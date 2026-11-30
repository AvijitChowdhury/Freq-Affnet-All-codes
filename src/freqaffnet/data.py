"""Dataset discovery, spectrogram caches (built once, shared by both GPU workers) and leakage-free splits."""
import json
import os
import re
import time
from multiprocessing import Pool

import numpy as np

from .audio import file_to_segments_and_images

AUDIO_EXT = (".wav", ".WAV")   # Bojnord .mp3 files are copies of the .wav files and are ignored

BOJNORD_KEYWORDS = [            # (canonical name, keywords that identify it in a folder / file name)
    ("Bearing", ["bearing"]),
    ("BlockedFan", ["fan", "cooling"]),
    ("BlockedRotor", ["blocked rotor", "blocked_rotor", "blockedrotor", "locked", "rotor block", "blocked",
                      "blocking the rotor", "blocking rotor"]),
    ("BrokenBar", ["broken", "bar"]),
    ("ShortCircuit", ["short", "circuit", "winding"]),
    ("Normal", ["normal", "healthy", "health"]),
]


def _canon(name):
    low = name.lower().replace("-", " ").replace("_", " ")
    for canon, keys in BOJNORD_KEYWORDS:
        if any(k.replace("_", " ") in low for k in keys):
            return canon
    return None


def discover_bojnord(root):
    """Return [(path, class_name)]. Classes come from sub-folder names (or file names as fallback)."""
    items = []
    for dirpath, _, files in os.walk(root):
        for f in sorted(files):
            if not f.endswith(AUDIO_EXT):
                continue
            path = os.path.join(dirpath, f)
            rel = os.path.relpath(dirpath, root)
            label = None
            if rel != ".":
                parts = rel.split(os.sep)
                if "low quality" in rel.lower().replace("_", " "):
                    continue                     # not one of the six classes of the paper
                label = _canon(parts[-1]) or _canon(rel) or parts[-1]
            if label is None:
                label = _canon(os.path.splitext(f)[0])
            if label is None:
                raise ValueError(f"Cannot infer the Bojnord class of {path}; put files in class sub-folders.")
            items.append((path, label))
    if not items:
        raise FileNotFoundError(f"No .wav files under {root}")
    return items


_SNR_RE = re.compile(r"^(-?6|0)_?dB", re.I)
_MACHINES = {"fan", "pump", "slider", "valve"}


def _snr_of(parts):
    for p in reversed(parts):                    # "-6_dB_pump", "-6dB", "6_dB", "minus6db", "m6dB"
        m = re.search(r"(minus|neg|-|(?<![a-z])m)?[ _]?(\d+)[ _]?db", p, re.I)
        if m:
            return ("-" if m.group(1) and m.group(2) != "0" else "") + m.group(2) + "dB"
    return "unknown"


def discover_mimii(root):
    """Return {(snr, machine, id): [(path, 'normal'|'abnormal')]} for every MIMII .wav under root.
    Folder names are matched case-insensitively and symbolic links are followed (Kaggle mounts inputs as links)."""
    out = {}
    for dirpath, _, files in os.walk(root, followlinks=True):
        wavs = [f for f in files if f.lower().endswith(".wav")]
        if not wavs:
            continue
        parts = os.path.normpath(dirpath).split(os.sep)
        low = [p.lower() for p in parts]
        label = next((p for p in reversed(low) if p in ("normal", "abnormal")), None)
        mid = next((p for p in reversed(low) if re.fullmatch(r"id_?\d+", p)), None)
        machine = next((p for p in reversed(low) if p in _MACHINES), None)
        if machine is None:                      # e.g. "-6_dB_pump"
            machine = next((m.group(1) for p in reversed(low) for m in [re.search(r"(fan|pump|slider|valve)", p)] if m), None)
        if None in (label, mid, machine):
            continue
        mid = "id_%02d" % int(re.sub(r"\D", "", mid))
        key = (_snr_of(parts), machine, mid)
        out.setdefault(key, []).extend((os.path.join(dirpath, f), label) for f in sorted(wavs))
    return out


def snr_tag(snr):
    return snr.replace("-", "m")


def build_registry(cfg):
    """Datasets used by the jobs: Bojnord, M0/M2/M4/M6 and (optionally) G_<snr>_<machine>_<id>."""
    reg = {}
    if cfg.get("bojnord_dir"):
        items = discover_bojnord(cfg["bojnord_dir"])
        reg["Bojnord"] = _entry(items, cfg["img_size"], True)
    if cfg.get("mimii_root"):
        mimii = discover_mimii(cfg["mimii_root"])
        mm = cfg["main_mimii"]
        for mid in mm["ids"]:
            key = (mm["snr"], mm["machine"], mid)
            if key in mimii:
                reg["M" + str(int(mid[-2:]))] = _entry(mimii[key], cfg["img_size"], True, ["normal", "abnormal"])
            else:
                print(f"[registry] MIMII {key} not found")
        gen = mimii.keys() if cfg.get("gen_mimii") == "all" else [tuple(k) for k in cfg.get("gen_mimii") or []]
        for key in sorted(gen):
            if key in mimii:
                name = f"G_{snr_tag(key[0])}_{key[1]}_{key[2]}"
                reg[name] = _entry(mimii[key], cfg["gen_cache_size"], False, ["normal", "abnormal"])
                reg[name]["meta"] = {"snr": key[0], "machine": key[1], "id": key[2]}
    return reg


def _entry(items, size, keep_wave, classes=None):
    labels = [lab for _, lab in items]
    classes = classes or sorted(set(labels))
    return {"files": [p for p, _ in items], "labels": [classes.index(l) for l in labels],
            "classes": classes, "cache_size": size, "keep_wave": keep_wave}


# --------------------------------------------------------------------------- caches
def cache_paths(cfg, name):
    d = os.path.join(cfg["cache_dir"], name)
    return {"dir": d, "img": os.path.join(d, "images.npy"), "wave": os.path.join(d, "waves.npy"),
            "meta": os.path.join(d, "meta.json"), "done": os.path.join(d, "DONE"),
            "lock": os.path.join(d, "BUILDING")}


def ensure_cache(cfg, name, entry, n_proc=2, log=print):
    """Build the cache of one dataset once. Concurrent workers wait for the builder."""
    cp = cache_paths(cfg, name)
    os.makedirs(cp["dir"], exist_ok=True)
    if os.path.exists(cp["done"]):
        return cp
    try:
        fd = os.open(cp["lock"], os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        while not os.path.exists(cp["done"]):
            if not os.path.exists(cp["lock"]):   # builder died: take over
                return ensure_cache(cfg, name, entry, n_proc, log)
            time.sleep(10)
        return cp
    try:
        t0 = time.time()
        size, keep = entry["cache_size"], entry["keep_wave"]
        args = [(p, cfg, size, keep) for p in entry["files"]]
        imgs, waves, seg_label, seg_group, errors = [], [], [], [], []
        with Pool(n_proc) as pool:
            for i, (path, im, wv, err) in enumerate(pool.imap(file_to_segments_and_images, args, chunksize=4)):
                if err:
                    errors.append((path, err))
                    continue
                imgs.append(im)
                if keep:
                    waves.append(wv)
                seg_label += [entry["labels"][i]] * len(im)
                seg_group += [i] * len(im)
        n = sum(len(x) for x in imgs)
        arr = np.lib.format.open_memmap(cp["img"], mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
        k = 0
        for im in imgs:
            arr[k:k + len(im)] = im
            k += len(im)
        arr.flush()
        del arr, imgs
        if keep:
            wv = [w for w in waves if w is not None]
            np.save(cp["wave"], np.concatenate(wv) if wv else np.zeros((0, 1), np.float16))
        meta = {"name": name, "n": n, "size": size, "labels": seg_label, "groups": seg_group,
                "classes": entry["classes"], "n_files": len(entry["files"]), "errors": errors,
                "files": entry["files"], "seconds": round(time.time() - t0, 1)}
        with open(cp["meta"], "w") as f:
            json.dump(meta, f)
        open(cp["done"], "w").close()
        log(f"[cache] {name}: {n} segments from {len(entry['files'])} files in {meta['seconds']} s"
            + (f", {len(errors)} unreadable" if errors else ""))
    finally:
        if os.path.exists(cp["lock"]):
            os.remove(cp["lock"])
    return cp


def load_cache(cfg, name):
    cp = cache_paths(cfg, name)
    with open(cp["meta"]) as f:
        meta = json.load(f)
    imgs = np.load(cp["img"], mmap_mode="r")
    waves = np.load(cp["wave"], mmap_mode="r") if os.path.exists(cp["wave"]) else None
    return imgs, waves, meta


# --------------------------------------------------------------------------- splits
def _group_table(labels, groups, split_level):
    labels = np.asarray(labels)
    groups = np.arange(len(labels)) if split_level == "segment" else np.asarray(groups)
    ug, first = np.unique(groups, return_index=True)
    return labels, groups, ug, labels[first]


def _expand(groups, chosen):
    return np.where(np.isin(groups, chosen))[0]


def _split_groups(ug, glab, test_size, seed):
    """Stratified split of recordings; each side keeps at least one recording of every class when possible."""
    from sklearn.model_selection import train_test_split
    ug, glab = np.asarray(ug), np.asarray(glab)
    n, n_cls = len(ug), len(np.unique(glab))
    n_test = int(round(test_size * n))
    strat = None
    if np.min(np.bincount(glab)[np.unique(glab)]) >= 2:
        strat = glab
        n_test = min(max(n_test, n_cls), n - n_cls)
    n_test = min(max(n_test, 1), n - 1)
    return train_test_split(ug, test_size=n_test, random_state=seed, stratify=strat)


def cv_split(labels, groups, fold, cfg):
    """Fold `fold` of stratified K-fold over recordings; 15 % of the training recordings -> validation."""
    from sklearn.model_selection import StratifiedKFold
    labels, groups, ug, glab = _group_table(labels, groups, cfg["split_level"])
    skf = StratifiedKFold(n_splits=cfg["n_folds"], shuffle=True, random_state=cfg["seed"])
    tr_g, te_g = list(skf.split(ug, glab))[fold]
    tr_g, va_g = _split_groups(ug[tr_g], glab[tr_g], cfg["val_frac"], cfg["seed"] + fold)
    return _expand(groups, tr_g), _expand(groups, va_g), _expand(groups, ug[te_g])


def holdout_split(labels, groups, train_frac, seed, cfg, val_frac=None):
    """Stratified train/test split of recordings (Table 9, 13); validation carved from the training part."""
    labels, groups, ug, glab = _group_table(labels, groups, cfg["split_level"])
    tr_g, te_g = _split_groups(ug, glab, 1.0 - train_frac, seed)
    vf = cfg["val_frac"] if val_frac is None else val_frac
    gl = dict(zip(ug, glab))
    tr_g, va_g = _split_groups(np.asarray(tr_g), np.asarray([gl[g] for g in tr_g]), vf, seed + 100)
    return _expand(groups, tr_g), _expand(groups, va_g), _expand(groups, te_g)
