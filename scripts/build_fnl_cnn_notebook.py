"""Builds notebooks/fnl_cnn_3models_kaggle.ipynb: trains FNL-CNN on Bojnord, MIMII pump (-6 dB) and MIMII-DG fan
and exports one web-app weight file per dataset. Run:  python scripts/build_fnl_cnn_notebook.py"""
import os, nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FNL_SRC = open(os.path.join(ROOT, "src", "fnlcnn", "__init__.py")).read()
FNL_SRC = "import math" + FNL_SRC.split("import math", 1)[1]

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# FNL-CNN: train on Bojnord, MIMII and MIMII-DG and download the three model weights

**Nothing has to be edited.** Attach the datasets, choose the GPU, press *Run All*.

1. **Add Input** (right panel) – add any of these Kaggle datasets (one, two or all three):
   * **Bojnord induction-motor sound dataset** – one folder per class (`Bearing fault`, `Blocked rotor`, `Normal`, …);
   * **MIMII pump** – folders `-6_dB_pump/pump/id_xx/normal|abnormal/*.wav` (−6 dB is used; another SNR is used if −6 dB is not attached);
   * **MIMII-DG (DCASE 2022 Task 2) fan** – files `fan/train|test/section_0x_*_normal|anomaly_*.wav`.
2. **Settings → Accelerator → GPU T4** (one GPU is enough).
3. **Run All**. Each dataset is found automatically; datasets that are not attached are skipped with a message.
4. The last cell shows download links:
   `fnl_cnn_bojnord.pt`, `fnl_cnn_mimii_pump.pt`, `fnl_cnn_mimii_dg_fan.pt` and **`fnl_cnn_all_models.zip`** (all three).
   They are also in the *Output* panel under `/kaggle/working`.
5. Put the `.pt` files in `webapp\backend\models\fnl_cnn\` and restart `python main.py`.
   Each file appears in the app as its own model (*FNL-CNN · Bojnord motor*, *FNL-CNN · MIMII pump −6 dB*, *FNL-CNN · MIMII-DG fan*).

Protocol of the FNL-CNN paper: 16 kHz mono, 10-s clips, 128-band log-Mel; locked test split before any statistic
(20 % Bojnord, 10 % MIMII / MIMII-DG), stratified by class and machine ID / section; 15 % of the development pool for
early stopping and threshold selection; RA-FreqNorm statistics from the training split only (K = 4);
random 6-s crops and frequency/time masks (12/40, p = 0.5); AdamW 2e-3, weight decay 1e-2, 5 warm-up epochs + cosine,
60 epochs (min 15, patience 12); batch 16 (Bojnord) / 32 (MIMII); cross-entropy with square-root inverse-frequency
class weights and label smoothing 0.05. Bojnord: only the .wav copies (the .mp3 files duplicate them) and no
"Low quality clips" folder. MIMII-DG: the train and test files of sections 00–02 are pooled (3,600 fan clips).
Expected run time on a T4: about 35–60 min for all three.
""")

code(r"""
import os, re, glob, json, math, random, time, zipfile, gc
import numpy as np, torch, torch.nn as nn
import librosa
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report

INPUT_ROOT = os.environ.get("FNL_INPUT", "/kaggle/input")
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "fnl_cnn_out"
SEED = 42
EPOCHS, MIN_EPOCHS, PATIENCE, WARMUP = int(os.environ.get("FNL_EPOCHS", 60)), 15, 12, 5
MIN_EPOCHS, PATIENCE, WARMUP = min(MIN_EPOCHS, EPOCHS), min(PATIENCE, EPOCHS), min(WARMUP, max(1, EPOCHS // 4))
LR, WEIGHT_DECAY, LABEL_SMOOTHING, VAL_FRAC = 2e-3, 1e-2, 0.05, 0.15

JOBS = [  # key, name shown in the app, locked-test fraction, batch size
    {"key": "bojnord",      "name": "Bojnord motor",     "test_frac": 0.20, "batch": 16},
    {"key": "mimii_pump",   "name": "MIMII pump -6 dB",  "test_frac": 0.10, "batch": 32},
    {"key": "mimii_dg_fan", "name": "MIMII-DG fan",      "test_frac": 0.10, "batch": 32},
]
MIMII_MACHINE, MIMII_SNR = "pump", "-6"
DG_MACHINE, DG_SECTIONS = "fan", ("00", "01", "02")

os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "",
      "| torch", torch.__version__, "| librosa", librosa.__version__, "| input:", INPUT_ROOT)
""")

md("## 1. FNL-CNN and RA-FreqNorm (same code as `src/fnlcnn`, which the web-app backend uses)")
code(FNL_SRC.strip())

md("## 2. Find the three datasets in the attached inputs")
code(r'''
AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg")
ID_RE, SNR_RE = re.compile(r"^id_\d+$", re.I), re.compile(r"(-?\d+)\s*_?\s*db", re.I)
DG_RE = re.compile(r"^section_(\d+)_(source|target)_(train|test)_(normal|anomaly)_", re.I)

def canon(name):
    n = name.strip().lower().replace("_", " ").replace("-", " ")
    if "abnormal" in n or "anomal" in n: return "Abnormal"
    if n.startswith("normal") or n.startswith("healthy"): return "Normal"
    if "low quality" in n: return None
    if "bearing" in n: return "Bearing"
    if "fan" in n: return "Blocking Cooling Fan"
    if "rotor" in n and "bar" not in n: return "Blocking the Rotor"
    if "bar" in n: return "Broken Bar"
    if "short" in n: return "Short Circuit Fault"
    return None

audio = []
for dp, _, fs in os.walk(INPUT_ROOT, followlinks=True):
    audio += [os.path.join(dp, f) for f in fs if f.lower().endswith(AUDIO_EXT)]
print(f"{len(audio):,} audio files under {INPUT_ROOT}")

mimii, dg, boj = {}, {}, {}
for f in audio:
    parts = f.split(os.sep); base, parent = parts[-1], parts[-2]
    m = DG_RE.match(base)
    if m:                                                          # MIMII-DG (DCASE 2022 Task 2)
        machine = parts[-3].lower()
        if machine == DG_MACHINE and m.group(1) in DG_SECTIONS:
            dg[(machine, base.lower())] = (f, "Abnormal" if m.group(4).lower() == "anomaly" else "Normal",
                                           f"section_{m.group(1)}_{m.group(2).lower()}")
        continue
    if parent.lower() in ("normal", "abnormal") and len(parts) > 3 and ID_RE.match(parts[-3]):   # MIMII
        machine = parts[-4].lower()
        snr = next((s.group(1) for p in parts for s in [SNR_RE.search(p)] if s), "unknown")
        mimii.setdefault((machine, snr), {})[(parts[-3], parent.lower(), base)] = (
            f, "Abnormal" if parent.lower() == "abnormal" else "Normal", parts[-3])
        continue
    c = canon(parent)                                              # Bojnord: one folder per class
    if c and c not in ("Abnormal",):
        root = os.path.dirname(os.path.dirname(f))
        boj.setdefault(root, []).append((f, c, "all"))

def pick_bojnord():
    roots = [(len({c for _, c, _ in v}), r) for r, v in boj.items() if len({c for _, c, _ in v}) >= 3]
    if not roots: return None
    items = boj[max(roots)[1]]
    if any(f.lower().endswith(".wav") for f, _, _ in items):      # .mp3 copies duplicate the .wav files
        items = [x for x in items if x[0].lower().endswith(".wav")]
    return items

def pick_mimii():
    keys = [k for k in mimii if k[0] == MIMII_MACHINE] or list(mimii)
    if not keys: return None
    pref = [k for k in keys if k[1] == MIMII_SNR and k[0] == MIMII_MACHINE]
    k = pref[0] if pref else max(keys, key=lambda k: len(mimii[k]))
    print(f"  MIMII: using machine={k[0]}, SNR={k[1]} dB  (available: {sorted(mimii)})")
    return list(mimii[k].values())

DATA = {"bojnord": pick_bojnord(), "mimii_pump": pick_mimii(), "mimii_dg_fan": list(dg.values()) or None}
for j in JOBS:
    d = DATA[j["key"]]
    if d:
        from collections import Counter
        print(f"FOUND   {j['name']:18s} {len(d):6,} files  {dict(Counter(c for _, c, _ in d))}")
    else:
        print(f"MISSING {j['name']:18s} -> attach it with 'Add Input' to also get this model")
''')

md("## 3. Training and export function (one call per dataset)")
code(r'''
CROP = int(round(6.0 * PREPROCESS["sr"] / PREPROCESS["hop"]))      # 6-s random crop = 188 frames

def featurize(f):
    y, _ = librosa.load(f, sr=PREPROCESS["sr"], mono=True)
    return log_mel(y)

def strat_split(idx, frac, y, g, rng):
    a, b = [], []
    keys = [f"{y[i]}|{g[i]}" for i in idx]
    for k in sorted(set(keys)):
        m = [i for i, kk in zip(idx, keys) if kk == k]
        rng.shuffle(m)
        n = int(round(frac * len(m)))
        if n == 0 and len(m) >= 3: n = 1
        b += m[:n]; a += m[n:]
    return np.array(sorted(a)), np.array(sorted(b))

def augment(z):
    B, _, Fq, T = z.shape
    s = torch.randint(0, T - CROP + 1, (B,), device=z.device)
    z = torch.stack([z[i, :, :, s[i]:s[i] + CROP] for i in range(B)])
    for i in range(B):
        if random.random() < 0.5:
            w = random.randint(0, 12); f0 = random.randint(0, Fq - w); z[i, :, f0:f0 + w, :] = 0
        if random.random() < 0.5:
            w = random.randint(0, 40); t0 = random.randint(0, CROP - w); z[i, :, :, t0:t0 + w] = 0
    return z

@torch.no_grad()
def predict(model, Z, idx, bs=64):
    model.eval(); out = []
    for i in range(0, len(idx), bs):
        zb = torch.from_numpy(Z[idx[i:i + bs]].astype(np.float32))[:, None].to(DEVICE)
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            out.append(torch.softmax(model(zb).float(), 1).cpu().numpy())
    return np.concatenate(out)

def run_job(job, items):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    key, name = job["key"], job["name"]
    print(f"\n{'=' * 80}\n{name}\n{'=' * 80}")
    labels = sorted({c for _, c, _ in items})
    classes = ["Normal", "Abnormal"] if set(labels) == {"Normal", "Abnormal"} else labels   # binary: index 1 = fault
    binary = len(classes) == 2
    files = np.array([f for f, _, _ in items]); y = np.array([classes.index(c) for _, c, _ in items])
    g = np.array([gr for _, _, gr in items])
    rng = random.Random(SEED)
    dev, test = strat_split(list(range(len(files))), job["test_frac"], y, g, rng)
    tr, va = strat_split(list(dev), VAL_FRAC, y, g, rng)
    print(f"classes {classes}\ntrain {len(tr)} | val {len(va)} | locked test {len(test)}")

    t0 = time.time()
    X = np.stack(Parallel(n_jobs=os.cpu_count(), batch_size=16)(delayed(featurize)(f) for f in files))
    stats = fit_stats(X[tr], K=4, sigma_min=0.5, s_min=0.1)          # training split only
    Z = np.stack([ra_freqnorm(x, stats) for x in X]).astype(np.float16); del X; gc.collect()
    print(f"features {Z.shape} in {time.time() - t0:.0f} s")

    model = FNLCNN(len(classes)).to(DEVICE)
    counts = np.bincount(y[tr], minlength=len(classes)).astype(np.float64)
    cw = np.sqrt(counts.sum() / np.maximum(counts, 1)); cw /= cw.mean()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=DEVICE), label_smoothing=LABEL_SMOOTHING)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    bs = job["batch"]; steps = max(1, math.ceil(len(tr) / bs))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / (WARMUP * steps) if s < WARMUP * steps else
                                              0.5 * (1 + math.cos(math.pi * (s - WARMUP * steps) / max(1, (EPOCHS - WARMUP) * steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    score = (lambda p, t: roc_auc_score(t, p[:, 1]) if len(set(t)) > 1 else accuracy_score(t, p.argmax(1))) if binary \
        else (lambda p, t: f1_score(t, p.argmax(1), average="macro"))
    best, best_ep, best_sd, ytr = -1.0, 0, None, torch.tensor(y[tr])
    for ep in range(1, EPOCHS + 1):
        model.train(); perm = np.random.permutation(len(tr)); tl = 0.0; t1 = time.time()
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2: continue
            zb = augment(torch.from_numpy(Z[tr[b]].astype(np.float32))[:, None].to(DEVICE))
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                loss = crit(model(zb).float(), ytr[b].to(DEVICE))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(b)
        v = score(predict(model, Z, va), y[va]); flag = ""
        if v > best:
            best, best_ep, flag = v, ep, " *"
            best_sd = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        print(f"epoch {ep:3d}  loss {tl / len(tr):.4f}  val {'AUC' if binary else 'macro-F1'} {v:.4f}  {time.time() - t1:.1f}s{flag}")
        if ep >= MIN_EPOCHS and ep - best_ep >= PATIENCE:
            print("early stop"); break
    model.load_state_dict(best_sd)

    thr = None
    if binary:
        pv = predict(model, Z, va)
        cand = np.unique(np.round(pv[:, 1], 4))
        thr = float(max(cand, key=lambda t: f1_score(y[va], (pv[:, 1] >= t).astype(int), zero_division=0)))
    pt = predict(model, Z, test); yt = y[test]
    yhat = (pt[:, 1] >= thr).astype(int) if binary else pt.argmax(1)
    res = {"model": name, "accuracy": float(accuracy_score(yt, yhat)), "macro_f1": float(f1_score(yt, yhat, average="macro"))}
    if binary:
        res["f1_fault"] = float(f1_score(yt, yhat, zero_division=0))
        res["auc"] = float(roc_auc_score(yt, pt[:, 1])) if len(set(yt)) > 1 else float("nan")
        res["threshold"] = thr
    print(f"\nbest epoch {best_ep} (val {best:.4f})\nlocked test: " + ", ".join(f"{k} {v:.4f}" for k, v in res.items() if k != "model"))
    print(classification_report(yt, yhat, labels=list(range(len(classes))), target_names=classes, digits=4, zero_division=0))
    print("confusion matrix (rows = true):\n", confusion_matrix(yt, yhat, labels=list(range(len(classes)))))

    path = os.path.join(OUT_DIR, f"fnl_cnn_{key}.pt")
    torch.save({"state_dict": best_sd, "classes": classes, "stats": stats, "threshold": thr, "widths": (72, 112, 152),
                "preprocess": PREPROCESS, "dataset_name": name,
                "info": {"seed": SEED, "best_epoch": best_ep, "n_train": int(len(tr)), "n_val": int(len(va)),
                         "n_test": int(len(test)), "test": {k: v for k, v in res.items() if k != "model"}}}, path)
    json.dump({"classes": classes, "train": files[tr].tolist(), "val": files[va].tolist(), "test": files[test].tolist()},
              open(os.path.join(OUT_DIR, f"fnl_cnn_{key}_split.json"), "w"))

    m2, meta = load_checkpoint(path, "cpu")                           # reload exactly as the backend does
    yv, _ = librosa.load(files[test[0]], sr=PREPROCESS["sr"], mono=True)
    with torch.no_grad():
        p = torch.softmax(m2(torch.from_numpy(ra_freqnorm(log_mel(yv), meta["stats"]))[None, None]), 1)[0].numpy()
    print(f"reload check: {os.path.basename(files[test[0]])} -> {meta['classes'][int(p.argmax())]} ({p.max():.3f})")
    print(f"saved {path} ({os.path.getsize(path) / 1e6:.2f} MB)")
    del Z, model; gc.collect(); torch.cuda.empty_cache()
    return path, res
''')

md("## 4. Train and export all available datasets")
code(r'''
EXPORTED, RESULTS = [], []
for job in JOBS:
    if not DATA[job["key"]]:
        print(f"\nskipping {job['name']}: dataset not attached"); continue
    try:
        path, res = run_job(job, DATA[job["key"]])
        EXPORTED.append(path); RESULTS.append(res)
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"{job['name']} failed: {e} -- continuing with the next dataset")

print("\nSUMMARY (locked test)")
for r in RESULTS:
    print("  " + f"{r['model']:18s} " + "  ".join(f"{k}={v:.4f}" for k, v in r.items() if k not in ("model",)))
''')

md("## 5. Download")
code(r'''
readme = ("Copy the .pt files into  webapp\\backend\\models\\fnl_cnn\\  and restart the backend (python main.py).\n"
          "Each file is listed in the app as its own model.\n\n" +
          "\n".join(f"{os.path.basename(p)}: {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})}"
                    for p, r in zip(EXPORTED, RESULTS)))
open(os.path.join(OUT_DIR, "README_fnl_cnn.txt"), "w").write(readme)
with zipfile.ZipFile(os.path.join(OUT_DIR, "fnl_cnn_all_models.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for p in EXPORTED: z.write(p, os.path.basename(p))
    z.write(os.path.join(OUT_DIR, "README_fnl_cnn.txt"), "README_fnl_cnn.txt")
print(readme)
try:
    from IPython.display import FileLink, display
    os.chdir(OUT_DIR)
    for p in EXPORTED + [os.path.join(OUT_DIR, "fnl_cnn_all_models.zip")]:
        display(FileLink(os.path.basename(p)))
except Exception:
    pass
print("\nClick a link above, or Output panel -> /kaggle/working -> fnl_cnn_all_models.zip -> Download.")
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": False}})
out = os.path.join(ROOT, "notebooks", "fnl_cnn_3models_kaggle.ipynb")
nbf.write(nb, out)
print("wrote", out)
