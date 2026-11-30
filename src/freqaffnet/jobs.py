"""Experiment queue: one job = one training run. Jobs are claimed by the GPU workers through lock files,
so two T4s work through the queue in parallel and an interrupted session resumes where it stopped."""
import json
import os
import time
import traceback

import numpy as np

MAIN_DATASETS = ["Bojnord", "M0", "M2", "M4", "M6"]


def _job(group, ds, model="freqaffnet", split=None, tasks=(), **over):
    split = split or {"type": "cv", "fold": 0}
    tag = "_".join(f"{k}-{v}" for k, v in sorted(over.items()))
    sp = f"f{split['fold']}" if split["type"] == "cv" else f"p{int(round(split['train_frac'] * 100))}s{split['seed']}"
    jid = "__".join(x for x in [group, ds, model, tag, sp] if x)
    return {"id": jid, "group": group, "dataset": ds, "model": model, "split": split,
            "overrides": over, "tasks": list(tasks)}


def build_jobs(cfg, registry):
    g = cfg["groups"]
    main = [d for d in MAIN_DATASETS if d in registry]
    gen = sorted(d for d in registry if d.startswith("G_"))
    nf, naf = cfg["n_folds"], min(cfg["ablation_folds"], cfg["n_folds"])
    jobs = []
    cv = lambda k: {"type": "cv", "fold": k}
    if g.get("main"):
        for k in range(nf):
            for d in main:
                tasks = ["classifiers", "noise"] + (["efficiency", "save"] if k == 0 else [])
                jobs.append(_job("main", d, split=cv(k), tasks=tasks))
    if g.get("ablation"):
        for v in ["no_ftc", "no_se", "no_ppm", "uniform_se", "no_aff", "resnet_fpn"]:
            for k in range(naf):
                for d in main:
                    jobs.append(_job("ablation", d, v, cv(k), tasks=["efficiency"] if k == 0 else []))
    if g.get("sota"):
        for m in ["effnet_att", "vit", "hybrid", "resnet18"]:
            for k in range(naf):
                for d in main:
                    jobs.append(_job("sota", d, m, cv(k), tasks=["efficiency"] if k == 0 else []))
    if g.get("resolution"):
        for r in cfg["res_ablation"]:
            for k in range(naf):
                for d in main:
                    jobs.append(_job("resolution", d, split=cv(k), tasks=["efficiency"] if k == 0 else [], res=r))
    if g.get("augmentation"):
        for a in ["none", "medium", "heavy"]:
            for k in range(naf):
                for d in main:
                    jobs.append(_job("augmentation", d, split=cv(k), aug=a))
    if g.get("optimizer"):
        for o in ["adam", "sgd", "rmsprop"]:
            for k in range(naf):
                for d in main:
                    jobs.append(_job("optimizer", d, split=cv(k), optimizer=o))
    if g.get("trainsize"):
        ep = cfg["group_epochs"].get("trainsize")
        for s in cfg["trainsize_seeds"]:
            for p in cfg["train_fracs"]:
                for d in main:
                    jobs.append(_job("trainsize", d, split={"type": "holdout", "train_frac": p, "seed": s},
                                     tasks=["train_acc"], epochs=ep))
    if g.get("generalization"):
        ep = cfg["group_epochs"].get("generalization")
        for d in gen:
            jobs.append(_job("generalization", d, split={"type": "holdout", "train_frac": 0.85, "seed": 0,
                                                       "val_frac": 0.15 / 0.85},
                             tasks=["latency"], epochs=ep))
    return jobs


# ------------------------------------------------------------------ one job
def run_job(cfg, job, registry, device, log=print):
    import joblib
    import torch

    from . import data as D
    from .audio import add_white_noise, seg_to_image
    from .engine import (CLASSIFIERS, PCASVM, efficiency, metrics, predict, to_device_images, train_model)
    from .models import build_model, count_params

    t_job = time.time()
    ov = job["overrides"]
    ds = job["dataset"]
    entry = registry[ds]
    D.ensure_cache(cfg, ds, entry, n_proc=max(1, (os.cpu_count() or 2) // 2), log=log)
    imgs, waves, meta = D.load_cache(cfg, ds)
    labels, groups = np.asarray(meta["labels"]), np.asarray(meta["groups"])
    C = len(meta["classes"])
    sp = job["split"]
    if sp["type"] == "cv":
        tr, va, te = D.cv_split(labels, groups, sp["fold"], cfg)
        seed = cfg["seed"] + sp["fold"]
    else:
        tr, va, te = D.holdout_split(labels, groups, sp["train_frac"], sp["seed"], cfg, sp.get("val_frac"))
        seed = cfg["seed"] + sp["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    res = ov.get("res") or cfg["res"]
    xtr, tr = to_device_images(imgs, tr, res, device)
    xva, va = to_device_images(imgs, va, res, device)
    xte, te = to_device_images(imgs, te, res, device)
    yt = lambda idx: torch.as_tensor(labels[idx], device=device, dtype=torch.long)
    ytr, yva, yte = yt(tr), yt(va), yt(te)
    log(f"  {job['id']}: train {len(tr)} / val {len(va)} / test {len(te)} segments, res {res}")

    model = build_model(job["model"], C, cfg, res).to(device).to(memory_format=torch.channels_last)
    fit = train_model(model, xtr, ytr, xva, yva, cfg, log=log, aug=ov.get("aug"),
                      optimizer=ov.get("optimizer"), epochs=ov.get("epochs"))
    mean, std = fit.pop("mean"), fit.pop("std")
    amp = cfg["amp"]
    lo_tr, f_tr = predict(model, xtr, mean, std, cfg["eval_batch"], amp)
    lo_va, f_va = predict(model, xva, mean, std, cfg["eval_batch"], amp)
    lo_te, f_te = predict(model, xte, mean, std, cfg["eval_batch"], amp)
    Ftr, Fva, Fte = f_tr.cpu().numpy(), f_va.cpu().numpy(), f_te.cpu().numpy()
    Ytr, Yva, Yte = labels[tr], labels[va], labels[te]

    res_out = {"job": job, "classes": meta["classes"], "n_train": len(tr), "n_val": len(va), "n_test": len(te),
               "n_files": meta["n_files"], "res": res, "params": count_params(model), **fit}
    res_out["softmax"] = metrics(Yte, lo_te.argmax(1).cpu().numpy(), C)

    t0 = time.time()
    clf = PCASVM(cfg["pca_components"], cfg["svm_C"]).fit(Ftr, Ytr)
    res_out["svm_fit_seconds"] = round(time.time() - t0, 2)
    res_out["pca"] = {"k": clf.pca.n_components_, "explained": clf.explained, "k95": clf.k95}
    yp = clf.predict(Fte)
    res_out["proposed"] = metrics(Yte, yp, C)
    res_out["y_test"], res_out["y_pred"] = Yte.tolist(), yp.tolist()
    if "train_acc" in job["tasks"]:
        res_out["proposed_train"] = metrics(Ytr, clf.predict(Ftr), C)
    if "classifiers" in job["tasks"]:
        res_out["classifiers"] = {"ovr_rbf": res_out["proposed"]["acc"]}
        for name, kw in CLASSIFIERS.items():
            if name == "ovr_rbf":
                continue
            try:
                res_out["classifiers"][name] = metrics(Yte, PCASVM(cfg["pca_components"], cfg["svm_C"], **kw)
                                                       .fit(Ftr, Ytr).predict(Fte), C)["acc"]
            except Exception as e:
                res_out["classifiers"][name] = None
                log(f"    classifier {name} failed: {e}")

    if "noise" in job["tasks"] and waves is not None:
        rng = np.random.default_rng(seed)
        res_out["noise"] = {"clean": res_out["proposed"]["acc"]}
        for snr in cfg["noise_snrs"]:
            noisy = np.stack([seg_to_image(add_white_noise(waves[i].astype(np.float32), snr, rng), cfg,
                                           imgs.shape[1]) for i in te])
            xn, _ = to_device_images(noisy, np.arange(len(te)), res, device)
            _, fn = predict(model, xn, mean, std, cfg["eval_batch"], amp)
            res_out["noise"][str(snr)] = float(np.mean(clf.predict(fn.cpu().numpy()) == Yte))
            del xn
        log(f"    noise: {res_out['noise']}")

    if "efficiency" in job["tasks"] or "latency" in job["tasks"]:
        torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
        eff = efficiency(model, res, device, n_iter=200 if "efficiency" in job["tasks"] else 100)
        if "efficiency" in job["tasks"] and res != 224:
            try:
                e224 = efficiency(build_model(job["model"], C, cfg, 224).to(device), 224, device, 10, 30)
                eff["gflops_224"] = e224.get("gflops")
            except Exception:
                pass
        x1 = Fte[:1]
        t0 = time.perf_counter()
        for _ in range(100):
            clf.predict(x1)
        eff["pca_svm_ms"] = (time.perf_counter() - t0) * 10
        res_out["efficiency"] = eff

    if "save" in job["tasks"]:
        adir = os.path.join(cfg["out_dir"], "artifacts", f"{ds}_{job['model']}_fold{sp.get('fold', 0)}")
        os.makedirs(adir, exist_ok=True)
        clf.calibrate(Fva, Yva)
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "variant": job["model"],
                    "n_classes": C, "classes": meta["classes"], "res": res, "mean": mean.cpu().tolist(),
                    "std": std.cpu().tolist(), "preprocess": {k: cfg[k] for k in
                    ["sr", "seg_sec", "min_peak", "min_len", "n_fft", "hop", "n_mels", "fmin", "fmax", "top_db",
                     "img_size"]}}, os.path.join(adir, "model.pt"))
        joblib.dump(clf, os.path.join(adir, "pca_svm.joblib"))
        np.savez_compressed(os.path.join(adir, "test_features.npz"), features=Fte, labels=Yte, index=te,
                            pred=yp)
        res_out["artifact_dir"] = adir

    if job["group"] == "generalization" and cfg.get("delete_gen_cache", True):
        import shutil
        del imgs, waves
        shutil.rmtree(D.cache_paths(cfg, ds)["dir"], ignore_errors=True)
    res_out["job_seconds"] = round(time.time() - t_job, 1)
    log(f"  done {job['id']}: proposed acc {res_out['proposed']['acc']:.4f}, softmax "
        f"{res_out['softmax']['acc']:.4f}, {res_out['epochs_run']} epochs, {res_out['job_seconds']} s")
    del xtr, xva, xte, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res_out


# ------------------------------------------------------------------ queue helpers
def paths(cfg):
    o = cfg["out_dir"]
    return {"results": os.path.join(o, "results"), "locks": os.path.join(o, "locks"),
            "logs": os.path.join(o, "logs"), "jobs": os.path.join(o, "jobs.json"),
            "registry": os.path.join(o, "registry.json"), "config": os.path.join(o, "config.json")}


def worker_loop(cfg, worker_id, device, log):
    P = paths(cfg)
    with open(P["jobs"]) as f:
        jobs = json.load(f)
    with open(P["registry"]) as f:
        registry = json.load(f)
    for job in jobs:
        rpath = os.path.join(P["results"], job["id"] + ".json")
        lpath = os.path.join(P["locks"], job["id"] + ".lock")
        if os.path.exists(rpath):
            continue
        try:
            fd = os.open(lpath, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(worker_id).encode())
            os.close(fd)
        except FileExistsError:
            continue
        log(f"[worker {worker_id}] start {job['id']}")
        try:
            out = run_job(cfg, job, registry, device, log)
            tmp = rpath + ".tmp"
            with open(tmp, "w") as f:
                json.dump(out, f)
            os.replace(tmp, rpath)
            err = os.path.join(P["results"], job["id"] + ".error.txt")
            if os.path.exists(err):
                os.remove(err)
        except Exception:
            tb = traceback.format_exc()
            log(f"[worker {worker_id}] FAILED {job['id']}\n{tb}")
            with open(os.path.join(P["results"], job["id"] + ".error.txt"), "w") as f:
                f.write(tb)
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
        finally:
            if os.path.exists(lpath):
                os.remove(lpath)
    log(f"[worker {worker_id}] queue finished")
