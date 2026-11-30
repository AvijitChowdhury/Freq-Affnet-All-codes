"""Prepare the queue, launch one worker process per GPU and monitor progress."""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

from .config import load_config, save_config
from .jobs import build_jobs, paths, worker_loop


def prepare(cfg, log=print):
    from .data import build_registry
    P = paths(cfg)
    for k in ("results", "locks", "logs"):
        os.makedirs(P[k], exist_ok=True)
    os.makedirs(cfg["cache_dir"], exist_ok=True)
    # reuse results of earlier sessions (attach the previous notebook output as a Kaggle input)
    n_reused = 0
    for d in cfg.get("resume_dirs") or []:
        for f in glob.glob(os.path.join(d, "**", "results", "*.json"), recursive=True):
            dst = os.path.join(P["results"], os.path.basename(f))
            if not os.path.exists(dst):
                shutil.copy(f, dst)
                n_reused += 1
        for f in glob.glob(os.path.join(d, "**", "artifacts", "*", "*"), recursive=True):
            rel = os.path.relpath(f, os.path.dirname(os.path.dirname(f)))
            dst = os.path.join(cfg["out_dir"], "artifacts", rel)
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy(f, dst)
    registry = build_registry(cfg)
    jobs = build_jobs(cfg, registry)
    with open(P["registry"], "w") as f:
        json.dump(registry, f)
    with open(P["jobs"], "w") as f:
        json.dump(jobs, f, indent=1)
    save_config(cfg, P["config"])
    for lk in glob.glob(os.path.join(P["locks"], "*.lock")):   # stale locks of a killed session
        os.remove(lk)
    done = sum(os.path.exists(os.path.join(P["results"], j["id"] + ".json")) for j in jobs)
    log("datasets: " + ", ".join(f"{k} ({len(v['files'])} files, {len(v['classes'])} classes)"
                                 for k, v in registry.items() if not k.startswith("G_")))
    n_gen = sum(k.startswith("G_") for k in registry)
    if n_gen:
        log(f"generalization datasets: {n_gen}")
    by_group = {}
    for j in jobs:
        by_group[j["group"]] = by_group.get(j["group"], 0) + 1
    log(f"jobs: {len(jobs)} {by_group}; already done: {done} (reused from earlier sessions: {n_reused})")
    return registry, jobs


def launch(cfg, n_workers=None, log=print, poll=60, block=True):
    """Start one worker per GPU (CUDA_VISIBLE_DEVICES pinned) and print progress every `poll` seconds."""
    import torch
    P = paths(cfg)
    n_gpu = torch.cuda.device_count()
    n_workers = n_workers or max(1, n_gpu)
    procs = []
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for w in range(n_workers):
        env = dict(os.environ, PYTHONPATH=src + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        if n_gpu:
            env["CUDA_VISIBLE_DEVICES"] = str(w % n_gpu)
        logf = open(os.path.join(P["logs"], f"worker{w}.log"), "a")
        procs.append(subprocess.Popen([sys.executable, "-u", "-m", "freqaffnet.runner", "worker",
                                       "--config", P["config"], "--worker", str(w)],
                                      stdout=logf, stderr=subprocess.STDOUT, env=env))
        time.sleep(2)
    log(f"launched {n_workers} worker(s); logs in {P['logs']}")
    if block:
        monitor(cfg, procs, poll, log)
    return procs


def status(cfg):
    P = paths(cfg)
    with open(P["jobs"]) as f:
        jobs = json.load(f)
    s = {"total": len(jobs), "done": 0, "failed": 0, "running": []}
    for j in jobs:
        if os.path.exists(os.path.join(P["results"], j["id"] + ".json")):
            s["done"] += 1
        elif os.path.exists(os.path.join(P["results"], j["id"] + ".error.txt")):
            s["failed"] += 1
        if os.path.exists(os.path.join(P["locks"], j["id"] + ".lock")):
            s["running"].append(j["id"])
    return s


def monitor(cfg, procs, poll=60, log=print):
    t0 = time.time()
    try:
        while any(p.poll() is None for p in procs):
            time.sleep(poll)
            s = status(cfg)
            log(f"[{(time.time() - t0) / 60:6.1f} min] done {s['done']}/{s['total']}, failed {s['failed']}, "
                f"running: {', '.join(s['running']) or '-'}")
    except KeyboardInterrupt:
        log("monitor interrupted; workers keep running in the background (call status(cfg) or stop(procs))")
        return
    s = status(cfg)
    log(f"all workers finished: done {s['done']}/{s['total']}, failed {s['failed']}")


def stop(procs):
    for p in procs:
        if p.poll() is None:
            p.terminate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["worker", "prepare", "launch"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--worker", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.cmd == "worker":
        import torch
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = True
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
        log = lambda m: print(time.strftime("%H:%M:%S ") + m, flush=True)
        log(f"[worker {a.worker}] device {dev} ({name})")
        worker_loop(cfg, a.worker, dev, log)
    elif a.cmd == "prepare":
        prepare(cfg)
    else:
        prepare(cfg)
        launch(cfg)


if __name__ == "__main__":
    main()
