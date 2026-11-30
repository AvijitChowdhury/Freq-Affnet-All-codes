"""Generate notebooks/freqaffnet_kaggle_t4x2.ipynb from the package sources (single source of truth).

    python scripts/build_notebook.py
"""
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "src", "freqaffnet")
MODULES = ["__init__.py", "config.py", "audio.py", "data.py", "models.py", "engine.py", "jobs.py", "runner.py",
           "report.py", "viz.py"]

md = lambda s: nbf.v4.new_markdown_cell(s.strip())
code = lambda s: nbf.v4.new_code_cell(s.strip())

cells = [md("""
# Freq-AFFNet — all experiments on Kaggle (2 × T4)

Reproduces every experiment of *Real-Time Acoustic Fault Diagnosis of Induction Motors Using Freq-AFFNet*:

| Group | Paper item | Jobs (default) |
|---|---|---|
| `main` | Table 5 (overall), Table 8 upper block (SVM kernels), Table 10 (noise), Table 11 (efficiency), Figs. 11–12, confusion matrices | 5 datasets × 5 folds |
| `ablation` | Table 6 (+ uniform SE, static fusion, standard ResNet-FPN) | 6 variants × 5 × 5 |
| `sota` | Table 12, re-trained baselines (EfficientNet-B0 + CBAM, ViT-S/16, hybrid CNN–Transformer, ResNet-18) | 4 × 5 × 5 |
| `resolution` | Fig. 10 (64, 96, 160, 224; 128 from `main`) | 4 × 5 × 5 |
| `augmentation` | Table 7 (none, medium, heavy; light from `main`) | 3 × 5 × 5 |
| `optimizer` | Table 8 lower block (Adam, SGD, RMSprop; AdamW from `main`) | 3 × 5 × 5 |
| `trainsize` | Table 9 (10/90 … 90/10, 3 seeds) | off by default |
| `generalization` | Table 13 (every MIMII machine / ID / SNR, 70/15/15) | off by default |

**How it uses both GPUs.** Each training run is a *job*. One worker process is pinned to each T4
(`CUDA_VISIBLE_DEVICES=0` and `=1`) and the two workers pull jobs from a shared queue through lock files.
Every finished job writes `results/<job>.json` immediately, so nothing is lost when the session ends.

**Kaggle settings.** Accelerator **GPU T4 × 2**, **Internet on** (pretrained baselines), Persistence: *Files only* (optional).
Add as inputs: the **Bojnord** induction-motor sound dataset and the **MIMII** dataset (at least `-6_dB_pump`;
all 12 machine/SNR folders for Table 13).

**Sessions.** The default groups need roughly 12–16 GPU-hours on 2 × T4 at the paper's batch size of 8, i.e. two
or three Kaggle sessions. To continue: *Save Version* (Quick save keeps `/kaggle/working`), start a new session,
add the previous version's output as an input, and run all cells again. Finished jobs are detected and skipped.
"""),
         md("## 1. Environment"),
         code("""
import os, sys, subprocess, json, time, glob
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
def _pip(*pk):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pk], check=False)
for mod, pk in [("librosa", "librosa>=0.10"), ("timm", "timm>=0.9"), ("cv2", "opencv-python-headless"), ("tabulate", "tabulate")]:
    try:
        __import__(mod)
    except ImportError:
        _pip(pk)
import torch, librosa, timm, sklearn
print("torch", torch.__version__, "| CUDA GPUs:", torch.cuda.device_count(), "| librosa", librosa.__version__,
      "| timm", timm.__version__, "| sklearn", sklearn.__version__)
"""),
         md("## 2. Write the `freqaffnet` package\nThe same files are in `src/freqaffnet/` of the GitHub repository.")]

cells.append(code("os.makedirs('/kaggle/working/src/freqaffnet', exist_ok=True)\n"
                  "sys.path.insert(0, '/kaggle/working/src')"))
for m in MODULES:
    with open(os.path.join(PKG, m)) as f:
        src = f.read()
    cells.append(code(f"%%writefile /kaggle/working/src/freqaffnet/{m}\n{src}"))

cells += [
    md("""
## 3. Configuration
Paths are detected automatically under `/kaggle/input`; set them by hand if detection fails.
All defaults follow Sections 2.3 and 3.2 of the paper (see `config.py`).

`split_level="file"` keeps all 1-s segments of a recording in the same split. Splitting segments independently
(`"segment"`) puts segments of the same recording into training and test and inflates accuracy; use it only to
compare with numbers obtained that way.
"""),
    code("""
import importlib, freqaffnet
for m in ["config", "audio", "data", "models", "engine", "jobs", "runner", "report", "viz"]:
    importlib.reload(importlib.import_module("freqaffnet." + m))
from freqaffnet.config import make_config
from freqaffnet.data import discover_mimii, _canon

def find_bojnord(base="/kaggle/input"):
    best = None
    for d, subs, files in os.walk(base):
        if d.count(os.sep) - base.count(os.sep) > 6:
            continue
        cls = {_canon(s) for s in subs} - {None}
        if len(cls) >= 5:
            best = d
            break
    return best

BOJNORD_DIR = find_bojnord()
MIMII_ROOT = "/kaggle/input"   # every MIMII folder under all inputs is found automatically
found = discover_mimii(MIMII_ROOT)
print("Bojnord:", BOJNORD_DIR)
print("MIMII (snr, machine, id) found:", len(found), sorted(found)[:6], "...")

# earlier sessions: any attached input that contains freqaffnet_out/results
RESUME = sorted({os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/freqaffnet_out/results", recursive=True)})
print("resume from:", RESUME)

cfg = make_config(
    out_dir="/kaggle/working/freqaffnet_out",
    cache_dir="/tmp/freqaffnet_cache",
    bojnord_dir=BOJNORD_DIR,
    mimii_root=MIMII_ROOT,
    resume_dirs=RESUME,
    main_mimii={"machine": "pump", "snr": "-6dB", "ids": ["id_00", "id_02", "id_04", "id_06"]},
    groups={"main": True, "ablation": True, "sota": True, "resolution": True, "augmentation": True,
            "optimizer": True, "trainsize": False, "generalization": False},
    ablation_folds=5,          # 3 saves 40 % of the ablation time
    epochs=50, batch_size=8, res=128, early_stop_patience=15,
)
print(json.dumps({k: cfg[k] for k in ["epochs", "batch_size", "lr", "res", "aug", "n_folds", "split_level", "groups"]}, indent=1))
"""),
    md("## 4. Check the architecture against Table 3"),
    code("""
from freqaffnet.models import FreqAFFNet, param_table, VARIANTS, count_params
m = FreqAFFNet(6)
for name, n in param_table(m):
    print(f"{name:42s}{n:>14,}")
print()
for v in VARIANTS:
    print(f"{v:12s}{count_params(FreqAFFNet(6, v)) / 1e6:8.2f} M")
del m
"""),
    md("## 5. Build the job queue"),
    code("""
from freqaffnet.runner import prepare, launch, status, stop
registry, jobs = prepare(cfg)
"""),
    md("""
## 6. Run all jobs on both GPUs
The cell prints progress every minute. Worker logs: `freqaffnet_out/logs/worker0.log`, `worker1.log`.
Spectrogram caches are built on first use (a few minutes per dataset) and shared by both workers.
If the cell is interrupted, the workers keep running in the background; `status(cfg)` shows progress.
"""),
    code("procs = launch(cfg, poll=60)"),
    code("""
# last lines of each worker log
for f in sorted(glob.glob(os.path.join(cfg["out_dir"], "logs", "worker*.log"))):
    print("=" * 20, os.path.basename(f))
    print("".join(open(f).readlines()[-15:]))
s = status(cfg); print({k: v for k, v in s.items() if k != "running"})
for e in glob.glob(os.path.join(cfg["out_dir"], "results", "*.error.txt"))[:5]:
    print("FAILED:", os.path.basename(e)); print(open(e).read()[-1500:])
"""),
    md("## 7. Tables (CSV + Markdown in `freqaffnet_out/tables/`)"),
    code("""
from freqaffnet.report import build_tables, plot_figures
T = build_tables(cfg, log=lambda *a: None)
for k, df in T.items():
    print("\\n" + "=" * 8, k); display(df)
"""),
    md("## 8. Figures: confusion matrices, training curves, Fig. 10, noise, t-SNE (Fig. 11), Grad-CAM (Fig. 12)"),
    code("""
from freqaffnet.viz import plot_tsne, plot_gradcam, export_webapp_model
from IPython.display import Image, display
plot_figures(cfg)
plot_tsne(cfg)
plot_gradcam(cfg, datasets=("Bojnord", "M0"))
for f in sorted(glob.glob(os.path.join(cfg["out_dir"], "figures", "*.png"))):
    print(os.path.basename(f)); display(Image(f, width=900))
"""),
    md("## 9. Export the web-app model and pack the outputs"),
    code("""
export_webapp_model(cfg, "Bojnord")
import shutil
pack = "/kaggle/working/freqaffnet_results"
shutil.make_archive(pack, "zip", cfg["out_dir"], ".")
print(pack + ".zip", round(os.path.getsize(pack + ".zip") / 2**20, 1), "MB")
"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}})
out = os.path.join(ROOT, "notebooks", "freqaffnet_kaggle_t4x2.ipynb")
os.makedirs(os.path.dirname(out), exist_ok=True)
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
