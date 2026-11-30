"""Builds notebooks/freqaffnet_webapp_models_kaggle.ipynb: trains Freq-AFFNet (fold 0) on Bojnord and the
MIMII pump -6 dB ids 00/02/04/06 and exports the web-app weights. Run: python scripts/build_freqaffnet_webapp_notebook.py"""
import os
import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "src", "freqaffnet")
MODULES = ["__init__.py", "config.py", "audio.py", "data.py", "models.py", "engine.py", "jobs.py", "runner.py"]
md = lambda s: nbf.v4.new_markdown_cell(s.strip())
code = lambda s: nbf.v4.new_code_cell(s.strip())

cells = [md(r"""
# Freq-AFFNet: train and download the model weights for the MotorDiag web app

**Nothing has to be edited.** Attach the data, choose the GPU, press *Run All*.

1. **Add Input**: the **Bojnord** induction-motor sound dataset and/or **MIMII pump −6 dB**
   (`-6_dB_pump/pump/id_00 … id_06/normal|abnormal`). Missing datasets are skipped.
2. **Settings → Accelerator → GPU T4 × 2** (one T4 also works, it just takes longer).
3. **Run All.** One Freq-AFFNet is trained per dataset (fold 0 of the paper's 5-fold protocol, 80 % train incl.
   15 % validation, 20 % test, file-level split), then the PCA + Platt-calibrated OvR-SVM head is fitted.
   About 10 min for Bojnord and 20–40 min per MIMII id on a T4; the two GPUs train two datasets at the same time.
4. Download **`freqaffnet_webapp_models.zip`** from the link in the last cell (or *Output* → `/kaggle/working`).
5. Unzip it into `webapp\backend\models\` (it contains a `freqaffnet\` folder with one sub-folder per dataset)
   and restart `python main.py`. The app lists *Freq-AFFNet · Bojnord motor*, *Freq-AFFNet · MIMII pump -6 dB id_00*, …

The settings are those of the paper (`config.py`): 22,050 Hz, 1-s segments, 128-band Mel, 224 × 224 inferno images
resized to 128 × 128, AdamW 1e-4, batch 8, up to 50 epochs (early stop 15), light augmentation, PCA 128 + RBF OvR-SVM.
"""),
         md("## 1. Environment"),
         code(r"""
import os, sys, subprocess, json, time, glob, shutil, zipfile
if shutil.which("nvidia-smi"):
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
else:
    print("No GPU found: Settings -> Accelerator -> GPU T4 x 2 (training on CPU is very slow)")
for mod, pk in [("librosa", "librosa>=0.10"), ("cv2", "opencv-python-headless")]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pk], check=False)
INPUT = os.environ.get("FAFF_INPUT", "/kaggle/input")
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("faff_work")
SRC = os.environ.get("FAFF_SRC", os.path.join(WORK, "src"))
os.makedirs(os.path.join(SRC, "freqaffnet"), exist_ok=True)
sys.path.insert(0, SRC)
import torch, librosa, sklearn
print("torch", torch.__version__, "| GPUs:", torch.cuda.device_count(), "| librosa", librosa.__version__, "| sklearn", sklearn.__version__)
"""),
         md("## 2. The `freqaffnet` package (same files as `src/freqaffnet/` in the repository)")]

for m in MODULES:
    src = open(os.path.join(PKG, m)).read()
    cells.append(code(f"%%writefile {{SRC}}/freqaffnet/{m}\n{src}"))

cells += [
    md("## 3. Find the datasets and build the training queue"),
    code(r"""
import importlib, freqaffnet
for m in ["config", "audio", "data", "models", "engine", "jobs", "runner"]:
    importlib.reload(importlib.import_module("freqaffnet." + m))
from freqaffnet.config import make_config
from freqaffnet.data import discover_mimii, _canon
from freqaffnet.jobs import MAIN_DATASETS, _job, paths
from freqaffnet.runner import prepare, launch, status

def find_bojnord(base=INPUT):
    for d, subs, files in os.walk(base, followlinks=True):
        if len({_canon(s) for s in subs} - {None}) >= 5:
            return d
    return None

BOJNORD_DIR = find_bojnord()
mimii = discover_mimii(INPUT)
print("Bojnord folder:", BOJNORD_DIR or "NOT FOUND (attach it to get the Bojnord model)")
pump_snrs = sorted({k[0] for k in mimii if k[1] == "pump"})
MIMII_SNR = "-6dB" if "-6dB" in pump_snrs else (max(pump_snrs, key=lambda s: sum(k[:2] == (s, "pump") for k in mimii)) if pump_snrs else "-6dB")
print("MIMII (snr, machine) found:", sorted({k[:2] for k in mimii}) or "NONE")
if not mimii:                                    # show where audio is, to diagnose an unusual folder layout
    ex = [os.path.join(d, f[0]) for d, _, f in os.walk(INPUT, followlinks=True) if f and "normal" in d.lower()][:5]
    print("example audio paths containing 'normal':", ex or "none")
print(f"MIMII pump {MIMII_SNR} ids:", sorted(k[2] for k in mimii if k[:2] == (MIMII_SNR, "pump")) or
      "NOT FOUND -> attach the MIMII pump dataset (-6_dB_pump/pump/id_xx/normal|abnormal) with 'Add Input'")

EPOCHS = int(os.environ.get("FAFF_EPOCHS", 50))
cfg = make_config(
    out_dir=os.path.join(WORK, "freqaffnet_webapp_out"), cache_dir="/tmp/freqaffnet_cache",
    bojnord_dir=BOJNORD_DIR, mimii_root=INPUT if mimii else None, gen_mimii=[],
    main_mimii={"machine": "pump", "snr": MIMII_SNR, "ids": ["id_00", "id_02", "id_04", "id_06"]},
    groups={k: False for k in make_config()["groups"]},
    epochs=EPOCHS, early_stop_patience=min(15, EPOCHS), batch_size=8, res=int(os.environ.get("FAFF_RES", 128)),
)
registry, _ = prepare(cfg)
jobs = [_job("main", d, split={"type": "cv", "fold": 0}, tasks=["save"]) for d in MAIN_DATASETS if d in registry]
if not jobs:
    raise SystemExit("No dataset found: attach Bojnord and/or MIMII pump -6 dB with 'Add Input'.")
json.dump(jobs, open(paths(cfg)["jobs"], "w"), indent=1)
print("training queue:", [j["dataset"] for j in jobs])
"""),
    md("## 4. Train (both GPUs in parallel; progress every minute, logs in `freqaffnet_webapp_out/logs/`)"),
    code(r"""
procs = launch(cfg, poll=int(os.environ.get("FAFF_POLL", 60)))
for f in sorted(glob.glob(os.path.join(cfg["out_dir"], "logs", "worker*.log"))):
    print("=" * 20, os.path.basename(f)); print("".join(open(f).readlines()[-8:]))
for e in glob.glob(os.path.join(cfg["out_dir"], "results", "*.error.txt")):
    print("FAILED:", os.path.basename(e)); print(open(e).read()[-1500:])
"""),
    md("## 5. Export for the web app and download"),
    code(r"""
NAMES = {"Bojnord": ("bojnord", "Bojnord motor")}
NAMES.update({f"M{i}": (f"mimii_pump_id_0{i}", f"MIMII pump {MIMII_SNR.replace('dB', ' dB')} id_0{i}") for i in (0, 2, 4, 6)})
EXP = os.path.join(WORK, "freqaffnet_webapp_models")
shutil.rmtree(EXP, ignore_errors=True)
rows = []
for j in jobs:
    rfile = os.path.join(paths(cfg)["results"], j["id"] + ".json")
    if not os.path.exists(rfile):
        print("no result for", j["dataset"]); continue
    r = json.load(open(rfile))
    sub, name = NAMES[j["dataset"]]
    dst = os.path.join(EXP, "freqaffnet", sub); os.makedirs(dst, exist_ok=True)
    for f in ("model.pt", "pca_svm.joblib"):
        shutil.copy(os.path.join(r["artifact_dir"], f), os.path.join(dst, f))
    info = {"dataset_name": name, "classes": r["classes"], "test_segments": r["n_test"], "test_files_fold": 0,
            "test_accuracy": r["proposed"]["acc"], "test_macro_f1": r["proposed"]["f1_macro"],
            "softmax_accuracy": r["softmax"]["acc"], "epochs_run": r.get("epochs_run")}
    json.dump(info, open(os.path.join(dst, "info.json"), "w"), indent=1)
    rows.append((sub, info))
    print(f"{name:26s} test acc {info['test_accuracy']:.4f}  macro-F1 {info["test_macro_f1"]:.4f}  ({r['n_test']} test segments)")

open(os.path.join(EXP, "README.txt"), "w").write(
    "Unzip into webapp\\backend\\models\\  (creates models\\freqaffnet\\<dataset>\\model.pt + pca_svm.joblib)\n"
    "and restart the backend (python main.py). Each folder is listed in the app as its own model.\n\n"
    + "\n".join(f"{s}: {json.dumps(i)}" for s, i in rows))
ZIP = os.path.join(WORK, "freqaffnet_webapp_models.zip")
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for dp, _, fs in os.walk(EXP):
        for f in fs:
            z.write(os.path.join(dp, f), os.path.relpath(os.path.join(dp, f), EXP))
print(f"\n{ZIP}  ({os.path.getsize(ZIP) / 1e6:.1f} MB)")
try:
    from IPython.display import FileLink, display
    os.chdir(WORK); display(FileLink("freqaffnet_webapp_models.zip"))
except Exception:
    pass
print("Click the link above, or Output panel -> /kaggle/working -> freqaffnet_webapp_models.zip -> Download.")
"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": False}})
out = os.path.join(ROOT, "notebooks", "freqaffnet_webapp_models_kaggle.ipynb")
nbf.write(nb, out)
print("wrote", out)
