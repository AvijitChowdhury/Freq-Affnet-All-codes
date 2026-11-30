<div align="center">

# Freq-AFFNet
### Real-Time Acoustic Fault Diagnosis of Induction Motors Using Freq-AFFNet

**Frequency–time separable convolutions · Selective SE attention · Feature pyramid + Pyramid Pooling · Adaptive Feature Fusion · PCA + Platt-calibrated OvR SVM · React / FastAPI web app**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-2×T4-20BEFF?logo=kaggle&logoColor=white)
![Task](https://img.shields.io/badge/Task-Motor%20Fault%20Classification-4C8BF5)
![License](https://img.shields.io/badge/License-MIT-yellow)

</div>

---

## TL;DR

**Freq-AFFNet** classifies induction-motor faults from sound. Each 1-s audio segment becomes a 224 × 224 RGB
Mel-spectrogram image. A ResNet-FPN backbone whose 2-D kernels are split into a **frequency-axis** and a
**time-axis** filter (FreqTimeConv) extracts features. **Squeeze-and-Excitation** acts only in the deep stages,
a **Pyramid Pooling Module** adds global context, and **Adaptive Feature Fusion** weights the pyramid levels for
every sample. The 512-d deep feature is compressed by **PCA (128)** and classified by a **Platt-calibrated
one-vs-rest RBF SVM ensemble**.

| | |
|---|---|
| CNN parameters | 14.94 M (Table 3) |
| Compute at 128 × 128 | 4.35 GMACs |
| Datasets | Bojnord (6 classes), MIMII pump −6 dB IDs 00/02/04/06 (M0–M6), full MIMII for generalization |
| Deployment | React + FastAPI web app: upload a recording → fault class and class probabilities |

This repository contains **one Kaggle notebook that runs every experiment of the paper on 2 × T4 GPUs**, the
underlying Python package, and the web application.

---

## Method at a glance

```mermaid
flowchart LR
    A["Motor audio<br/>22.05 kHz"] --> B["1-s segments<br/>peak ≥ 0.01"]
    B --> C["Mel-spectrogram<br/>n_fft 4096, hop 1024<br/>128 bands, 0–8 kHz, −80 dB"]
    C --> D["224×224 RGB<br/>inferno"]
    D --> E["FreqTimeConv stem<br/>7×1 → 1×7"]
    E --> F["4 residual stages<br/>FreqTimeConv blocks<br/>SE in stages 3–4"]
    F --> G["FPN laterals<br/>+ PPM on P5"]
    G --> H["Adaptive Feature<br/>Fusion (P2 size)"]
    H --> I["GAP → FC 512<br/>BN, ReLU, Dropout"]
    I --> J["PCA 128"]
    J --> K["OvR RBF SVM<br/>+ Platt scaling"]
    K --> L["Fault class<br/>+ probabilities"]
```

### Architecture (Table 3, verified in the notebook)

| Block | Output (input 224) | Params |
|---|---|---:|
| FreqTimeConv stem (7×1, 1×7, stride 2) + MaxPool | 64 × 56 × 56 | 30,144 |
| Layer 1 (2 blocks) | 64 × 56 × 56 | 98,816 |
| Layer 2 (2 blocks) | 128 × 28 × 28 | 378,112 |
| Layer 3 (2 blocks + SE) | 256 × 14 × 14 | 1,526,272 |
| Layer 4 (2 blocks + SE) | 512 × 7 × 7 | 6,099,968 |
| FPN lateral 1×1 (×4) | 256 | 245,760 |
| PPM {1, 2, 3, 6} | 256 × 7 × 7 | 1,049,600 |
| FPN smooth 3×3 (×4) | 256 | 2,359,296 |
| Adaptive Feature Fusion | 512 × 56 × 56 | 2,885,632 |
| FC 512 + BN | 512 | 263,680 |
| **CNN total** | | **14,937,280** |

---

## Experiments → paper

| Group | Reproduces | Default |
|---|---|---|
| `main` | Table 5 (overall), Table 8 upper block (SVM kernels), Table 10 (added white noise), Table 11 (efficiency), Fig. 11 (t-SNE), Fig. 12 (Grad-CAM), confusion matrices | on |
| `ablation` | Table 6: w/o FreqTimeConv, w/o SE, w/o PPM, plus uniform SE, static fusion (w/o AFF) and the standard ResNet-FPN | on |
| `sota` | Table 12, re-trained baselines: EfficientNet-B0 + CBAM, ViT-Small/16, hybrid CNN–Transformer, ResNet-18 | on |
| `resolution` | Fig. 10: 64, 96, 128, 160, 224 | on |
| `augmentation` | Table 7: none, light, medium, heavy | on |
| `optimizer` | Table 8 lower block: AdamW, Adam, SGD, RMSprop | on |
| `trainsize` | Table 9: train/test 10/90 … 90/10, 3 seeds | off (enable in a later session) |
| `generalization` | Table 13: every MIMII machine × ID × SNR, 70/15/15 | off (enable in a later session) |

Literature rows of Table 12 are taken from the cited papers and are not re-run.

---

## Quick start on Kaggle

1. Create a notebook from `notebooks/freqaffnet_kaggle_t4x2.ipynb` (*File → Import notebook*).
2. Settings: **Accelerator GPU T4 × 2**, **Internet on**.
3. Add inputs: the **Bojnord** induction-motor sound dataset and **MIMII** (at least `-6_dB_pump`; all twelve
   machine/SNR folders for Table 13). Paths are detected automatically.
4. **Run all.** Progress is printed every minute; tables appear in section 7 and figures in section 8.
5. Long runs: *Save Version*, start a new session with that version's output added as an input, and run all
   again. Finished jobs are skipped.

Outputs (in `/kaggle/working/freqaffnet_out/`): `results/*.json` (one per training run), `tables/*.csv` and
`ALL_TABLES.md`, `figures/*.png`, `artifacts/` (fold-0 models and PCA–SVM), `webapp_model/`.

### How the two GPUs are used

```text
prepare()  → registry.json (datasets) + jobs.json (one entry per training run)
launch()   → worker 0: CUDA_VISIBLE_DEVICES=0 ┐
             worker 1: CUDA_VISIBLE_DEVICES=1 ┘ claim jobs with lock files, write results/<job>.json
```

Each worker keeps its training images on its own GPU as uint8 and applies augmentation on the GPU, so the
paper's batch size of 8 is not limited by data loading. Spectrogram caches are built once per dataset and
shared by both workers.

---

## Local use

```bash
git clone https://github.com/AvijitChowdhury/Freq-AFFNet.git
cd Freq-AFFNet
pip install -r requirements.txt
```

```python
import sys; sys.path.insert(0, "src")
from freqaffnet.config import make_config
from freqaffnet.runner import prepare, launch
from freqaffnet.report import build_tables, plot_figures

cfg = make_config(out_dir="out", cache_dir="cache", bojnord_dir="data/bojnord", mimii_root="data/mimii",
                  groups={"main": True, "ablation": False, "sota": False, "resolution": False,
                          "augmentation": False, "optimizer": False})
prepare(cfg)
launch(cfg)          # one worker per visible GPU (CPU if none)
build_tables(cfg)
plot_figures(cfg)
```

See [`data/README.md`](data/README.md) for the expected dataset layout.

---

## Protocol and settings (Sections 2.3, 3.2, 3.3)

| Setting | Value |
|---|---|
| Audio | 22,050 Hz mono, amplitude-normalized; 1-s non-overlapping segments; drop peak < 0.01 or < 4,096 samples |
| Spectrogram | Hann STFT, n_fft 4,096, hop 1,024; 128 Mel bands 0–8 kHz; dB clipped at −80 dB; 224 × 224 inferno RGB |
| Normalization | per-channel mean / std of the training split only |
| Input resolution | 128 × 128 |
| Optimizer | AdamW, lr 1e-4, weight decay 1e-5, batch 8, 50 epochs |
| Schedule | ReduceLROnPlateau (factor 0.5, patience 10), gradient clipping 1.0, dropout 0.3 |
| Augmentation | light: horizontal flip (p 0.5), rotation ±10° |
| Classifier | StandardScaler → PCA 128 → one-vs-rest RBF SVM (C = 1, γ = scale), Platt scaling on the validation split |
| Evaluation | stratified 5-fold cross-validation; 15 % of each training fold for validation |

### Implementation notes

- **No leakage between segments.** A recording yields many 1-s segments. By default (`split_level="file"`) all
  segments of one recording stay in the same fold, so a model is never tested on another second of a recording
  it was trained on. `split_level="segment"` reproduces a segment-level split for comparison only.
- **Early stopping** (patience 15 on validation accuracy) is added to save GPU time; set
  `early_stop_patience=None` to train all 50 epochs.
- **Compute.** The "FLOPs (G) 4.348" of Table 11 equals the multiply–accumulate count at 128 × 128
  (4.35 GMACs = 8.7 GFLOPs). The notebook reports both, and also the cost at 224 × 224.
- **Table 3, Layer 2.** The implementation gives 378,112 parameters for Layer 2 (Table 3: 382,208); all other
  rows match exactly.
- **Platt scaling** is fitted on the validation split, so the training data are not reused for calibration.

---

## Web application – real-time monitoring (MotorDiag)

A React + FastAPI app that classifies live microphone audio (or uploaded recordings) with
**Freq-AFFNet**, **FNL-CNN** or a small baseline CNN, selectable in the app.

```text
webapp/
├── backend/   FastAPI: GET /models, POST /predict?model=freqaffnet|fnl_cnn|legacy_cnn
│   └── models/{freqaffnet, fnl_cnn, legacy_cnn}/
└── frontend/  React: real-time monitor, upload, spectrograms, history (CSV), alerts
```

Quick start on Windows (two terminals):

```powershell
# terminal 1 – backend
cd webapp\backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py                      # http://localhost:8000

# terminal 2 – frontend
cd webapp\frontend
npm install
npm start                           # http://localhost:3000
```

Model weights (Kaggle, no edits needed): Freq-AFFNet → `notebooks/freqaffnet_webapp_models_kaggle.ipynb`;
FNL-CNN (Bojnord, MIMII pump, MIMII-DG fan) → `notebooks/fnl_cnn_3models_kaggle.ipynb`.
Model files, export of Freq-AFFNet / FNL-CNN weights and troubleshooting:
**[webapp/README.md](webapp/README.md)**. The app is a research demonstration and has not been tested in an
industrial setting.

---

## Repository structure

```text
Freq-AFFNet/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── notebooks/
│   ├── freqaffnet_kaggle_t4x2.ipynb   # all experiments, 2 × T4 (generated from src/)
│   ├── freqaffnet_webapp_models_kaggle.ipynb   # Freq-AFFNet weights for the web app
│   └── fnl_cnn_3models_kaggle.ipynb   # FNL-CNN weights for the web app (3 datasets)
├── src/freqaffnet/
│   ├── config.py      # every setting of the paper in one place
│   ├── audio.py       # Section 2.3 preprocessing
│   ├── data.py        # dataset discovery, caches, leakage-free splits
│   ├── models.py      # Freq-AFFNet, ablation variants, baselines
│   ├── engine.py      # GPU training, PCA + SVM, metrics, efficiency
│   ├── jobs.py        # experiment queue (one job = one training run)
│   ├── runner.py      # dual-GPU launcher and monitor
│   ├── report.py      # tables and figures of the paper
│   └── viz.py         # t-SNE, Grad-CAM, web-app export
├── src/fnlcnn/        # FNL-CNN + RA-FreqNorm inference code (web app)
├── tools/export_fnl_cnn.py
├── scripts/
│   └── build_notebook.py
├── webapp/            # real-time app, see webapp/README.md
│   ├── backend/
│   └── frontend/
├── data/README.md
└── results/           # add tables/ and figures/ from the notebook output
```

---

## Citation

```bibtex
@article{chowdhury_freqaffnet,
  title   = {Real-Time Acoustic Fault Diagnosis of Induction Motors Using Freq-AFFNet},
  author  = {Chowdhury, Avijit and Islam, Md. Saiful and Salam, Bodius and Zabin, Mahe},
  journal = {Annals of Emerging Technologies in Computing (AETiC)},
  note    = {Under review},
  year    = {2026}
}
```

## Contact

- Avijit Chowdhury, CUET — 24mete701@student.cuet.ac.bd
- Md. Saiful Islam, CUET — saiful05eee@cuet.ac.bd
- Mahe Zabin, Woosong University — mahezabin@wsu.ac.kr

## License

MIT (see [`LICENSE`](LICENSE)). The datasets keep their own licenses.
