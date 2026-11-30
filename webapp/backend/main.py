"""MotorDiag backend: real-time acoustic fault diagnosis with Freq-AFFNet and FNL-CNN.

Endpoints
  GET  /health           server and model status
  GET  /models           available models (id, name, classes, analysis window)
  POST /predict          multipart "file" (wav / mp3 / flac / ogg) + query ?model=<id>
                         -> predictedClass, confidence, allPredictions, audioStats, melSpectrogram, windows

Models are loaded from webapp/backend/models/<id>/ (see models/README.md):
  freqaffnet  model.pt + pca_svm.joblib            exported by the Freq-AFFNet Kaggle notebook
  fnl_cnn     fnl_cnn.pt   (or fnl_cnn.ts + fnl_cnn.json)
  legacy_cnn  best_bojnord_model.pth               earlier 4-layer CNN (7 classes, 81.8 % test accuracy)

Run (Windows / Linux / macOS):  python main.py      or      uvicorn main:app --port 8000
"""
import glob
import json
import io
import logging
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(ROOT, "..", "..", "src")))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("motordiag")
MODEL_ROOT = os.environ.get("MOTORDIAG_MODELS", os.path.join(ROOT, "models"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))

# ------------------------------------------------------------------ class names shown in the app
DISPLAY = {
    "bearing": "Bearing", "blockedfan": "Blocking Cooling Fan", "blocking cooling fan": "Blocking Cooling Fan",
    "blockedrotor": "Blocking the Rotor", "blocking the rotor": "Blocking the Rotor",
    "brokenbar": "Broken Bar", "broken bar": "Broken Bar", "normal": "Normal",
    "shortcircuit": "Short Circuit Fault", "short circuit": "Short Circuit Fault",
    "low quality clips": "Low Quality Clip", "abnormal": "Abnormal",
}


def display_name(c):
    return DISPLAY.get(str(c).strip().lower().replace("_", " "), DISPLAY.get(str(c).lower().replace("_", ""), str(c)))


# ------------------------------------------------------------------ audio helpers
def load_audio(data: bytes, sr: int) -> np.ndarray:
    import librosa
    import soundfile as sf
    try:
        y, file_sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        y = y.mean(1)
        if file_sr != sr:
            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    except Exception:  # mp3 / m4a etc. through audioread
        y, _ = librosa.load(io.BytesIO(data), sr=sr, mono=True)
    if y.size == 0:
        raise ValueError("the file contains no audio samples")
    return y.astype(np.float32)


def audio_stats(y):
    y = y.astype(np.float64)
    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-12)
    peak = float(np.max(np.abs(y)))
    mu, sd = y.mean(), y.std() + 1e-12
    return {"rms": rms, "peak": peak, "crestFactor": peak / rms,
            "kurtosis": float(np.mean(((y - mu) / sd) ** 4) - 3), "skewness": float(np.mean(((y - mu) / sd) ** 3)),
            "zcr": float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int8))))),
            "impulseFactor": peak / (float(np.mean(np.abs(y))) + 1e-12)}


def display_spectrogram(y, sr, max_frames=240):
    """Mel spectrogram (dB, 0 to -80) for the Spectrogram page, at most `max_frames` columns."""
    import librosa
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=512, n_mels=96, fmax=min(8000, sr / 2))
    S = librosa.power_to_db(S, ref=np.max, top_db=80)
    if S.shape[1] > max_frames:
        idx = np.linspace(0, S.shape[1] - 1, max_frames).astype(int)
        S = S[:, idx]
    return {"db": np.round(S, 1).tolist(), "fmax": float(min(8000, sr / 2)), "seconds": len(y) / sr}


def windows(y, n, min_len):
    """Non-overlapping analysis windows of n samples (last one kept if >= min_len)."""
    out = [y[i:i + n] for i in range(0, len(y), n)]
    return [w for w in out if len(w) >= min_len] or [y]


# ------------------------------------------------------------------ detectors
class Detector:
    id = name = paper = ""
    sr = 22050
    window_sec = 1.0

    def predict_windows(self, y):  # -> probabilities [n_windows, C]
        raise NotImplementedError

    def info(self):
        return {"id": self.id, "name": self.name, "paper": self.paper, "classes": self.display_classes,
                "sampleRate": self.sr, "windowSec": self.window_sec, "device": str(DEVICE)}


class FreqAFFNetDetector(Detector):
    id, name = "freqaffnet", "Freq-AFFNet (PCA + OvR-SVM)"
    paper = "Real-Time Acoustic Fault Diagnosis of Induction Motors Using Freq-AFFNet"

    def __init__(self, d, sub=None):
        import joblib
        from freqaffnet.engine import PCASVM  # noqa: F401  (unpickling)
        from freqaffnet.models import FreqAFFNet
        if sub:                                     # models/freqaffnet/<sub>/model.pt -> one model per folder
            d = os.path.join(d, sub)
            self.id = f"freqaffnet_{sub}"
            info = {}
            if os.path.exists(os.path.join(d, "info.json")):
                with open(os.path.join(d, "info.json")) as fh:
                    info = json.load(fh)
            self.name = f"Freq-AFFNet \u00b7 {info.get('dataset_name', sub)}"
        ck = torch.load(os.path.join(d, "model.pt"), map_location="cpu", weights_only=True)
        self.model = FreqAFFNet(ck["n_classes"], ck["variant"])
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.to(DEVICE).eval()
        self.clf = joblib.load(os.path.join(d, "pca_svm.joblib"))
        self.ck, self.cfg = ck, ck["preprocess"]
        self.sr, self.window_sec = self.cfg["sr"], self.cfg["seg_sec"]
        self.mean = torch.tensor(ck["mean"], device=DEVICE)[None, :, None, None]
        self.std = torch.tensor(ck["std"], device=DEVICE)[None, :, None, None]
        self.display_classes = [display_name(c) for c in ck["classes"]]

    @torch.no_grad()
    def predict_windows(self, y):
        from freqaffnet.audio import seg_to_image, segment
        peak = np.max(np.abs(y))
        segs = segment(y / peak if peak > 0 else y, self.cfg)
        if not segs:
            raise ValueError("no usable 1-s segment (too short or silent)")
        x = torch.from_numpy(np.stack([seg_to_image(s, self.cfg) for s in segs])).permute(0, 3, 1, 2).float()
        x = F.interpolate(x.to(DEVICE), size=(self.ck["res"],) * 2, mode="bilinear", align_corners=False,
                          antialias=True) / 255.0
        _, feats = self.model((x - self.mean) / self.std)
        return self.clf.predict_proba(feats.cpu().numpy())


class FNLCNNDetector(Detector):
    id, name = "fnl_cnn", "FNL-CNN (RA-FreqNorm)"
    paper = "FNL-CNN: Lightweight CNN with Reference-Anchored Frequency Normalization"

    def __init__(self, d, f=None):
        from fnlcnn import PREPROCESS, load_checkpoint
        f = f or next((os.path.join(d, x) for x in ("fnl_cnn.pt", "fnl_cnn.ts", "fnl_cnn.torchscript")
                       if os.path.exists(os.path.join(d, x))), None)
        if f is None:
            raise FileNotFoundError("fnl_cnn*.pt or fnl_cnn*.ts")
        stem = os.path.splitext(os.path.basename(f))[0]                 # fnl_cnn, fnl_cnn_bojnord, ...
        self.id = stem if stem.startswith("fnl_cnn") else f"fnl_cnn_{stem}"
        self.model, self.meta = load_checkpoint(f, DEVICE)
        self.pre = {**PREPROCESS, **self.meta.get("preprocess", {})}
        self.sr, self.window_sec = self.pre["sr"], self.pre["clip_sec"]
        self.display_classes = [display_name(c) for c in self.meta["classes"]]
        self.threshold = self.meta.get("threshold")   # binary models: validation-tuned threshold
        tag = self.meta.get("dataset_name") or (self.id[len("fnl_cnn_"):] if self.id != "fnl_cnn" else "")
        if tag:
            self.name = f"FNL-CNN · {tag}"

    @torch.no_grad()
    def predict_windows(self, y):
        from fnlcnn import log_mel, ra_freqnorm
        n = int(self.sr * self.window_sec)
        Z = [ra_freqnorm(log_mel(w, self.pre), self.meta["stats"]) for w in windows(y, n, int(self.sr * 1.0))]
        logits = self.model(torch.from_numpy(np.stack(Z))[:, None].to(DEVICE))
        return torch.softmax(logits.float(), 1).cpu().numpy()


class LegacyCNN(nn.Module):
    """Earlier 4-block CNN (best_bojnord_model.pth), kept so the app works before the new models are exported."""

    def __init__(self, n_classes=7, p=0.3):
        super().__init__()
        def blk(i, o, pool=True):
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2, 2) if pool else nn.AdaptiveAvgPool2d(1))
        self.conv1, self.conv2, self.conv3, self.conv4 = blk(3, 32), blk(32, 64), blk(64, 128), blk(128, 256, False)
        self.classifier = nn.Sequential(nn.Dropout(p), nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(p),
                                        nn.Linear(128, n_classes))

    def forward(self, x):
        return self.classifier(self.conv4(self.conv3(self.conv2(self.conv1(x)))).flatten(1))


class LegacyCNNDetector(Detector):
    id, name = "legacy_cnn", "Baseline CNN (earlier checkpoint)"
    paper = "4-block CNN, 7 classes, test accuracy 81.8 % (from the checkpoint)"

    def __init__(self, d):
        ck = torch.load(os.path.join(d, "best_bojnord_model.pth"), map_location="cpu", weights_only=False)
        self.cfg = ck.get("spectrogram_config", {"sr": 22050, "duration": 5.0, "n_mels": 128, "n_fft": 2048,
                                                 "hop_length": 512, "fmax": 8000, "img_size": 224})
        classes = ck.get("class_names") or ["Bearing", "Blocking cooling fan", "Blocking the rotor", "Broken bar",
                                            "Low quality clips", "Normal", "Short circuit"]
        self.model = LegacyCNN(len(classes))
        self.model.load_state_dict(ck.get("model_state_dict", ck), strict=True)
        self.model.to(DEVICE).eval()
        self.sr, self.window_sec = self.cfg["sr"], self.cfg["duration"]
        self.display_classes = [display_name(c) for c in classes]
        self.test_acc = ck.get("test_acc")

    @torch.no_grad()
    def predict_windows(self, y):
        import librosa
        from PIL import Image
        c, n = self.cfg, int(self.cfg["sr"] * self.cfg["duration"])
        xs = []
        for w in windows(y, n, int(self.sr * 1.0)):
            w = np.pad(w, (0, max(0, n - len(w))))[:n]
            S = librosa.feature.melspectrogram(y=w, sr=c["sr"], n_mels=c["n_mels"], n_fft=c["n_fft"],
                                               hop_length=c["hop_length"], fmax=c["fmax"])
            S = librosa.power_to_db(S, ref=np.max)
            S = (S - S.min()) / (S.max() - S.min() + 1e-8)
            img = Image.fromarray(np.repeat((S * 255).astype(np.uint8)[:, :, None], 3, 2))
            img = img.resize((c["img_size"], c["img_size"]), Image.Resampling.LANCZOS)
            xs.append(np.asarray(img, np.float32) / 255.0)
        x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2)
        m = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        s = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return torch.softmax(self.model(((x - m) / s).to(DEVICE)), 1).cpu().numpy()


DETECTORS = {}
LOAD_ERRORS = {}


def load_all():
    jobs = []
    for cls in (FreqAFFNetDetector, FNLCNNDetector, LegacyCNNDetector):
        d = os.path.join(MODEL_ROOT, cls.id)
        if cls is FNLCNNDetector:                                         # one FNL-CNN model per file
            files = sorted(glob.glob(os.path.join(d, "*.pt")) + glob.glob(os.path.join(d, "*.ts")))
        elif cls is FreqAFFNetDetector:                                   # model.pt here and/or in sub-folders
            files = ([None] if os.path.exists(os.path.join(d, "model.pt")) else []) + sorted(
                os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(d, "*", "model.pt")))
        else:
            files = []
        jobs += [(cls, d, f) for f in files] or [(cls, d, None)]
    for cls, d, f in jobs:
        key = (os.path.splitext(os.path.basename(f))[0] if cls is FNLCNNDetector else f"{cls.id}_{f}") if f else cls.id
        try:
            det = cls(d, f) if f else cls(d)
            DETECTORS[det.id] = det
            log.info(f"loaded {det.id}: {det.name}, classes {det.display_classes}, window {det.window_sec} s")
        except FileNotFoundError as e:
            LOAD_ERRORS[key] = f"files not found in {d} ({e.filename or e})"
            log.warning(f"{key}: not available ({LOAD_ERRORS[key]})")
        except Exception as e:
            LOAD_ERRORS[key] = f"{type(e).__name__}: {e}"
            log.error(f"{key}: failed to load: {LOAD_ERRORS[key]}")


# ------------------------------------------------------------------ API
app = FastAPI(title="MotorDiag API", version="3.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
load_all()


@app.get("/health")
def health():
    return {"status": "ok" if DETECTORS else "no_model", "models": list(DETECTORS), "errors": LOAD_ERRORS,
            "device": str(DEVICE)}


@app.get("/models")
def models():
    order = (sorted(k for k in DETECTORS if k.startswith("freqaffnet")) +
             sorted(k for k in DETECTORS if k.startswith("fnl_cnn")) + ["legacy_cnn"])
    return {"models": [DETECTORS[k].info() for k in order if k in DETECTORS],
            "unavailable": LOAD_ERRORS, "default": next((k for k in order if k in DETECTORS), None)}


@app.get("/labels")
def labels(model: str = Query(None)):
    return {"labels": _det(model).display_classes}


def _det(model):
    if not DETECTORS:
        raise HTTPException(503, "no model loaded; see webapp/backend/models/README.md")
    if model is None:
        return DETECTORS[models()["default"]]
    if model not in DETECTORS:
        raise HTTPException(404, f"model '{model}' not loaded: {LOAD_ERRORS.get(model, 'unknown id')}")
    return DETECTORS[model]


@app.post("/predict")
async def predict(file: UploadFile = File(...), model: str = Query(None), spectrogram: bool = Query(True)):
    det = _det(model)
    t0 = time.perf_counter()
    try:
        y = load_audio(await file.read(), det.sr)
    except Exception as e:
        raise HTTPException(400, f"cannot decode audio: {e}")
    if len(y) < det.sr * 0.5:
        raise HTTPException(422, "recording shorter than 0.5 s")
    try:
        t1 = time.perf_counter()
        P = det.predict_windows(y)
        infer_ms = (time.perf_counter() - t1) * 1000
    except ValueError as e:
        raise HTTPException(422, str(e))
    p = P.mean(0)
    if getattr(det, "threshold", None) is not None and len(p) == 2:
        k = int(p[1] >= det.threshold)
    else:
        k = int(np.argmax(p))
    out = {"model": det.id, "modelName": det.name, "predictedClass": det.display_classes[k],
           "confidence": float(p[k]), "allPredictions": {c: float(v) for c, v in zip(det.display_classes, p)},
           "windows": int(len(P)), "windowSec": det.window_sec,
           "windowPredictions": [det.display_classes[int(i)] for i in P.argmax(1)],
           "audioFileName": file.filename, "audioLength": len(y) / det.sr, "sampleRate": det.sr,
           "audioStats": audio_stats(y), "inferenceMs": round(infer_ms, 1)}
    if spectrogram:
        out["melSpectrogram"] = display_spectrogram(y, det.sr)
    out["processingMs"] = round((time.perf_counter() - t0) * 1000, 1)
    log.info(f"{det.id}: {file.filename} -> {out['predictedClass']} ({out['confidence']:.3f}), "
             f"{len(P)} window(s), {out['processingMs']} ms")
    return out


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
