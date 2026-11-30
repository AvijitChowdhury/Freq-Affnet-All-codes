"""FNL-CNN with RA-FreqNorm (Chowdhury, Islam, Zabin), inference-side implementation used by the web app.

Pipeline (Sections II-B to II-F of the FNL-CNN paper):
  audio -> 16 kHz mono -> crop / wrap-pad to 10 s -> Hann STFT (2048, hop 512) -> 128 Mel bands 20 Hz-8 kHz
  -> X = 10 log10(Mel power + 1e-10) [128 x 313] -> RA-FreqNorm (training statistics mu, sigma, rho; K = 4)
  -> FNL-CNN (0.42 M parameters) -> softmax (multi-class: arg max; binary: validation-tuned threshold).
"""
import math

import numpy as np
import torch
import torch.nn as nn

PREPROCESS = {"sr": 16000, "clip_sec": 10.0, "n_fft": 2048, "hop": 512, "n_mels": 128, "fmin": 20.0,
              "fmax": 8000.0, "eps": 1e-10}


# ------------------------------------------------------------------ log-Mel (Eqs. 15-16)
def log_mel(y, cfg=PREPROCESS):
    import librosa
    n = int(cfg["sr"] * cfg["clip_sec"])
    if len(y) == 0:
        raise ValueError("empty audio")
    if len(y) < n:                                  # wrap-pad short clips
        y = np.tile(y, int(math.ceil(n / len(y))))
    y = y[:n]
    S = librosa.feature.melspectrogram(y=y, sr=cfg["sr"], n_fft=cfg["n_fft"], hop_length=cfg["hop"],
                                       window="hann", center=True, power=2.0, n_mels=cfg["n_mels"],
                                       fmin=cfg["fmin"], fmax=cfg["fmax"])
    return (10.0 * np.log10(S + cfg["eps"])).astype(np.float32)        # [F, T]


# ------------------------------------------------------------------ RA-FreqNorm (Eqs. 17-25)
def dct_basis(F, K):
    f = np.arange(F)
    B = np.stack([np.sqrt((2.0 - (k == 0)) / F) * np.cos(np.pi * k * (2 * f + 1) / (2 * F)) for k in range(K)])
    return B.astype(np.float64)                                          # [K, F], B B^T = I_K


def level_removed(X):
    return X - X.mean()                                                  # Eq. (17)


def fit_stats(X_train, K=4, sigma_min=0.5, s_min=0.1):
    """Training-fold statistics from a stack of log-Mel clips [N, F, T] (Eqs. 18-19 and rho)."""
    Xc = np.stack([level_removed(x) for x in X_train]).astype(np.float64)
    mu = Xc.mean((0, 2))
    sigma = np.maximum(Xc.std((0, 2)), sigma_min)
    s = np.maximum(Xc.std(2, ddof=1), s_min)
    rho = np.log(s).mean(0)
    return {"mu": mu.tolist(), "sigma": sigma.tolist(), "rho": rho.tolist(), "K": K, "s_min": s_min}


def ra_freqnorm(X, stats):
    """Eqs. (21)-(25): remove the smooth (first-K DCT) part of the clip's deviation from the training reference."""
    mu, sigma, rho = (np.asarray(stats[k], np.float64) for k in ("mu", "sigma", "rho"))
    K, s_min = int(stats.get("K", 4)), float(stats.get("s_min", 0.1))
    Xc = level_removed(X.astype(np.float64))
    B = dct_basis(Xc.shape[0], K)
    P = B.T @ B
    m = Xc.mean(1)
    s = np.maximum(Xc.std(1, ddof=1), s_min)
    d = P @ (m - mu)
    r = P @ (np.log(s) - rho)
    Xh = m[:, None] + (Xc - m[:, None]) * np.exp(-r)[:, None] - d[:, None]
    return ((Xh - mu[:, None]) / sigma[:, None]).astype(np.float32)


# ------------------------------------------------------------------ network (Table IV)
class Stem(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.GELU())


class IRBlock(nn.Module):
    """Eqs. (27)-(29): 1x1 expand (x3) -> 3x3 depthwise (stride s) -> linear 1x1 projection (+ identity)."""

    def __init__(self, cin, cout, stride, expand=3):
        super().__init__()
        h = cin * expand
        self.expand = nn.Sequential(nn.Conv2d(cin, h, 1, bias=False), nn.BatchNorm2d(h), nn.GELU())
        self.dw = nn.Sequential(nn.Conv2d(h, h, 3, stride, 1, groups=h, bias=False), nn.BatchNorm2d(h), nn.GELU())
        self.project = nn.Sequential(nn.Conv2d(h, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.residual = stride == 1 and cin == cout

    def forward(self, x):
        y = self.project(self.dw(self.expand(x)))
        return x + y if self.residual else y


class FNLCNN(nn.Module):
    def __init__(self, n_classes=2, widths=(72, 112, 152), dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(Stem(1, 16), Stem(16, 40))
        stages, cin = [], 40
        for w in widths:
            stages.append(nn.Sequential(IRBlock(cin, w, 2), IRBlock(w, w, 1)))
            cin = w
        self.stages = nn.Sequential(*stages)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(cin, n_classes)

    def forward(self, z):                       # z: [B, 1, 128, T] after RA-FreqNorm
        h = self.stages(self.stem(z))
        return self.fc(self.drop(h.mean((2, 3))))


def load_checkpoint(path, device="cpu"):
    """Native checkpoint: {"state_dict", "classes", "stats": {mu, sigma, rho, K}, "threshold"(binary, optional)}.
    TorchScript (.ts / .torchscript) is also accepted: its input is the RA-FreqNorm output [B,1,128,T] and the
    statistics come from a JSON file with the same stem (see webapp/backend/models/README.md)."""
    import json
    import os
    if path.endswith((".ts", ".torchscript")):
        model = torch.jit.load(path, map_location=device).eval()
        with open(os.path.splitext(path)[0] + ".json") as f:
            meta = json.load(f)
        return model, meta
    import numpy as np_
    safe = [np_.dtype, type(np_.dtype("float64")), type(np_.dtype("float32"))]
    try:
        safe.append(np_._core.multiarray.scalar)
    except AttributeError:                                             # numpy < 2
        safe.append(np_.core.multiarray.scalar)
    with torch.serialization.safe_globals(safe):                        # no arbitrary code from the file
        ck = torch.load(path, map_location="cpu", weights_only=True)
    model = FNLCNN(len(ck["classes"]), tuple(ck.get("widths", (72, 112, 152))))
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.to(device).eval(), {k: v for k, v in ck.items() if k != "state_dict"}
