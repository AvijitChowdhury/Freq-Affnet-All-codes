"""Training (GPU-resident data + GPU augmentation), deep-feature extraction and the PCA + SVM stage."""
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ data on the GPU
def to_device_images(imgs, idx, res, device, chunk=512):
    """uint8 [n,S,S,3] memmap rows -> uint8 tensor [n,3,res,res] on `device` (bilinear resize on the GPU)."""
    idx = np.sort(np.asarray(idx))
    out = torch.empty((len(idx), 3, res, res), dtype=torch.uint8, device=device)
    for s in range(0, len(idx), chunk):
        x = torch.from_numpy(np.array(imgs[idx[s:s + chunk]])).to(device)
        x = x.permute(0, 3, 1, 2).float()
        if x.shape[-1] != res:
            x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False, antialias=x.shape[-1] > res)
        out[s:s + len(x)] = x.round().clamp(0, 255).to(torch.uint8)
    return out, idx


def channel_stats(x_u8):
    """Sec. 2.3 (6): per-channel mean / std from the training images only."""
    m = torch.zeros(3, device=x_u8.device, dtype=torch.float64)
    s = torch.zeros(3, device=x_u8.device, dtype=torch.float64)
    n = 0
    for i in range(0, len(x_u8), 1024):
        x = x_u8[i:i + 1024].double() / 255.0
        m += x.sum((0, 2, 3))
        s += (x ** 2).sum((0, 2, 3))
        n += x.shape[0] * x.shape[2] * x.shape[3]
    mean = m / n
    std = (s / n - mean ** 2).clamp_min(1e-12).sqrt()
    return mean.float(), std.float()


# ------------------------------------------------------------------ augmentation (Table 7)
AUG = {
    "none":   dict(hflip=0.0, vflip=0.0, rot=0, trans=0.0, scale=0.0, jitter=0.0, erase=0.0, mask=0.0),
    "light":  dict(hflip=0.5, vflip=0.0, rot=10, trans=0.0, scale=0.0, jitter=0.0, erase=0.0, mask=0.0),
    "medium": dict(hflip=0.5, vflip=0.0, rot=15, trans=0.10, scale=0.10, jitter=0.2, erase=0.0, mask=0.0),
    "heavy":  dict(hflip=0.5, vflip=0.5, rot=30, trans=0.20, scale=0.20, jitter=0.4, erase=0.5, mask=0.5),
}


def augment(x, kind):
    """x: float [B,3,H,W] in [0,1]."""
    a = AUG[kind]
    if kind == "none":
        return x
    B = x.shape[0]
    dev = x.device
    if a["hflip"] > 0:
        f = torch.rand(B, device=dev) < a["hflip"]
        x = torch.where(f[:, None, None, None], x.flip(3), x)
    if a["vflip"] > 0:
        f = torch.rand(B, device=dev) < a["vflip"]
        x = torch.where(f[:, None, None, None], x.flip(2), x)
    if a["rot"] or a["trans"] or a["scale"]:
        ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(a["rot"])
        sc = 1 + (torch.rand(B, device=dev) * 2 - 1) * a["scale"]
        tx = (torch.rand(B, device=dev) * 2 - 1) * a["trans"] * 2
        ty = (torch.rand(B, device=dev) * 2 - 1) * a["trans"] * 2
        cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
        theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if a["jitter"] > 0:
        b = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * a["jitter"]
        c = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * a["jitter"]
        mu = x.mean((1, 2, 3), keepdim=True)
        x = ((x - mu) * c + mu * b).clamp(0, 1)
    if a["erase"] > 0:
        H, W = x.shape[-2:]
        for i in torch.nonzero(torch.rand(B, device=dev) < a["erase"]).flatten().tolist():
            h, w = int(H * np.random.uniform(0.1, 0.3)), int(W * np.random.uniform(0.1, 0.3))
            y0, x0 = np.random.randint(0, H - h + 1), np.random.randint(0, W - w + 1)
            x[i, :, y0:y0 + h, x0:x0 + w] = torch.rand(3, 1, 1, device=dev)
    if a["mask"] > 0:   # SpecAugment-style frequency (rows) and time (columns) masks
        H, W = x.shape[-2:]
        for i in torch.nonzero(torch.rand(B, device=dev) < a["mask"]).flatten().tolist():
            fh, tw = np.random.randint(1, max(2, H // 8)), np.random.randint(1, max(2, W // 8))
            f0, t0 = np.random.randint(0, H - fh + 1), np.random.randint(0, W - tw + 1)
            x[i, :, f0:f0 + fh] = 0
            x[i, :, :, t0:t0 + tw] = 0
    return x


# ------------------------------------------------------------------ optimizers (Table 8)
def make_optimizer(name, params, lr, wd):
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "sgd":   # SGD needs a larger step size than the adaptive methods
        return torch.optim.SGD(params, lr=lr * 100, momentum=0.9, weight_decay=wd)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=wd)
    raise KeyError(name)


# ------------------------------------------------------------------ train / predict
@torch.no_grad()
def predict(model, x_u8, mean, std, bs=256, amp=True):
    model.eval()
    logits, feats = [], []
    dev = x_u8.device
    for i in range(0, len(x_u8), bs):
        x = (x_u8[i:i + bs].float() / 255.0 - mean[None, :, None, None]) / std[None, :, None, None]
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp and dev.type == "cuda"):
            lo, f = model(x)
        logits.append(lo.float())
        feats.append(f.float())
    return torch.cat(logits), torch.cat(feats)


def train_model(model, xtr, ytr, xva, yva, cfg, log=print, aug=None, optimizer=None, epochs=None):
    """Sec. 3.2: AdamW, lr 1e-4, wd 1e-5, batch 8, ReduceLROnPlateau(0.5, 10) on the validation loss,
    gradient clipping 1.0, AMP on CUDA. The checkpoint with the best validation accuracy is restored."""
    dev = xtr.device
    amp = cfg["amp"] and dev.type == "cuda"
    aug = aug or cfg["aug"]
    epochs = epochs or cfg["epochs"]
    mean, std = channel_stats(xtr)
    opt = make_optimizer(optimizer or cfg["optimizer"], model.parameters(), cfg["lr"], cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=cfg["plateau_factor"],
                                                       patience=cfg["plateau_patience"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    crit = nn.CrossEntropyLoss()
    bs = cfg["batch_size"]
    n = len(xtr)
    hist, best, best_state, bad = [], (-1.0, float("inf")), None, 0
    t_start = time.time()
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n, device=dev)
        tot, correct, seen = 0.0, 0, 0
        for i in range(0, n - bs + 1, bs):        # drop_last: BatchNorm1d needs > 1 sample
            idx = perm[i:i + bs]
            x = augment(xtr[idx].float() / 255.0, aug)
            x = (x - mean[None, :, None, None]) / std[None, :, None, None]
            y = ytr[idx]
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                logits, _ = model(x)
                loss = crit(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        vlog, _ = predict(model, xva, mean, std, cfg["eval_batch"], cfg["amp"])
        vloss = F.cross_entropy(vlog, yva).item()
        vacc = (vlog.argmax(1) == yva).float().mean().item()
        sched.step(vloss)
        hist.append({"epoch": ep + 1, "train_loss": tot / max(seen, 1), "train_acc": correct / max(seen, 1),
                     "val_loss": vloss, "val_acc": vacc, "lr": opt.param_groups[0]["lr"],
                     "seconds": round(time.time() - t0, 2)})
        if (vacc, -vloss) > (best[0], -best[1]):
            best, bad = (vacc, vloss), 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if (ep + 1) % 5 == 0 or ep == 0:
            log(f"    ep {ep + 1:3d}  loss {hist[-1]['train_loss']:.4f}  acc {hist[-1]['train_acc']:.4f}  "
                f"val {vacc:.4f}/{vloss:.4f}  {hist[-1]['seconds']:.1f}s")
        if cfg.get("early_stop_patience") and bad >= cfg["early_stop_patience"]:
            log(f"    early stop at epoch {ep + 1}")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"history": hist, "mean": mean, "std": std, "train_seconds": round(time.time() - t_start, 2),
            "epochs_run": len(hist), "best_val_acc": best[0],
            "epoch_seconds": float(np.mean([h["seconds"] for h in hist])) if hist else 0.0}


# ------------------------------------------------------------------ PCA + SVM (Sec. 2.5)
class PCASVM:
    """StandardScaler -> PCA(128) -> one-vs-rest RBF SVMs (C = 1, gamma = 'scale'), Platt-calibrated on
    the validation set (Eq. 25). Prediction = arg max of the decision values (Eq. 24)."""

    def __init__(self, n_components=128, C=1.0, kernel="rbf", strategy="ovr"):
        self.k, self.C, self.kernel, self.strategy = n_components, C, kernel, strategy

    def _clf(self):
        from sklearn.multiclass import OneVsRestClassifier
        from sklearn.svm import SVC, LinearSVC
        if self.kernel == "linear":
            return LinearSVC(C=self.C, max_iter=10000)
        base = SVC(kernel=self.kernel, C=self.C, gamma="scale", degree=3)
        return OneVsRestClassifier(base) if self.strategy == "ovr" else base

    def fit(self, X, y):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler().fit(X)
        Z = self.scaler.transform(X)
        k = int(min(self.k, Z.shape[0], Z.shape[1]))
        self.pca = PCA(n_components=k, random_state=0).fit(Z)
        ev = np.cumsum(self.pca.explained_variance_ratio_)
        self.k95 = int(np.searchsorted(ev, 0.95) + 1) if ev[-1] >= 0.95 else None
        self.explained = float(ev[-1])
        self.classes_ = np.unique(y)
        self.clf = self._clf().fit(self.pca.transform(Z), y)
        self.platt = None
        return self

    def transform(self, X):
        return self.pca.transform(self.scaler.transform(X))

    def decision(self, X):
        d = self.clf.decision_function(self.transform(X))
        if d.ndim == 1:
            d = np.stack([-d, d], 1)
        return d

    def predict(self, X):
        return self.classes_[np.argmax(self.decision(X), 1)]

    def calibrate(self, X, y):
        """Platt scaling per class on held-out data: P(y=c|x) = 1 / (1 + exp(A_c d_c + B_c))."""
        from sklearn.linear_model import LogisticRegression
        d = self.decision(X)
        self.platt = []
        for j, c in enumerate(self.classes_):
            t = (y == c).astype(int)
            if t.min() == t.max():
                self.platt.append(None)
                continue
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(d[:, j:j + 1], t)
            self.platt.append((float(lr.coef_[0, 0]), float(lr.intercept_[0])))
        return self

    def predict_proba(self, X):
        d = self.decision(X)
        p = np.zeros_like(d)
        for j in range(d.shape[1]):
            ab = self.platt[j] if self.platt else None
            p[:, j] = 1 / (1 + np.exp(-(ab[0] * d[:, j] + ab[1]))) if ab else 1 / (1 + np.exp(-d[:, j]))
        return p / p.sum(1, keepdims=True).clip(1e-12)


def metrics(y, yp, n_classes):
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    out = {"acc": float(accuracy_score(y, yp))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y, yp, average=avg, zero_division=0)
        out.update({f"precision_{avg}": float(p), f"recall_{avg}": float(r), f"f1_{avg}": float(f)})
    out["cm"] = confusion_matrix(y, yp, labels=list(range(n_classes))).tolist()
    return out


CLASSIFIERS = {   # Table 8 (upper block); "ovr_rbf" is the proposed classifier
    "ovr_rbf": dict(kernel="rbf", strategy="ovr"),
    "svc_rbf": dict(kernel="rbf", strategy="ovo"),
    "linear": dict(kernel="linear", strategy="ovr"),
    "poly": dict(kernel="poly", strategy="ovo"),
}


# ------------------------------------------------------------------ efficiency (Table 11)
def efficiency(model, res, device, n_warm=30, n_iter=200):
    from torch.utils.flop_counter import FlopCounterMode
    model.eval()
    out = {"params": int(sum(p.numel() for p in model.parameters()))}
    x = torch.randn(1, 3, res, res, device=device)
    try:
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad():
                model(x)
        out["gflops"] = fc.get_total_flops() / 1e9
        out["gmacs"] = out["gflops"] / 2
    except Exception as e:
        out["gflops_error"] = repr(e)
    sd = copy.deepcopy(model.state_dict())
    out["size_mb"] = sum(v.numel() * v.element_size() for v in sd.values()) / 2 ** 20
    with torch.no_grad():
        for _ in range(n_warm):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iter):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    out["latency_ms"] = (time.perf_counter() - t0) / n_iter * 1000
    out["fps"] = 1000 / out["latency_ms"]
    if device.type == "cuda":
        out["peak_mem_mb"] = torch.cuda.max_memory_allocated(device) / 2 ** 20
    return out
