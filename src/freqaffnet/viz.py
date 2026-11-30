"""Fig. 11 (t-SNE of the 512-d deep features) and Fig. 12 (Grad-CAM) from the saved fold-0 models."""
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F

from .jobs import MAIN_DATASETS


def _artifacts(cfg, model="freqaffnet"):
    out = {}
    for d in MAIN_DATASETS:
        a = os.path.join(cfg["out_dir"], "artifacts", f"{d}_{model}_fold0")
        if os.path.exists(os.path.join(a, "model.pt")):
            out[d] = a
    return out


def plot_tsne(cfg, log=print, max_points=3000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    arts = _artifacts(cfg)
    if not arts:
        log("t-SNE: no saved artifacts yet")
        return
    fig, axes = plt.subplots(1, len(arts), figsize=(3.6 * len(arts), 3.6))
    axes = np.atleast_1d(axes)
    for ax, (d, a) in zip(axes, arts.items()):
        z = np.load(os.path.join(a, "test_features.npz"))
        X, y = z["features"], z["labels"]
        if len(X) > max_points:
            sel = np.random.default_rng(0).choice(len(X), max_points, replace=False)
            X, y = X[sel], y[sel]
        classes = torch.load(os.path.join(a, "model.pt"), map_location="cpu", weights_only=False)["classes"]
        emb = TSNE(2, perplexity=min(30, max(5, len(X) // 10)), init="pca", random_state=0).fit_transform(X)
        s = silhouette_score(X, y) if len(np.unique(y)) > 1 else float("nan")
        for c in np.unique(y):
            m = y == c
            ax.scatter(emb[m, 0], emb[m, 1], s=4, alpha=0.7, label=classes[c])
        ax.set_title(f"{d} (silhouette {s:.2f})", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(fontsize=6, markerscale=2, loc="best")
    fig.tight_layout()
    path = os.path.join(cfg["out_dir"], "figures", "fig11_tsne.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    log(f"t-SNE -> {path}")


def load_artifact(adir, device="cpu"):
    from .models import FreqAFFNet
    ck = torch.load(os.path.join(adir, "model.pt"), map_location="cpu", weights_only=False)
    m = FreqAFFNet(ck["n_classes"], ck["variant"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck


def gradcam(model, x, target, layer):
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.zero_grad()
    logits, _ = model(x)
    logits[:, target].sum().backward()
    h1.remove()
    h2.remove()
    w = grads["g"].mean((2, 3), keepdim=True)
    cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam - cam.amin((1, 2), keepdim=True)
    return (cam / cam.amax((1, 2), keepdim=True).clamp_min(1e-8)).detach().cpu().numpy()


def plot_gradcam(cfg, datasets=("Bojnord", "M0"), log=print, device=None):
    """For each class, the first correctly classified test segment: input, Grad-CAM at layer 4 and at the
    adaptive-fusion output (P2 resolution)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .data import load_cache
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arts = _artifacts(cfg)
    for d in datasets:
        if d not in arts:
            continue
        model, ck = load_artifact(arts[d], device)
        z = np.load(os.path.join(arts[d], "test_features.npz"))
        imgs, _, meta = load_cache(cfg, d)
        idx, y, yp = z["index"], z["labels"], z["pred"]
        mean = torch.tensor(ck["mean"], device=device)[None, :, None, None]
        std = torch.tensor(ck["std"], device=device)[None, :, None, None]
        picks = [(c, idx[np.where((y == c) & (yp == c))[0][0]]) for c in np.unique(y) if np.any((y == c) & (yp == c))]
        fig, axes = plt.subplots(3, len(picks), figsize=(2.4 * len(picks), 7.2), squeeze=False)
        for j, (c, i) in enumerate(picks):
            raw = torch.from_numpy(np.array(imgs[i])).permute(2, 0, 1)[None].float().to(device)
            raw = F.interpolate(raw, size=(ck["res"], ck["res"]), mode="bilinear", align_corners=False) / 255
            x = ((raw - mean) / std).requires_grad_(True)
            show = raw[0].permute(1, 2, 0).cpu().numpy()
            for row, (name, layer) in enumerate([("Layer 4", model.layer4), ("AFF", model.fuse)]):
                cam = gradcam(model, x, int(c), layer)[0]
                axes[row + 1, j].imshow(show)
                axes[row + 1, j].imshow(cam, cmap="jet", alpha=0.45)
                axes[row + 1, j].set_title(f"Grad-CAM: {name}", fontsize=7)
            axes[0, j].imshow(show)
            axes[0, j].set_title(ck["classes"][c], fontsize=8)
            for r in range(3):
                axes[r, j].axis("off")
        fig.tight_layout()
        path = os.path.join(cfg["out_dir"], "figures", f"fig12_gradcam_{d}.png")
        fig.savefig(path, dpi=300)
        plt.close(fig)
        log(f"Grad-CAM -> {path}")


def export_webapp_model(cfg, dataset="Bojnord", dest=None, log=print):
    """Copy the fold-0 Bojnord model + PCA-SVM into the web-app backend folder."""
    import shutil
    a = _artifacts(cfg).get(dataset)
    if not a:
        log(f"no artifact for {dataset}")
        return None
    dest = dest or os.path.join(cfg["out_dir"], "webapp_model")
    os.makedirs(dest, exist_ok=True)
    for f in ("model.pt", "pca_svm.joblib"):
        shutil.copy(os.path.join(a, f), os.path.join(dest, f))
    log(f"web-app model -> {dest} (copy model.pt and pca_svm.joblib into webapp/backend/models/freqaffnet/)")
    return dest
