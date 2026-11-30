"""Collect the job results into the tables and figures of the paper (CSV + Markdown + PNG)."""
import glob
import json
import os

import numpy as np
import pandas as pd

from .jobs import MAIN_DATASETS, paths

COLS = MAIN_DATASETS


def load_results(cfg):
    rows = []
    for f in glob.glob(os.path.join(paths(cfg)["results"], "*.json")):
        with open(f) as fh:
            rows.append(json.load(fh))
    return rows


def _pm(vals, scale=100, nd=2):
    vals = [v for v in vals if v is not None]
    if not vals:
        return ""
    v = np.asarray(vals) * scale
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{nd}f}" + ("" if len(v) > 1 else " (n=1)")


def _table(rows, key_fn, value_fn, row_order=None, cols=COLS):
    cells = {}
    for r in rows:
        k = key_fn(r)
        if k is None:
            continue
        cells.setdefault((k, r["job"]["dataset"]), []).append(value_fn(r))
    keys = row_order or sorted({k for k, _ in cells})
    df = pd.DataFrame({c: [_pm(cells.get((k, c), [])) for k in keys] for c in cols}, index=keys)
    return df[[c for c in cols if df[c].astype(bool).any()]] if len(df) else df


def build_tables(cfg, log=print):
    rows = load_results(cfg)
    out_dir = os.path.join(cfg["out_dir"], "tables")
    os.makedirs(out_dir, exist_ok=True)
    T = {}
    g = lambda name: [r for r in rows if r["job"]["group"] == name]
    main = g("main")
    acc = lambda r: r["proposed"]["acc"]

    # Table 5: overall performance (proposed PCA + OvR-SVM) and the softmax head for reference
    if main:
        T["table5_overall"] = pd.DataFrame({
            "Accuracy (%)": _table(main, lambda r: "Freq-AFFNet", acc).T.iloc[:, 0],
            "Macro-F1 (%)": _table(main, lambda r: "x", lambda r: r["proposed"]["f1_macro"]).T.iloc[:, 0],
            "Softmax head acc. (%)": _table(main, lambda r: "x", lambda r: r["softmax"]["acc"]).T.iloc[:, 0],
            "Folds": pd.Series({d: sum(r["job"]["dataset"] == d for r in main) for d in COLS}),
        })
        T["table5_overall"] = T["table5_overall"][T["table5_overall"]["Folds"] > 0]
    # Table 6: component ablation
    names = {"freqaffnet": "Full Freq-AFFNet", "no_ftc": "w/o FreqTimeConv", "no_se": "w/o SE attention",
             "no_ppm": "w/o PPM", "uniform_se": "Uniform SE (all layers)", "no_aff": "Static fusion (w/o AFF)",
             "resnet_fpn": "Standard ResNet-FPN"}
    abl = main + g("ablation")
    if g("ablation"):
        T["table6_ablation"] = _table(abl, lambda r: names.get(r["job"]["model"]), acc,
                                      [v for v in names.values() if any(names.get(r["job"]["model"]) == v for r in abl)])
        T["table6_params"] = pd.DataFrame({names[m]: {"Params (M)": r["params"] / 1e6,
                                           "GMACs @res": r.get("efficiency", {}).get("gmacs")}
                                           for r in abl if (m := r["job"]["model"]) in names
                                           and "efficiency" in r}).T
    # Fig. 10: resolution
    resr = main + g("resolution")
    if g("resolution"):
        T["fig10_resolution"] = _table(resr, lambda r: r["res"], acc,
                                       sorted({r["res"] for r in resr}))
    # Table 7: augmentation
    if g("augmentation"):
        aug = main + g("augmentation")
        T["table7_augmentation"] = _table(aug, lambda r: r["job"]["overrides"].get("aug", cfg["aug"]).capitalize(),
                                          acc, ["None", "Light", "Medium", "Heavy"])
    # Table 8: classifiers (from the main runs) and optimizers
    if main and any("classifiers" in r for r in main):
        lab = {"ovr_rbf": "Ensemble OvR (RBF), proposed", "svc_rbf": "Single SVC (RBF)", "linear": "Linear SVM",
               "poly": "Polynomial SVM"}
        rr = []
        for r in main:
            for k, v in (r.get("classifiers") or {}).items():
                rr.append({"job": r["job"], "k": lab[k], "v": v})
            rr.append({"job": r["job"], "k": "FC softmax head", "v": r["softmax"]["acc"]})
        T["table8_classifiers"] = _table(rr, lambda r: r["k"], lambda r: r["v"],
                                         list(lab.values()) + ["FC softmax head"])
    if g("optimizer"):
        opt = main + g("optimizer")
        lab = {"adamw": "AdamW (proposed)", "adam": "Adam", "sgd": "SGD (momentum 0.9)", "rmsprop": "RMSprop"}
        T["table8_optimizers"] = _table(opt, lambda r: lab[r["job"]["overrides"].get("optimizer", "adamw")], acc,
                                        list(lab.values()))
    # Table 9: training-set size
    if g("trainsize"):
        ts = g("trainsize")
        cells = {}
        for r in ts:
            p = int(round(r["job"]["split"]["train_frac"] * 100))
            cells.setdefault((f"{p}/{100 - p}", r["job"]["dataset"]), []).append(r)
        keys = sorted({k for k, _ in cells}, key=lambda s: int(s.split("/")[0]))
        df = {}
        for d in COLS:
            df[f"{d} train"] = [_pm([x["proposed_train"]["acc"] for x in cells.get((k, d), [])]) for k in keys]
            df[f"{d} test"] = [_pm([x["proposed"]["acc"] for x in cells.get((k, d), [])]) for k in keys]
        df = pd.DataFrame(df, index=keys)
        T["table9_trainsize"] = df[[c for c in df.columns if df[c].astype(bool).any()]]
    # Table 10: noise robustness
    nz = [r for r in main if "noise" in r]
    if nz:
        levels = ["clean"] + [str(s) for s in cfg["noise_snrs"]]
        rr = [{"job": r["job"], "k": lv, "v": r["noise"].get(lv)} for r in nz for lv in levels]
        T["table10_noise"] = _table(rr, lambda r: "Clean" if r["k"] == "clean" else f"{r['k']} dB",
                                    lambda r: r["v"], ["Clean"] + [f"{s} dB" for s in cfg["noise_snrs"]])
    # Table 11: efficiency
    eff = [r for r in main if "efficiency" in r]
    if eff:
        T["table11_efficiency"] = pd.DataFrame({r["job"]["dataset"]: {
            "Train time (s)": r["train_seconds"], "Epochs run": r["epochs_run"], "Epoch (s)": r["epoch_seconds"],
            "Inference (ms, batch 1)": r["efficiency"]["latency_ms"], "Throughput (FPS)": r["efficiency"]["fps"],
            "PCA+SVM (ms)": r["efficiency"]["pca_svm_ms"], f"GMACs @{r['res']}": r["efficiency"].get("gmacs"),
            f"GFLOPs @{r['res']}": r["efficiency"].get("gflops"),
            "GFLOPs @224": r["efficiency"].get("gflops_224"), "Params (M)": r["params"] / 1e6,
            "Size (MB, FP32)": r["efficiency"]["size_mb"], "Peak GPU mem (MB)": r["efficiency"].get("peak_mem_mb")}
            for r in eff}).T.round(3)
    # Table 12: re-trained baselines (same protocol)
    if g("sota"):
        lab = {"freqaffnet": "Freq-AFFNet (ours)", "effnet_att": "EfficientNet-B0 + CBAM", "vit": "ViT-Small/16",
               "hybrid": "Hybrid CNN-Transformer", "resnet18": "ResNet-18", "resnet_fpn": "Standard ResNet-FPN"}
        sota = main + g("sota") + [r for r in g("ablation") if r["job"]["model"] == "resnet_fpn"]
        T["table12_sota"] = _table(sota, lambda r: lab.get(r["job"]["model"]), acc,
                                   [v for v in lab.values() if any(lab.get(r["job"]["model"]) == v for r in sota)])
        T["table12_sota_softmax"] = _table(sota, lambda r: lab.get(r["job"]["model"]), lambda r: r["softmax"]["acc"],
                                           [v for v in lab.values() if any(lab.get(r["job"]["model"]) == v for r in sota)])
    # Table 13: generalization
    gen = g("generalization")
    if gen:
        recs = []
        for r in gen:
            m = r["job"]["dataset"].split("_")
            p = r["proposed"]
            recs.append({"SNR (dB)": m[1].replace("m", "-").replace("dB", ""), "Machine": m[2], "ID": "_".join(m[3:]),
                         "Accuracy (%)": 100 * p["acc"], "Precision (%)": 100 * p["precision_weighted"],
                         "Recall (%)": 100 * p["recall_weighted"], "F1 (%)": 100 * p["f1_weighted"],
                         "Inference (ms)": r.get("efficiency", {}).get("latency_ms"),
                         "FPS": r.get("efficiency", {}).get("fps"), "Test segments": r["n_test"]})
        df = pd.DataFrame(recs).sort_values(["Machine", "ID", "SNR (dB)"]).reset_index(drop=True)
        summ = df[["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 (%)", "Inference (ms)", "FPS"]].agg(["mean", "std"])
        T["table13_generalization"] = df.round(2)
        T["table13_summary"] = summ.round(2)

    with open(os.path.join(out_dir, "ALL_TABLES.md"), "w") as md:
        for k, df in T.items():
            df.to_csv(os.path.join(out_dir, f"{k}.csv"))
            try:
                body = df.to_markdown()
            except ImportError:
                body = "```\n" + df.to_string() + "\n```"
            md.write(f"## {k}\n\n{body}\n\n")
            log(f"\n=== {k} ===\n{df.to_string()}")
    return T


# ------------------------------------------------------------------ figures
def plot_figures(cfg, log=print):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = load_results(cfg)
    fdir = os.path.join(cfg["out_dir"], "figures")
    os.makedirs(fdir, exist_ok=True)
    main = [r for r in rows if r["job"]["group"] == "main"]

    # confusion matrices (sum over folds)
    ds = [d for d in COLS if any(r["job"]["dataset"] == d for r in main)]
    if ds:
        fig, axes = plt.subplots(1, len(ds), figsize=(3.6 * len(ds), 3.4))
        axes = np.atleast_1d(axes)
        for ax, d in zip(axes, ds):
            rr = [r for r in main if r["job"]["dataset"] == d]
            cm = np.sum([np.asarray(r["proposed"]["cm"]) for r in rr], 0)
            cmn = cm / cm.sum(1, keepdims=True).clip(1)
            ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            cls = rr[0]["classes"]
            short = [c[:6] for c in cls]
            ax.set_xticks(range(len(cls)), short, rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(len(cls)), short, fontsize=7)
            for i in range(len(cls)):
                for j in range(len(cls)):
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                            color="white" if cmn[i, j] > 0.5 else "black")
            ax.set_title(f"{d} ({len(rr)} folds)", fontsize=9)
            ax.set_xlabel("Predicted", fontsize=8)
        axes[0].set_ylabel("True", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(fdir, "confusion_matrices.png"), dpi=300)
        plt.close(fig)

    # training curves (fold 0)
    r0 = [r for r in main if r["job"]["split"].get("fold") == 0]
    if r0:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        for r in r0:
            h = r["history"]
            axes[0].plot([x["train_loss"] for x in h], label=r["job"]["dataset"])
            axes[1].plot([x["val_acc"] * 100 for x in h], label=r["job"]["dataset"])
        axes[0].set(xlabel="Epoch", ylabel="Training loss")
        axes[1].set(xlabel="Epoch", ylabel="Validation accuracy (%)")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(fdir, "training_curves.png"), dpi=300)
        plt.close(fig)

    # Fig. 10: resolution
    resr = main + [r for r in rows if r["job"]["group"] == "resolution"]
    if any(r["job"]["group"] == "resolution" for r in resr):
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for d in ds:
            pts = {}
            for r in resr:
                if r["job"]["dataset"] == d:
                    pts.setdefault(r["res"], []).append(r["proposed"]["acc"] * 100)
            xs = sorted(pts)
            ax.errorbar(xs, [np.mean(pts[x]) for x in xs], [np.std(pts[x]) for x in xs], marker="o", capsize=3, label=d)
        ax.set(xlabel="Input resolution (pixels)", ylabel="Accuracy (%)")
        ax.set_xticks(sorted({r["res"] for r in resr}))
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(fdir, "fig10_resolution.png"), dpi=300)
        plt.close(fig)

    # Table 10 as a figure
    nz = [r for r in main if "noise" in r]
    if nz:
        levels = ["clean"] + [str(s) for s in cfg["noise_snrs"]]
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for d in ds:
            rr = [r for r in nz if r["job"]["dataset"] == d]
            if rr:
                ax.plot(range(len(levels)), [np.mean([r["noise"][lv] for r in rr]) * 100 for lv in levels], marker="o", label=d)
        ax.set_xticks(range(len(levels)), ["Clean"] + [f"{s} dB" for s in cfg["noise_snrs"]])
        ax.set(xlabel="Added white noise (SNR)", ylabel="Accuracy (%)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(fdir, "noise_robustness.png"), dpi=300)
        plt.close(fig)
    log(f"figures written to {fdir}")
