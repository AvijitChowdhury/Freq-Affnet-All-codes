"""Halve the size of exported Freq-AFFNet weights (float32 -> float16) for sharing or GitHub.

    python tools\\shrink_freqaffnet.py webapp\\backend\\models\\freqaffnet --out shrunk

Every <dataset>\\model.pt below the given folder is rewritten with half-precision weights (BatchNorm statistics
stay in float32); pca_svm.joblib and info.json are copied unchanged. The backend loads the shrunk files
exactly like the originals (weights are cast back to float32 on load).
"""
import argparse, glob, os, shutil
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="models\\freqaffnet folder (or any folder holding <dataset>\\model.pt)")
    ap.add_argument("--out", required=True, help="output folder (same sub-folder layout)")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.folder, "**", "model.pt"), recursive=True))
    if not files:
        raise SystemExit(f"no model.pt found under {a.folder}")
    tot_in = tot_out = 0
    for f in files:
        rel = os.path.relpath(os.path.dirname(f), a.folder)
        dst = os.path.join(a.out, rel); os.makedirs(dst, exist_ok=True)
        ck = torch.load(f, map_location="cpu", weights_only=True)
        keep32 = ("running_mean", "running_var")
        ck["state_dict"] = {k: (v.half() if v.is_floating_point() and not k.endswith(keep32) else v)
                            for k, v in ck["state_dict"].items()}
        torch.save(ck, os.path.join(dst, "model.pt"))
        for extra in ("pca_svm.joblib", "info.json"):
            if os.path.exists(os.path.join(os.path.dirname(f), extra)):
                shutil.copy(os.path.join(os.path.dirname(f), extra), dst)
        a_, b_ = os.path.getsize(f) / 1e6, os.path.getsize(os.path.join(dst, "model.pt")) / 1e6
        tot_in += a_; tot_out += b_
        print(f"{rel:24s} {a_:6.1f} MB -> {b_:6.1f} MB")
    print(f"total model.pt: {tot_in:.0f} MB -> {tot_out:.0f} MB   (written to {a.out})")


if __name__ == "__main__":
    main()
