r"""Export a trained FNL-CNN for the MotorDiag web app.

The web app needs three things: the network weights, the class names in the
training order, and the RA-FreqNorm reference statistics (mu, sigma, rho)
fitted on the TRAINING clips of the same split.

Example (Windows, from the repository root):

    python tools\export_fnl_cnn.py ^
        --weights  path\to\best_fnl_cnn_state_dict.pt ^
        --train-dir path\to\Bojnord\train ^
        --out webapp\backend\models\fnl_cnn\fnl_cnn.pt

--train-dir must hold one sub-folder per class (folder names = class names,
sorted alphabetically unless --classes is given). For a binary model with a
validation-tuned threshold add  --threshold 0.42 .
If you saved the stats in your notebook already, pass --stats stats.npz
(keys mu, sigma, rho) instead of --train-dir.
"""
import argparse, glob, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fnlcnn import FNLCNN, PREPROCESS, fit_stats, log_mel  # noqa: E402

AUDIO = (".wav", ".flac", ".mp3", ".ogg")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="state_dict (.pt) saved by the training notebook")
    ap.add_argument("--train-dir", help="training audio, one folder per class")
    ap.add_argument("--stats", help="npz with mu, sigma, rho (alternative to --train-dir)")
    ap.add_argument("--classes", help="comma-separated class names in training order")
    ap.add_argument("--threshold", type=float, default=None, help="decision threshold for binary models")
    ap.add_argument("--out", default="webapp/backend/models/fnl_cnn/fnl_cnn.pt")
    a = ap.parse_args()
    import librosa

    if a.classes:
        classes = [c.strip() for c in a.classes.split(",")]
    elif a.train_dir:
        classes = sorted(d for d in os.listdir(a.train_dir) if os.path.isdir(os.path.join(a.train_dir, d)))
    else:
        sys.exit("give --classes or --train-dir")

    sd = torch.load(a.weights, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}      # DataParallel prefix
    net = FNLCNN(n_classes=len(classes))
    net.load_state_dict(sd, strict=True)                                # fails loudly on any mismatch

    if a.stats:
        z = np.load(a.stats)
        stats = fit_stats(np.zeros((1, PREPROCESS["n_mels"], 4), np.float32))
        stats.update(mu=z["mu"], sigma=z["sigma"], rho=z["rho"])
    else:
        if not a.train_dir:
            sys.exit("give --train-dir or --stats")
        X = []
        for c in classes:
            files = [f for f in glob.glob(os.path.join(a.train_dir, c, "**", "*"), recursive=True) if f.lower().endswith(AUDIO)]
            print(f"{c}: {len(files)} files")
            for f in files:
                y, _ = librosa.load(f, sr=PREPROCESS["sr"], mono=True)
                X.append(log_mel(y))
        stats = fit_stats(np.stack(X))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "classes": classes, "stats": stats,
                "threshold": a.threshold, "preprocess": PREPROCESS}, a.out)
    print(f"saved {a.out}  ({sum(p.numel() for p in net.parameters()):,} parameters, classes={classes})")


if __name__ == "__main__":
    main()
