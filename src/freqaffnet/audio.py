"""Section 2.3: waveform -> 1-s segments -> Mel-spectrogram -> 224 x 224 RGB (inferno) image."""
import numpy as np

_INFERNO = None


def _lut():
    global _INFERNO
    if _INFERNO is None:
        from matplotlib import colormaps
        _INFERNO = (colormaps["inferno"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    return _INFERNO


def load_audio(path, sr):
    """(1) Load mono at `sr` and normalize the amplitude to [-1, 1]."""
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0:
        y = y / peak
    return y.astype(np.float32)


def segment(y, cfg):
    """(2) Non-overlapping 1-s segments; drop segments with peak < min_peak or length < min_len."""
    n = int(round(cfg["sr"] * cfg["seg_sec"]))
    segs = []
    for start in range(0, len(y), n):
        s = y[start:start + n]
        if len(s) < cfg["min_len"] or np.max(np.abs(s)) < cfg["min_peak"]:
            continue
        if len(s) < n:
            s = np.pad(s, (0, n - len(s)))
        segs.append(s)
    return segs


def seg_to_image(seg, cfg, out_size=None):
    """(3)-(5) STFT (Hann, n_fft 4096, hop 1024) -> 128 Mel bands 0-8 kHz -> dB clipped at -80 dB
    -> bilinear resize -> min-max -> inferno colormap -> uint8 H x W x 3 (low frequencies at the bottom)."""
    import cv2
    import librosa
    size = out_size or cfg["img_size"]
    S = librosa.feature.melspectrogram(
        y=seg, sr=cfg["sr"], n_fft=cfg["n_fft"], hop_length=cfg["hop"], window="hann",
        center=False, power=2.0, n_mels=cfg["n_mels"], fmin=cfg["fmin"], fmax=cfg["fmax"])
    S_db = librosa.power_to_db(S, ref=np.max, top_db=cfg["top_db"])
    img = np.flipud(S_db).astype(np.float32)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    lo, hi = float(img.min()), float(img.max())
    img = (img - lo) / (hi - lo) if hi > lo else np.zeros_like(img)
    idx = np.clip((img * 255.0).round(), 0, 255).astype(np.uint8)
    return _lut()[idx]


def add_white_noise(seg, snr_db, rng):
    """Table 10: white Gaussian noise at a given SNR relative to the segment power."""
    p = float(np.mean(seg.astype(np.float64) ** 2))
    if p <= 0:
        return seg
    noise = rng.standard_normal(seg.shape) * np.sqrt(p / (10.0 ** (snr_db / 10.0)))
    return (seg + noise).astype(np.float32)


def file_to_segments_and_images(args):
    """Worker for the cache builder: returns (images uint8 [n,S,S,3], waves float16 [n,L] or None)."""
    path, cfg, size, keep_wave = args
    try:
        y = load_audio(path, cfg["sr"])
    except Exception as e:  # unreadable file
        return path, None, None, repr(e)
    segs = segment(y, cfg)
    if not segs:
        return path, np.zeros((0, size, size, 3), np.uint8), None, None
    imgs = np.stack([seg_to_image(s, cfg, size) for s in segs])
    waves = np.stack(segs).astype(np.float16) if keep_wave else None
    return path, imgs, waves, None
