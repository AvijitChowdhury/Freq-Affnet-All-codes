"""Default configuration. Every value can be overridden from the notebook / CLI.

Values marked [paper] follow Sections 2.3 and 3.2 of the manuscript.
"""
import copy
import json

DEFAULT_CONFIG = {
    # ----------------------------------------------------------------- paths
    "out_dir": "/kaggle/working/freqaffnet_out",   # results, logs, artifacts, figures
    "cache_dir": "/tmp/freqaffnet_cache",           # spectrogram caches (large, not part of the saved output)
    "bojnord_dir": None,      # folder whose sub-folders are the six classes
    "mimii_root": None,       # folder that contains -6_dB_pump/, 0_dB_fan/, ... (any depth)
    "resume_dirs": [],        # earlier output folders whose results/*.json should be reused

    # -------------------------------------------------------------- datasets
    # M0/M2/M4/M6 = MIMII ids 00/02/04/06 of one machine at one SNR [paper: pump, -6 dB]
    "main_mimii": {"machine": "pump", "snr": "-6dB", "ids": ["id_00", "id_02", "id_04", "id_06"]},
    # Table 13: (snr, machine, id) triples for the generalization study; "all" = every one found
    "gen_mimii": "all",

    # --------------------------------------------------------- preprocessing [paper]
    "sr": 22050,
    "seg_sec": 1.0,
    "min_peak": 0.01,
    "min_len": 4096,
    "n_fft": 4096,
    "hop": 1024,
    "n_mels": 128,
    "fmin": 0.0,
    "fmax": 8000.0,
    "top_db": 80.0,
    "img_size": 224,          # stored spectrogram image size (paper: 224 x 224 RGB, inferno)
    "gen_cache_size": 128,    # generalization caches are stored at the training size to save disk
    "delete_gen_cache": True, # delete each generalization cache once its job has finished

    # ------------------------------------------------------------ training [paper]
    "res": 128,               # network input resolution (Sec. 3.2: 128 x 128)
    "epochs": 50,
    "batch_size": 8,
    "lr": 1e-4,
    "weight_decay": 1e-5,
    "optimizer": "adamw",
    "plateau_factor": 0.5,
    "plateau_patience": 10,
    "early_stop_patience": 15,  # not in the paper; set None to train all epochs
    "grad_clip": 1.0,
    "dropout": 0.3,
    "aug": "light",           # none | light | medium | heavy (Sec. 2.3 step 7)
    "amp": True,
    "eval_batch": 256,

    # --------------------------------------------------------- classifier [paper]
    "pca_components": 128,
    "svm_C": 1.0,

    # ------------------------------------------------------------ protocol
    "n_folds": 5,             # stratified 5-fold CV [paper]
    "val_frac": 0.15,         # validation share of each training fold (early stopping, LR schedule, Platt)
    "split_level": "file",    # "file": all 1-s segments of a recording stay in one split (no leakage)
                              # "segment": segments split independently (leaks; only to compare with old numbers)
    "seed": 42,
    "noise_snrs": [20, 10, 0, -6],          # Table 10, white Gaussian noise added to test audio
    "train_fracs": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],   # Table 9
    "trainsize_seeds": [0, 1, 2],
    "res_ablation": [64, 96, 160, 224],      # Fig. 10 (128 comes from the main run)
    "pretrained_baselines": True,            # needs Kaggle "Internet on"; falls back to random init

    # --------------------------------------------------- which experiment groups to queue
    "groups": {
        "main": True,          # Table 5, 8 (SVM kernels), 10 (noise), 11 (efficiency), Figs. t-SNE / Grad-CAM / CM
        "ablation": True,      # Table 6 (+ uniform SE, static fusion, standard ResNet-FPN)
        "resolution": True,    # Fig. 10
        "augmentation": True,  # Table 7
        "optimizer": True,     # Table 8 (lower block)
        "sota": True,          # Table 12 (our re-trained baselines)
        "trainsize": False,    # Table 9 (135 trainings; enable in a later session)
        "generalization": False,  # Table 13 (all MIMII machine/id/SNR; enable in a later session)
    },
    "ablation_folds": 5,       # reduce (e.g. 3) to save time
    "group_epochs": {"trainsize": 30, "generalization": 30},
}


def make_config(**overrides):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


def save_config(cfg, path):
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)


def load_config(path):
    with open(path) as f:
        return json.load(f)
