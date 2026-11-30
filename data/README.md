# Datasets

The audio is **not included**. Download the datasets from their official sources (on Kaggle, add them as inputs).

| Dataset | Use | Layout the code expects |
|---|---|---|
| Bojnord induction-motor sound dataset (Shirdel et al.) | six-class fault classification | one sub-folder per class; only `.wav` files are used (the `.mp3` files are copies) |
| MIMII (Purohit et al., DCASE 2019) | M0/M2/M4/M6 (pump, −6 dB, IDs 00/02/04/06) and Table 13 | the official layout, e.g. `-6_dB_pump/pump/id_00/{normal,abnormal}/*.wav` |

Bojnord class folders are matched by keywords (bearing, fan, blocked rotor, broken bar, short circuit, normal),
so names such as `Bearing fault` or `blocked_cooling_fan` work.

```text
data/
├── bojnord/
│   ├── Bearing fault/*.wav
│   ├── Blocked cooling fan/*.wav
│   ├── Blocked rotor/*.wav
│   ├── Broken rotor bar/*.wav
│   ├── Short circuit/*.wav
│   └── Normal/*.wav
└── mimii/
    ├── -6_dB_pump/pump/id_00/normal/*.wav
    ├── -6_dB_pump/pump/id_00/abnormal/*.wav
    └── ...   (0_dB_*, 6_dB_*, fan, slider, valve for Table 13)
```

MIMII files are 8-channel; they are averaged to mono and resampled to 22,050 Hz.
