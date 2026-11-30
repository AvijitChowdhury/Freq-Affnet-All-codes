# Model folders

The backend loads every model whose files are present and lists it in the app's model selector.

| Folder | Files | Where they come from |
|---|---|---|
| `freqaffnet/` | `<dataset>/model.pt`, `<dataset>/pca_svm.joblib`, `<dataset>/info.json` | Run `notebooks/freqaffnet_webapp_models_kaggle.ipynb` on Kaggle (attach Bojnord and/or MIMII pump -6 dB, GPU T4 x 2, Run All) and unzip `freqaffnet_webapp_models.zip` into this `models/` folder. Every sub-folder is loaded as its own model (Bojnord motor, MIMII pump id_00 ... id_06). A single `model.pt` + `pca_svm.joblib` placed directly in `freqaffnet/` also works. The files are about 60 MB each and are not committed to git. |
| `fnl_cnn/` | `fnl_cnn_bojnord.pt`, `fnl_cnn_mimii_pump.pt`, `fnl_cnn_mimii_dg_fan.pt` (any `fnl_cnn*.pt`) | Run `notebooks/fnl_cnn_3models_kaggle.ipynb` on Kaggle (attach the datasets, GPU T4, Run All) and download `fnl_cnn_all_models.zip`. Every `.pt` file in this folder is loaded as its own model. Alternatively export one model with `python tools/export_fnl_cnn.py --weights ... --train-dir ...`. |
| `legacy_cnn/` | `best_bojnord_model.pth` | Included. A 4-block CNN with 7 Bojnord classes (81.8 % test accuracy) from the original MotorDiag backend; used as a working baseline until the other two are exported. |

Set the environment variable `MOTORDIAG_MODELS` to use another folder.
Check what is loaded at http://localhost:8000/models.

## Sharing / GitHub (the five Freq-AFFNet models are about 290 MB)

* Nothing needs to be uploaded anywhere to use the app: unzip `freqaffnet_webapp_models.zip` so that the
  folders end up as `models\freqaffnet\bojnord\model.pt`, `models\freqaffnet\mimii_pump_id_00\...` (no extra folder level).
* To publish them, halve the size first (about 145 MB for all five, predictions change by < 0.001):

      python tools\shrink_freqaffnet.py webapp\backend\models\freqaffnet --out shrunk

  then attach the folder (zipped) to a **GitHub Release** (up to 2 GB per file) or a Kaggle/Hugging Face dataset.
  Plain git refuses files over 100 MB and the repository would grow by that much with every re-upload, so the
  weights are not committed (see `.gitignore`).
