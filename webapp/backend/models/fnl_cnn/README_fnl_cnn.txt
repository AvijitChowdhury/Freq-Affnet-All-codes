Copy the .pt files into  webapp\backend\models\fnl_cnn\  and restart the backend (python main.py).
Each file is listed in the app as its own model.

fnl_cnn_bojnord.pt: {"model": "Bojnord motor", "accuracy": 0.8, "macro_f1": 0.7639}
fnl_cnn_mimii_pump.pt: {"model": "MIMII pump -6 dB", "accuracy": 0.9929, "macro_f1": 0.9811, "f1_fault": 0.9663, "auc": 0.9998, "threshold": 0.5288}
fnl_cnn_mimii_dg_fan.pt: {"model": "MIMII-DG fan", "accuracy": 0.9667, "macro_f1": 0.8838, "f1_fault": 0.7857, "auc": 0.9684, "threshold": 0.7224}