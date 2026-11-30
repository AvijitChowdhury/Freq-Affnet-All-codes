# MotorDiag – real-time acoustic fault diagnosis (Freq-AFFNet · FNL-CNN)

```text
webapp/
├── backend/            FastAPI server, runs the models (Python)
│   ├── main.py
│   ├── requirements.txt
│   └── models/
│       ├── freqaffnet/   model.pt + pca_svm.joblib   (export from the Freq-AFFNet notebook)
│       ├── fnl_cnn/      fnl_cnn.pt                  (export with tools/export_fnl_cnn.py)
│       └── legacy_cnn/   best_bojnord_model.pth      (included, works out of the box)
└── frontend/           React app (create-react-app)
```

The browser records the microphone (or plays a recording as a live stream), keeps the last
*N* seconds in a ring buffer (1 s for Freq-AFFNet, 10 s for FNL-CNN, 5 s for the legacy CNN) and
sends that window to the backend every 1–5 s. The backend returns class probabilities, and the app shows
the decision, the probability history, a live waveform and a live spectrogram, and raises alerts.
Uploaded files are classified window by window and averaged.

---

## Run on Windows (terminal)

### 0. Install once

1. **Python 3.10, 3.11 or 3.12** from https://www.python.org/downloads/ – tick **“Add python.exe to PATH”** in the installer.
2. **Node.js LTS** from https://nodejs.org/ (includes `npm`).
3. Open **Windows Terminal / PowerShell** and check:

```powershell
python --version
node --version
npm --version
```

### 1. Get the code

```powershell
git clone https://github.com/<your-account>/Freq-AFFNet.git
cd Freq-AFFNet
```
(or unzip the repository and `cd` into the folder)

### 2. Put the models in place

* **Legacy CNN** – already in `webapp\backend\models\legacy_cnn\`.
* **Freq-AFFNet** – upload `notebooks/freqaffnet_webapp_models_kaggle.ipynb` to Kaggle, attach the Bojnord and
  MIMII pump −6 dB datasets, choose *GPU T4 × 2* and press *Run All* (nothing to edit). Download
  `freqaffnet_webapp_models.zip` from the last cell and unzip it into `webapp\backend\models\`
  (it creates `models\freqaffnet\bojnord\`, `models\freqaffnet\mimii_pump_id_00\`, …). Check that the path is
  `webapp\backend\models\freqaffnet\bojnord\model.pt`, not `...\freqaffnet_webapp_models\freqaffnet\...`.
* **FNL-CNN** – upload `notebooks/fnl_cnn_3models_kaggle.ipynb` to Kaggle, attach the Bojnord, MIMII pump and
  MIMII-DG fan datasets, choose *GPU T4* and press *Run All* (nothing to edit). Download `fnl_cnn_all_models.zip`
  from the last cell and unzip the three `.pt` files into `webapp\backend\models\fnl_cnn\`.
  Each file appears in the app as its own model (FNL-CNN · Bojnord motor / MIMII pump -6 dB / MIMII-DG fan).

Models whose files are missing are simply not offered in the app.

### 3. Start the backend (terminal 1)

```powershell
cd webapp\backend
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

Wait for `Uvicorn running on http://127.0.0.1:8000`. Check http://localhost:8000/models in the browser:
it lists the loaded models.

> If PowerShell refuses `activate` (“running scripts is disabled”), run once
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use **cmd.exe** where the command is
> `.venv\Scripts\activate.bat`.
>
> For a GPU build of PyTorch, install it first from https://pytorch.org/get-started/locally/ and then
> `pip install -r requirements.txt`.

### 4. Start the frontend (terminal 2)

```powershell
cd webapp\frontend
npm install
npm start
```

The browser opens http://localhost:3000.

### 5. Use it

* **Real-Time Monitor** → choose the model (Freq-AFFNet, FNL-CNN or legacy CNN) and the source
  (*Microphone* or *Recording played as a live stream*) → **Start monitoring**. Allow microphone access
  when the browser asks. Place the microphone close to the motor.
* **Audio Upload** → drop a WAV/MP3/FLAC file to classify it, with signal statistics and the Mel spectrogram.
* **History & Logs** → every prediction of the session, downloadable as CSV.
* **Settings** → backend address, model, alert confidence and number of consecutive detections.

Next time only steps 3 and 4 are needed, without the install lines:

```powershell
# terminal 1
cd webapp\backend ; .venv\Scripts\activate ; python main.py
# terminal 2
cd webapp\frontend ; npm start
```

---

## Notes

* The microphone works on `http://localhost`. To open the app from another computer you need HTTPS,
  because browsers block the microphone on plain-HTTP remote addresses.
* Another port: `set PORT=8001` (cmd) or `$env:PORT=8001` (PowerShell) before `python main.py`, and set
  the same address in **Settings → API address** (or `REACT_APP_API_URL` in `webapp\frontend\.env`).
* Freq-AFFNet extracts features for each 1-s segment; on a laptop CPU this takes about 0.1–1.5 s per request,
  so a prediction interval of 2 s is a safe default. FNL-CNN and the legacy CNN take tens of milliseconds.
* Production build: `npm run build` creates `webapp\frontend\build\` (static files).
* API: `GET /health`, `GET /models`, `GET /labels`, `POST /predict?model=<id>` (form field `file`).
* This is a research demonstration; it has not been validated in an industrial plant.
