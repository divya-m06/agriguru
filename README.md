# Smart Farming Assistant

A web app with four farming models:

| Page | Model | Input → output |
|---|---|---|
| Crop | crop recommendation | soil N, P, K, pH, temperature, humidity, rainfall → top 3 crops |
| Disease | leaf disease detection | leaf photo → top 3 diseases, Grad-CAM heat map; photos that do not look like a leaf are refused |
| Yield | crop yield forecast | crop, year, rainfall, pesticides, temperature, optional country → yield in t/ha and hg/ha with a 10–90 % range |
| Fertilizer | fertilizer recommendation | temperature, humidity, moisture, soil and crop type, N, K, P → top 3 fertilizers |

The frontend is React + Vite (`frontend/`), the API is FastAPI (`backend/`) with SQLite prediction history, and the
models are trained by the code in `ml/`. Trained models live in `artifacts/` and are **not** stored in git.

* How the parts fit together: [`docs/PROJECT_MAP.md`](docs/PROJECT_MAP.md)
* API contract with real example responses: [`docs/api.md`](docs/api.md)

## Requirements

* Windows 10/11 with PowerShell
* Python **3.11** (`py -3.11 --version`)
* Node.js **22.18 or newer** (`node --version`)
* The trained artifacts in `artifacts/` (one folder per model; see `docs/PROJECT_MAP.md`)

## Setup (once)

Run in PowerShell from the repository root:

```powershell
# 1. Python environment with the exact versions the models were trained with
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r backend\requirements-backend.txt
#    (or, for the exact tested environment:  .\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt)

# 2. Settings
Copy-Item .env.example .env
#    Edit .env if your models are elsewhere, e.g. YIELD_MODEL_DIR=artifacts/yield_prediction_quick

# 3. Frontend packages
cd frontend
npm ci
cd ..
```

Use `.venv`, not the global Python: the models are scikit-learn 1.9.1 pickles and do not load with older versions.

## Start the app

Two PowerShell windows, both in the repository root.

Backend (API on http://127.0.0.1:8000, docs at http://127.0.0.1:8000/docs):

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Frontend (open http://localhost:5173):

```powershell
cd frontend
npm run dev
```

Alternatively, double-click `start_all.bat`, which opens both in separate windows.

Models load once at startup (a few seconds; longer with the disease model). If a model's files are missing,
the app still starts: that page shows "model unavailable" and `/api/v1/health` reports `degraded`.

## Tests and checks

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q -rs   # API tests (skips tests of missing models, with the reason)
.\.venv\Scripts\python.exe -m pytest -q                      # ml/*/tests (inference unit tests)
cd frontend
npm run lint
npm test         # input-parsing unit tests
npm run build
```

## Entering values

Every model input is typed exactly; there are no sliders. Each field shows its unit and allowed range,
a comma works as a decimal point, an empty field is an error (never treated as 0), and nothing is
calculated until you press the Predict button or Enter. The result lists the exact "Inputs used".
The allowed ranges come from the training data stored with each model (plus a margin), so the app never
accepts values the model has not been prepared for.

## Training (not needed to run the app)

Each model has its own README in `ml/<model>/README.md`. Datasets go in `data/` (not in git).
The disease model is trained in Google Colab (`ml/disease_detection/notebooks/`); copy its output
(`disease_model.keras`, `class_names.json`, `metadata.json`) to `artifacts/disease_detection/`.
