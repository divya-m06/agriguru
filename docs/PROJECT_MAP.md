# Project map

Smart Farming Assistant: a React + Vite frontend, a FastAPI backend with SQLite history, and four models
(scikit-learn and TensorFlow/Keras). Trained artifacts live in `artifacts/` and are **not** in git.

## Tree (tracked files, simplified)

```
.
├── README.md                  setup and run steps (Windows PowerShell)
├── requirements.txt           ML pins; must match the artifacts' library_versions
├── requirements-lock.txt      exact environment the tests passed in (pip freeze of .venv)
├── .env.example               backend settings (copy to .env, git-ignored)
├── start_all.bat / start_backend.bat / start_frontend.bat   double-click launchers
├── pytest.ini                 root test config (ml/*/tests)
├── docs/
│   ├── api.md                 API contract with real captured responses
│   ├── DEMO_CHECKLIST.md      start commands and sample inputs for a demo
│   ├── DISEASE_VALIDITY.md    how unusable leaf photos are recognised
│   ├── ML_IMPROVEMENT_PLAN.md weaknesses of the models and what to improve
│   └── PROJECT_MAP.md         this file
├── ml/
│   ├── common/                logger, metrics, plots, seed, crop_names.json (display names)
│   ├── crop_recommendation/   train.py, config.yaml, src/, inference.py, tests/
│   ├── fertilizer_recommendation/  same layout
│   ├── yield_prediction/      same layout; trains Variant B (with country) and Variant A (no country)
│   └── disease_detection/     train.py (Colab notebook in notebooks/), src/inference.py, src/gradcam.py
├── backend/
│   ├── app/
│   │   ├── main.py            app factory, lifespan (load + warm models), CORS, error handlers, request log
│   │   ├── config.py          Settings from .env; artifact paths
│   │   ├── input_limits.yaml  physically impossible values, with the reason for each limit
│   │   ├── registry.py        loads every model once, keeps going if one fails; disease lock
│   │   ├── db.py, models.py   SQLAlchemy engine/session; PredictionHistory table
│   │   ├── errors.py          {"error": {code, message, details}} for every failure
│   │   ├── routers/           one thin router per endpoint group
│   │   ├── schemas/           Pydantic request/response models (strict, finite numbers, no extra fields)
│   │   └── services/          ranges.py (limits and training-range warnings), notes.py (limitations), one service per model, meta, history helper
│   ├── tests/                 pytest: API, validation, uploads, history, dataset smoke tests
│   └── requirements-backend.txt
├── frontend/
│   ├── vite.config.ts         dev proxy /api -> http://127.0.0.1:8000
│   └── src/
│       ├── api/client.ts, types.ts    fetch wrapper and types matching docs/api.md
│       ├── lib/numeric.ts             exact numeric parsing/validation (+ numeric.test.ts)
│       ├── lib/useNumericForm.ts      raw-string form state, blur/submit validation
│       ├── lib/tools.ts, fields.ts     names, icons, labels and units used everywhere
│       ├── lib/format.ts, history.ts, disease.ts   numbers, metrics, history rows and disease names as text
│       ├── components/                NumericField, InputsUsed, ModelStatus, Layout, Combobox, ...
│       └── pages/                     Overview, Crop, Disease, Yield, Fertilizer, History
└── scripts/                   yield training/speed profiling helpers (not used at runtime)
```

Not tracked: `data/` (datasets), `artifacts/` (trained models), `reports/`, `catboost_info/`, `.venv/`,
`frontend/node_modules/`, `frontend/dist/`, `.env`, `backend/data/` (SQLite history).

## Models and artifacts

| Model | Artifact folder | Files the backend loads | Algorithm (local run) |
|---|---|---|---|
| Crop recommendation | `artifacts/crop_recommendation` | `crop_model.joblib`, `label_encoder.joblib`, `feature_order.json`, `input_ranges.json`, `classes.json`, `metadata.json` | GaussianNB, full run |
| Fertilizer recommendation | `artifacts/fertilizer_recommendation` | `fertilizer_model.joblib`, `numeric_ranges.json`, `allowed_categories.json`, `classes.json`, `feature_order.json`, `metadata.json` | RandomForest, full run |
| Yield prediction | `artifacts/yield_prediction` (+ `variant_a/`) | `yield_model.joblib`, `quantile_low_model.joblib`, `quantile_high_model.joblib`, `input_ranges.json`, `valid_categories.json`, `feature_order.json`, `metadata.json` | RandomForest, **quick** run (see below) |
| Disease detection | `artifacts/disease_detection` | `disease_model.keras`, `class_names.json`, `metadata.json` (temperature, uncertainty threshold) | Keras CNN, trained in Colab |

State on the development machine (checked: all files non-empty, every `metadata.json` valid JSON):

* `artifacts/yield_prediction/` is **empty**: the full training run of 2026-11-12 never finished. It stalled because the
  country encoder treated integer yields as classes (thousands of columns); this is fixed, and a full run should now take
  minutes. Until then the quick run in `artifacts/yield_prediction_quick` is used through
  `YIELD_MODEL_DIR=artifacts/yield_prediction_quick` in `.env`. Its 80 % interval covers about 61–67 % of actual values
  on the data (below nominal; a quick-run limitation).
  **To switch to the full model**, change that one line in `.env` to `YIELD_MODEL_DIR=artifacts/yield_prediction`
  and restart the backend.
* `artifacts/disease_detection/` holds the trained EfficientNetB0 (38 classes, test accuracy 97.4 %). Its metadata has no
  version string, so the API reports the training commit (`git-79a794b`; the app shows `build 79a794b`).
* `artifacts/fertilizer_recommendation_quick` exists but is not used (the full run is).

## Data flow

```
Page (frontend/src/pages/CropPage.tsx)
  └─ text fields → lib/numeric.ts parse/validate (ranges from GET /meta/options)
     └─ api/client.ts  POST /api/v1/predict/crop  (Vite proxy → :8000)
        └─ routers/crop.py → services/crop_service.py
           ├─ services/ranges.py check_ranges (422 for impossible values), training_range_warnings
           ├─ registry.crop_predictor (ml/crop_recommendation/inference.py, its own range check off)
           │    └─ artifacts/crop_recommendation/*.joblib
           └─ services/common.py record_prediction → SQLite prediction_history
```

The other models follow the same path:

| Page | Endpoint | Router → service | Inference | Notes |
|---|---|---|---|---|
| YieldPage | `POST /predict/yield` | `yield_.py` → `yield_service.py` | `ml/yield_prediction/inference.py` | with-country model when the country is known, else `variant_a/` |
| FertilizerPage | `POST /predict/fertilizer` | `fertilizer.py` → `fertilizer_service.py` | `ml/fertilizer_recommendation/inference.py` | soil/crop matched to the artifact categories |
| DiseasePage | `POST /predict/disease` | `disease.py` → `disease_service.py` | `ml/disease_detection/src/inference.py`, `validity.py`, `gradcam.py` | Pillow validation and EXIF fix, then leaf-photo checks (`docs/DISEASE_VALIDITY.md`); one prediction at a time (lock) |
| HistoryPage, Overview | `GET /history`, `DELETE /history/{id}` | `history.py` | — | |
| all pages | `GET /health`, `/models`, `/meta/options` | `health.py`, `meta.py` → `meta_service.py` | — | ranges and categories read from the artifacts |

## Endpoints

All under `/api/v1`; see `docs/api.md` for the request/response bodies.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | app and per-model status (`ok` / `degraded`) |
| GET | `/models` | model catalog: version, run mode, metrics, limitations |
| GET | `/meta/options` | form categories, limits and training ranges |
| POST | `/predict/crop` | crop ranking (top 3) |
| POST | `/predict/yield` | yield in t/ha and hg/ha, interval, variant used |
| POST | `/predict/fertilizer` | fertilizer ranking (top 3) |
| POST | `/predict/disease?gradcam=true\|false` | multipart image → status (`ok` / `uncertain` / `rejected`), top 3, Grad-CAM PNG |
| GET | `/history?model=&limit=&offset=` | saved predictions, newest first |
| DELETE | `/history/{id}` | delete one record |

## Environment variables

Backend (`.env` in the repository root; relative paths are resolved from the root):

| Variable | Default | Meaning |
|---|---|---|
| `ARTIFACTS_DIR` | `artifacts` | folder with one sub-folder per model |
| `CROP_MODEL_DIR`, `FERTILIZER_MODEL_DIR`, `YIELD_MODEL_DIR`, `DISEASE_MODEL_DIR` | empty | per-model override of `ARTIFACTS_DIR/<model>` |
| `DATABASE_URL` | `sqlite:///backend/data/app.db` | history database |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | comma-separated or JSON list |
| `MAX_UPLOAD_MB` | `8` | leaf-photo size limit |
| `DISEASE_VALIDITY__<NAME>` | see `docs/api.md` | one threshold of the leaf-photo checks |
| `LEAF_GATE`, `LEAF_GATE_DIR` | `off`, `artifacts/clip_leaf_gate` | optional CLIP check (`docs/DISEASE_VALIDITY.md`) |

Frontend: `VITE_API_URL` (optional; default `/api/v1` through the Vite proxy).

## Library versions: artifacts vs environments

The pickled scikit-learn models only load with the version they were saved with.

| Library | Artifact `library_versions` (crop, yield) | Global Python on this machine | `.venv` (used) |
|---|---|---|---|
| Python | 3.11.9 | 3.11.9 | 3.11.9 |
| scikit-learn | 1.9.1 | **1.5.2** (fertilizer fails: `'ColumnTransformer' object has no attribute 'force_int_remainder_cols'`) | 1.9.1 |
| pandas | 3.0.5 | **2.2.3** | 3.0.5 |
| joblib | 1.6.0 | **1.4.2** | 1.6.0 |
| numpy | 2.4.6 | 2.4.6 | 2.4.6 |
| xgboost / lightgbm | 3.2.0 / 4.7.0 | 3.2.0 / 4.7.0 | 3.2.0 / 4.7.0 |
| catboost / optuna (yield) | 1.2.10 / 5.0.0 | 1.2.10 / not checked | 1.2.10 / 5.0.0 |
| tensorflow (disease) | 2.21.0, saved with Keras 3.13.2 on Python 3.13 | **missing** | 2.21.0 (Keras 3.16.0); loads correctly |
| fastapi / sqlalchemy | — | 0.115.0 / **missing** | 0.167.0 / 2.1.10 |

* The fertilizer export had no `artifact_version` and stored its library versions under `libraries`;
  `scripts/patch_fertilizer_metadata.py` added the missing keys. New exports write both.
* The artifacts were trained on Windows 10 (build 19045); this machine runs Windows 11. No effect was observed.
* Use `.venv` (`requirements.txt` pins exactly these versions); the global Python cannot load the models.

## How to run

See `README.md`. In short (PowerShell, repository root):

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
cd frontend; npm run dev
```
