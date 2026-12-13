# Smart Farming Assistant

A web application with four prediction tools for farming:

| Tool | You enter | You get |
|---|---|---|
| Crop recommendation | N, P, K, temperature, humidity, soil pH, rainfall | the three crops that fit best, with probabilities |
| Disease detection | a photo of one leaf | the three most likely conditions and a heat map of where the model looked; photos that do not look like a leaf are refused |
| Yield forecast | crop, year, rainfall, pesticide use, temperature, optional country | the national average yield in t/ha with a likely range |
| Fertilizer recommendation | nutrient values, soil type, crop type, temperature, humidity, moisture | the three best matching fertilizers, with probabilities |

Every prediction is saved in a local history. Inputs outside the range a model was trained on are answered with a warning;
physically impossible values are refused.

## The models

The results below are read from each model's `metadata.json` and are also shown in the app under "About this model".

| Tool | Dataset | Algorithm | Headline results |
|---|---|---|---|
| Crop recommendation | [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset), 2,200 rows, 22 crops | Gaussian Naive Bayes | test accuracy 99.7 %, macro F1 99.7 % |
| Disease detection | PlantVillage, 38 classes of leaf photos | EfficientNetB0 (transfer learning) | test accuracy 97.4 %, macro F1 97.2 %, top-3 accuracy 99.7 % |
| Yield forecast | `yield_df.csv`, FAO and World Bank figures by country, 10 crops, 1990 to 2013 | Random forest; LightGBM when no country is chosen | R² 0.88, mean absolute error 1.67 t/ha on later years (2011 to 2013) |
| Fertilizer recommendation | [Fertilizer Prediction](https://www.kaggle.com/datasets/gdabhishek/fertilizer-prediction), 99 rows, 7 fertilizers | Random forest | nested cross-validation accuracy 98.0 %, macro F1 95.5 % |

The yield model in use comes from a **quick training run** on a small sample (1,158 training rows). The app says so on the page.
These scores describe the datasets, not real fields; see [Limitations and future work](#limitations-and-future-work).

## Architecture

```
Browser (React, TypeScript, Vite)            frontend/
   |  JSON over HTTP, /api/v1
FastAPI service                              backend/
   |-- checks inputs, adds warnings, stores the history (SQLite)
   |-- loads the four models once at startup
Model code: training and inference           ml/
Trained models (not in git)                  artifacts/
```

Form limits, lists of crops and countries, model versions and metrics come from the API, which reads them from the model files.

* [Project map](docs/PROJECT_MAP.md): folders, data flow, settings
* [API reference](docs/api.md): requests and real example responses
* [Leaf photo checks](docs/DISEASE_VALIDITY.md): how unusable photos are recognised
* [Model weaknesses and improvement plan](docs/ML_IMPROVEMENT_PLAN.md)
* [Demo checklist](docs/DEMO_CHECKLIST.md): start commands and sample inputs

## Setup on Windows (once)

You need Python **3.11**, Node.js **22.18 or newer**, and the trained models in `artifacts/`.
Run in PowerShell from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r backend\requirements-backend.txt
Copy-Item .env.example .env

cd frontend
npm ci
cd ..
```

To use the quick yield model, set `YIELD_MODEL_DIR=artifacts/yield_prediction_quick` in `.env`.
Always use `.venv`: the models do not load with other scikit-learn versions than the one in `requirements.txt`.

## Run

Double-click `start_all.bat`, or use two PowerShell windows in the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

```powershell
cd frontend
npm run dev
```

Open http://localhost:5173. The API documentation is at http://127.0.0.1:8000/docs.
If one model cannot be loaded, the app still starts and that page says the model is unavailable.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q     # API
.\.venv\Scripts\python.exe -m pytest -q                   # model code in ml/
cd frontend
npm run lint
npm test
npm run build
```

## Limitations and future work

**Limitations**

* **Crop:** the dataset appears to be generated rather than measured on farms, so 99.7 % is not the accuracy to expect on a real field.
* **Disease:** the model learned from laboratory photos of single leaves on plain backgrounds. In a small test it named the right class for
  16 of 79 field photos. The photo check is not perfect either: some pictures without a leaf still get an answer.
* **Yield:** the data are yearly averages of whole countries up to 2013, not fields. The quick model is in use, and in our test repeating the
  last known yield of a country was more accurate than the model. The likely range is narrower than it should be.
* **Fertilizer:** 99 rows are very few, the source gives no units for N, P and K, and in our test only these three values changed the first
  recommendation. It is a demonstration, not agronomic advice.
* No model has been tested with real sensors or on a real farm.

**Future work**

* Forecast the change from the last known yield and recalibrate the likely range.
* Let the user name the crop in disease detection, and train with field photos.
* Replace the fertilizer model with published, crop-specific dose formulas.
* Train the crop model with realistic sensor noise.

The evidence and a ranked plan are in [docs/ML_IMPROVEMENT_PLAN.md](docs/ML_IMPROVEMENT_PLAN.md).

## Training

Training is not needed to run the app. Each model has its own guide in `ml/<model>/README.md`. Datasets go in `data/` (not in git).
The disease model is trained in Google Colab with the notebook in `ml/disease_detection/notebooks/`.
