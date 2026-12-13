# Smart Farming Assistant: backend

FastAPI service for the four models:
1. **Crop Recommendation** (Multiclass classification with probability ranking)
2. **Plant Disease Detection** (Vision classification with a low-confidence status, photo checks and Grad-CAM)
3. **Crop Yield Prediction** (Regression with a with-country and a no-country model, t/ha and hg/ha, 10th–90th percentile interval)
4. **Fertilizer Recommendation** (Multiclass classification with probability ranking)

---

## 1. Setup & Installation

See the root `README.md` ("Setup") for creating `.venv`. In short, from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r backend\requirements-backend.txt
Copy-Item .env.example .env
```

The versions in `requirements.txt` must match the versions the artifacts were trained with
(`library_versions` in each `metadata.json`): a pickle made with scikit-learn 1.9.1 does not load under 1.5.
`requirements-lock.txt` holds the exact environment the tests passed in.

---

## 2. Running the Server

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

* Interactive OpenAPI documentation: `http://127.0.0.1:8000/docs`
* API contract with real example responses: `docs/api.md`

Models load once at startup. A model whose artifact is missing or broken is reported in `/api/v1/health`
(`status: "degraded"`) and its endpoint answers 503; the others keep working.

Impossible input values are refused according to `app/input_limits.yaml`; values outside a model's training range get a warning.

Settings come from `.env` (see `.env.example`): `ARTIFACTS_DIR`, optional per-model `*_MODEL_DIR`,
`DATABASE_URL`, `CORS_ORIGINS`, `MAX_UPLOAD_MB`.

---

## 3. Running Backend Tests

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q
```

Tests for a model whose artifact is missing are skipped with the reason shown (`-rs`).

---

## 4. PowerShell API Examples (`curl` / `Invoke-RestMethod`)

### Health Check
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/health" -Method Get | ConvertTo-Json -Depth 4
```

### Models Catalog & Limitations
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/models" -Method Get | ConvertTo-Json -Depth 4
```

### Form Validation Options
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/meta/options" -Method Get | ConvertTo-Json -Depth 4
```

### 1. Predict Crop Recommendation
```powershell
$body = @{
    N = 90.0
    P = 42.0
    K = 43.0
    temperature = 20.8
    humidity = 82.0
    ph = 6.5
    rainfall = 202.9
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:8000/api/v1/predict/crop" -Method Post -Body $body -ContentType "application/json" | ConvertTo-Json -Depth 4
```

### 2. Predict Crop Yield
```powershell
$body = @{
    crop = "Maize"
    year = 2010
    rainfall_mm = 1100.0
    pesticides_tonnes = 1200.0
    temperature_c = 22.5
    area = "India"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:8000/api/v1/predict/yield" -Method Post -Body $body -ContentType "application/json" | ConvertTo-Json -Depth 4
```

### 3. Predict Fertilizer
```powershell
$body = @{
    temperature = 26.0
    humidity = 52.0
    moisture = 38.0
    soil_type = "Sandy"
    crop_type = "Maize"
    nitrogen = 37.0
    potassium = 0.0
    phosphorous = 0.0
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:8000/api/v1/predict/fertilizer" -Method Post -Body $body -ContentType "application/json" | ConvertTo-Json -Depth 4
```

### 4. Predict Plant Disease with Grad-CAM
Windows PowerShell 5.1 has no `-Form` parameter, so use the bundled `curl.exe` (replace the path with a leaf photo):
```powershell
curl.exe -s -X POST "http://localhost:8000/api/v1/predict/disease?gradcam=true" -F "file=@C:\path\to\leaf.jpg"
```

### 5. Prediction History & Deletion
```powershell
# List history
$history = Invoke-RestMethod -Uri "http://localhost:8000/api/v1/history?limit=10" -Method Get
$history | ConvertTo-Json -Depth 4

# Delete a record
$recordId = $history.items[0].id
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/history/$recordId" -Method Delete | ConvertTo-Json -Depth 4
```
