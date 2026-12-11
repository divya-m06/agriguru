# Smart Farming Assistant — FastAPI Backend

Production REST API serving four agricultural Machine Learning models:
1. **Crop Recommendation** (Multiclass classification with probability ranking)
2. **Plant Disease Detection** (Vision classification with calibrated uncertainty and Grad-CAM attention maps)
3. **Crop Yield Prediction** (Regression with dual-variant fallback and 80% prediction intervals)
4. **Fertilizer Recommendation** (Multiclass classification for soil nutrient balancing)

---

## 1. Setup & Installation

From the repository root:

```powershell
# Activate Python 3.11 virtual environment
.\.venv\Scripts\Activate.ps1

# Install backend dependencies
python -m pip install -r backend/requirements-backend.txt
```

---

## 2. Running the Server

Start Uvicorn from the `backend/` directory:

```powershell
cd backend
python -m uvicorn app.main:app --reload --port 8000
```

The server binds to `http://localhost:8000`.
* Interactive OpenAPI Documentation: `http://localhost:8000/docs`
* Alternative ReDoc: `http://localhost:8000/redoc`

---

## 3. Running Backend Tests

From the repository root:

```powershell
python -m pytest backend/tests/ -v
```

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
```powershell
$filePath = "artifacts/disease_detection/sample_images/sample_00_leaf.jpg"
$form = @{
    file = Get-Item -Path $filePath
}
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/predict/disease?gradcam=true" -Method Post -Form $form | ConvertTo-Json -Depth 4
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
