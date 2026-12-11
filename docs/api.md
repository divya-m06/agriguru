# Smart Farming Assistant API Specification

Base URL: `http://localhost:8000/api/v1`

All responses follow standard HTTP status codes and strict JSON formatting. All error responses share a single, unified JSON error shape.

---

## Unified Error Shape

Every error returned by the API (4xx and 5xx) strictly adheres to the following structure:

```json
{
  "error": {
    "code": "validation_error",
    "message": "Human-readable explanation of what went wrong.",
    "details": [
      "Field specific error description"
    ]
  }
}
```

### Standard Error Codes
| HTTP Status | Error Code | Description |
| :--- | :--- | :--- |
| **400** | `bad_request` / `invalid_dimensions` / `empty_file` | Malformed syntax, invalid parameters or unacceptable dimensions |
| **404** | `not_found` | Requested resource ID does not exist |
| **413** | `file_too_large` | File exceeds `MAX_UPLOAD_MB` (default 8MB) |
| **415** | `unsupported_media_type` | Uploaded file is not valid JPEG, PNG, or WEBP |
| **422** | `validation_error` | Pydantic schema validation failure or domain bounds breach |
| **503** | `model_unavailable` | Requested ML model failed to initialize or load |
| **500** | `internal_server_error` | Unexpected server failure (error logged internally, no traces in response) |

---

## Endpoints

### 1. Health Status
* **Route:** `GET /health`
* **Summary:** Application & Model Health Status
* **Response (200 OK):**
```json
{
  "status": "ok",
  "app": "ok",
  "models": {
    "crop_recommendation": {
      "loaded": true,
      "version": "1.0.0",
      "run_mode": "full",
      "error": null
    },
    "fertilizer_recommendation": {
      "loaded": true,
      "version": "1.0.0",
      "run_mode": "full",
      "error": null
    },
    "yield_prediction": {
      "loaded": true,
      "version": "1.0.0",
      "run_mode": "full",
      "error": null
    },
    "disease_detection": {
      "loaded": true,
      "version": "1.0.0",
      "run_mode": "full",
      "error": null
    }
  }
}
```

---

### 2. Model Catalog & Limitations
* **Route:** `GET /models`
* **Summary:** Model Metadata Catalog
* **Description:** Plain-language limitations, test metrics, and metadata read directly from artifact JSON files.
* **Response (200 OK):**
```json
{
  "models": [
    {
      "key": "crop_recommendation",
      "name": "Crop Recommendation (GaussianNB)",
      "version": "1.0.0",
      "training_date": "2026-11-09T14:51:50.491029+00:00",
      "headline_metrics": {
        "accuracy": 0.996969696969697,
        "macro_f1": 0.9969663262210537,
        "top_3_accuracy": 1.0
      },
      "input_schema": {
        "feature_order": ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
      },
      "limitations": "Model trained with GaussianNB on benchmark agricultural data."
    },
    {
      "key": "fertilizer_recommendation",
      "name": "Fertilizer Recommendation (RandomForest)",
      "version": "1.0.0",
      "training_date": "2026-11-11T16:55:31.198779+00:00",
      "headline_metrics": {
        "nested_macro_f1_mean": 0.955374149659864
      },
      "input_schema": {},
      "limitations": "Extremely small dataset (99 rows). Evaluation conducted via Repeated Stratified Nested CV."
    },
    {
      "key": "yield_prediction",
      "name": "Crop Yield Prediction (ExtraTrees Variant B)",
      "version": "1.0.0",
      "training_date": "2026-11-12T13:40:15.013036+00:00",
      "headline_metrics": {
        "r2": 0.9491167644718147,
        "rmse_hg_ha": 21671.979518956523,
        "mae_hg_ha": 11036.32366690792,
        "rmse_t_ha": 2.1671979518956523,
        "mae_t_ha": 1.103632366690792,
        "smape_pct": 14.51123306611682
      },
      "input_schema": {
        "feature_order": ["Area", "Item", "Year", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"]
      },
      "limitations": "Strict Temporal Split: Train <=2008, Val 2009-2010, Test 2011-2013"
    },
    {
      "key": "disease_detection",
      "name": "Plant Disease Detection (EfficientNetB0)",
      "version": "1.0.0",
      "training_date": "2026-11-12T17:18:18.492955+00:00",
      "headline_metrics": {
        "accuracy": 0.9744128553770086,
        "macro_f1": 0.9715312221489704,
        "weighted_f1": 0.9747346164505915,
        "top_3_accuracy": 0.9970333745364648
      },
      "input_schema": {
        "input_dimensions": [224, 224, 3]
      },
      "limitations": "EfficientNetB0 selected: Superior parameter-to-accuracy ratio and highest validation generalization score."
    }
  ]
}
```

---

### 3. Form Validation Options & Categories
* **Route:** `GET /meta/options`
* **Summary:** Frontend Form Validation Options & Categories
* **Response (200 OK):**
```json
{
  "crop_recommendation": {
    "input_ranges": {
      "N": { "min": 0.0, "max": 140.0 },
      "P": { "min": 5.0, "max": 145.0 },
      "K": { "min": 5.0, "max": 205.0 },
      "temperature": { "min": 8.82, "max": 43.68 },
      "humidity": { "min": 14.26, "max": 99.98 },
      "ph": { "min": 3.5, "max": 9.93 },
      "rainfall": { "min": 20.21, "max": 298.56 }
    },
    "classes": ["apple", "banana", "blackgram", "chickpea", "coconut", "coffee", "cotton", "grapes", "jute", "kidneybeans", "lentil", "maize", "mango", "mothbeans", "mungbean", "muskmelon", "orange", "papaya", "pigeonpeas", "pomegranate", "rice", "watermelon"]
  },
  "yield_prediction": {
    "crops": ["Cassava", "Maize", "Plantains and others", "Potatoes", "Rice, paddy", "Sorghum", "Soybeans", "Sweet potatoes", "Wheat", "Yams"],
    "areas": ["Albania", "Algeria", "Angola", "Argentina", "Armenia", "..."],
    "input_ranges": {
      "Year": { "min": 1990.0, "max": 2008.0 },
      "average_rain_fall_mm_per_year": { "min": 51.0, "max": 3240.0 },
      "pesticides_tonnes": { "min": 0.04, "max": 312637.0 },
      "avg_temp": { "min": 1.61, "max": 30.02 }
    },
    "year_range": { "min": 1990, "max": 2008, "training_max": 2013 }
  },
  "fertilizer_recommendation": {
    "soil_types": ["Black", "Clayey", "Loamy", "Red", "Sandy"],
    "crop_types": ["Barley", "Cotton", "Ground Nuts", "Maize", "Millets", "Oil seeds", "Paddy", "Pulses", "Sugarcane", "Tobacco", "Wheat"],
    "numeric_ranges": {
      "temperature": { "min": 25.0, "max": 38.0 },
      "humidity": { "min": 50.0, "max": 72.0 },
      "moisture": { "min": 25.0, "max": 65.0 },
      "nitrogen": { "min": 4.0, "max": 42.0 },
      "potassium": { "min": 0.0, "max": 19.0 },
      "phosphorous": { "min": 0.0, "max": 42.0 }
    }
  },
  "crop_names": {
    "apple": "Apple",
    "banana": "Banana",
    "blackgram": "Blackgram",
    "rice": "Rice",
    "wheat": "Wheat",
    "..." : "..."
  }
}
```

---

### 4. Crop Recommendation
* **Route:** `POST /predict/crop`
* **Request (application/json):**
```json
{
  "N": 90.0,
  "P": 42.0,
  "K": 43.0,
  "temperature": 20.8,
  "humidity": 82.0,
  "ph": 6.5,
  "rainfall": 202.9
}
```
* **Response (200 OK):**
```json
{
  "top_crop": "rice",
  "top_probability": 0.9966,
  "recommendations": [
    {
      "crop": "rice",
      "probability": 0.9966,
      "percentage": "99.7%"
    },
    {
      "crop": "jute",
      "probability": 0.0034,
      "percentage": "0.3%"
    },
    {
      "crop": "coffee",
      "probability": 0.0,
      "percentage": "0.0%"
    }
  ]
}
```
* **Error Response (422 Unprocessable Content):**
```json
{
  "error": {
    "code": "validation_error",
    "message": "Validation error: ph: Input should be greater than or equal to 1",
    "details": ["ph: Input should be greater than or equal to 1"]
  }
}
```

---

### 5. Crop Yield Prediction
* **Route:** `POST /predict/yield`
* **Request (application/json):**
```json
{
  "crop": "Maize",
  "year": 2010,
  "rainfall_mm": 1100.0,
  "pesticides_tonnes": 1200.0,
  "temperature_c": 22.5,
  "area": "India"
}
```
* **Response (200 OK):**
```json
{
  "crop": "Maize",
  "year": 2010,
  "yield_hg_ha": 35240.25,
  "yield_t_ha": 3.524,
  "prediction_interval_80_hg_ha": [29810.0, 41250.0],
  "prediction_interval_80_t_ha": [2.981, 4.125],
  "variant_used": "with_country (Variant B)",
  "warnings": [],
  "note": "Trained on national yearly FAO statistical datasets, representing national macro averages rather than micro field-level soil precision."
}
```
* **Response when Area is omitted or unrecognized (200 OK):**
```json
{
  "crop": "Maize",
  "year": 2025,
  "yield_hg_ha": 28410.0,
  "yield_t_ha": 2.841,
  "prediction_interval_80_hg_ha": [24100.0, 33500.0],
  "prediction_interval_80_t_ha": [2.41, 3.35],
  "variant_used": "no_country (Variant A)",
  "warnings": [
    "Year 2025 is outside the training period (1990-2013). Tree-based regressors cannot extrapolate temporal trends; predictions may saturate.",
    "Country 'Atlantis' is not recognized in training records. Defaulting to Variant A model trained without country features."
  ],
  "note": "Trained on national yearly FAO statistical datasets, representing national macro averages rather than micro field-level soil precision."
}
```

---

### 6. Fertilizer Recommendation
* **Route:** `POST /predict/fertilizer`
* **Request (application/json):**
```json
{
  "temperature": 26.0,
  "humidity": 52.0,
  "moisture": 38.0,
  "soil_type": "Sandy",
  "crop_type": "Maize",
  "nitrogen": 37.0,
  "potassium": 0.0,
  "phosphorous": 0.0
}
```
* **Response (200 OK):**
```json
{
  "top_fertilizer": "Urea",
  "top_confidence": 0.885,
  "recommendations": [
    {
      "fertilizer": "Urea",
      "probability": 0.885,
      "confidence_pct": "88.5%"
    },
    {
      "fertilizer": "DAP",
      "probability": 0.075,
      "confidence_pct": "7.5%"
    },
    {
      "fertilizer": "28-28",
      "probability": 0.04,
      "confidence_pct": "4.0%"
    }
  ],
  "inputs": {
    "temperature": 26.0,
    "humidity": 52.0,
    "moisture": 38.0,
    "soil_type": "Sandy",
    "crop_type": "Maize",
    "nitrogen": 37.0,
    "potassium": 0.0,
    "phosphorous": 0.0
  },
  "note": "Trained on a compact experimental dataset (99 rows). Treat as advisory and verify with local agronomists."
}
```

---

### 7. Plant Disease Detection & Grad-CAM
* **Route:** `POST /predict/disease?gradcam=true`
* **Content-Type:** `multipart/form-data`
* **Parameters:**
  * `file`: Uploaded leaf image (JPEG, PNG, WEBP, max 8MB)
  * `gradcam`: boolean query parameter (default: `true`)
* **Response (200 OK):**
```json
{
  "predicted_crop": "Tomato",
  "predicted_disease": "Early blight",
  "predicted_class": "Tomato___Early_blight",
  "confidence": 0.9421,
  "uncertain": false,
  "top_predictions": [
    {
      "class_index": 28,
      "class_label": "Tomato___Early_blight",
      "crop_name": "Tomato",
      "disease_name": "Early blight",
      "confidence": 0.9421,
      "percentage": "94.2%"
    },
    {
      "class_index": 33,
      "class_label": "Tomato___Target_Spot",
      "crop_name": "Tomato",
      "disease_name": "Target Spot",
      "confidence": 0.0412,
      "percentage": "4.1%"
    },
    {
      "class_index": 30,
      "class_label": "Tomato___Late_blight",
      "crop_name": "Tomato",
      "disease_name": "Late blight",
      "confidence": 0.0125,
      "percentage": "1.3%"
    }
  ],
  "gradcam_base64": "iVBORw0KGgoAAAANSUhEUgAAAOAAAADgCAYAAAA...",
  "note": "Trained on laboratory single-leaf images against uniform backgrounds. Accuracy on real field photos with complex shadows or multiple leaves may differ."
}
```
* **Error: Unsupported Media Type (415):**
```json
{
  "error": {
    "code": "unsupported_media_type",
    "message": "Invalid image file: cannot identify image file. Supported formats: JPEG, PNG, WEBP.",
    "details": []
  }
}
```
* **Error: File Too Large (413):**
```json
{
  "error": {
    "code": "file_too_large",
    "message": "Uploaded file exceeds maximum allowed size of 8 MB.",
    "details": []
  }
}
```

---

### 8. Prediction History
* **Route:** `GET /history?model=crop_recommendation&limit=20&offset=0`
* **Response (200 OK):**
```json
{
  "items": [
    {
      "id": 1,
      "created_at": "2026-11-13T10:14:02.123456+00:00",
      "model": "crop_recommendation",
      "input": {
        "N": 90.0,
        "P": 42.0,
        "K": 43.0,
        "temperature": 20.8,
        "humidity": 82.0,
        "ph": 6.5,
        "rainfall": 202.9
      },
      "output": {
        "top_crop": "rice",
        "top_probability": 0.9966,
        "recommendations": [
          { "crop": "rice", "probability": 0.9966, "percentage": "99.7%" }
        ]
      },
      "model_version": "1.0.0"
    }
  ],
  "total": 1,
  "limit": 20,
  "offset": 0
}
```

* **Route:** `DELETE /history/{id}`
* **Response (200 OK):**
```json
{
  "success": true,
  "id": 1,
  "message": "Prediction record #1 deleted successfully."
}
```
* **Error: Not Found (404):**
```json
{
  "error": {
    "code": "not_found",
    "message": "Prediction record with ID 999999 does not exist.",
    "details": []
  }
}
```
