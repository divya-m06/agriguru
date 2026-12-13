# Smart Farming Assistant — API contract

Base URL: `http://127.0.0.1:8000/api/v1`. The Vite dev server proxies `/api` there, so the frontend calls `/api/v1/...`.
Interactive docs: `http://127.0.0.1:8000/docs`.

Every example below is a **real response captured from the backend** on the development machine
(artifacts in `artifacts/`, yield model = the quick run in `artifacts/yield_prediction_quick`).
The disease examples come from the trained EfficientNetB0 model: a PlantVillage photo of a strawberry leaf and a photo of an aeroplane.

## Conventions

* Numbers must be finite JSON numbers: strings (`"6.5"`), booleans, `null`, `NaN` and `Infinity` are rejected (422).
* Unknown or misspelled fields (e.g. `"Humidity "`) are rejected (422).
* Only physically impossible values are refused (422), for example a humidity over 100 %. The limits and the reason for each are in
  one file, `backend/app/input_limits.yaml`. `GET /meta/options` returns them as `min` and `max` in `allowed_ranges`.
* A possible value outside the range the model was trained on is accepted, and the response has one sentence about it in `warnings`
  (an empty list otherwise). The training ranges come from the model files and are returned as `training_min` and `training_max`.
* Every prediction response echoes `inputs`: the exact values the model received.
* One history row is written per successful prediction. Images and Grad-CAM overlays are never stored.

## Units

| Field | Unit |
|---|---|
| crop `N`, `P`, `K`; fertilizer `nitrogen`, `potassium`, `phosphorous` | dataset values (the source datasets give no physical unit) |
| `temperature`, `temperature_c` | °C |
| `humidity`, `moisture` | % |
| crop `rainfall` | mm |
| yield `rainfall_mm` | mm per year (country long-term average) |
| yield `pesticides_tonnes` | tonnes (national total) |
| `yield_t_ha` / `yield_hg_ha` | tonnes / hectograms per hectare; **1 t/ha = 10,000 hg/ha** |

## Error shape

Every 4xx/5xx response, unknown routes included, has this shape and never contains a stack trace:

```json
{"error": {"code": "validation_error", "message": "Human-readable message", "details": ["..."]}}
```

| Status | `code` | When |
|---|---|---|
| 400 | `empty_file`, `invalid_dimensions` | empty upload; image side over 8192 px |
| 404 | `not_found` | unknown history id or route |
| 405 | `method_not_allowed` | wrong HTTP method |
| 413 | `file_too_large` | upload larger than `MAX_UPLOAD_MB` (default 8) |
| 415 | `unsupported_media_type` | content is not a JPEG, PNG or WEBP image (checked with Pillow, not by file name) |
| 422 | `validation_error` | schema error, impossible value, unknown category |
| 500 | `internal_server_error`, `inference_error` | unexpected failure (details only in the server log) |
| 503 | `model_unavailable` | the model's artifact failed to load |

---

## GET /health

`status` is `ok` when all four models are loaded and `degraded` otherwise. The app keeps serving the loaded models.

```json
{
  "status": "ok",
  "app": "ok",
  "models": {
    "crop_recommendation": {
      "loaded": true,
      "version": "1.0.0",
      "run_mode": "full",
      "error": null,
      "load_seconds": 4.23,
      "details": {}
    },
    "fertilizer_recommendation": {
      "loaded": true,
      "version": "1.0.0",
      "run_mode": "full",
      "error": null,
      "load_seconds": 0.91,
      "details": {}
    },
    "yield_prediction": {
      "loaded": true,
      "version": "1.0.0",
      "run_mode": "quick",
      "error": null,
      "load_seconds": 0.8,
      "details": {
        "no_country_variant_loaded": true
      }
    },
    "disease_detection": {
      "loaded": true,
      "version": "git-79a794b",
      "run_mode": "full",
      "error": null,
      "load_seconds": 35.67,
      "details": {
        "leaf_gate": "off"
      }
    }
  }
}
```

## GET /models

```json
{
  "models": [
    {
      "key": "crop_recommendation",
      "name": "Crop Recommendation (GaussianNB)",
      "version": "1.0.0",
      "run_mode": "full",
      "loaded": true,
      "training_date": "2026-11-09T14:51:50.491029+00:00",
      "headline_metrics": {
        "accuracy": 0.996969696969697,
        "macro_f1": 0.9969663262210537,
        "top_3_accuracy": 1.0,
        "log_loss": 0.012212455521585055,
        "brier_score": 0.006983352416172004
      },
      "input_schema": {
        "feature_order": [
          "N",
          "P",
          "K",
          "temperature",
          "humidity",
          "ph",
          "rainfall"
        ]
      },
      "limitations": "Trained on 1540 rows of a public dataset whose values appear to be generated rather than measured on farms. Results for real fields can be less accurate than the test scores."
    },
    "... one entry per model (4 total)"
  ]
}
```

## GET /meta/options

Form options and limits, all read from the artifacts (`areas` truncated here; there are 96 countries).

```json
{
  "crop_recommendation": {
    "allowed_ranges": {
      "N": {
        "min": 0.0,
        "max": 1000000.0,
        "training_min": 0.0,
        "training_max": 140.0,
        "unit": "",
        "label": "Nitrogen (N)",
        "integer": false
      },
      "P": {
        "min": 0.0,
        "max": 1000000.0,
        "training_min": 5.0,
        "training_max": 145.0,
        "unit": "",
        "label": "Phosphorus (P)",
        "integer": false
      },
      "K": {
        "min": 0.0,
        "max": 1000000.0,
        "training_min": 5.0,
        "training_max": 205.0,
        "unit": "",
        "label": "Potassium (K)",
        "integer": false
      },
      "temperature": {
        "min": -90.0,
        "max": 60.0,
        "training_min": 8.825674745,
        "training_max": 43.67549305,
        "unit": "°C",
        "label": "Temperature",
        "integer": false
      },
      "humidity": {
        "min": 0.0,
        "max": 100.0,
        "training_min": 14.25803981,
        "training_max": 99.98187601,
        "unit": "%",
        "label": "Relative humidity",
        "integer": false
      },
      "ph": {
        "min": 0.0,
        "max": 14.0,
        "training_min": 3.504752314,
        "training_max": 9.926212291,
        "unit": "",
        "label": "Soil pH",
        "integer": false
      },
      "rainfall": {
        "min": 0.0,
        "max": 27000.0,
        "training_min": 20.21126747,
        "training_max": 298.5601175,
        "unit": "mm",
        "label": "Rainfall",
        "integer": false
      }
    },
    "input_ranges": {
      "N": {
        "min": 0.0,
        "max": 140.0,
        "mean": 50.72987012987013,
        "std": 36.95486267362913
      },
      "P": {
        "min": 5.0,
        "max": 145.0,
        "mean": 53.323376623376625,
        "std": 32.90329776079862
      },
      "K": {
        "min": 5.0,
        "max": 205.0,
        "mean": 48.108441558441555,
        "std": 50.67509734324217
      },
      "temperature": {
        "min": 8.825674745,
        "max": 43.67549305,
        "mean": 25.635262794361036,
        "std": 5.0635322056549645
      },
      "humidity": {
        "min": 14.25803981,
        "max": 99.98187601,
        "mean": 71.46554150248701,
        "std": 22.301108084061674
      },
      "ph": {
        "min": 3.504752314,
        "max": 9.926212291,
        "mean": 6.466757575988312,
        "std": 0.7784084893950454
      },
      "rainfall": {
        "min": 20.21126747,
        "max": 298.5601175,
        "mean": 103.74260369325324,
        "std": 55.370687016981876
      }
    },
    "classes": [
      "apple",
      "banana",
      "blackgram",
      "chickpea",
      "coconut",
      "coffee",
      "cotton",
      "grapes",
      "jute",
      "kidneybeans",
      "lentil",
      "maize",
      "mango",
      "mothbeans",
      "mungbean",
      "muskmelon",
      "orange",
      "papaya",
      "pigeonpeas",
      "pomegranate",
      "rice",
      "watermelon"
    ]
  },
  "yield_prediction": {
    "crops": [
      "Cassava",
      "Maize",
      "Plantains and others",
      "Potatoes",
      "Rice, paddy",
      "Sorghum",
      "Soybeans",
      "Sweet potatoes",
      "Wheat",
      "Yams"
    ],
    "areas": [
      "Albania",
      "Algeria",
      "Angola",
      "Argentina",
      "Armenia",
      "..."
    ],
    "allowed_ranges": {
      "year": {
        "min": 1961,
        "max": 2100,
        "training_min": 1990,
        "training_max": 2013,
        "unit": "",
        "label": "Year",
        "integer": true
      },
      "rainfall_mm": {
        "min": 0.0,
        "max": 27000.0,
        "training_min": 51.0,
        "training_max": 3240.0,
        "unit": "mm/year",
        "label": "Average annual rainfall",
        "integer": false
      },
      "pesticides_tonnes": {
        "min": 0.0,
        "max": 4000000.0,
        "training_min": 0.04,
        "training_max": 312637.0,
        "unit": "tonnes",
        "label": "Pesticides used (national total)",
        "integer": false
      },
      "temperature_c": {
        "min": -60.0,
        "max": 40.0,
        "training_min": 3.12,
        "training_max": 29.8,
        "unit": "°C",
        "label": "Average temperature",
        "integer": false
      }
    },
    "input_ranges": {
      "Year": {
        "min": 1990.0,
        "max": 2008.0,
        "mean": 1998.873920552677,
        "std": 5.630635458080183
      },
      "average_rain_fall_mm_per_year": {
        "min": 51.0,
        "max": 3240.0,
        "mean": 1166.1338514680483,
        "std": 735.7740227079294
      },
      "pesticides_tonnes": {
        "min": 0.04,
        "max": 312637.0,
        "mean": 30637.415423143353,
        "std": 45286.40839347648
      },
      "avg_temp": {
        "min": 3.12,
        "max": 29.8,
        "mean": 20.339093264248703,
        "std": 6.486107615773463
      }
    },
    "year_range": {
      "min": 1961,
      "max": 2100,
      "training_min": 1990,
      "training_max": 2013
    }
  },
  "fertilizer_recommendation": {
    "soil_types": [
      "Black",
      "Clayey",
      "Loamy",
      "Red",
      "Sandy"
    ],
    "crop_types": [
      "Barley",
      "Cotton",
      "Ground Nuts",
      "Maize",
      "Millets",
      "Oil seeds",
      "Paddy",
      "Pulses",
      "Sugarcane",
      "Tobacco",
      "Wheat"
    ],
    "classes": [
      "10-26-26",
      "14-35-14",
      "17-17-17",
      "20-20",
      "28-28",
      "DAP",
      "Urea"
    ],
    "allowed_ranges": {
      "temperature": {
        "min": -90.0,
        "max": 60.0,
        "training_min": 25.0,
        "training_max": 38.0,
        "unit": "°C",
        "label": "Temperature",
        "integer": false
      },
      "humidity": {
        "min": 0.0,
        "max": 100.0,
        "training_min": 50.0,
        "training_max": 72.0,
        "unit": "%",
        "label": "Relative humidity",
        "integer": false
      },
      "moisture": {
        "min": 0.0,
        "max": 100.0,
        "training_min": 25.0,
        "training_max": 65.0,
        "unit": "%",
        "label": "Soil moisture",
        "integer": false
      },
      "nitrogen": {
        "min": 0.0,
        "max": 1000000.0,
        "training_min": 4.0,
        "training_max": 42.0,
        "unit": "",
        "label": "Nitrogen (N)",
        "integer": false
      },
      "potassium": {
        "min": 0.0,
        "max": 1000000.0,
        "training_min": 0.0,
        "training_max": 19.0,
        "unit": "",
        "label": "Potassium (K)",
        "integer": false
      },
      "phosphorous": {
        "min": 0.0,
        "max": 1000000.0,
        "training_min": 0.0,
        "training_max": 42.0,
        "unit": "",
        "label": "Phosphorus (P)",
        "integer": false
      }
    },
    "numeric_ranges": {
      "temperature": {
        "min": 25.0,
        "max": 38.0,
        "mean": 30.282828282828284,
        "std": 3.502303626857917
      },
      "humidity": {
        "min": 50.0,
        "max": 72.0,
        "mean": 59.15151515151515,
        "std": 5.840330638466013
      },
      "moisture": {
        "min": 25.0,
        "max": 65.0,
        "mean": 43.18181818181818,
        "std": 11.271567658352094
      },
      "nitrogen": {
        "min": 4.0,
        "max": 42.0,
        "mean": 18.90909090909091,
        "std": 11.599692913854781
      },
      "potassium": {
        "min": 0.0,
        "max": 19.0,
        "mean": 3.3838383838383836,
        "std": 5.814666661277922
      },
      "phosphorous": {
        "min": 0.0,
        "max": 42.0,
        "mean": 18.606060606060606,
        "std": 13.476978240172585
      }
    }
  },
  "disease_detection": {
    "max_upload_mb": 8,
    "accepted_formats": [
      "image/jpeg",
      "image/png",
      "image/webp"
    ],
    "num_classes": 38
  },
  "crop_names": {
    "Barley": "Barley",
    "Cassava": "Cassava",
    "Cotton": "Cotton",
    "Ground Nuts": "Groundnuts",
    "Maize": "Maize",
    "Millets": "Millets",
    "Oil seeds": "Oilseeds",
    "Paddy": "Rice (paddy)",
    "Plantains and others": "Plantains and others",
    "Potatoes": "Potatoes",
    "Pulses": "Pulses",
    "Rice, paddy": "Rice (paddy)",
    "Sorghum": "Sorghum",
    "Soybeans": "Soybeans",
    "Sugarcane": "Sugarcane",
    "Sweet potatoes": "Sweet potatoes",
    "Tobacco": "Tobacco",
    "Wheat": "Wheat",
    "Yams": "Yams",
    "apple": "Apple",
    "banana": "Banana",
    "blackgram": "Black gram",
    "chickpea": "Chickpea",
    "coconut": "Coconut",
    "coffee": "Coffee",
    "cotton": "Cotton",
    "grapes": "Grapes",
    "jute": "Jute",
    "kidneybeans": "Kidney beans",
    "lentil": "Lentil",
    "maize": "Maize",
    "mango": "Mango",
    "mothbeans": "Moth beans",
    "mungbean": "Mung bean",
    "muskmelon": "Muskmelon",
    "orange": "Orange",
    "papaya": "Papaya",
    "pigeonpeas": "Pigeon peas",
    "pomegranate": "Pomegranate",
    "rice": "Rice",
    "watermelon": "Watermelon"
  }
}
```

---

## POST /predict/crop

Request (first row of `Crop_recommendation.csv`, labelled *rice*):

```json
{"N": 90, "P": 42, "K": 43, "temperature": 20.87974371, "humidity": 82.00274423, "ph": 6.502985292, "rainfall": 202.9355362}
```

200:

```json
{
  "top_crop": "rice",
  "top_crop_display_name": "Rice",
  "top_probability": 0.996,
  "recommendations": [
    {
      "crop": "rice",
      "display_name": "Rice",
      "probability": 0.996,
      "percentage": "99.6%"
    },
    {
      "crop": "jute",
      "display_name": "Jute",
      "probability": 0.004,
      "percentage": "0.4%"
    },
    {
      "crop": "coffee",
      "display_name": "Coffee",
      "probability": 0.0,
      "percentage": "0.0%"
    }
  ],
  "warnings": [],
  "inputs": {
    "N": 90.0,
    "P": 42.0,
    "K": 43.0,
    "temperature": 20.87974371,
    "humidity": 82.00274423,
    "ph": 6.502985292,
    "rainfall": 202.9355362
  }
}
```

422, impossible value:

```json
{
  "error": {
    "code": "validation_error",
    "message": "Soil pH must be between 0 and 14 (you entered 15).",
    "details": [
      "Soil pH must be between 0 and 14 (you entered 15)."
    ]
  }
}
```

422, schema errors (a string instead of a number, a missing field):

```json
{
  "error": {
    "code": "validation_error",
    "message": "Validation error: N: Input should be a valid number",
    "details": [
      "N: Input should be a valid number",
      "ph: Field required"
    ]
  }
}
```

## POST /predict/yield

`area` is optional. A known country uses the **with-country model** (Variant B); an empty or unknown country uses the
**no-country model** (Variant A, `variant_a/`). `variant_used` and `variant_label` say which one answered.
`year` must be an integer. Years in the data period (1990–2013) give no warning;
other years from 1961 to 2100 are accepted with a warning, because the model cannot follow trends beyond its data.

Request (India, Maize, 2010; recorded yield 25,401 hg/ha):

```json
{"crop": "Maize", "year": 2010, "rainfall_mm": 1083, "pesticides_tonnes": 40093.69, "temperature_c": 26.51, "area": "India"}
```

200:

```json
{
  "crop": "Maize",
  "year": 2010,
  "area": "India",
  "yield_t_ha": 2.2389,
  "yield_hg_ha": 22388.93,
  "prediction_interval_80_t_ha": [
    1.945,
    3.4384
  ],
  "prediction_interval_80_hg_ha": [
    19450.14,
    34383.52
  ],
  "variant_used": "with_country",
  "variant_label": "With-country model (Variant B)",
  "warnings": [],
  "inputs": {
    "crop": "Maize",
    "year": 2010,
    "rainfall_mm": 1083.0,
    "pesticides_tonnes": 40093.69,
    "temperature_c": 26.51,
    "area": "India"
  },
  "note": "Trained on national yearly FAO statistics (country averages), not field-level measurements. Rainfall is the country's long-term average and pesticides are the country's total use."
}
```

200, unknown country and a year after the data period:

```json
{
  "crop": "Maize",
  "year": 2020,
  "area": null,
  "yield_t_ha": 2.1695,
  "yield_hg_ha": 21694.84,
  "prediction_interval_80_t_ha": [
    2.1524,
    3.1019
  ],
  "prediction_interval_80_hg_ha": [
    21523.74,
    31019.14
  ],
  "variant_used": "no_country",
  "variant_label": "No-country model (Variant A)",
  "warnings": [
    "Year 2020 is outside the data period (1990-2013). The model cannot follow trends beyond its data, so the forecast stays close to the years it knows.",
    "Country 'Atlantis' is not in the training data, so the no-country model was used. Closest known countries: Albania, Netherlands."
  ],
  "inputs": {
    "crop": "Maize",
    "year": 2020,
    "rainfall_mm": 1083.0,
    "pesticides_tonnes": 40093.69,
    "temperature_c": 26.51,
    "area": "Atlantis"
  },
  "note": "Trained on national yearly FAO statistics (country averages), not field-level measurements. Rainfall is the country's long-term average and pesticides are the country's total use."
}
```

## POST /predict/fertilizer

`soil_type` and `crop_type` must be values from `/meta/options` (matching ignores case and spaces; the canonical
spelling is echoed in `inputs`).

```json
{"temperature": 26, "humidity": 52, "moisture": 38, "soil_type": "Sandy", "crop_type": "Maize", "nitrogen": 37, "potassium": 0, "phosphorous": 0}
```

200:

```json
{
  "top_fertilizer": "Urea",
  "top_confidence": 0.535,
  "recommendations": [
    {
      "fertilizer": "Urea",
      "probability": 0.535,
      "confidence_pct": "53.5%"
    },
    {
      "fertilizer": "28-28",
      "probability": 0.1772,
      "confidence_pct": "17.7%"
    },
    {
      "fertilizer": "20-20",
      "probability": 0.1088,
      "confidence_pct": "10.9%"
    }
  ],
  "warnings": [],
  "inputs": {
    "temperature": 26.0,
    "humidity": 52.0,
    "moisture": 38.0,
    "nitrogen": 37.0,
    "potassium": 0.0,
    "phosphorous": 0.0,
    "soil_type": "Sandy",
    "crop_type": "Maize"
  },
  "note": "Trained on a small public dataset (99 rows). Treat the result as advisory and confirm with a soil test or a local agronomist."
}
```

With `"temperature": 48` the prediction is still made and `warnings` holds:

```json
[
  "Temperature 48 is outside the range the model learned from (25 to 38). The result may be unreliable."
]
```

422:

```json
{
  "error": {
    "code": "validation_error",
    "message": "Unknown soil type 'Martian'. Allowed: Black, Clayey, Loamy, Red, Sandy.",
    "details": [
      "soil type: must be one of Black, Clayey, Loamy, Red, Sandy"
    ]
  }
}
```

## POST /predict/disease?gradcam=true|false

`multipart/form-data` with one field, `file` (JPEG, PNG or WEBP; MPO phone JPEGs are accepted). The server reads at most
`MAX_UPLOAD_MB` + 1 bytes, verifies the real content with Pillow, applies the EXIF orientation and runs the model under a lock.
`status` says how to use the answer:

| `status` | Meaning | Result fields |
|---|---|---|
| `ok` | usable suggestion; `reason` and `message` are null | filled |
| `uncertain` | show it only as a guess (`uncertain` is true) | filled |
| `rejected` | the photo is unusable or does not look like a leaf | `predicted_*`, `confidence` and `gradcam_base64` are null, `top_predictions` is empty |

`reason` is a code for programs and `message` the same in plain words:

| `status` | `reason` |
|---|---|
| `rejected` | `image_too_small`, `image_too_dark`, `image_too_bright`, `image_too_uniform`, `image_too_blurry`, `image_too_noisy`, `not_leaf_like` |
| `uncertain` | `low_confidence`, `unfamiliar_image`, `few_leaf_colours` |

Rejected photos are answered with HTTP 200 and are **not saved in the history**, because nothing was predicted.

Default thresholds (override in `.env` as `DISEASE_VALIDITY__<NAME>`; reasoning and measured error rates in
[DISEASE_VALIDITY.md](DISEASE_VALIDITY.md)):

| Name | Value | Name | Value |
|---|---|---|---|
| `MIN_SIDE_PX` | 64 | `MIN_GREEN_FRACTION` | 0.10 |
| `MAX_DARK_FRACTION` | 0.95 | `REJECT_BELOW_ENERGY` | 7 |
| `MAX_BRIGHT_FRACTION` | 0.95 | `REJECT_BELOW_ENERGY_IF_NOT_GREEN` | 24 |
| `MIN_CONTRAST` | 10 | `UNCERTAIN_BELOW_ENERGY` | 14 |
| `MIN_SHARPNESS` | 4 | `MIN_MARGIN`, `MAX_ENTROPY` | 0, infinity (off) |
| `MIN_SMOOTHNESS` | 0.60 | `MIN_LEAF_PROBABILITY` (only with `LEAF_GATE=clip`) | 0.5 |

`uncertainty_threshold` (0.65) comes from the model's `metadata.json`. The checks are not perfect: grass, and animals or
people on grass, can still get a confident result. `confidence` is temperature-calibrated when `calibrated` is true.
`gradcam_base64` is a PNG (no `data:` prefix) resized to the photo's aspect ratio so it lines up with the original.

200, `ok` (base64 truncated):

```json
{
  "status": "ok",
  "reason": null,
  "message": null,
  "predicted_crop": "Strawberry",
  "predicted_disease": "Leaf scorch",
  "predicted_class": "Strawberry___Leaf_scorch",
  "confidence": 1.0,
  "uncertain": false,
  "uncertainty_threshold": 0.65,
  "calibrated": false,
  "top_predictions": [
    {
      "class_index": 26,
      "class_label": "Strawberry___Leaf_scorch",
      "crop_name": "Strawberry",
      "disease_name": "Leaf scorch",
      "confidence": 1.0,
      "percentage": "100.0%"
    },
    {
      "class_index": 20,
      "class_label": "Potato___Early_blight",
      "crop_name": "Potato",
      "disease_name": "Early blight",
      "confidence": 0.0,
      "percentage": "0.0%"
    },
    {
      "class_index": 37,
      "class_label": "Tomato___healthy",
      "crop_name": "Tomato",
      "disease_name": "healthy",
      "confidence": 0.0,
      "percentage": "0.0%"
    }
  ],
  "gradcam_base64": "iVBORw0KGgoAAAANSUhEUgAAAQAAAAEACAIAAADT...(truncated)",
  "note": "Trained on laboratory photos of single leaves on plain backgrounds (PlantVillage). Accuracy on field photos with shadows, soil or several leaves can be much lower."
}
```

200, `rejected`:

```json
{
  "status": "rejected",
  "reason": "not_leaf_like",
  "message": "This doesn't look like a plant leaf, so no disease was suggested.",
  "predicted_crop": null,
  "predicted_disease": null,
  "predicted_class": null,
  "confidence": null,
  "uncertain": false,
  "uncertainty_threshold": 0.65,
  "calibrated": false,
  "top_predictions": [],
  "gradcam_base64": null,
  "note": "Trained on laboratory photos of single leaves on plain backgrounds (PlantVillage). Accuracy on field photos with shadows, soil or several leaves can be much lower."
}
```

415, not an image:

```json
{
  "error": {
    "code": "unsupported_media_type",
    "message": "The file is not a valid image. Upload a JPEG, PNG or WEBP photo.",
    "details": []
  }
}
```

413, too large:

```json
{
  "error": {
    "code": "file_too_large",
    "message": "Uploaded file exceeds maximum allowed size of 8 MB.",
    "details": []
  }
}
```

503 when `artifacts/disease_detection/disease_model.keras` is missing:

```json
{"error": {"code": "model_unavailable", "message": "The disease detection model is unavailable. Its files could not be loaded.", "details": []}}
```

---

## GET /history?model=&limit=20&offset=0

`model` (optional) is one of the four model keys; `limit` is 1–100. Newest first. `created_at` is UTC with an explicit offset.

```json
{
  "items": [
    {
      "id": 2,
      "created_at": "2026-12-13T14:44:45.068897+00:00",
      "model": "disease_detection",
      "input": {
        "filename": "field.jpg",
        "content_type": "image/jpeg",
        "size_bytes": 805641,
        "gradcam": true
      },
      "output": {
        "status": "uncertain",
        "reason": "low_confidence",
        "message": "The model is not sure which disease this is.",
        "predicted_crop": "Cherry (including sour)",
        "predicted_disease": "Powdery mildew",
        "predicted_class": "Cherry_(including_sour)___Powdery_mildew",
        "confidence": 0.6064,
        "uncertain": true,
        "uncertainty_threshold": 0.65,
        "calibrated": false,
        "top_predictions": [
          {
            "class_index": 5,
            "class_label": "Cherry_(including_sour)___Powdery_mildew",
            "crop_name": "Cherry (including sour)",
            "disease_name": "Powdery mildew",
            "confidence": 0.6064,
            "percentage": "60.6%"
          },
          {
            "class_index": 30,
            "class_label": "Tomato___Late_blight",
            "crop_name": "Tomato",
            "disease_name": "Late blight",
            "confidence": 0.3265,
            "percentage": "32.7%"
          },
          {
            "class_index": 20,
            "class_label": "Potato___Early_blight",
            "crop_name": "Potato",
            "disease_name": "Early blight",
            "confidence": 0.0361,
            "percentage": "3.6%"
          }
        ],
        "note": "Trained on laboratory photos of single leaves on plain backgrounds (PlantVillage). Accuracy on field photos with shadows, soil or several leaves can be much lower."
      },
      "model_version": "git-79a794b"
    }
  ],
  "total": 2,
  "limit": 1,
  "offset": 0
}
```

## DELETE /history/{id}

```json
{
  "success": true,
  "id": 5,
  "message": "Prediction record #5 deleted successfully."
}
```

404:

```json
{
  "error": {
    "code": "not_found",
    "message": "Prediction record with ID 999999 does not exist.",
    "details": []
  }
}
```
