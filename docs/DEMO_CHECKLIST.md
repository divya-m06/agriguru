# Demo checklist

All expected outputs below were produced by the app with the models currently in `artifacts/`.

## Before the demo

1. Start the app about five minutes early. In PowerShell, from the repository root:

   ```powershell
   .\start_all.bat
   ```

   or in two windows:

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
   ```

   ```powershell
   cd frontend
   npm run dev
   ```

2. If it says port 8000 is already in use, an older copy of the backend is still running. It does not know the latest changes, so stop it and start again:

   ```powershell
   Stop-Process -Id (Get-NetTCPConnection -LocalPort 8000 -State Listen).OwningProcess
   ```

3. Open http://localhost:5173. The Overview page must say **4 of 4 models ready**. The disease model needs the longest to load.
4. Run one prediction per page, so that everything is warmed up.
5. Delete test rows on the Prediction history page if you want a clean list.

"Fill example" on the crop, yield and fertilizer pages enters the first row of each table below.

## Crop recommendation

| N | P | K | Temperature (°C) | Humidity (%) | pH | Rainfall (mm) | Expected |
|---|---|---|---|---|---|---|---|
| 90 | 42 | 43 | 20.88 | 82 | 6.5 | 202.94 | Rice 99.6 %, then Jute 0.4 % |
| 71 | 54 | 16 | 22.6 | 63.7 | 5.7 | 87.8 | Maize 100.0 % |
| 40 | 72 | 77 | 17 | 17 | 7.5 | 88.6 | Chickpea 100.0 % |
| 133 | 47 | 24 | 24.4 | 79.2 | 7.2 | 90.8 | Cotton 100.0 % |
| 24 | 128 | 196 | 22.8 | 90.7 | 5.5 | 110.4 | Apple 100.0 % |

These are rows of the dataset, rounded to one decimal (the first to two), so the model is expected to be very sure.

## Yield forecast

| Crop | Country | Year | Rainfall (mm/year) | Pesticides (tonnes) | Temperature (°C) | Expected forecast and range (t/ha) | Recorded (t/ha) |
|---|---|---|---|---|---|---|---|
| Maize | India | 2010 | 1083 | 40093.69 | 26.51 | 2.24 (1.95 to 3.44) | 2.54 |
| Potatoes | Germany | 2011 | 700 | 43754.35 | 10.56 | 34.00 (16.55 to 37.28) | 45.76 |
| Maize | Kenya | 2012 | 630 | 1578 | 16.84 | 2.65 (1.99 to 6.12) | 1.74 |
| Soybeans | Brazil | 2012 | 1761 | 346583 | 22.16 | 2.34 (2.07 to 2.86), with a warning about pesticides | 2.64 |
| Rice (paddy) | India | 2012 | 1083 | 52980 | 25.86 | 3.41 (3.44 to 3.62), with a warning that the forecast is outside its range | 3.69 |

Be ready to say that this is the quick model and that its forecasts are rough, as the recorded values show.

## Fertilizer recommendation

| Soil | Crop | Temperature (°C) | Humidity (%) | Moisture (%) | N | P | K | Expected |
|---|---|---|---|---|---|---|---|---|
| Sandy | Maize | 26 | 52 | 38 | 37 | 0 | 0 | Urea 53.5 % |
| Loamy | Sugarcane | 29 | 52 | 45 | 12 | 36 | 0 | DAP 45.8 % |
| Red | Tobacco | 32 | 62 | 34 | 22 | 20 | 0 | 28-28 42.8 % |
| Black | Cotton | 34 | 65 | 62 | 7 | 30 | 9 | 14-35-14 44.1 % |
| Sandy | Barley | 28 | 54 | 47 | 5 | 15 | 18 | 10-26-26 33.6 % |

## Warnings and limits

| Page | Change in the example | Expected |
|---|---|---|
| Fertilizer | temperature 48 | a result with "Temperature 48 is outside the range the model learned from (25 to 38). The result may be unreliable." |
| Crop | pH 14,5 | refused: "Soil pH must be between 0 and 14." |
| Crop | leave a field empty | refused: "... is required." |

## Disease detection

Ready-to-use photos are in `reports/demo_images/`. This folder exists only on this computer, it is not in git.

| Photo | Expected |
|---|---|
| `tomato-late-blight.jpg` | Tomato, Late blight, 100.0 % |
| `apple-scab.jpg` | Apple, Apple scab, 90.5 % |
| `maize-common-rust.jpg` | Corn (maize), Common rust, 100.0 % |
| `grape-black-rot.jpg` | Grape, Black rot, 100.0 % |
| `strawberry-leaf-scorch.jpg` | Strawberry, Leaf scorch, 100.0 % |
| `tomato-healthy.jpg` | Tomato, Healthy, 100.0 % |
| `field-apple-leaf.jpg` | **wrong answer on purpose:** Tomato, Healthy, 90.7 %, marked "Low confidence" |
| `not-a-leaf.jpg` | "This doesn't look like a plant leaf, so no disease was suggested." |

The last two show the limits honestly: one is a real field photo, the other is not a leaf.

## Questions you may get

* **Why is the crop model so accurate?** The dataset looks generated and its classes are cleanly separated. Real fields would be harder.
* **Why is a photo marked low confidence at 90.7 %?** The percentage only compares the 38 classes the model knows. A second check noticed that the photo
  is unlike the training photos.
* **Does the fertilizer depend on the crop?** In our tests only N, P and K changed the first recommendation.

More in [ML_IMPROVEMENT_PLAN.md](ML_IMPROVEMENT_PLAN.md).
