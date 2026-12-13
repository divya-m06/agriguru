# How to improve the predictions

Analysis only: no model, code or interface was changed for this document. The numbers marked *(tested here)* come from
small read-only experiments run on 13 December 2026. The others come from the files in this repository or from the linked sources.

> Update: since this analysis the app accepts values outside the training range with a warning and refuses only impossible
> values. Statements below about refused values describe the app before that change.

## 1. Summary

The app is well built, but **the test scores describe the datasets, not real farms**. Three of the four models score
above 95 % on data that is synthetic, tiny or photographed in a laboratory.

| Model | Score in the report | What it means in practice |
|---|---|---|
| Crop | 99.7 % accuracy | The data looks computer-generated. With realistic sensor errors accuracy drops to about 87 %, and the model stays 97 % confident. |
| Disease | 97.4 % accuracy | 20 % on 79 field photos. If the user says which crop it is, 56 %. |
| Yield | R² 0.88 | Repeating the country's last known yield is much better: average error 0.91 t/ha against 2.45 t/ha for our model. |
| Fertilizer | 98 % accuracy | It ignores crop, soil type, moisture and weather, and may read the nutrient values the wrong way round. |

**The five most useful steps**

1. **Yield:** start from the last known yield and predict only the change. Cuts the average error by more than half.
2. **Disease:** let the user choose the crop, and compare only that crop's diseases. 20 % to 56 % on field photos, without retraining.
3. **Fertilizer:** stop presenting it as advice based on crop and soil. Later, replace it with published Indian dose formulas.
4. **Crop:** train with simulated sensor noise and warn when the input resembles no crop in the data.
5. **Yield range:** recalibrate it. The "80 %" range contains the true value only 64 % of the time.

**Biggest risk:** confident answers to inputs unlike the training data. The fertilizer model is the worst case, because
its advice could be the opposite of what a field needs.

A bigger model would not fix any of this. Better data and more honest handling of unfamiliar inputs would.

## 2. The models one by one

### 2.1 Crop recommendation

**What exists**

1. Data: `Crop_recommendation.csv`, 2,200 rows, 22 crops, exactly 100 rows each.
2. Inputs: N, P, K, temperature, humidity, pH, rainfall.
3. Algorithm: Gaussian Naive Bayes, chosen as the simplest of 11 candidates close to the best score.
4. Validation: 70/15/15 split, repeated 5-fold cross-validation on the training part, one final test.
5. Test result: accuracy 0.997, macro-F1 0.997, top-3 1.000, on 330 rows.
6. Noise test in the report: 97.3 % with noise of 10 % of each input's spread.
7. Extra features (nutrient ratios and so on) were tried and did not help.
8. The service refuses values more than 20 % outside the training range.
9. The app shows the three best crops with a probability, and saves the request in the history.
10. There is no warning for unfamiliar combinations and no "none of these" answer.

**Weaknesses**

* **The data looks generated** *(tested here)*. Within each crop, 92 % of the inputs fit a plain uniform distribution and
  none fit a bell curve. Inputs are unrelated to each other within a crop (average correlation 0.075; pure chance gives about 0.08).
  Crops occupy neat boxes, for example apple: N 0-40, P 120-145, K 195-205. The [Kaggle page](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)
  says it was built by "augmenting" Indian rainfall, climate and fertilizer data. Any model can learn such boxes.
* **Sensor errors matter** *(tested here, simulated)*. The [DHT11 datasheet](https://cdn.hackaday.io/files/273481170056832/Datasheet%20DHT11.pdf) allows ±2 °C and ±5 % humidity.

  | Simulated error | Accuracy | Wrong although over 90 % confident |
  |---|---|---|
  | none | 99.7 % | 0 % |
  | DHT11 at its limits | 95.7 % | 2.5 % |
  | pH, 0.5 | 98.2 % | 1.3 % |
  | N, P, K, 30 % | 90.6 % | 6.3 % |
  | rainfall, 20 % | 93.0 % | 4.9 % |
  | all together, moderate (1 °C, 2.5 % humidity, pH 0.3, others 20 %) | 87.4 % | 8.4 % |

* **It is always sure** *(tested here)*. For 20,000 random combinations inside the allowed ranges, it was over 90 % confident in 96 %.
* **Rainfall has no period.** The data stops at 299 mm and rice sits at 183-299 mm, so this is not yearly rain. The form only
  says "mm". Yearly rain for India in our yield data is 1,083 mm, and the form refuses anything above about 354 mm.
* **N, P and K units are unknown.** The dataset calls them a "ratio". They cannot be matched to a soil test in kg/ha.

**What would help:** noise training and an "unfamiliar input" check. In the moderate-noise test, the same algorithm trained on
noisy copies reached 95.2 % instead of 87.2 %, and confident mistakes fell from 8.3 % to 0.5 % *(tested here)*.
A simple distance check flagged 99.9 % of the random combinations while flagging about 1 % of the test rows.

**What would not help:** tuning, ensembles or a neural network. 99.7 % cannot improve in a meaningful way.

### 2.2 Disease detection

**What exists**

1. Data: PlantVillage, about 54,000 photos of single leaves on plain backgrounds, 38 classes, 14 crops.
2. Input: one 224x224 colour photo.
3. Model: EfficientNetB0 pre-trained on ImageNet, trained in two phases on a Colab T4.
4. Augmentation: flips, rotation, zoom, brightness, contrast. Class weights are used.
5. Split: 70/15/15, keeping near-identical photos together (perceptual hash).
6. Test result: accuracy 0.974, macro-F1 0.972, top-3 0.997.
7. Calibration: temperature 1.0, uncertainty limit 0.65.
8. Photo checks reject or flag unusable and non-leaf photos ([DISEASE_VALIDITY.md](DISEASE_VALIDITY.md)).
9. The app shows three candidates, a status (ok, not sure, rejected) and a Grad-CAM image.
10. Rejected photos are not saved in the history.

**Weaknesses**

* **Lab-to-field gap** *(tested here, 79 PlantDoc photos, labels matched approximately)*. The right class in 16 of 79 (20 %, likely
  range 13-30 %) and the right crop in 38 %, with an average confidence of 82 %. This is a known problem, not a mistake in
  this project: the [PlantDoc paper](https://arxiv.org/pdf/1911.10317) reports 15 % when training on PlantVillage and testing on PlantDoc.
* **Favourite answers.** 16 of the 79 field photos were called "Strawberry leaf scorch" and 35 were called tomato; the true
  numbers are 0 and 23. No apple, grape, peach or potato photo was named correctly. Half of the healthy leaves were called diseased.
* **The background gives hints in PlantVillage.** [Noyan (2022)](https://arxiv.org/abs/2206.04374) reached 49 % using only 8 background pixels.
* **Bug: calibration never worked** *(tested here)*. `TemperatureScaler` gets 32-bit numbers, so the optimiser's tiny test step is
  rounded away and it always returns exactly 1.0. Metadata shows the sign: calibration error is identical before and after.
  With 64-bit numbers the same code finds the right value. The effect on lab photos is small (best value about 1.2 in our sample).
* **Bug: poor shuffling** *(simulated here)*. Training photos are sorted by class but shuffled only 2,048 at a time. A batch of 32 then holds
  about 7 classes instead of about 22. This may explain part of the bias towards a few classes. Only retraining can show that.
* **The test may be slightly optimistic.** PlantVillage has several photos of the same leaf. The perceptual hash finds near-copies, but
  not the same leaf turned. The [version published by its author](https://huggingface.co/datasets/mohanty/PlantVillage) has a `leaf_id` for a proper split.
* **Could not verify:** per-class results, confused pairs and the comparison with other backbones. Those Colab files are not in this repository.
* **Grad-CAM** shows where the model looked, not whether it is right. It is useful to explain in a demo that the model looked at the
  background. We have no measurement of its quality.

**Ideas tested on the field photos** *(tested here)*

| Idea | Right class | Comment |
|---|---|---|
| Today | 16 of 79 (20 %) | |
| Average over 6 flipped, rotated and cropped versions | 15 of 79 | no gain; confident mistakes fall from 57 % to 41 % of photos, but it takes 6 times longer |
| **User names the crop** | **44 of 79 (56 %)** | range 45-66 % |
| The same, without the 12 photos of crops with only one class | 32 of 67 (48 %) instead of 12 of 67 (18 %) | guessing gives 26 % |

Even with the crop known, 44 % of the photos still got a confident wrong answer. The "not sure" rule must become stricter with it.

**Bigger backbone or other schedule?** Not first. The model already scores 97 % on lab photos; what is missing is field photos.

### 2.3 Yield prediction

**What exists**

1. Data: `yield_df.csv`, FAO and World Bank figures for 101 countries, 10 crops, 1990-2013 (2003 is missing).
2. Inputs: country, crop, year, rainfall, pesticides, temperature.
3. Algorithm: Random Forest with country; LightGBM without country, used when the country is unknown. Two more models give the 80 % range.
4. Validation: trained up to 2008, tuned on 2009-2010, tested on 2011-2013, plus a test on unseen countries.
5. **The app uses the quick test version**, trained on a sample of 1,158 rows.
6. Reported: R² 0.876 and average error 1.67 t/ha, measured on only 215 test rows.
7. Unseen countries: R² 0.59.
8. The full training stopped after about 5 hours with an error that the log does not show. No full model exists.
9. The app shows the yield in t/ha, the range, and a warning for years outside the data.
10. Countries that are not in the data use the no-country model, with a note.

**Weaknesses**

* **A simple rule beats the model** *(tested here, 2011-2013, one row per country, crop and year)*.

  | Method | Average error (t/ha) | Typical error | R² |
  |---|---|---|---|
  | Average yield of the crop | 3.67 | 42 % | 0.54 |
  | **Model in the app, with country** | **2.45** | 23 % | 0.76 |
  | Model in the app, no country | 2.53 | 27 % | 0.77 |
  | Same kind of model, all data (Extra Trees) | 1.09 | 10 % | 0.94 |
  | **Last known yield (2010 or earlier)** | **0.91** | 7 % | 0.96 |
  | Last known yield plus a small model for the change | 0.87 | 7 % | 0.96 |

  So finishing the 5-hour training would help, but would still lose to the simple rule. The last step (0.91 to 0.87) is small and may be chance.
* **R² flatters the model.** Potatoes yield about ten times more than soybeans, so knowing the crop alone gives 0.54.
* **Repeated rows** *(tested here)*. 25,932 rows describe only 13,130 different cases. India has up to 19 rows with the same yield and
  slightly different temperatures, and makes up 13 % of the data. Those countries count too much in training and in the score.
* **"No country" still knows the country.** Rainfall is one fixed number per country, and 99 of the 100 values belong to a single country.
  That is why this version scores R² 0.95 in cross-validation but 0.59 on unseen countries. Do not quote 0.95 or 0.98 as real accuracy.
* **Weather hardly acts.** With fixed rainfall the model cannot learn dry or wet years. For maize in India, 200 mm and 3,000 mm of rain
  both give 2.7 t/ha, while 1,083 mm gives 2.3 t/ha *(tested here)*.
* **No progress over time.** The forecast for India is identical for 2010, 2026 and 2036. The data ends in 2013.
* **The range is too narrow** *(tested here)*. It should contain 80 % of the true values, but contains 64 %. On all data it would still be 74 %.
* **National averages are not field yields.** The form asks for the pesticides of the whole country, which a farmer cannot know.

**What would help** *(tested here)*

| Range | Contains the true value | Width compared with the yield |
|---|---|---|
| Today | 64 % | 0.86 |
| Today, widened using 2009-2010 | 78 % | 1.06 |
| Last known yield plus or minus its usual past change | 83 % | 0.45 |

For unseen countries a more strongly limited model gained a little (R² 0.60 to 0.63). Without local data this stays weak.

### 2.4 Fertilizer recommendation

**What exists**

1. Data: `Fertilizer Prediction.csv`, 99 rows, 7 fertilizers, 5 soils, 11 crops. [Kaggle](https://www.kaggle.com/datasets/gdabhishek/fertilizer-prediction) lists the licence as "Unknown".
2. Inputs: temperature, humidity, moisture, soil type, crop, N, K, P.
3. Algorithm: Random Forest, 200 small trees, balanced class weights.
4. Validation: repeated nested cross-validation, the right choice for so few rows.
5. Result: accuracy 0.98, macro-F1 0.96 (95 % interval 0.92-1.00).
6. A label-shuffle test confirms that the model learned a real pattern in the data.
7. The smallest classes have 7 rows.
8. Values more than 25 % outside the training range are refused.
9. The app shows three fertilizers with a confidence and a note to check with a soil test.
10. Dose per hectare is not predicted.

**Weaknesses**

* **Only N, P and K count** *(tested here)*. With these three alone, macro-F1 is 1.00. With soil and crop alone it is 0.08, like guessing.
  Changing the crop, soil, moisture, temperature or humidity of any of the 99 rows never changed the first recommendation.
* **The numbers describe the fertilizer, not the soil.** Rows labelled Urea (a nitrogen fertilizer) have the highest nitrogen (35-42) and no P or K.
  Rows labelled DAP have the highest phosphorus. If N is the soil's content, as our code and report say, the model recommends more
  nitrogen where there is already most. The columns may mean "nutrient needed"; the source does not say, so we could not verify it.
* **Weather values look made up:** humidity follows temperature almost perfectly (correlation 0.97). Only 15 of 55 crop and soil pairs occur.
* **The confidence is hard to read** *(tested here)*: 95 % right in cross-validation with an average confidence of only 40 %.
  With N, P and K all at zero, it still suggests Urea at 30 %.

**What would not help:** another algorithm, more tuning or synthetic rows. They would raise the score on the same 99 questionable rows.

## 3. The system as a whole

* **Crop names.** The lists hold 22, 10 and 11 crops. Only **rice and maize** occur in all three. `ml/common/crop_names.json` links four
  crops, but the app does not use that link yet. Seven pulses (chickpea, lentil and others) could map to the fertilizer group "Pulses".
* **The models cannot be chained.** Rain is "mm" in one and "mm per year" in another. P and K reach 145 and 205 in the crop data, but 42 and 19 in the
  fertilizer data. Do not pass N, P and K from one form to another.
* **Sensors.** This repository has no sensor or IoT code, so the link is untested. Cheap NPK probes are the weak point: a
  [CGIAR evaluation](https://cgspace.cgiar.org/server/api/core/bitstreams/fe955214-2ee7-490a-9f63-1d5a7fa09f96/content) advises against them for fertilizer decisions, and a
  [2026 greenhouse study](https://cris.unibo.it/retrieve/d4272fb1-b784-42d6-8c5e-d5b4503d4c7e/horticulturae-12-00898-v2.pdf) found no significant link with laboratory values. Use laboratory soil tests for N, P and K.
  A DHT11 measures one moment, while the models expect season or yearly averages.
* **Impossible combinations are accepted.** Each value is checked alone, never together.
* **Reproducibility.** Seeds, library versions and settings are saved, which is good. Gaps: the crop model has no git commit, the TensorFlow seed is not
  set, data files have no checksum, and three models are all called "1.0.0", so a retrained model would look the same in the history.
* **Monitoring.** The history stores inputs, outputs and model version, enough to compare inputs with the training data later. It cannot
  measure accuracy, because nobody records what really happened. Rejected photos are only in the log file.

## 4. Recommendations

Effort is working time for one person. "Now" means before the submission.

| # | What to change | Impact | Effort | New data | Compute | When |
|---|---|---|---|---|---|---|
| 1 | Yield: start from the last known value | high | 1 day | no | CPU | **now** |
| 2 | Disease: user chooses the crop | high | 1 day | no | CPU | **now** |
| 3 | Fertilizer: honest labels and wording | high | half a day | no | none | **now** |
| 4 | Yield: recalibrated range | high | half a day | no | CPU | **now** |
| 5 | Crop: noise training and unfamiliar-input warning | medium-high | 1 day | no | CPU | **now** |
| 6 | Crop: explain rainfall and units in the form | medium | 2 hours | no | none | **now** |
| 7 | Turn on the CLIP leaf check | medium | 1 hour | no (156 MB model) | CPU | **now**, optional |
| 8 | Shared crop list between the forms | medium | half a day | no | none | now, if time |
| 9 | Disease: fix both bugs, retrain with field photos | high | 2-4 days | yes, about 1 GB | Colab GPU | now only if the demo depends on it |
| 10 | Fertilizer: published dose formulas | high | 3-5 days | yes, from ICAR documents | none | future |
| 11 | Yield: Indian state or district data | medium-high | 2-4 days | yes | CPU | future, or now if the users are in India |
| 12 | Own test set of 100 local leaf photos | high (as evidence) | 1-2 days | yes, your photos | CPU | now, if fields are near |
| 13 | Versions, checksums, seeds, input monitoring | low-medium | 1 day | no | CPU | future |

### How to do and measure each one

1. **Yield from the last value.** Store the last known yield per country and crop; predict the change with a small model. Why: 0.91 or 0.87 against 2.45 t/ha.
   Measure: average error on 2011-2013, one row per case, always beside the "last known value" rule. Risk: low. It needs a known country, and it is weak for years far
   after the data. Newer FAO figures (see below) would help most here.
2. **Crop choice for disease.** Optional list; hide the classes of other crops and recompute the probabilities. Measure: PlantDoc's full test folder (236 photos). Risk: a wrong choice
   forces a wrong answer, so keep "I don't know" and make "not sure" stricter. This uses extra information; the model itself does not get better, so report both numbers.
3. **Fertilizer wording.** Say that only N, P and K influence the result, that the data does not define them, and that it is a demonstration. Measure: change each input and list
   what moves the result. The score will not change, but the app becomes more honest. Risk: none.
4. **Yield range.** Build it from past changes per crop, or widen the present one using 2009-2010. Measure: share of true values inside (target 80 %) and width on 2011-2013. Risk: low; ranges become wider if step 1 is skipped.
5. **Crop robustness.** Train on copies with realistic noise; warn when the input is far from every crop. Measure: accuracy, log-loss and confident mistakes on a noisy test set. Risk: low.
   The gain is measured with noise we invented, so use real sensor errors when available.
6. **Crop form.** Say that rainfall is for the growing season, not the year, as far as the dataset shows. Measure: users enter valid values. Risk: none.
7. **CLIP leaf check.** Confident answers on ordinary non-leaf photos fall from 6.9 % to 0.7 %, with none of 246 leaves rejected ([DISEASE_VALIDITY.md](DISEASE_VALIDITY.md)). Risk: 156 MB and two packages more.
8. **Shared crop list.** Use `same_crop`, add the pulses, and offer "forecast the yield of this crop" only where it exists. Copy the crop, never the nutrients. Measure: a test for every link. Risk: low.
9. **Disease retraining.** Shuffle the whole list, use 64-bit calibration, split by `leaf_id`, then add PlantDoc's training folder, stronger colour and background changes. Measure: PlantDoc's test folder, used once, plus the PlantVillage
   test. Expect progress, not a solution: in the PlantDoc paper, adding PlantVillage pre-training to PlantDoc training reached 30 % instead of 14 %. Risk: medium; lab accuracy may fall a little. Keep the old model.
10. **Fertilizer doses.** Use India's [soil test crop response](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11601127/) method: dose = need for the target yield minus what the soil supplies. No machine learning needed, and every result can be explained.
    Measure: compare with Soil Health Card advice for 20 cases, checked by an agronomist. Risk: formulas are valid only for their crop, soil and region. We did not find one ready-made table; it must be collected.
11. **Indian yield data.** Measure on the last three years against "last known value". Risk: medium, see the data table.
12. **Own photos.** Photograph leaves with a disease confirmed by someone qualified. Never train on them. Risk: wrong labels.
13. **Housekeeping.** New version number per training, data checksum, commit, `tf.keras.utils.set_random_seed`, and a monthly comparison of inputs with the training ranges. Measure: two trainings give the same result. Risk: none.

### Checked, but not recommended

| Idea | Why not |
|---|---|
| Test-time augmentation | No accuracy gain on field photos and 6 times slower |
| More class weighting | Crop data is balanced; the disease and fertilizer models already use weights |
| Bigger models or ensembles for crop and fertilizer | Only the score on artificial data would rise |
| Finishing the full yield training as it is | 1.09 t/ha, still behind the simple rule |
| Quoting random-split or cross-validation R² for yield | Looks better, is not more trustworthy |

### Datasets

Checked online on 13 December 2026.

| Dataset | Size | Licence | Fits our inputs? |
|---|---|---|---|
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | 2,578 photos in the repository (2,342 training, 236 test), about 1 GB | CC BY 4.0 | Yes, 27 usable classes match ours. Photos come from the internet, so some labels may be wrong. |
| [PlantWild](https://huggingface.co/datasets/uqtwei2/PlantWild) | 18,542 photos, 89 classes, 2.7 GB | CC BY-NC-ND 4.0 | Partly. No commercial use and no sharing of changed versions; check the terms before training on it. |
| [PlantVillage with leaf_id](https://huggingface.co/datasets/mohanty/PlantVillage) | 54,306 photos, about 2 GB | CC BY-SA 3.0 | Yes, the same photos with a better split. |
| [Paddy Doctor](https://paddydoc.github.io/dataset) | 16,225 rice photos, 13 classes, fields in Tamil Nadu | could not confirm | No rice class today; would add a new crop. |
| [FAOSTAT](https://www.fao.org/contact-us/terms/db-terms-of-use) | national yields, updated regularly | CC BY 4.0 | Yes, for years after 2013. We did not download it. |
| [Crop Yield in Indian States](https://www.kaggle.com/datasets/akshatgupta7/crop-yield-in-indian-states-dataset) | 19,689 rows, 55 crops, 30 states and territories, 1997-2020, 1.6 MB | CC BY-SA 4.0 | Mostly; no temperature. See below. |
| [ICRISAT district data](https://tci.cornell.edu/data) | 571 districts, 20 states, 1966-2020 according to its authors | could not confirm | Probably; has rainfall and irrigation. Must be prepared. |
| [NASA POWER](https://power.larc.nasa.gov/docs/) | daily and monthly weather for any location | free; asks to be cited | Yes, real temperature, humidity and rain by place and year. |
| [Western Maharashtra fertilizer data](https://www.kaggle.com/datasets/sanchitagholap/crop-and-fertilizer-dataset-for-westernmaharashtra) | 4,513 rows, 16 crops, 19 fertilizers | CC0 | **Not recommended**, see below. |

* **Indian states** *(tested here)*: rainfall changes by year, which is better than today. But fertilizer and pesticide are one national amount per hectare
  multiplied by the area, so they carry no local information. For 2017-2019 the last known yield again had a smaller typical error (10 %) than a
  tree model (18 %). Averaging both gave the best R² (0.90 on a log scale, against 0.87) but a typical error of 14 %.
* **Western Maharashtra** *(tested here)*: 94 % accuracy with a random split, but only 23-38 % when tested on another district. Always answering "Urea" gives 30 %.
  More rows, but no transferable knowledge, and a good example of a misleading score.

### Hardware

Steps 1 to 8 run on a normal CPU in minutes. For step 9 use Colab. TensorFlow no longer supports GPUs directly on Windows, so a T400 would need WSL2, and its small memory allows only small batches.

## 5. Suggested order of work

| Day | Work |
|---|---|
| 1 | Yield from the last known value (1) and its range (4) |
| 2 | Crop choice for disease (2), CLIP check (7), test on all 236 PlantDoc test photos |
| 3 | Crop noise training and warning (5), form texts (3, 6) |
| 4 | Shared crop list (8), update the reports, rehearse the demo |
| Spare | Disease retraining on Colab (9), in parallel, only replacing the model if the field test improves |

## 6. Limitations to state honestly in the report

* The crop data appears to be generated; 99.7 % shows that the method works on that data, not that the advice is right.
* The disease model was trained on laboratory photos and named the right class for about 20 % of 79 field photos.
* The photo checks reduce wrong answers on non-leaf photos but do not remove them.
* The yield model uses national averages up to 2013. It cannot predict a single field or the effect of this year's weather.
* In our test, the last known yield was a better forecast than the trained model.
* The fertilizer model learned from 99 rows, uses only N, P and K, and is a demonstration, not advice.
* Confidence values are not guarantees, and the yield range is narrower than it claims.
* The models use different units and crop names, so one result cannot simply feed the next.
* No model was tested with real sensors or on a real farm.

## 7. What could not be verified

* Per-class disease results and the backbone comparison (files stayed on Colab).
* Whether the shuffling problem caused the bias towards certain classes (needs retraining).
* What N, P and K mean in the crop and fertilizer data, and in which units.
* Why the full yield training stopped.
* The licences of the ICRISAT district data and Paddy Doctor.
* Real sensor errors; the noise here is simulated. The field test is small and its labels were matched approximately.
