# Disease photos: is this a usable picture of a leaf?

The disease model has 38 classes and always picks one, so a wall, a dog or a blank page also gets a disease name,
often with high confidence. Raising the confidence threshold does not help: before this layer existed, 88 % of
ordinary photos passed the 0.65 threshold. `POST /predict/disease` therefore judges the photo as well as the
prediction and answers `ok`, `uncertain` or `rejected`. The model itself was not changed.

Code: signals and rules in `ml/disease_detection/src/validity.py`, thresholds in `DiseaseValidity`
(`backend/app/config.py`), messages in `backend/app/services/disease_service.py`.

## Rules, in order

| Layer | Check (values measured on the 224x224 model input unless noted) | Threshold | Result |
|---|---|---|---|
| 1 | shorter side of the original photo | under 64 px | rejected `image_too_small` |
| 1 | share of nearly black / nearly white pixels | over 95 % | rejected `image_too_dark` / `image_too_bright` |
| 1 | contrast (standard deviation of the colours, 0-255) | under 10 | rejected `image_too_uniform` |
| 1 | sharpness (variance of the Laplacian) | under 4 | rejected `image_too_blurry` |
| 1 | smoothness (correlation of neighbouring pixels) | under 0.60 | rejected `image_too_noisy` |
| 3 | energy (log-sum-exp of the 38 raw scores: total evidence for any known class) | under 7 | rejected `not_leaf_like` |
| 2+3 | green pixels under 10 % **and** energy under 24 | | rejected `not_leaf_like` |
| 3 | top probability | under 0.65 (model `metadata.json`) | uncertain `low_confidence` |
| 3 | energy | under 14 | uncertain `unfamiliar_image` |
| 2 | green pixels | under 10 % | uncertain `few_leaf_colours` |

Colour is a soft signal: a brown leaf with strong model evidence is never rejected, only marked uncertain.
Override a value in `.env`, for example `DISEASE_VALIDITY__MIN_GREEN_FRACTION=0.05`.

### Why these values

* **Quality limits** sit in the gap between real leaves and unusable images. The flattest of 246 leaves has contrast 15
  and the least smooth has 0.77; noise scores about 0.25. **Sharpness** was set by blurring the 15 original leaves: at
  about 9 the model is still right 93 % of the time, at about 4 it is right 80 % of the time and starts to be confidently
  wrong, and at about 1 it is almost always confidently wrong.
* **Green only, not yellow or brown.** Counting yellow and brown as plant colours was worse: soil, skin, wood and food
  share them (AUC for leaf against ordinary photo: 0.89 green only, 0.66 with yellow and brown). Of the 246
  leaves, 7 have less than 10 % green. The yellow and brown share is still measured and logged.
* **Energy, not only probability.** Softmax only compares classes with each other; energy keeps the absolute strength
  of the evidence.
* **Margin and entropy** are measured and configurable (`MIN_MARGIN`, `MAX_ENTROPY`) but off: they add little to
  the checks above. A minimum margin of 0.5 or maximum entropy of 1.0 removes no wrong result; a margin of 0.9 lowers
  accepted photos from 6.9 % to 5.5 % but also turns 5 % of the PlantVillage leaves and 9 % of the field leaves uncertain.

## Evaluation

`scripts/evaluate_disease_validity.py` runs the real service code over `reports/disease_detection/ood_eval/images/<group>/`
(git-ignored, 556 images). Thresholds were chosen on one half of each group and checked on the other half; the exception
is the sharpness limit. It was lowered from 10 to 4 after the first full run, using blurred copies of the 15 original leaves,
because 10 also refused slightly soft photos that the model still reads correctly. The held-out numbers below are
therefore not fully independent for that one limit.

| Group | Images | Source |
|---|---|---|
| PlantVillage leaves | 167 | the 15 used earlier plus 4 from each of the 38 classes |
| Field leaves | 79 | PlantDoc test photos (hands, gardens, cluttered backgrounds); slides removed |
| Ordinary photos | 145 | COCO128 without potted plants, Wikimedia Commons (markets, charts, buildings) |
| Ordinary, low resolution | 89 | CIFAR-100 without plants, enlarged from 32 to 256 px, so artificially blurry |
| Hard | 33 | flowers 14, grass 10, bare soil 9 |
| Synthetic | 36 | plain colours, noise, gradients, text, nearly black or white, tiny, blurred leaves |
| Leaf held in a hand | 7 | mostly maple leaves: real leaves but not a known crop, reported separately |

**The leaf set is small, and the PlantVillage photos probably overlap with the training data. Read the numbers as indicative.**

Not a leaf, but accepted with a confident diagnosis (status `ok`; lower is better):

| Group | Before | After | After, held-out half | With CLIP gate |
|---|---|---|---|---|
| Ordinary photos | 87.6 % | 6.9 % | 6.8 % | 0.7 % |
| Ordinary, low resolution | 88.8 % | 5.6 % | 6.8 % | 1.1 % |
| Hard | 90.9 % | 18.2 % | 25.0 % | 0 % |
| Synthetic | 66.7 % | 0 % | 0 % | 0 % |

Leaves:

| Group | Rejected before | Rejected after | Held-out half | With CLIP gate | Marked uncertain before / after |
|---|---|---|---|---|---|
| PlantVillage | 0 % | 1.2 % (2 of 167) | 0 % | 0 % | 0 % / 4.2 % |
| Field | 0 % | 3.8 % (3 of 79) | 2.6 % | 0 % | 26.6 % / 54.4 % |

More than half of the field leaves are now `uncertain`. That is intended: matching PlantDoc's labels to ours, the model
names the right class for only about 20 % of these photos, and about 22 % of those with a confidence of 0.65 or more.

### Trade-off

Share of each group, whole set. "Accepted" means status `ok`.

| Setting | PlantVillage rejected | Field rejected | PlantVillage ok | Photos accepted | Hard accepted | Synthetic accepted |
|---|---|---|---|---|---|---|
| Confidence 0.65 only (before) | 0 % | 0 % | 100 % | 87.6 % | 90.9 % | 66.7 % |
| + quality checks | 0 % | 0 % | 100 % | 87.6 % | 72.7 % | 8.3 % |
| + energy | 0 % | 0 % | 97.0 % | 24.8 % | 36.4 % | 8.3 % |
| + colour, lenient (green 5 %, energy 18 / 12) | 0.6 % | 2.5 % | 98.8 % | 15.2 % | 24.2 % | 2.8 % |
| **+ colour, chosen (green 10 %, energy 24 / 14)** | **1.2 %** | **3.8 %** | **94.6 %** | **6.9 %** | **18.2 %** | **0 %** |
| + colour, strict (green 20 %, energy 24 / 18) | 4.2 % | 10.1 % | 77.2 % | 5.5 % | 12.1 % | 0 % |
| Chosen + CLIP gate | 0 % | 0 % | 94.6 % | 0.7 % | 0 % | 0 % |

The chosen row keeps both leaf groups under 5 % rejected. Stricter settings lose many leaves for little gain.

## What still gets through

Without the CLIP gate, images that are green and detailed can still get a confident diagnosis:

* grass (4 of 10) and flowers among leaves or dense blossom (2 of 14);
* animals or people on grass or among trees, such as zebras, giraffes, a dog and tennis players (7 of the COCO photos);
* a map coloured in greens, an old engraving of a forest, a market stall;
* 5 of the 89 low-resolution photos (a boy, a butterfly, a caterpillar, cattle, a train);
* leaves of plants the model does not know: 3 of 7 hand-held leaves got a confident crop disease, with or without the gate.

A real leaf with a wrong diagnosis is a different problem, and this layer does not solve it.

## Optional CLIP gate

`LEAF_GATE=clip` adds a zero-shot check: CLIP ViT-B/32 compares the photo with 5 leaf prompts and 14 other prompts
(`ml/disease_detection/src/leaf_gate.py`) and rejects it when the leaf prompts get less than half of the probability.
When the gate sees a leaf, colour and energy can only mark the result uncertain, not reject it.
It rejected none of the 246 leaves. Cost: about 45 ms per photo, 156 MB of files and two extra packages. It is off by default.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-optional.txt
.\.venv\Scripts\python.exe scripts\download_leaf_gate.py
```

Then set `LEAF_GATE=clip` in `.env` and restart the backend. `/health` shows `leaf_gate: "clip"`. If the gate cannot load,
the app keeps running with the built-in checks and `/health` shows `leaf_gate_error`.

## Repeating the evaluation

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_disease_validity.py
```

It works in chunks of about 150 seconds; run it again until it prints the tables. Delete `results_*.csv` after changing a threshold.
