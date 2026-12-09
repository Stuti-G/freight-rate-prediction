# Freight Rate Prediction

Predicts the posted rate ($) of a truckload from lane, equipment, weight, and quote signal.
Model: **LightGBM on log(posted_rate)**, trained on label-cleaned data and validated with time-ordered splits.

## Quick start

```bash
python -m pip install -r requirements.txt

# 1. Train, validate, and write predictions (a few minutes on one CPU)
python src/train.py

# 2. Validate the outputs and generate the December chart
python score.py \
  --predictions validation_predictions.csv \
  --december-predictions december-chart-inputs-predicted.csv \
  --output-dir outputs/scorer-results
```

Python 3.10+ recommended. All input files are already in `data/`.

## Outputs

| File | What it is |
|---|---|
| `validation_predictions.csv` | Final predictions for the 12,000 validation loads (`load_id,predicted_rate`) |
| `december-chart-inputs-predicted.csv` | The 31 fixed December scenario rows with `predicted_rate` filled in |
| `outputs/scorer-results/candidate_december.png` | December chart produced by the provided `score.py` |
| `outputs/cv_results.csv` | Time-split validation metrics for every model variant |
| `outputs/cleaning_stats.json` | Count of label outliers removed |
| `Freight_Rate_Report.pdf` | Report: data issues, split approach, results, December chart |

## Repo layout

```
data/                 Provided inputs (train-test, validation, templates, December inputs)
src/features.py       Cleaning and feature engineering
src/train.py          Outlier detection, time-split validation, final fit, predictions
score.py              Provided scorer (unmodified)
outputs/              Validation results and scorer chart
```

## Approach

**Data cleaning**
- **Mislabeled rates:** 677 rows (1.4%) have rates roughly 3.4x or 0.28x the level their distance and equipment imply. They are flagged using out-of-fold residuals (`|log residual| > 0.4`) and dropped from training only.
- **Negative weights:** treated as sign errors and fixed with `abs()`.
- **Missing values:** `weight` is left as NaN, which LightGBM handles natively.

**Features:** stated distance, log distance, haversine distance, distance ratio, weight, equipment, pickup and delivery city (categorical), coordinates, `quote_signal`, day of week.

**Validation:** the validation set (Nov–Dec 2025) is entirely after the development data (Jan–Oct 2025), so random K-fold would overstate accuracy. Expanding-window splits are used instead:

| Fold | Train | Test |
|---|---|---|
| 1 | Jan–Jun | Jul–Aug |
| 2 | Jan–Aug | Sep–Oct |

**Results (mean of 2 folds)**

| Model | MAE ($) | MAPE % |
|---|---|---|
| A. Ridge on logs (baseline) | 66.8 | 2.98 |
| B. LightGBM, raw labels | 75.4 | 3.36 |
| **C. LightGBM, outliers removed (chosen)** | **53.2** | **2.31** |
| D. C + `market_index` | 75.1 | 3.30 |
| E. C without day of week | 54.6 | 2.37 |

- Removing outliers cuts MAE by about 29% vs raw labels.
- `market_index` helps fold 1 but hurts fold 2 badly, so it is excluded as unstable over time.

**Final model:** refit on all cleaned development data, average of 3 seeds, predictions converted back with `exp`.

**December chart:** each day uses that day's median `quote_signal` from the validation loads, and the weekday comes from the date.

## Limitations
- One year of data, so Nov–Dec seasonality cannot be learned directly.
- Unpredictable mislabeled rows in the validation labels, if present, will dominate squared-error metrics for any model.

## Links
- Loom walkthrough: _add link_