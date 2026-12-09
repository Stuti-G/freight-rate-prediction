# Freight Rate Prediction – solution

LightGBM on log(posted_rate), trained on label-cleaned data, validated with time-ordered splits.

## Run
```bash
python -m pip install -r requirements.txt
# put the provided files in data/: train-test.csv, validation.csv,
#   validation-predictions-template.csv, december-chart-inputs.csv  (score.py in repo root)
python src/train.py                                       
                             
python score.py --predictions validation_predictions.csv \
  --december-predictions december_chart_inputs_predicted.csv --output-dir outputs/scorer-results
```
Runtime ≈ 3–4 min on one CPU.

## Layout
- `src/features.py` – cleaning (abs weight) + features (haversine, distance ratio, geo, categorical cities/equipment, quote_signal, day-of-week)
- `src/train.py` – outlier detection, time-split CV + ablations, final 3-seed fit, validation + December predictions
- `outputs/` – CV results, scorer chart
