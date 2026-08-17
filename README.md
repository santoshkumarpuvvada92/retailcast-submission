# RetailCast India — Submission

Forecasts 28 days ahead for 60 product-store series using a top-down hierarchical ensemble.

## Approach

1. **Bottom level (store x item, 60 series):** 4 auto-stat models (AutoETS, AutoCES, AutoTheta,
   AutoARIMA with calendar/vendor exogenous regressors) plus a per-item CatBoost model (unscaled),
   averaged into `Ensemble_top5`.
2. **Top level (item, 6 series):** the store-level series pooled by item, forecast with the same
   4 stat models, combined as `MedianStat4` (median of the 4).
3. **Reconciliation:** `MedianStat4` is disaggregated back down to the 60 store-level series using each
   store's share of `Ensemble_top5` that day ("top-down, forecast proportions"). This is the production
   column, `TopDown_MedianStat4`.

See `forecast/config.py` for the exact model list, per-item training-history cutoffs, and exogenous
feature columns.

## Running

```bash
pip install -r requirements.txt
python3 pipeline.py --data ../data --out submission.csv
```

`pipeline.py` reads `sales_train.csv`, `calendar.csv`, `vendor_signal.csv`, and `sample_submission.csv`
(the only files this pipeline actually uses — `sell_prices.csv` and `market_signal.csv` are supplied by
the challenge but are not read by any model here). It looks for these first in a sibling `../data/`
directory (how the evaluation agent stages the shared data); if that isn't present it falls back to the
bundled `data/` folder in this repo, so the pipeline also runs standalone.

## Output contract

`submission.csv`: 60 rows, columns `id, F1..F28`, all values numeric and non-negative, aligned to
`sample_submission.csv`'s ids (row order doesn't matter).
