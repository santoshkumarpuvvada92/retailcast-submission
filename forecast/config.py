HORIZON = 28
SEASON_LENGTH = 7
LONG_SEASON_LENGTH = 365

# Per-item training-history start dates (see plan: blanket 2020-01-01 cutoff,
# except HOMECARE_2_AGARBATTI which has a permanent regime break in Aug 2021).
ITEM_CUTOFFS = {
    "ELECTRONICS_1_CABLE": "2020-01-01",
    "ELECTRONICS_1_CHARGER": "2020-01-01",
    "GROCERY_3_ATTA": "2020-01-01",
    "GROCERY_3_PICKLE": "2020-01-01",
    "HOMECARE_1_DETERGENT": "2020-01-01",
    "HOMECARE_2_AGARBATTI": "2021-08-01",
}

LAGS = [1, 2, 7, 28, 365]

# Final submission = mean of the tightly-clustered top backtest performers
# (0.727-0.740 RMSSE), chosen over any single model per user decision after
# reviewing the backtest -- these 5 separate cleanly from the next cluster
# (MovingAvg/LightGBM at 0.784+).
ENSEMBLE_MEMBERS = ["AutoETS", "AutoCES", "AutoTheta", "AutoSARIMAX", "CatBoost_unscaled"]
ENSEMBLE_NAME = "Ensemble_top5"

# Item-level top-down median: the 4 auto-stat models (excludes CatBoost/ARIMA's
# exogenous-only variant), combined by median rather than mean at the item level.
MEDIAN_MEMBERS = ["AutoCES", "AutoETS", "AutoSARIMAX", "AutoTheta"]

# ML feature columns that are genuinely exogenous (not derived from y).
# Passed to LightGBM/CatBoost in full.
ML_EXOG_COLS = [
    "wday", "month", "year", "snap",
    "event_national", "event_cultural", "event_religious", "event_sporting",
    "vendor_forecast",
]

# Subset passed as AutoARIMA's X_df regressors (the "SARIMAX" designation).
# wday is dropped here: AutoARIMA(season_length=7) already models day-of-week
# periodicity through its own seasonal AR/differencing terms, so adding it as
# a regressor would just be redundant (same reasoning as excluding lag features).
ARIMA_EXOG_COLS = [
    "month", "year", "snap",
    "event_national", "event_cultural", "event_religious", "event_sporting",
    "vendor_forecast",
]
