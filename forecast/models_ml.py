import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from mlforecast import MLForecast

from forecast import config, features


def make_lightgbm() -> LGBMRegressor:
    return LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63, verbose=-1)


def make_catboost() -> CatBoostRegressor:
    return CatBoostRegressor(iterations=300, learning_rate=0.05, depth=6, verbose=False)


MODEL_FACTORIES = {"LightGBM": make_lightgbm, "CatBoost": make_catboost}


def compute_sample_weight(dates: pd.Series, cutoff_date: pd.Timestamp) -> pd.Series:
    """weight = 0.5 ** (years_back), years_back = floor(weeks_back / 52).
    weeks_back=0..51 (last 52 weeks before cutoff) -> weight 1.0
    weeks_back=52..103 (year before that)          -> weight 0.5
    weeks_back=104..155 (year before that)         -> weight 0.25, etc."""
    weeks_back = (cutoff_date - dates).dt.days // 7
    years_back = (weeks_back // 52).clip(lower=0)
    return 0.5 ** years_back


def compute_scale_factors(df: pd.DataFrame, cutoff_date: pd.Timestamp) -> pd.Series:
    """Trailing-365-day mean demand per id, as of cutoff_date. Falls back to the
    id's full-history mean (then to 1.0) if the trailing window is degenerate."""
    window = df[(df["ds"] > cutoff_date - pd.Timedelta(days=365)) & (df["ds"] <= cutoff_date)]
    factors = window.groupby("unique_id")["y"].mean()
    fallback = df.groupby("unique_id")["y"].mean()
    factors = factors.reindex(fallback.index)
    factors = factors.where(factors > 0, fallback)
    factors = factors.where(factors > 0, 1.0)
    return factors


def _fit_predict_one(
    item_train: pd.DataFrame,
    item_future_exog: pd.DataFrame,
    model_factory,
    scaled: bool,
    cutoff_date: pd.Timestamp,
    h: int,
) -> pd.DataFrame:
    train_df = item_train[["unique_id", "ds", "y"] + config.ML_EXOG_COLS].copy()
    train_df["weight"] = compute_sample_weight(train_df["ds"], cutoff_date)

    scale_factors = None
    if scaled:
        scale_factors = compute_scale_factors(train_df, cutoff_date)
        train_df["y"] = train_df["y"] / train_df["unique_id"].map(scale_factors)

    fcst = MLForecast(models=[model_factory()], **features.MLFORECAST_KWARGS)
    fcst.fit(train_df, static_features=[], weight_col="weight")

    future_df = item_future_exog[["unique_id", "ds"] + config.ML_EXOG_COLS]
    preds = fcst.predict(h=h, X_df=future_df)

    model_col = preds.columns[-1]
    if scaled:
        preds[model_col] = preds[model_col] * preds["unique_id"].map(scale_factors)
    preds[model_col] = preds[model_col].clip(lower=0)
    return preds


def run_ml_models(
    panel_df: pd.DataFrame, future_exog_df: pd.DataFrame, cutoff_date: pd.Timestamp, h: int
) -> pd.DataFrame:
    """One global model per item_id (pools that item's 10 stores), for each of
    LightGBM/CatBoost x scaled/unscaled -- 6 items x 2 models x 2 variants = 24 fits."""
    per_variant = {}
    for item_id in sorted(panel_df["item_id"].unique()):
        item_train = panel_df[panel_df["item_id"] == item_id]
        item_ids = item_train["unique_id"].unique().tolist()
        item_future = future_exog_df[future_exog_df["unique_id"].isin(item_ids)]

        for model_name, model_factory in MODEL_FACTORIES.items():
            for scaled in (False, True):
                col_name = f"{model_name}_{'scaled' if scaled else 'unscaled'}"
                preds = _fit_predict_one(
                    item_train, item_future, model_factory, scaled, cutoff_date, h
                )
                preds = preds.rename(columns={preds.columns[-1]: col_name})
                per_variant.setdefault(col_name, []).append(
                    preds.set_index(["unique_id", "ds"])[col_name]
                )

    combined_cols = {
        col_name: pd.concat(series_list, axis=0) for col_name, series_list in per_variant.items()
    }
    combined = pd.DataFrame(combined_cols).reset_index()
    return combined
