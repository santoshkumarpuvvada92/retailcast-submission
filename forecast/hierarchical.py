import pandas as pd

from forecast import config, models_stat

# Calendar-only columns: identical across every store for a given ds, so
# pooling is just "keep one copy" rather than a real aggregation.
_CALENDAR_COLS = [
    "month", "year", "event_national", "event_cultural", "event_religious", "event_sporting",
]


def build_item_level_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Aggregates the store-level training panel up to one series per item_id.
    y and vendor_forecast are additive (summed across the item's 10 stores);
    snap is pooled as the fraction of those stores under an active SNAP state
    that day (an item spans 3 states with independent SNAP calendars, so a
    single 0/1 flag doesn't carry over); calendar columns are identical across
    stores already and just need one copy."""
    agg_kwargs = {
        "y": ("y", "sum"),
        "vendor_forecast": ("vendor_forecast", "sum"),
        "snap": ("snap", "mean"),
        **{c: (c, "first") for c in _CALENDAR_COLS},
    }
    agg = panel.groupby(["item_id", "ds"]).agg(**agg_kwargs).reset_index()
    agg = agg.rename(columns={"item_id": "unique_id"})
    return agg.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def build_item_level_future_exog(future_exog: pd.DataFrame, id_item_map: pd.Series) -> pd.DataFrame:
    """Same pooling as build_item_level_panel, applied to the future
    (horizon) exog frame so train-time and predict-time features match."""
    df = future_exog.copy()
    df["item_id"] = df["unique_id"].map(id_item_map)
    agg_kwargs = {
        "vendor_forecast": ("vendor_forecast", "sum"),
        "snap": ("snap", "mean"),
        **{c: (c, "first") for c in _CALENDAR_COLS},
    }
    agg = df.groupby(["item_id", "ds"]).agg(**agg_kwargs).reset_index()
    agg = agg.rename(columns={"item_id": "unique_id"})
    return agg.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def fit_item_level_stat_models(
    item_panel: pd.DataFrame, item_future_exog: pd.DataFrame, h: int
) -> pd.DataFrame:
    """Fits the exact same stat-model suite used at the store level
    (models_stat.build_stat_forecast) on the 6 item-level series."""
    train_cols = models_stat.stat_train_columns()
    exog_cols = models_stat.stat_exog_columns()
    sf = models_stat.build_stat_forecast()
    return sf.forecast(h=h, df=item_panel[train_cols], X_df=item_future_exog[exog_cols])


def disaggregate(
    item_forecasts: pd.DataFrame,
    bottom_level_forecasts: pd.DataFrame,
    id_item_map: pd.Series,
    model_cols: list,
    ensemble_col: str,
) -> pd.DataFrame:
    """Top-down 'forecast proportions' reconciliation: splits each item's
    forecast across its stores using that store's share of the *bottom-level*
    ensemble forecast on that same day, so day-of-week/store-level patterns
    still come through despite the top-level model only seeing the item total.
    Falls back to an equal split across the item's stores on any day where
    every one of them has a (clipped-at-0) ensemble forecast of exactly 0."""
    bottom = bottom_level_forecasts[["unique_id", "ds", ensemble_col]].copy()
    bottom["item_id"] = bottom["unique_id"].map(id_item_map)
    bottom["clipped"] = bottom[ensemble_col].clip(lower=0)

    item_totals = bottom.groupby(["item_id", "ds"])["clipped"].sum().rename("item_total")
    bottom = bottom.merge(item_totals, on=["item_id", "ds"])

    n_stores_per_item = bottom.groupby("item_id")["unique_id"].nunique()
    bottom["equal_share"] = bottom["item_id"].map(1.0 / n_stores_per_item)

    bottom["share"] = bottom["clipped"] / bottom["item_total"]
    bottom["share"] = bottom["share"].where(bottom["item_total"] > 0, bottom["equal_share"])

    item_fc = item_forecasts.rename(columns={"unique_id": "item_id"})
    merged = bottom[["unique_id", "ds", "item_id", "share"]].merge(
        item_fc, on=["item_id", "ds"], how="left"
    )

    out = merged[["unique_id", "ds"]].copy()
    for col in model_cols:
        out[f"TopDown_{col}"] = merged[col] * merged["share"]
    return out
