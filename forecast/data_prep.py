import os

import pandas as pd

# event_type_1's only observed values (event_type_2/event_name_2 are always
# NaN in this dataset, and event_name_1 is high-cardinality/thin, so both are
# dropped). One-hot encoded to numeric flags rather than kept as a category
# dtype: CatBoost's sklearn wrapper's `cat_features` constructor arg breaks
# scikit-learn's clone() (identity check on constructor params), which
# mlforecast relies on internally, so all exogenous features are kept numeric.
EVENT_TYPES = ["National", "Cultural", "Religious", "Sporting"]

_CAL_COLS = [
    "d", "date", "wday", "month", "year",
    "event_name_1", "event_type_1", "event_name_2", "event_type_2",
    "snap_MH", "snap_KA", "snap_TN",
]


def _collapse_snap(df: pd.DataFrame) -> pd.DataFrame:
    """Each row only ever sees its own state's SNAP flag (mirrors the M5 convention)."""
    snap_by_state = {"MH": "snap_MH", "KA": "snap_KA", "TN": "snap_TN"}
    df = df.copy()
    df["snap"] = 0
    for state, col in snap_by_state.items():
        mask = df["state_id"] == state
        df.loc[mask, "snap"] = df.loc[mask, col]
    return df.drop(columns=["snap_MH", "snap_KA", "snap_TN"])


def _encode_events(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for event_type in EVENT_TYPES:
        df[f"event_{event_type.lower()}"] = (df["event_type_1"] == event_type).astype(int)
    return df.drop(columns=["event_name_1", "event_type_1", "event_name_2", "event_type_2"])


def _apply_item_cutoffs(df: pd.DataFrame) -> pd.DataFrame:
    from forecast import config

    keep = pd.Series(True, index=df.index)
    for item_id, start_date in config.ITEM_CUTOFFS.items():
        mask = df["item_id"] == item_id
        keep &= ~(mask & (df["date"] < pd.Timestamp(start_date)))
    return df[keep].copy()


def _melt_sales(data_dir: str) -> pd.DataFrame:
    """Long panel built directly from sales_train.csv + calendar.csv (in-memory
    equivalent of the eda/01_build_long.py reshape, minus the sell_prices merge
    -- sell_price is never used as a model feature downstream)."""
    sales = pd.read_csv(os.path.join(data_dir, "sales_train.csv"))
    calendar = pd.read_csv(os.path.join(data_dir, "calendar.csv"))

    day_cols = [c for c in sales.columns if c.startswith("d_")]
    long_df = sales.melt(
        id_vars=["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"],
        value_vars=day_cols,
        var_name="d",
        value_name="units",
    )
    long_df["day_idx"] = long_df["d"].str.split("_").str[1].astype(int)

    long_df = long_df.merge(calendar[_CAL_COLS], on="d", how="left")
    long_df["date"] = pd.to_datetime(long_df["date"])
    return long_df


def load_base_panel(data_dir: str) -> pd.DataFrame:
    df = _melt_sales(data_dir)
    vendor = pd.read_csv(os.path.join(data_dir, "vendor_signal.csv"))
    df = df.merge(vendor, on=["id", "d"], how="left")
    df = _collapse_snap(df)
    df = _encode_events(df)
    return df


def build_modeling_panel(data_dir: str, cutoff_d: int | None = None) -> pd.DataFrame:
    """Long panel with per-item history cutoffs applied, renamed to Nixtla's
    unique_id/ds/y convention. cutoff_d restricts training data to d_idx<=cutoff_d
    (used for the backtest split; None keeps all history through d_1913)."""
    df = load_base_panel(data_dir)
    df = _apply_item_cutoffs(df)
    if cutoff_d is not None:
        df = df[df["day_idx"] <= cutoff_d]
    df = df.rename(columns={"id": "unique_id", "date": "ds", "units": "y"})
    return df.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def _id_state_map(data_dir: str) -> pd.DataFrame:
    sales = pd.read_csv(
        os.path.join(data_dir, "sales_train.csv"), usecols=["id", "state_id", "item_id"]
    )
    return sales.drop_duplicates()


def build_future_exog(data_dir: str, ids: list[str], d_start: int, d_end: int) -> pd.DataFrame:
    """Exogenous frame for the given ids over [d_start, d_end] (inclusive d-index),
    carrying calendar/snap/vendor_forecast/event features for use as X_df at
    prediction time. Sourced directly from calendar.csv + vendor_signal.csv since
    those cover the full horizon (sales_train.csv does not, by construction)."""
    calendar = pd.read_csv(os.path.join(data_dir, "calendar.csv"))
    calendar["day_idx"] = calendar["d"].str.replace("d_", "", regex=False).astype(int)
    calendar = calendar[(calendar["day_idx"] >= d_start) & (calendar["day_idx"] <= d_end)].copy()
    calendar["date"] = pd.to_datetime(calendar["date"])

    vendor = pd.read_csv(os.path.join(data_dir, "vendor_signal.csv"))
    vendor = vendor[vendor["id"].isin(ids)]

    id_state = _id_state_map(data_dir)
    id_state = id_state[id_state["id"].isin(ids)]

    frame = id_state.assign(key=1).merge(calendar.assign(key=1), on="key").drop(columns="key")
    frame = frame.merge(vendor, on=["id", "d"], how="left")
    frame = _collapse_snap(frame)
    frame = _encode_events(frame)
    frame = frame.rename(columns={"id": "unique_id", "date": "ds"})
    return frame.sort_values(["unique_id", "ds"]).reset_index(drop=True)
