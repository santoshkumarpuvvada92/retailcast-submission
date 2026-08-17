#!/usr/bin/env python3
"""
pipeline.py -- RetailCast India submission pipeline.

Top-down hierarchical ensemble: bottom-level (60 store x item series) stat +
CatBoost ensemble for the disaggregation shares, item-level (6 series) stat
ensemble for the production forecast total. See README.md for the full
methodology and forecast/config.py for exact model/feature configuration.

Usage:
    python3 pipeline.py --data ../data --out submission.csv
"""
import argparse
import os
import time

import pandas as pd

from forecast import config, data_prep, hierarchical, models_ml, models_stat


def resolve_data_dir(explicit: str | None, here: str) -> str:
    if explicit:
        return explicit
    sibling = os.path.join(here, os.pardir, "data")
    if os.path.isdir(sibling):
        return sibling
    return os.path.join(here, "data")


def compute_forecast(data_dir: str) -> pd.DataFrame:
    panel = data_prep.build_modeling_panel(data_dir)
    all_ids = panel["unique_id"].unique().tolist()
    cutoff_date = panel["ds"].max()
    id_item_map = panel[["unique_id", "item_id"]].drop_duplicates().set_index("unique_id")["item_id"]
    print(f"Training rows: {len(panel)}, series: {len(all_ids)}")

    d_start = panel["day_idx"].max() + 1
    d_end = d_start + config.HORIZON - 1
    future_exog = data_prep.build_future_exog(data_dir, all_ids, d_start, d_end)

    print("\n=== Fitting ensemble members: stat models ===")
    t1 = time.time()
    stat_train = panel[models_stat.stat_train_columns()]
    stat_exog = future_exog[models_stat.stat_exog_columns()]
    sf = models_stat.build_stat_forecast()
    stat_forecasts = sf.forecast(h=config.HORIZON, df=stat_train, X_df=stat_exog)
    print(f"stat models done in {time.time()-t1:.1f}s")

    print("\n=== Fitting ensemble members: ML models ===")
    t2 = time.time()
    ml_forecasts = models_ml.run_ml_models(panel, future_exog, cutoff_date, config.HORIZON)
    print(f"ML models done in {time.time()-t2:.1f}s")

    all_forecasts = stat_forecasts.merge(ml_forecasts, on=["unique_id", "ds"], how="inner")
    all_forecasts[config.ENSEMBLE_NAME] = all_forecasts[config.ENSEMBLE_MEMBERS].mean(axis=1)

    print("\n=== [Top-down] Fitting item-level stat models (6 series, pooled exog) ===")
    t3 = time.time()
    item_panel = hierarchical.build_item_level_panel(panel)
    item_future_exog = hierarchical.build_item_level_future_exog(future_exog, id_item_map)
    item_forecasts = hierarchical.fit_item_level_stat_models(item_panel, item_future_exog, config.HORIZON)
    print(f"item-level stat models done in {time.time()-t3:.1f}s")

    item_forecasts["MedianStat4"] = item_forecasts[config.MEDIAN_MEMBERS].median(axis=1)

    print("\n=== [Top-down] Disaggregating MedianStat4 via bottom-level Ensemble_top5 shares ===")
    topdown_shares = hierarchical.disaggregate(
        item_forecasts, all_forecasts, id_item_map, ["MedianStat4"], config.ENSEMBLE_NAME
    )
    all_forecasts = all_forecasts.merge(topdown_shares, on=["unique_id", "ds"], how="inner")

    production_col = "TopDown_MedianStat4"
    ensemble_total = all_forecasts[config.ENSEMBLE_NAME].clip(lower=0).sum()
    topdown_total = all_forecasts[production_col].clip(lower=0).sum()
    print(f"\nSanity check -- total forecasted volume: {config.ENSEMBLE_NAME}={ensemble_total:.0f}, "
          f"{production_col}={topdown_total:.0f} (ratio={topdown_total/ensemble_total:.3f})")

    final = all_forecasts[["unique_id", "ds", production_col]].copy()
    final = final.sort_values(["unique_id", "ds"])
    final["h"] = final.groupby("unique_id").cumcount() + 1
    final["F"] = "F" + final["h"].astype(str)

    wide = final.pivot(index="unique_id", columns="F", values=production_col)
    f_cols = [f"F{i}" for i in range(1, config.HORIZON + 1)]
    wide = wide[f_cols].clip(lower=0)
    return wide.reset_index().rename(columns={"unique_id": "id"})


def main(data_dir: str, out_path: str) -> None:
    t0 = time.time()
    wide = compute_forecast(data_dir)

    sample_sub = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"))
    wide = sample_sub[["id"]].merge(wide, on="id", how="left")

    f_cols = [f"F{i}" for i in range(1, config.HORIZON + 1)]
    assert wide.shape[0] == 60, f"expected 60 rows, got {wide.shape[0]}"
    assert wide[f_cols].isna().sum().sum() == 0, "missing forecast values"

    wide.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}, shape={wide.shape}")
    print(f"Total elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=os.path.join(here, "submission.csv"))
    args = ap.parse_args()
    main(resolve_data_dir(args.data, here), args.out)
