"""JOB 1 replicate noise floor + JOB 2 optional RF hyperparameter LOGO."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    EDWARDS_RF_N_ESTIMATORS,
    EDWARDS_SOURCE_WATER_COLS,
    EDWARDS_SOURCE_WATER_ROUND,
    PROCESSED_DIR,
    RANDOM_STATE,
    TABLES_DIR,
)


def _water_group_id(ed: pd.DataFrame, cols: list[str], prec: dict[str, int]) -> pd.Series:
    parts = []
    for c in cols:
        parts.append(ed[c].round(prec[c]).astype(str))
    return parts[0].str.cat(parts[1:], sep="|")


def source_water_group(ed: pd.DataFrame) -> pd.Series:
    if "water_group_id" in ed.columns:
        return ed["water_group_id"].astype(str)
    return _water_group_id(ed, EDWARDS_SOURCE_WATER_COLS, EDWARDS_SOURCE_WATER_ROUND)


def replicate_unit_key(ed: pd.DataFrame, sw: pd.Series) -> pd.Series:
    dose = ed["dose_mmol_l"].round(4).astype(str)
    settle = ed["settle_time_min"].apply(
        lambda x: "missing" if pd.isna(x) else str(int(round(float(x))))
    )
    return (
        sw.astype(str)
        + "|coag="
        + ed["coagulant_code"].astype(str)
        + "|dose="
        + dose
        + "|settle="
        + settle
    )


def within_group_sd(y: np.ndarray) -> float:
    if len(y) < 2:
        return float("nan")
    return float(np.std(y, ddof=1))


def job1(ed: pd.DataFrame) -> pd.DataFrame:
    y_col = "settled_turbidity_ntu"
    sw = source_water_group(ed)
    ed = ed.copy()
    ed["_sw"] = sw
    ed["_rep_unit"] = replicate_unit_key(ed, sw)

    # Within replicate unit SD
    unit_stats = (
        ed.groupby("_rep_unit", as_index=False)
        .agg(n_jars=(y_col, "size"), sd=(y_col, lambda s: within_group_sd(s.values)))
    )
    multi_unit = unit_stats[unit_stats["n_jars"] >= 2].copy()
    n_units = int(len(multi_unit))
    n_jars_in_units = int(multi_unit["n_jars"].sum())
    median_unit_sd = float(multi_unit["sd"].median())

    # Pooled within-unit variance (weighted by n-1)
    weights = multi_unit["n_jars"] - 1
    pooled_var = float(np.sum(weights * multi_unit["sd"] ** 2) / np.sum(weights))
    pooled_unit_sd = float(np.sqrt(pooled_var))

    # Within source-water SD (all 101 groups, n>=2)
    water_stats = (
        ed.groupby("_sw", as_index=False)
        .agg(n_jars=(y_col, "size"), sd=(y_col, lambda s: within_group_sd(s.values)))
    )
    n_source_waters = int(water_stats["_sw"].nunique())
    multi_water = water_stats[water_stats["n_jars"] >= 2]
    median_water_sd = float(multi_water["sd"].median())

    r2_ceiling_median = 1.0 - (median_unit_sd**2 / median_water_sd**2)
    r2_ceiling_pooled = 1.0 - (pooled_unit_sd**2 / median_water_sd**2)

    # 27 waters: n>=12 and within-water SD>1 — median LOGO r2_within_group
    high_var = water_stats[(water_stats["n_jars"] >= 12) & (water_stats["sd"] > 1)]
    logo_path = TABLES_DIR / "si_edwards_logo_mae_by_water_group.csv"
    median_logo_r2_high_var = float("nan")
    n_high_var_joined = 0
    if logo_path.exists():
        logo = pd.read_csv(logo_path)
        logo["water_group_id"] = logo["water_group_id"].astype(str)
        merged = high_var.merge(
            logo[["water_group_id", "r2_within_group"]],
            left_on="_sw",
            right_on="water_group_id",
            how="inner",
        )
        n_high_var_joined = int(len(merged))
        if len(merged) > 0:
            median_logo_r2_high_var = float(merged["r2_within_group"].median())

    rows = [
        {"metric": "n_replicate_units_ge2_jars", "value": n_units},
        {"metric": "n_jars_in_those_units", "value": n_jars_in_units},
        {"metric": "median_within_unit_sd_settled_turbidity_ntu", "value": median_unit_sd},
        {"metric": "pooled_within_unit_sd_settled_turbidity_ntu", "value": pooled_unit_sd},
        {"metric": "n_source_water_groups", "value": n_source_waters},
        {"metric": "median_within_water_sd_settled_turbidity_ntu_ge2_jars", "value": median_water_sd},
        {
            "metric": "r2_ceiling_median_unit_sd_vs_median_water_sd",
            "value": r2_ceiling_median,
        },
        {
            "metric": "r2_ceiling_pooled_unit_sd_vs_median_water_sd",
            "value": r2_ceiling_pooled,
        },
        {"metric": "n_waters_n_ge12_within_sd_gt1", "value": int(len(high_var))},
        {"metric": "n_waters_joined_to_logo_table", "value": n_high_var_joined},
        {
            "metric": "median_r2_within_group_logo_among_high_var_waters",
            "value": median_logo_r2_high_var,
        },
    ]
    return pd.DataFrame(rows)


def _metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    out = {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }
    if len(y_true) >= 2 and np.var(y_true) > 1e-12:
        out["r2"] = float(r2_score(y_true, y_pred))
    else:
        out["r2"] = float("nan")
    return out


def _logo(model_factory, X, y, groups):
    logo = LeaveOneGroupOut()
    y_pred = np.zeros_like(y, dtype=float)
    for train_idx, test_idx in logo.split(X, y, groups):
        model = model_factory()
        model.fit(X[train_idx], y[train_idx])
        y_pred[test_idx] = model.predict(X[test_idx])
    return y_pred


def prepare_xy(ed: pd.DataFrame):
    feature_cols = [
        "turbidity_ntu",
        "ph",
        "doc_mg_l",
        "toc_in_mg_l",
        "uv254_in",
        "alkalinity_mg_caco3",
        "dose_mmol_l",
        "settle_time_min",
        "coagulant_code",
    ]
    ed_model = ed.copy()
    for col in [
        "doc_mg_l",
        "toc_in_mg_l",
        "uv254_in",
        "alkalinity_mg_caco3",
        "settle_time_min",
    ]:
        ed_model[col] = ed_model[col].fillna(ed_model[col].median())
    X = ed_model[feature_cols].values
    y = ed_model["settled_turbidity_ntu"].values
    groups = source_water_group(ed_model).values
    return X, y, groups


def job2(ed: pd.DataFrame, max_seconds: float = 180.0) -> pd.DataFrame | None:
    X, y, groups = prepare_xy(ed)
    configs = [
        ("default", None),  # skip run
        ("max_features_sqrt", {"max_features": "sqrt"}),
        ("min_samples_leaf_5", {"min_samples_leaf": 5}),
    ]
    rows = []
    rows.append(
        {
            "variant": "default",
            "max_features": "default",
            "min_samples_leaf": "default",
            "n_estimators": EDWARDS_RF_N_ESTIMATORS,
            "rmse": float("nan"),
            "mae": float("nan"),
            "r2": 0.2685,
            "note": "not_rerun_known_r2",
        }
    )
    t0 = time.perf_counter()
    for name, extra in configs[1:]:
        elapsed = time.perf_counter() - t0
        if elapsed > max_seconds:
            return None

        def factory(extra=extra):
            kw = dict(
                n_estimators=EDWARDS_RF_N_ESTIMATORS,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            kw.update(extra)
            return RandomForestRegressor(**kw)

        y_hat = _logo(factory, X, y, groups)
        m = _metrics(y, y_hat)
        rows.append(
            {
                "variant": name,
                "max_features": extra.get("max_features", "default"),
                "min_samples_leaf": extra.get("min_samples_leaf", "default"),
                "n_estimators": EDWARDS_RF_N_ESTIMATORS,
                **m,
                "note": "logo_cv",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / "edwards_clean.parquet"
    ed = pd.read_parquet(path)

    df1 = job1(ed)
    out1 = TABLES_DIR / "si_edwards_replicate_noise.csv"
    df1.to_csv(out1, index=False)

    print("=" * 60)
    print("JOB 1 — Edwards replicate noise floor")
    print("=" * 60)
    for _, r in df1.iterrows():
        v = r["value"]
        if isinstance(v, float) and not np.isnan(v):
            print(f"  {r['metric']}: {v:.6g}")
        else:
            print(f"  {r['metric']}: {v}")

    print()
    print("=" * 60)
    print("JOB 2 — RF hyperparameter LOGO (seed 42, 300 trees)")
    print("=" * 60)
    t_start = time.perf_counter()
    df2 = job2(ed, max_seconds=180.0)
    if df2 is None:
        print("  SKIPPED: would exceed 3 minute budget during hyperparameter runs.")
    else:
        out2 = TABLES_DIR / "si_edwards_rf_hyperparams_logo.csv"
        df2.to_csv(out2, index=False)
        for _, r in df2.iterrows():
            print(f"  variant={r['variant']}")
            if r.get("note") == "not_rerun_known_r2":
                print(f"    R2={r['r2']:.6g} (known, not rerun)")
            else:
                print(f"    RMSE={r['rmse']:.6g}  MAE={r['mae']:.6g}  R2={r['r2']:.6g}")
        print(f"  total_job2_seconds: {time.perf_counter() - t_start:.2f}")


if __name__ == "__main__":
    main()
