"""Recompute Edwards PLS without treating coagulant_code as a continuous feature.

Tree models in Table 3 keep the integer code (they split on it). PLS uses the
eight continuous inputs only. Also dumps unique Using TOC coagulant codes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    EDWARDS_PRIMARY_CV_PROTOCOL,
    EDWARDS_SOURCE_WATER_COLS,
    EDWARDS_SOURCE_WATER_ROUND,
    N_FOLDS,
    PROCESSED_DIR,
    RANDOM_STATE,
    TABLES_DIR,
)
from edwards_logo_alt_learners import (  # noqa: E402
    IMPUTE_MEDIAN_COLS,
    PLS_FEATURE_COLS,
    _leave_one_group_pls_predictions,
    _water_group_id,
)
from run_pipeline import _pls_fold_predict  # noqa: E402


def _metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _cv_pls(X, y, n_folds: int = N_FOLDS, n_components: int = 8):
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    y_pred = np.zeros_like(y, dtype=float)
    for train_idx, test_idx in kf.split(X):
        y_pred[test_idx] = _pls_fold_predict(
            X[train_idx], y[train_idx], X[test_idx], n_components=n_components
        )
    return y_pred


def main() -> None:
    parquet_path = PROCESSED_DIR / "edwards_clean.parquet"
    ed = pd.read_parquet(parquet_path)
    for col in IMPUTE_MEDIAN_COLS:
        ed[col] = ed[col].fillna(ed[col].median())

    codes = (
        ed["coagulant_code"]
        .value_counts()
        .rename_axis("coagulant_code")
        .reset_index(name="n_jars")
        .sort_values("coagulant_code")
    )
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    codes_path = TABLES_DIR / "si_edwards_coagulant_codes.csv"
    codes.to_csv(codes_path, index=False)
    print("Unique coagulant codes:")
    print(codes.to_string(index=False))

    if "water_group_id" in ed.columns:
        groups = ed["water_group_id"].astype(str).values
    else:
        groups = _water_group_id(
            ed, list(EDWARDS_SOURCE_WATER_COLS), dict(EDWARDS_SOURCE_WATER_ROUND)
        ).values

    X_pls = ed[PLS_FEATURE_COLS].values
    y = ed["settled_turbidity_ntu"].values.astype(float)

    y_logo = _leave_one_group_pls_predictions(X_pls, y, groups, n_components=8)
    y_rand = _cv_pls(X_pls, y, n_folds=N_FOLDS, n_components=8)
    m_logo = _metrics(y, y_logo)
    m_rand = _metrics(y, y_rand)
    print(f"PLS LOGO (8 continuous): RMSE={m_logo['rmse']:.6f} MAE={m_logo['mae']:.6f} R2={m_logo['r2']:.6f}")
    print(f"PLS random 5-fold (8 continuous): RMSE={m_rand['rmse']:.6f} MAE={m_rand['mae']:.6f} R2={m_rand['r2']:.6f}")

    t3_path = TABLES_DIR / "table3_edwards_cv_metrics.csv"
    t3 = pd.read_csv(t3_path)
    logo_mask = (t3["cv_protocol"] == EDWARDS_PRIMARY_CV_PROTOCOL) & (t3["model"] == "PLSR")
    rand_mask = (t3["cv_protocol"] == "random_5fold") & (t3["model"] == "PLSR")
    t3.loc[logo_mask, ["rmse", "mae", "r2"]] = [m_logo["rmse"], m_logo["mae"], m_logo["r2"]]
    t3.loc[rand_mask, ["rmse", "mae", "r2"]] = [m_rand["rmse"], m_rand["mae"], m_rand["r2"]]
    t3.to_csv(t3_path, index=False)
    print(f"Updated PLS rows in {t3_path}")

    si_path = TABLES_DIR / "si_edwards_logo_alt_learners.csv"
    si = pd.read_csv(si_path)
    si_mask = si["model"] == "PLSR"
    si.loc[si_mask, ["rmse", "mae", "r2"]] = [m_logo["rmse"], m_logo["mae"], m_logo["r2"]]
    si.to_csv(si_path, index=False)
    print(f"Updated PLS row in {si_path}")


if __name__ == "__main__":
    main()
