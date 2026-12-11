"""Leave-one-group-out CV for Edwards alt learners (LightGBM, GBM, PLS)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    EDWARDS_PRIMARY_CV_PROTOCOL,
    EDWARDS_SOURCE_WATER_COLS,
    EDWARDS_SOURCE_WATER_ROUND,
    PROCESSED_DIR,
    RANDOM_STATE,
    TABLES_DIR,
)

FEATURE_COLS = [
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
# Integer coagulant codes are categorical (equivalent-weight labels), not a
# continuous scale. Tree models may split on them; PLS must not.
PLS_FEATURE_COLS = [c for c in FEATURE_COLS if c != "coagulant_code"]

IMPUTE_MEDIAN_COLS = [
    "doc_mg_l",
    "toc_in_mg_l",
    "uv254_in",
    "alkalinity_mg_caco3",
    "settle_time_min",
]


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


def _water_group_id(ed: pd.DataFrame, cols: list[str], prec: dict[str, int]) -> pd.Series:
    parts = []
    for c in cols:
        parts.append(ed[c].round(prec[c]).astype(str))
    return parts[0].str.cat(parts[1:], sep="|")


def _leave_one_group_cv_predictions(model_factory, X, y, groups):
    groups = np.asarray(groups)
    logo = LeaveOneGroupOut()
    y_pred = np.zeros_like(y, dtype=float)
    for train_idx, test_idx in logo.split(X, y, groups):
        model = model_factory()
        model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[test_idx])
        y_pred[test_idx] = np.ravel(pred)
    return y_pred


def _leave_one_group_pls_predictions(X, y, groups, n_components: int = 8):
    """LOGO PLS on continuous features only (coagulant type excluded)."""
    groups = np.asarray(groups)
    logo = LeaveOneGroupOut()
    y_pred = np.zeros_like(y, dtype=float)
    n_comp = max(1, min(n_components, X.shape[1]))
    for train_idx, test_idx in logo.split(X, y, groups):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_te = scaler.transform(X[test_idx])
        n_fold = min(n_comp, X_tr.shape[0] - 1, X_tr.shape[1])
        pls = PLSRegression(n_components=max(1, n_fold))
        pls.fit(X_tr, y[train_idx])
        y_pred[test_idx] = pls.predict(X_te).ravel()
    return y_pred


def prepare_edwards() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    parquet_path = PROCESSED_DIR / "edwards_clean.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Missing parquet: {parquet_path}")

    ed = pd.read_parquet(parquet_path)
    ed_model = ed.copy()
    for col in IMPUTE_MEDIAN_COLS:
        ed_model[col] = ed_model[col].fillna(ed_model[col].median())

    if "water_group_id" in ed_model.columns:
        groups = ed_model["water_group_id"].astype(str).values
    else:
        groups = _water_group_id(
            ed_model, EDWARDS_SOURCE_WATER_COLS, EDWARDS_SOURCE_WATER_ROUND
        ).values

    X = ed_model[FEATURE_COLS].values
    X_pls = ed_model[PLS_FEATURE_COLS].values
    y = ed_model["settled_turbidity_ntu"].values.astype(float)
    return X, X_pls, y, groups


def main() -> None:
    X, X_pls, y, groups = prepare_edwards()
    n_groups = int(pd.Series(groups).nunique())
    protocol = EDWARDS_PRIMARY_CV_PROTOCOL

    def lgbm_factory():
        return LGBMRegressor(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            verbosity=-1,
        )

    def gbm_factory():
        return GradientBoostingRegressor(n_estimators=300, random_state=RANDOM_STATE)

    rows = []
    for model_name, y_hat in [
        ("LightGBM", _leave_one_group_cv_predictions(lgbm_factory, X, y, groups)),
        ("GradientBoosting", _leave_one_group_cv_predictions(gbm_factory, X, y, groups)),
        ("PLSR", _leave_one_group_pls_predictions(X_pls, y, groups, n_components=8)),
    ]:
        m = _metrics(y, y_hat)
        rows.append(
            {
                "cv_protocol": protocol,
                "model": model_name,
                "n_groups": n_groups,
                **m,
            }
        )
        print(
            f"{model_name} LOGO: RMSE={m['rmse']:.6f} MAE={m['mae']:.6f} R2={m['r2']:.6f}"
        )

    out_path = TABLES_DIR / "si_edwards_logo_alt_learners.csv"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
