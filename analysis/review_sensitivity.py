"""Reviewer-driven sensitivity checks on existing data (no new datasets, seed 42).

Edwards: log-scale and 2 NTU threshold metrics under the primary one-hot LOGO and
random five-fold protocols, random-CV seed spread, paired cluster bootstrap of the
random-minus-LOGO gap and of model-minus-dummy RMSE, and a fold-identity check of
the fingerprint + coagulant grouping. CoagOpt: turbidity-only classifier contrast.
Replica: dose-level support by scenario and transfer metrics on seen dose levels.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold

from config import (
    EDWARDS_RF_N_ESTIMATORS,
    LOGO_CLUSTER_BOOTSTRAP_B,
    PROCESSED_DIR,
    RANDOM_STATE,
    TABLES_DIR,
)
from run_pipeline import (
    NUMERIC_FEATURE_COLS,
    _leave_one_group_cv_onehot,
    _leave_one_group_mean_baseline,
    _onehot_fold_xy,
)

THRESHOLD_NTU = 2.0
N_RANDOM_SEEDS = 20


def _rf():
    return RandomForestRegressor(
        n_estimators=EDWARDS_RF_N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1
    )


def _random_cv_onehot(X_num, codes, y, seed):
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    pred = np.zeros_like(y, dtype=float)
    for tr, te in kf.split(X_num):
        X_tr, X_te, _ = _onehot_fold_xy(X_num, codes, tr, te)
        pred[te] = _rf().fit(X_tr, y[tr]).predict(X_te)
    return pred


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def _metric_row(protocol, y, pred):
    obs_hi = y >= THRESHOLD_NTU
    pred_hi = pred >= THRESHOLD_NTU
    return {
        "protocol": protocol,
        "r2_raw": float(r2_score(y, pred)),
        "rmse_raw": _rmse(y, pred),
        "r2_log1p": float(r2_score(np.log1p(y), np.log1p(np.clip(pred, 0, None)))),
        "spearman": float(spearmanr(y, pred).statistic),
        "threshold_ntu": THRESHOLD_NTU,
        "acc_threshold": float(accuracy_score(obs_hi, pred_hi)),
        "balanced_acc_threshold": float(balanced_accuracy_score(obs_hi, pred_hi)),
        "majority_class_acc": float(max(obs_hi.mean(), 1 - obs_hi.mean())),
    }


def edwards(out: dict) -> None:
    ed = pd.read_parquet(PROCESSED_DIR / "edwards_clean.parquet")
    X_num = ed[NUMERIC_FEATURE_COLS].to_numpy()
    codes = ed["coagulant_code"].to_numpy()
    y = ed["settled_turbidity_ntu"].to_numpy(dtype=float)
    g = ed["water_group_id"].to_numpy()

    y_logo = _leave_one_group_cv_onehot(_rf, X_num, codes, y, g)
    y_dummy = _leave_one_group_mean_baseline(y, g)
    rand_preds = {s: _random_cv_onehot(X_num, codes, y, s) for s in range(N_RANDOM_SEEDS)}
    y_rand = rand_preds[RANDOM_STATE] if RANDOM_STATE in rand_preds else _random_cv_onehot(
        X_num, codes, y, RANDOM_STATE
    )

    rows = [
        _metric_row("LOGO (primary, one-hot)", y, y_logo),
        _metric_row("Random five-fold (seed 42, one-hot)", y, y_rand),
        _metric_row("LOGO fold-specific training-mean dummy", y, y_dummy),
    ]
    pd.DataFrame(rows).to_csv(TABLES_DIR / "si_edwards_metric_scale.csv", index=False)

    seed_r2 = np.array([r2_score(y, p) for p in rand_preds.values()])
    seed_log = np.array(
        [r2_score(np.log1p(y), np.log1p(np.clip(p, 0, None))) for p in rand_preds.values()]
    )

    groups = pd.unique(g)
    idx_by_group = {k: np.flatnonzero(g == k) for k in groups}
    rng = np.random.default_rng(RANDOM_STATE)
    gap_raw, gap_log, d_rmse = [], [], []
    for _ in range(LOGO_CLUSTER_BOOTSTRAP_B):
        pick = rng.choice(groups, size=len(groups), replace=True)
        idx = np.concatenate([idx_by_group[k] for k in pick])
        yy = y[idx]
        if np.var(yy) <= 0:
            continue
        gap_raw.append(r2_score(yy, y_rand[idx]) - r2_score(yy, y_logo[idx]))
        gap_log.append(
            r2_score(np.log1p(yy), np.log1p(np.clip(y_rand[idx], 0, None)))
            - r2_score(np.log1p(yy), np.log1p(np.clip(y_logo[idx], 0, None)))
        )
        d_rmse.append(_rmse(yy, y_logo[idx]) - _rmse(yy, y_dummy[idx]))

    def _ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    boot = {
        "B": LOGO_CLUSTER_BOOTSTRAP_B,
        "gap_r2_raw_point": float(r2_score(y, y_rand) - r2_score(y, y_logo)),
        "gap_r2_raw_ci": _ci(gap_raw),
        "gap_r2_log1p_point": rows[1]["r2_log1p"] - rows[0]["r2_log1p"],
        "gap_r2_log1p_ci": _ci(gap_log),
        "rmse_model_minus_dummy_point": rows[0]["rmse_raw"] - rows[2]["rmse_raw"],
        "rmse_model_minus_dummy_ci": _ci(d_rmse),
        "share_boot_model_better_than_dummy": float(np.mean(np.array(d_rmse) < 0)),
        "random_cv_r2_raw_seeds_min_max": [float(seed_r2.min()), float(seed_r2.max())],
        "random_cv_r2_log1p_seeds_min_max": [float(seed_log.min()), float(seed_log.max())],
        "n_random_seeds": N_RANDOM_SEEDS,
    }
    pd.DataFrame([boot]).to_csv(TABLES_DIR / "si_edwards_gap_bootstrap.csv", index=False)
    out["edwards_metric_scale"] = rows
    out["edwards_gap_bootstrap"] = boot

    g_coag = (ed["water_group_id"] + "|coag=" + ed["coagulant_code"].astype(str)).to_numpy()
    y_logo_coag = _leave_one_group_cv_onehot(_rf, X_num, codes, y, g_coag)
    n_coag = ed.groupby("water_group_id")["coagulant_code"].nunique()
    multi = ed["water_group_id"].map(n_coag).to_numpy() > 1
    sse_p = (y - y_logo) ** 2
    sse_c = (y - y_logo_coag) ** 2
    out["edwards_fingerprint_plus_coagulant_check"] = {
        "n_groups": int(pd.Series(g_coag).nunique()),
        "pooled_r2_primary": float(r2_score(y, y_logo)),
        "pooled_r2_plus_coag": float(r2_score(y, y_logo_coag)),
        "n_jars_single_coag_fingerprints": int((~multi).sum()),
        "max_abs_pred_diff_single_coag": float(np.max(np.abs(y_logo - y_logo_coag)[~multi])),
        "n_fingerprints_multi_coag": int((n_coag > 1).sum()),
        "n_jars_multi_coag_fingerprints": int(multi.sum()),
        "sse_primary_multi": float(sse_p[multi].sum()),
        "sse_plus_coag_multi": float(sse_c[multi].sum()),
        "sse_primary_single": float(sse_p[~multi].sum()),
        "sse_plus_coag_single": float(sse_c[~multi].sum()),
    }


def coagopt(out: dict) -> None:
    opt = pd.read_parquet(PROCESSED_DIR / "naiades_min_dose.parquet")
    y = opt["min_dose_class"].astype(str).to_numpy()
    rows = []
    for label, cols in (("T_in only", ["turb_in"]), ("T_in, pH, conductivity", ["turb_in", "pH", "conduct"])):
        X = opt[cols].to_numpy()
        accs, f1s = [], []
        for seed in range(10):
            kf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE + seed)
            pred = np.empty_like(y, dtype=object)
            for tr, te in kf.split(X, y):
                m = RandomForestClassifier(300, random_state=RANDOM_STATE, n_jobs=-1)
                pred[te] = m.fit(X[tr], y[tr]).predict(X[te])
            accs.append(accuracy_score(y, pred))
            f1s.append(f1_score(y, pred, average="macro", zero_division=0))
        rows.append({"features": label, "n": len(y), "accuracy": float(np.mean(accs)), "macro_f1": float(np.mean(f1s))})
    pd.DataFrame(rows).to_csv(TABLES_DIR / "si_coagopt_classifier_feature_contrast.csv", index=False)
    out["coagopt_feature_contrast"] = rows


def replica(out: dict) -> None:
    df = pd.read_parquet(PROCESSED_DIR / "replica_clean.parquet")
    feats = ["turbidity_in", "ph_in", "conductivity_in"]
    df["dose_level"] = df["coagulantDosage"].round(4)
    table = pd.crosstab(df["dose_level"], df["scenario"]).reindex(
        columns=["normalOperation", "extremeEvents", "accidentalEvents"], fill_value=0
    )
    table.to_csv(TABLES_DIR / "si_replica_dose_levels_by_scenario.csv")
    train = df[df["scenario"] == "normalOperation"]
    seen = set(train["dose_level"])
    m = RandomForestRegressor(200, random_state=RANDOM_STATE, n_jobs=-1).fit(
        train[feats], train["coagulantDosage"]
    )
    med = float(train["coagulantDosage"].median())
    rows = []
    for sc in ("extremeEvents", "accidentalEvents"):
        test = df[df["scenario"] == sc]
        for subset, mask in (("all rows", np.ones(len(test), bool)), ("seen dose levels", test["dose_level"].isin(seen).to_numpy())):
            t = test[mask]
            yt = t["coagulantDosage"].to_numpy()
            p = m.predict(t[feats])
            rows.append(
                {
                    "test_scenario": sc,
                    "subset": subset,
                    "n": int(len(t)),
                    "share_of_test_rows": float(mask.mean()),
                    "r2": float(r2_score(yt, p)),
                    "rmse": _rmse(yt, p),
                    "mae": float(np.mean(np.abs(yt - p))),
                    "rmse_median": _rmse(yt, np.full(len(yt), med)),
                    "mae_median": float(np.mean(np.abs(yt - med))),
                }
            )
    pd.DataFrame(rows).to_csv(TABLES_DIR / "si_replica_transfer_seen_levels.csv", index=False)
    out["replica_dose_levels"] = table.to_dict()
    out["replica_seen_level_transfer"] = rows


def main() -> None:
    out: dict = {}
    coagopt(out)
    replica(out)
    edwards(out)
    path = TABLES_DIR / "review_sensitivity_summary.json"
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
