"""Second-round reviewer checks on existing data (no new datasets, seed 42).

Edwards: paired cluster-bootstrap contrasts of the primary one-hot LOGO forest
against fold-specific training-median predictions on log, absolute-error, rank,
and 2 NTU threshold scales; within-fingerprint rank and offset-corrected skill;
metrics stratified by single- versus multi-coagulant fingerprints; LOGO refit
within the aluminium-like (297, 333) and ferric-like (162, 270) code sets.
Replica: forward transfer of outlet turbidity from inlet quality and coagulant
dose (normal -> extreme / accidental) and sheet-level cluster bootstrap of model
minus training-median RMSE for the dose and outlet-turbidity tasks.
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import KFold, LeaveOneGroupOut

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
AL_CODES = (297, 333)
FE_CODES = (162, 270)
REPLICA_DOSE_FEATS = ["turbidity_in", "ph_in", "conductivity_in"]
REPLICA_FWD_FEATS = ["turbidity_in", "ph_in", "conductivity_in", "coagulantDosage"]


def _rf(n=EDWARDS_RF_N_ESTIMATORS):
    return RandomForestRegressor(n_estimators=n, random_state=RANDOM_STATE, n_jobs=-1)


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def _mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def _r2log(y, p):
    return float(r2_score(np.log1p(y), np.log1p(np.clip(p, 0, None))))


def _ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def _logo_median_baseline(y, groups):
    y = np.asarray(y, dtype=float)
    out = np.zeros_like(y)
    for tr, te in LeaveOneGroupOut().split(y, y, groups):
        out[te] = float(np.median(y[tr]))
    return out


def _within_group(y, p, g, min_n=3):
    rho, r2c = {}, {}
    for k in pd.unique(g):
        m = g == k
        if m.sum() < min_n or np.var(y[m]) <= 0:
            continue
        if np.ptp(p[m]) > 1e-6:
            rho[k] = float(spearmanr(y[m], p[m]).statistic)
        r2c[k] = float(r2_score(y[m], p[m] - p[m].mean() + y[m].mean()))
    return rho, r2c


def edwards(out: dict) -> None:
    ed = pd.read_parquet(PROCESSED_DIR / "edwards_clean.parquet")
    X_num = ed[NUMERIC_FEATURE_COLS].to_numpy()
    codes = ed["coagulant_code"].to_numpy()
    y = ed["settled_turbidity_ntu"].to_numpy(dtype=float)
    g = ed["water_group_id"].to_numpy()

    y_logo = _leave_one_group_cv_onehot(_rf, X_num, codes, y, g)
    y_mean = _leave_one_group_mean_baseline(y, g)
    y_med = _logo_median_baseline(y, g)
    hi = y >= THRESHOLD_NTU

    point = {
        "r2_log1p_model": _r2log(y, y_logo),
        "r2_log1p_median_dummy": _r2log(y, y_med),
        "mae_model": _mae(y, y_logo),
        "mae_median_dummy": _mae(y, y_med),
        "spearman_model": float(spearmanr(y, y_logo).statistic),
        "balanced_acc_model": float(balanced_accuracy_score(hi, y_logo >= THRESHOLD_NTU)),
        "balanced_acc_median_dummy": float(balanced_accuracy_score(hi, y_med >= THRESHOLD_NTU)),
    }

    rho, r2c = _within_group(y, y_logo, g)
    big = {
        k
        for k in pd.unique(g)
        if (g == k).sum() >= 12 and np.std(y[g == k], ddof=1) > 1.0
    }
    point["within_spearman_median"] = float(np.median(list(rho.values())))
    point["within_spearman_n_groups"] = len(rho)
    point["within_spearman_share_positive"] = float(np.mean(np.array(list(rho.values())) > 0))
    point["within_spearman_median_large"] = float(np.median([rho[k] for k in big if k in rho]))
    point["within_r2_offset_corrected_median"] = float(np.median(list(r2c.values())))
    point["within_r2_offset_corrected_median_large"] = float(np.median([r2c[k] for k in big]))
    point["n_large_groups"] = len(big)

    groups = pd.unique(g)
    idx = {k: np.flatnonzero(g == k) for k in groups}
    rho_keys = np.array(list(rho.keys()))
    rho_vals = np.array(list(rho.values()))
    rng = np.random.default_rng(RANDOM_STATE)
    acc = {k: [] for k in ("d_r2log", "d_mae", "spearman", "bacc", "within_rho")}
    for _ in range(LOGO_CLUSTER_BOOTSTRAP_B):
        pick = rng.choice(groups, size=len(groups), replace=True)
        ii = np.concatenate([idx[k] for k in pick])
        yy, pl, pm = y[ii], y_logo[ii], y_med[ii]
        hh = yy >= THRESHOLD_NTU
        if np.var(np.log1p(yy)) > 0:
            acc["d_r2log"].append(_r2log(yy, pl) - _r2log(yy, pm))
        acc["d_mae"].append(_mae(yy, pl) - _mae(yy, pm))
        acc["spearman"].append(float(spearmanr(yy, pl).statistic))
        if 0 < hh.mean() < 1:
            acc["bacc"].append(float(balanced_accuracy_score(hh, pl >= THRESHOLD_NTU)))
        sub = rng.choice(len(rho_vals), size=len(rho_vals), replace=True)
        acc["within_rho"].append(float(np.median(rho_vals[sub])))
    boot = {
        "B": LOGO_CLUSTER_BOOTSTRAP_B,
        "d_r2log_model_minus_median_ci": _ci(acc["d_r2log"]),
        "d_mae_model_minus_median_ci": _ci(acc["d_mae"]),
        "share_model_mae_better": float(np.mean(np.array(acc["d_mae"]) < 0)),
        "spearman_model_ci": _ci(acc["spearman"]),
        "balanced_acc_model_ci": _ci(acc["bacc"]),
        "within_spearman_median_ci": _ci(acc["within_rho"]),
    }
    contrast = {**point, **boot}
    pd.DataFrame([contrast]).to_csv(TABLES_DIR / "si_edwards_logo_vs_median_dummy.csv", index=False)
    out["edwards_logo_vs_median_dummy"] = contrast

    y_rand = np.zeros_like(y)
    for tr, te in KFold(5, shuffle=True, random_state=RANDOM_STATE).split(X_num):
        X_tr, X_te, _ = _onehot_fold_xy(X_num, codes, tr, te)
        y_rand[te] = _rf().fit(X_tr, y[tr]).predict(X_te)

    n_coag = ed.groupby("water_group_id")["coagulant_code"].nunique()
    multi = ed["water_group_id"].map(n_coag).to_numpy() > 1
    turb_in = ed["turbidity_ntu"].to_numpy(dtype=float)
    rows = []
    for label, mask in (("Single-coagulant fingerprints", ~multi), ("Multi-coagulant fingerprints", multi)):
        yy, pl, pm, pa = y[mask], y_logo[mask], y_med[mask], y_mean[mask]
        gg = g[mask]
        gm = pd.DataFrame({"g": gg, "y": yy, "p": pl}).groupby("g").mean()
        rows.append(
            {
                "stratum": label,
                "n_groups": int(pd.Series(gg).nunique()),
                "n_jars": int(mask.sum()),
                "median_inlet_turbidity": float(np.median(turb_in[mask])),
                "median_settled_turbidity": float(np.median(yy)),
                "r2_random_fivefold": float(r2_score(yy, y_rand[mask])),
                "r2_pooled": float(r2_score(yy, pl)),
                "r2_group_mean": float(r2_score(gm["y"], gm["p"])),
                "r2_log1p": _r2log(yy, pl),
                "rmse": _rmse(yy, pl),
                "rmse_mean_dummy": _rmse(yy, pa),
                "mae": _mae(yy, pl),
                "mae_median_dummy": _mae(yy, pm),
                "share_sse": float(((yy - pl) ** 2).sum() / ((y - y_logo) ** 2).sum()),
            }
        )

    for label, keep in (("Aluminium-like codes (297, 333), refit", AL_CODES), ("Ferric-like codes (162, 270), refit", FE_CODES)):
        m = np.isin(codes, keep)
        Xs, cs, ys, gs = X_num[m], codes[m], y[m], g[m]
        pl = _leave_one_group_cv_onehot(_rf, Xs, cs, ys, gs)
        pa = _leave_one_group_mean_baseline(ys, gs)
        pm = _logo_median_baseline(ys, gs)
        pr = np.zeros_like(ys)
        for tr, te in KFold(5, shuffle=True, random_state=RANDOM_STATE).split(Xs):
            X_tr, X_te, _ = _onehot_fold_xy(Xs, cs, tr, te)
            pr[te] = _rf().fit(X_tr, ys[tr]).predict(X_te)
        gm = pd.DataFrame({"g": gs, "y": ys, "p": pl}).groupby("g").mean()
        rows.append(
            {
                "stratum": label,
                "n_groups": int(pd.Series(gs).nunique()),
                "n_jars": int(m.sum()),
                "median_inlet_turbidity": float(np.median(turb_in[m])),
                "median_settled_turbidity": float(np.median(ys)),
                "r2_pooled": float(r2_score(ys, pl)),
                "r2_group_mean": float(r2_score(gm["y"], gm["p"])),
                "r2_log1p": _r2log(ys, pl),
                "rmse": _rmse(ys, pl),
                "rmse_mean_dummy": _rmse(ys, pa),
                "mae": _mae(ys, pl),
                "mae_median_dummy": _mae(ys, pm),
                "r2_random_fivefold": float(r2_score(ys, pr)),
            }
        )
    pd.DataFrame(rows).to_csv(TABLES_DIR / "si_edwards_logo_strata.csv", index=False)
    out["edwards_logo_strata"] = rows


def _sheet_boot(test: pd.DataFrame, y, p, base):
    sheets = test["group"].to_numpy()
    keys = pd.unique(sheets)
    idx = {k: np.flatnonzero(sheets == k) for k in keys}
    rng = np.random.default_rng(RANDOM_STATE)
    d = []
    for _ in range(LOGO_CLUSTER_BOOTSTRAP_B):
        ii = np.concatenate([idx[k] for k in rng.choice(keys, size=len(keys), replace=True)])
        d.append(_rmse(y[ii], p[ii]) - _rmse(y[ii], base))
    return _ci(d), float(np.mean(np.array(d) < 0)), len(keys)


def replica(out: dict) -> None:
    df = pd.read_parquet(PROCESSED_DIR / "replica_clean.parquet")
    df = df.dropna(subset=REPLICA_FWD_FEATS + ["turbidity_out"])
    train = df[df["scenario"] == "normalOperation"]
    rows = []
    for task, feats, target in (
        ("Coagulant dose from inlet quality", REPLICA_DOSE_FEATS, "coagulantDosage"),
        ("Outlet turbidity from inlet quality and dose", REPLICA_FWD_FEATS, "turbidity_out"),
    ):
        ytr = train[target].to_numpy(dtype=float)
        model = RandomForestRegressor(200, random_state=RANDOM_STATE, n_jobs=-1).fit(train[feats], ytr)
        med, mean = float(np.median(ytr)), float(np.mean(ytr))
        pr = np.zeros_like(ytr)
        for tr, te in KFold(5, shuffle=True, random_state=RANDOM_STATE).split(train):
            pr[te] = (
                RandomForestRegressor(200, random_state=RANDOM_STATE, n_jobs=-1)
                .fit(train[feats].iloc[tr], ytr[tr])
                .predict(train[feats].iloc[te])
            )
        for sc in ("extremeEvents", "accidentalEvents"):
            test = df[df["scenario"] == sc]
            yt = test[target].to_numpy(dtype=float)
            p = model.predict(test[feats])
            ci, share, n_sheets = _sheet_boot(test, yt, p, med)
            rows.append(
                {
                    "task": task,
                    "test_scenario": sc,
                    "n_test": int(len(test)),
                    "n_test_sheets": n_sheets,
                    "r2_random_fivefold_normal": float(r2_score(ytr, pr)),
                    "r2": float(r2_score(yt, p)),
                    "rmse": _rmse(yt, p),
                    "mae": _mae(yt, p),
                    "rmse_median": _rmse(yt, np.full(len(yt), med)),
                    "rmse_mean": _rmse(yt, np.full(len(yt), mean)),
                    "mae_median": _mae(yt, np.full(len(yt), med)),
                    "mae_mean": _mae(yt, np.full(len(yt), mean)),
                    "rmse_model_minus_median_sheet_ci": ci,
                    "share_sheet_boot_model_better": share,
                }
            )
    pd.DataFrame(rows).to_csv(TABLES_DIR / "si_replica_forward_transfer.csv", index=False)
    out["replica_transfer_round2"] = rows


def main() -> None:
    out: dict = {}
    replica(out)
    edwards(out)
    path = TABLES_DIR / "review_round2_summary.json"
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
