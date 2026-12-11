"""Manuscript Fig. 4 (file fig2_edwards_parity.png): one-hot LOGO parity + MAE histogram."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    EDWARDS_RF_N_ESTIMATORS,
    EDWARDS_SOURCE_WATER_COLS,
    EDWARDS_SOURCE_WATER_ROUND,
    FIGURES_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    TABLES_DIR,
)
from figure_style import (  # noqa: E402
    OKABE_ITO,
    WIDTH_DOUBLE_IN,
    add_y_grid,
    align_panels,
    apply_rc,
    panel_label,
    save_manuscript_figure,
)

import matplotlib.pyplot as plt

NUMERIC_FEATURE_COLS = [
    "turbidity_ntu",
    "ph",
    "doc_mg_l",
    "toc_in_mg_l",
    "uv254_in",
    "alkalinity_mg_caco3",
    "dose_mmol_l",
    "settle_time_min",
]


def _onehot_fold_xy(X_num, codes, train_idx, test_idx):
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    codes = np.asarray(codes).reshape(-1, 1)
    tr_oh = enc.fit_transform(codes[train_idx])
    te_oh = enc.transform(codes[test_idx])
    X_tr = np.hstack([np.asarray(X_num)[train_idx], tr_oh])
    X_te = np.hstack([np.asarray(X_num)[test_idx], te_oh])
    return X_tr, X_te, enc


def _leave_one_group_mean_baseline(y, groups):
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    y_pred = np.zeros_like(y, dtype=float)
    logo = LeaveOneGroupOut()
    for train_idx, test_idx in logo.split(y, y, groups):
        y_pred[test_idx] = float(np.mean(y[train_idx]))
    return y_pred

OOF_PATH = PROCESSED_DIR / "edwards_logo_oof_onehot.parquet"


def _metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _group_id(df: pd.DataFrame) -> pd.Series:
    parts = [
        df[c].round(EDWARDS_SOURCE_WATER_ROUND[c]).astype(str)
        for c in EDWARDS_SOURCE_WATER_COLS
    ]
    return parts[0].str.cat(parts[1:], sep="|")


def load_or_fit_oof() -> tuple[np.ndarray, np.ndarray, pd.Series, dict]:
    ed = pd.read_parquet(PROCESSED_DIR / "edwards_clean.parquet")
    y = ed["settled_turbidity_ntu"].to_numpy(dtype=float)
    groups = _group_id(ed)
    if OOF_PATH.exists():
        oof = pd.read_parquet(OOF_PATH)
        y_par = oof["y_logo"].to_numpy(dtype=float)
        m = _metrics(y, y_par)
        if abs(m["r2"] - 0.15911970524394092) < 1e-8:
            return y, y_par, groups, m
    X_num = ed[NUMERIC_FEATURE_COLS].to_numpy(dtype=float)
    codes = ed["coagulant_code"].to_numpy()
    logo = LeaveOneGroupOut()
    y_par = np.zeros_like(y, dtype=float)
    for train_idx, test_idx in logo.split(X_num, y, groups.to_numpy()):
        X_tr, X_te, _ = _onehot_fold_xy(X_num, codes, train_idx, test_idx)
        model = RandomForestRegressor(
            n_estimators=EDWARDS_RF_N_ESTIMATORS,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(X_tr, y[train_idx])
        y_par[test_idx] = np.ravel(model.predict(X_te))
    m = _metrics(y, y_par)
    out = ed.copy()
    out["water_group_id"] = groups.to_numpy()
    out["y_logo"] = y_par
    out.to_parquet(OOF_PATH, index=False)
    return y, y_par, groups, m


def plot_edwards_fig4(y, y_par, groups, m_loo, m_base, random_r2: float, out_png: Path) -> None:
    apply_rc()
    g = pd.DataFrame({"group": groups, "y": y, "yp": y_par})
    mae_s = g.groupby("group").apply(
        lambda d: mean_absolute_error(d["y"], d["yp"]), include_groups=False
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(WIDTH_DOUBLE_IN, 3.15), constrained_layout=True
    )
    ax = axes[0]
    hi = float(max(y.max(), y_par.max()))
    ax.scatter(
        y,
        y_par,
        alpha=0.28,
        s=10,
        c=OKABE_ITO["blue"],
        edgecolors="none",
        rasterized=True,
        zorder=2,
    )
    ax.plot([0, hi], [0, hi], color=OKABE_ITO["black"], ls="--", lw=1.0, zorder=3)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("Observed settled turbidity (NTU)")
    ax.set_ylabel("Predicted settled turbidity (NTU)")
    panel_label(ax, "a")
    ax.text(
        0.04,
        0.96,
        f"LOGO R² = {m_loo['r2']:.2f}\nrandom five-fold R² = {random_r2:.2f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
    )
    add_y_grid(ax)

    axb = axes[1]
    axb.hist(mae_s, bins=20, color=OKABE_ITO["blue"], edgecolor="white", linewidth=0.4)
    axb.axvline(2.0, color=OKABE_ITO["vermillion"], ls="--", lw=1.0)
    axb.axvline(5.0, color=OKABE_ITO["reddish_purple"], ls=":", lw=1.0)
    axb.set_xlabel("Per-fingerprint-group MAE (NTU)")
    axb.set_ylabel("Count")
    panel_label(axb, "b")
    n_lt2 = int((mae_s < 2).sum())
    n_gt5 = int((mae_s > 5).sum())
    axb.text(
        0.97,
        0.96,
        f"median {mae_s.median():.2f} NTU\n{n_lt2}/101 MAE < 2 NTU\n{n_gt5}/101 MAE > 5 NTU",
        transform=axb.transAxes,
        ha="right",
        va="top",
        fontsize=7,
    )
    add_y_grid(axb)
    align_panels(
        fig,
        out_png,
        exemptions=[
            {
                "panels": ["a", "b"],
                "checks": ["panel-width"],
                "reason": "Parity panel keeps identical NTU limits; histogram uses a different x-scale",
            }
        ],
    )
    save_manuscript_figure(fig, out_png)
    plt.close(fig)
    _ = m_base


def main() -> None:
    y, y_par, groups, m_loo = load_or_fit_oof()
    y_base = _leave_one_group_mean_baseline(y, groups.to_numpy())
    m_base = _metrics(y, y_base)
    t3 = pd.read_csv(TABLES_DIR / "table3_edwards_cv_metrics.csv")
    random_r2 = float(
        t3[
            (t3["cv_protocol"] == "random_5fold")
            & (t3["model"] == "RandomForest")
            & (t3["encoding"] == "onehot_in_fold")
        ]["r2"].iloc[0]
    )
    print("LOGO", m_loo, "dummy", m_base, "random_r2", random_r2)
    plot_edwards_fig4(
        y,
        y_par,
        groups,
        m_loo,
        m_base,
        random_r2,
        FIGURES_DIR / "fig2_edwards_parity.png",
    )
    print("wrote", FIGURES_DIR / "fig2_edwards_parity.png")


if __name__ == "__main__":
    main()
