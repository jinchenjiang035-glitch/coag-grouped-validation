"""Re-export manuscript figures at 600 dpi RGB without retraining the frozen analysis.

Edwards LOGO predictions are recomputed only if the cached OOF file is missing
(same seed 42 / 300-tree RF as the frozen pipeline).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.lines import Line2D
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    EDWARDS_PRIMARY_CV_PROTOCOL,
    EDWARDS_RF_N_ESTIMATORS,
    EDWARDS_SI_CV_PROTOCOL,
    EDWARDS_SOURCE_WATER_COLS,
    EDWARDS_SOURCE_WATER_ROUND,
    FIGURES_DIR,
    OUTPUT_ROOT,
    PROCESSED_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    TURB_FLOC_THRESHOLD,
)
from figure_style import (  # noqa: E402
    WIDTH_DOUBLE_IN,
    WIDTH_SINGLE_IN,
    apply_rc,
    labelled_features,
    save_manuscript_figure,
)
from make_fig1_audit_scope import main as make_fig1  # noqa: E402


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


def _leave_one_group_cv_predictions(model_factory, X, y, groups):
    groups = np.asarray(groups)
    logo = LeaveOneGroupOut()
    y_pred = np.zeros_like(y, dtype=float)
    for train_idx, test_idx in logo.split(X, y, groups):
        model = model_factory()
        model.fit(X[train_idx], y[train_idx])
        y_pred[test_idx] = model.predict(X[test_idx])
    return y_pred


def _water_group_id(ed_model: pd.DataFrame, cols: list[str], prec: dict[str, int]) -> pd.Series:
    parts = [ed_model[c].round(prec[c]).astype(str) for c in cols]
    return parts[0].str.cat(parts[1:], sep="|")


def _make_water_groups(ed_model: pd.DataFrame) -> dict[str, pd.Series]:
    cols6 = EDWARDS_SOURCE_WATER_COLS
    prec6 = EDWARDS_SOURCE_WATER_ROUND
    gid6 = _water_group_id(ed_model, cols6, prec6)
    gid6_coag = gid6 + "|coag=" + ed_model["coagulant_code"].astype(str)
    return {
        EDWARDS_PRIMARY_CV_PROTOCOL: gid6,
        EDWARDS_SI_CV_PROTOCOL: gid6_coag,
    }

OOF_PATH = PROCESSED_DIR / "edwards_logo_oof.parquet"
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


def _impute_edwards(ed: pd.DataFrame) -> pd.DataFrame:
    out = ed.copy()
    for col in [
        "doc_mg_l",
        "toc_in_mg_l",
        "uv254_in",
        "alkalinity_mg_caco3",
        "settle_time_min",
    ]:
        out[col] = out[col].fillna(out[col].median())
    return out


def _edwards_logo_frame() -> pd.DataFrame:
    ed = _impute_edwards(pd.read_parquet(PROCESSED_DIR / "edwards_clean.parquet"))
    if OOF_PATH.exists():
        oof = pd.read_parquet(OOF_PATH)
        if len(oof) == len(ed) and "y_logo" in oof.columns:
            return oof
    groups = _make_water_groups(ed)[EDWARDS_PRIMARY_CV_PROTOCOL].values
    X = ed[FEATURE_COLS].values
    y = ed["settled_turbidity_ntu"].values

    def rf_factory():
        return RandomForestRegressor(
            n_estimators=EDWARDS_RF_N_ESTIMATORS,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    y_logo = _leave_one_group_cv_predictions(rf_factory, X, y, groups)
    out = ed.copy()
    out["y_logo"] = y_logo
    out["water_group_id"] = groups
    out.to_parquet(OOF_PATH, index=False)
    return out


def plot_edwards_parity() -> None:
    from plot_fig4_edwards import main as plot_onehot_fig4

    plot_onehot_fig4()


def plot_shap() -> None:
    from plot_figS2_shap import main as plot_figs2

    plot_figs2()


def plot_coagopt() -> None:
    from data_loaders import load_coagulation_optimization
    from replot_coagopt_fig2 import plot_coagopt_fig2

    opt = pd.read_parquet(PROCESSED_DIR / "naiades_min_dose.parquet")
    plot_coagopt_fig2(
        load_coagulation_optimization(),
        opt,
        FIGURES_DIR / "fig4_coagopt_min_dose_vs_turbidity.png",
    )
    n_feasible = int(len(opt))
    counts = pd.read_csv(TABLES_DIR / "table_min_dose_level_counts.csv")
    fig, ax = plt.subplots(figsize=(WIDTH_SINGLE_IN, 2.4), constrained_layout=True)
    levels = counts.iloc[:, 0].astype(float)
    ax.bar(range(len(levels)), counts.iloc[:, 1].values, color="#009E73", edgecolor="white", width=0.7)
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([f"{v:g}" for v in levels])
    ax.set_xlabel("Minimum coagulant dose (published grid units)")
    ax.set_ylabel("Count of inlet states")
    ax.minorticks_off()
    save_manuscript_figure(fig, FIGURES_DIR / "fig_s_coagopt_min_dose_level_counts.png")
    plt.close(fig)
    _ = n_feasible


def plot_stimela() -> None:
    from plot_fig3_stimela import plot_stimela_fig3

    stim = pd.read_parquet(PROCESSED_DIR / "stimela_high_turb.parquet")
    plot_stimela_fig3(stim, FIGURES_DIR / "fig5_stimela_ratio_by_dose.png")


def plot_replica() -> None:
    from plot_fig6_replica import plot_replica_fig6

    logo_df = pd.read_csv(TABLES_DIR / "table_replica_logo_by_sheet.csv")
    plot_replica_fig6(logo_df, FIGURES_DIR / "fig6_replica_logo_boxplot.png")


def main() -> None:
    apply_rc()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print("Fig. 1 schematic …")
    make_fig1()
    print("Fig. 2 CoagOpt + Fig. S1 …")
    plot_coagopt()
    print("Fig. 3 Stimela …")
    plot_stimela()
    print("Fig. 4 Edwards one-hot LOGO …")
    plot_edwards_parity()
    print("Fig. 5 replica …")
    plot_replica()
    print("Fig. S2 SHAP (in-sample one-hot forest) …")
    plot_shap()
    print("Done.")


if __name__ == "__main__":
    main()
