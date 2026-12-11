"""SI Fig. S2: in-sample SHAP summary for the one-hot Edwards random forest."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

from config import EDWARDS_RF_N_ESTIMATORS, FIGURES_DIR, PROCESSED_DIR, RANDOM_STATE
from figure_style import (
    OKABE_ITO,
    WIDTH_DOUBLE_IN,
    apply_rc,
    labelled_features,
    save_manuscript_figure,
)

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
SHAP_CMAP = LinearSegmentedColormap.from_list(
    "okabe_blue_vermillion", [OKABE_ITO["blue"], "#BBBBBB", OKABE_ITO["vermillion"]]
)


def fit_onehot_shap(X_num: np.ndarray, codes: np.ndarray, y: np.ndarray):
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    oh = enc.fit_transform(np.asarray(codes).reshape(-1, 1))
    X = np.hstack([np.asarray(X_num), oh])
    names = labelled_features(NUMERIC_FEATURE_COLS) + [
        f"Coagulant code {int(c)}" for c in enc.categories_[0]
    ]
    model = RandomForestRegressor(
        n_estimators=EDWARDS_RF_N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1
    )
    model.fit(X, y)
    explainer = shap.TreeExplainer(model)
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X), size=min(800, len(X)), replace=False)
    return X, names, explainer, idx, explainer.shap_values(X[idx])


def plot_shap_summary(shap_values, X_sample: np.ndarray, names: list[str], out_png: Path) -> None:
    apply_rc()
    fig = plt.figure(figsize=(WIDTH_DOUBLE_IN, 4.8))
    shap.summary_plot(
        shap_values,
        pd.DataFrame(X_sample, columns=names),
        feature_names=names,
        show=False,
        max_display=len(names),
        plot_size=None,
        cmap=SHAP_CMAP,
        alpha=0.8,
    )
    ax, cax = fig.axes[0], fig.axes[-1]
    for coll in ax.collections:
        coll.set_sizes([7])
        coll.set_rasterized(True)
    ax.set_xlabel("SHAP value (settled turbidity, NTU)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7, direction="in", length=3, width=0.8)
    ax.tick_params(axis="y", labelsize=7, length=0)
    ax.spines["bottom"].set_linewidth(0.8)
    for line in ax.lines:
        if line.get_linestyle() == "-":
            line.set_color("#999999")
            line.set_linewidth(0.8)
    cax.tick_params(labelsize=7)
    cax.set_ylabel("Feature value", fontsize=8, labelpad=2)
    fig.tight_layout()
    save_manuscript_figure(fig, out_png)
    plt.close(fig)


def main() -> None:
    ed = pd.read_parquet(PROCESSED_DIR / "edwards_clean.parquet")
    X_num = ed[NUMERIC_FEATURE_COLS].values
    codes = ed["coagulant_code"].to_numpy()
    y = ed["settled_turbidity_ntu"].values
    X, names, _, idx, shap_values = fit_onehot_shap(X_num, codes, y)
    out = FIGURES_DIR / "fig3_shap_summary.png"
    plot_shap_summary(shap_values, X[idx], names, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
