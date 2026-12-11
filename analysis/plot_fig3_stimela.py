"""Manuscript Fig. 3: Stimela high-turbidity rows against the empirical T_in × k(d) scaling."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGURES_DIR, PROCESSED_DIR
from figure_style import (
    OKABE_ITO,
    WIDTH_DOUBLE_IN,
    add_y_grid,
    align_panels,
    apply_rc,
    panel_label,
    save_manuscript_figure,
)

RESID_SCALE = 1e4


def plot_stimela_fig3(stim: pd.DataFrame, out_png: Path) -> None:
    apply_rc()
    d = stim.copy()
    d = d[d["turb_in"] > 0]
    k = (d["turb_flocc"] / d["turb_in"]).groupby(d["coag_dos"]).mean()
    d["resid"] = (d["turb_flocc"] - d["turb_in"] * d["coag_dos"].map(k)) * RESID_SCALE
    doses = sorted(d["coag_dos"].unique())
    cmap = plt.get_cmap("viridis")
    colours = {dv: cmap(i / (len(doses) - 1) * 0.9) for i, dv in enumerate(doses)}

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(WIDTH_DOUBLE_IN, 2.6),
        gridspec_kw={"width_ratios": [1.35, 1, 1]},
        constrained_layout=True,
    )
    ax_a, ax_b, ax_c = axes

    x_max = float(d["turb_in"].max()) * 1.03
    xs = np.array([0.0, x_max])
    for dv in doses:
        sub = d[d["coag_dos"] == dv]
        ax_a.scatter(
            sub["turb_in"],
            sub["turb_flocc"],
            s=4,
            color=colours[dv],
            edgecolors="none",
            rasterized=True,
            zorder=2,
        )
        ax_a.plot(xs, xs * k[dv], color=colours[dv], lw=0.9, zorder=3, label=f"{dv:.2f}  (k = {k[dv]:.4f})")
    ax_a.set_xlim(0, x_max)
    ax_a.set_ylim(0, None)
    ax_a.set_xlabel(r"Inlet turbidity $T_{\mathrm{in}}$ (NTU)")
    ax_a.set_ylabel(r"Flocculated turbidity $T_{\mathrm{floc}}$ (NTU)")
    ax_a.legend(title="Dose (grid units)", loc="upper left", fontsize=6.5, title_fontsize=7)
    panel_label(ax_a, "a")

    for ax, col, label, letter in (
        (ax_b, "ph", "pH", "b"),
        (ax_c, "conduct", r"Conductivity (mS m$^{-1}$)", "c"),
    ):
        ax.scatter(
            d[col],
            d["resid"],
            s=4,
            color=OKABE_ITO["blue"],
            alpha=0.5,
            edgecolors="none",
            rasterized=True,
            zorder=2,
        )
        ax.axhline(0, color=OKABE_ITO["black"], lw=0.8, zorder=3)
        ax.set_xlabel(label)
        r = float(np.corrcoef(d[col], d["resid"])[0, 1])
        r_txt = "|r| < 0.01" if abs(r) < 0.005 else f"r = {r:.2f}"
        ax.text(1.0, 1.04, r_txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
        add_y_grid(ax)
        panel_label(ax, letter)
    ax_b.set_ylabel(r"Residual $T_{\mathrm{floc}} - T_{\mathrm{in}}k(d)$ ($10^{-4}$ NTU)")
    lo, hi = float(d["resid"].min()), float(d["resid"].max())
    pad = 0.08 * (hi - lo)
    for ax in (ax_b, ax_c):
        ax.set_ylim(lo - pad, hi + pad)
    ax_c.sharey(ax_b)
    ax_c.tick_params(labelleft=False)

    out_png = Path(out_png)
    align_panels(
        fig,
        out_png,
        exemptions=[
            {
                "panels": ["a", "b", "c"],
                "checks": ["panel-width"],
                "reason": "Panel (a) shows all 1,620 rows and is intentionally wider than the two residual panels",
            },
            {
                "panels": ["a", "b", "c"],
                "checks": ["horizontal-gutter"],
                "reason": "Panel (c) shares the residual y-axis with (b), so the b–c gutter carries no y-axis labels",
            },
        ],
    )
    save_manuscript_figure(fig, out_png)
    plt.close(fig)


def main() -> None:
    stim = pd.read_parquet(PROCESSED_DIR / "stimela_high_turb.parquet")
    out = FIGURES_DIR / "fig5_stimela_ratio_by_dose.png"
    plot_stimela_fig3(stim, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
