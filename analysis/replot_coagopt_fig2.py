"""Manuscript Fig. 2: CoagOpt full dose–response grid and the extracted min-dose lookup."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from config import FIGURES_DIR, PROCESSED_DIR, TURB_FLOC_THRESHOLD
from data_loaders import load_coagulation_optimization
from figure_style import (
    OKABE_ITO,
    WIDTH_DOUBLE_IN,
    align_panels,
    apply_rc,
    panel_label,
    save_manuscript_figure,
)

TURB_TICKS = [1, 5, 20, 40, 70, 140]
COND_STYLE = {
    10.0: dict(color=OKABE_ITO["blue"], lw=2.6, ls="-", alpha=0.35, marker="o", ms=7, mfc="none"),
    50.0: dict(color=OKABE_ITO["vermillion"], lw=1.4, ls="--", alpha=0.9, marker="s", ms=4.5, mfc="none"),
    100.0: dict(color=OKABE_ITO["black"], lw=0.8, ls=":", alpha=1.0, marker=".", ms=4, mfc=OKABE_ITO["black"]),
}


def plot_coagopt_fig2(co: pd.DataFrame, opt: pd.DataFrame, out_png: Path) -> None:
    apply_rc()
    turbs = np.sort(co["turb_in"].unique())
    doses = np.sort(co["dose"].unique())
    grid = (
        co.groupby(["dose", "turb_in"])["turb_floc"].mean().unstack("turb_in").loc[doses, turbs]
    )
    z = grid.to_numpy()

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(WIDTH_DOUBLE_IN, 2.9),
        gridspec_kw={"width_ratios": [1.5, 1]},
        constrained_layout=True,
    )
    fig.get_layout_engine().set(wspace=0.08)

    mesh = ax_a.pcolormesh(
        np.arange(len(turbs) + 1),
        np.arange(len(doses) + 1),
        z,
        cmap="cividis",
        norm=LogNorm(vmin=float(z.min()), vmax=float(z.max())),
        shading="flat",
        rasterized=True,
    )
    feasible = z <= TURB_FLOC_THRESHOLD
    yy, xx = np.nonzero(feasible)
    ax_a.scatter(xx + 0.5, yy + 0.5, s=3, c="white", marker="s", linewidths=0, zorder=3)
    min_rows = feasible.argmax(axis=0)
    has = feasible.any(axis=0)
    ax_a.scatter(
        np.nonzero(has)[0] + 0.5,
        min_rows[has] + 0.5,
        s=22,
        facecolors="none",
        edgecolors=OKABE_ITO["orange"],
        linewidths=1.0,
        zorder=4,
    )
    first_infeasible = int(np.argmin(has)) if not has.all() else len(turbs)
    ax_a.axvline(first_infeasible, color=OKABE_ITO["orange"], lw=1.0, ls="--", zorder=4)
    ax_a.text(
        first_infeasible + 0.6,
        len(doses) - 0.5,
        f"No grid dose reaches τ = {TURB_FLOC_THRESHOLD:g} NTU\n(252/333 inlets)",
        ha="left",
        va="top",
        fontsize=7,
        color="white",
    )
    tick_idx = [int(np.where(turbs == t)[0][0]) for t in TURB_TICKS if t in turbs]
    ax_a.set_xticks([i + 0.5 for i in tick_idx])
    ax_a.set_xticklabels([f"{turbs[i]:g}" for i in tick_idx])
    dose_labels = {0.002: "0.002", 0.01: "0.01", 0.08: "0.08", 0.4286: "0.43", 1.5: "1.5"}
    ytick = [i for i, dv in enumerate(doses) if round(float(dv), 4) in dose_labels]
    ax_a.set_yticks([i + 0.5 for i in ytick])
    ax_a.set_yticklabels([dose_labels[round(float(doses[i]), 4)] for i in ytick])
    ax_a.minorticks_off()
    ax_a.set_xlabel("Inlet turbidity setting (NTU; 37 levels, equal spacing)")
    ax_a.set_ylabel("Dose level (grid units; 14 levels, equal spacing)")
    for side in ("top", "right"):
        ax_a.spines[side].set_visible(False)
    cbar = fig.colorbar(mesh, ax=ax_a, pad=0.01, fraction=0.045)
    cbar.set_label("Simulated flocculated turbidity (NTU)")
    cbar_ticks = [t for t in (0.2, 0.5, 1, 2, 5, 10, 20, 40) if z.min() <= t <= z.max()]
    cbar.set_ticks(cbar_ticks)
    cbar.set_ticklabels([f"{t:g}" for t in cbar_ticks])
    cbar.ax.minorticks_off()
    cbar.ax.axhline(TURB_FLOC_THRESHOLD, color=OKABE_ITO["orange"], lw=1.2)
    cbar.ax.tick_params(labelsize=7)
    panel_label(ax_a, "a")

    for cond, style in COND_STYLE.items():
        sub = opt[np.isclose(opt["conduct"], cond)]
        lookup = sub.groupby("turb_in", sort=True)["min_dose"].agg(["first", "nunique"])
        if (lookup["nunique"] != 1).any():
            raise ValueError(f"min_dose varies with pH at conductivity {cond}")
        ax_b.step(
            lookup.index,
            lookup["first"],
            where="post",
            color=style["color"],
            lw=style["lw"],
            ls=style["ls"],
            alpha=style["alpha"],
            zorder=2,
        )
        ax_b.plot(
            lookup.index,
            lookup["first"],
            ls="none",
            marker=style["marker"],
            ms=style["ms"],
            mfc=style["mfc"],
            mec=style["color"],
            mew=0.9,
            label=rf"{cond:g} mS m$^{{-1}}$",
            zorder=3,
        )
    ax_b.set_yscale("log")
    ax_b.set_ylim(1.2e-3, 2.4)
    ax_b.yaxis.set_major_locator(mticker.FixedLocator([0.002, 0.08, 0.4286, 1.5]))
    ax_b.yaxis.set_major_formatter(mticker.FixedFormatter(["0.002", "0.08", "0.43", "1.5"]))
    ax_b.yaxis.set_minor_locator(mticker.NullLocator())
    ax_b.set_xticks([1, 2, 3, 4, 5])
    ax_b.xaxis.set_minor_locator(mticker.NullLocator())
    ax_b.set_xlim(0.75, 5.35)
    ax_b.set_xlabel("Inlet turbidity (NTU)")
    ax_b.set_ylabel("Minimum coagulant dose (grid units)")
    ax_b.legend(title="Conductivity (lines overlap)", loc="upper left", fontsize=6.5, title_fontsize=7)
    panel_label(ax_b, "b")

    out_png = Path(out_png)
    align_panels(
        fig,
        out_png,
        exclude_axes=[cbar.ax],
        exemptions=[
            {
                "panels": ["a", "b"],
                "checks": ["panel-width"],
                "reason": "Full 37 × 14 grid heatmap is intentionally wider than the 81-state lookup panel",
            }
        ],
    )
    save_manuscript_figure(fig, out_png)
    plt.close(fig)


def main() -> None:
    co = load_coagulation_optimization()
    opt = pd.read_parquet(PROCESSED_DIR / "naiades_min_dose.parquet")
    out = FIGURES_DIR / "fig4_coagopt_min_dose_vs_turbidity.png"
    plot_coagopt_fig2(co, opt, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
