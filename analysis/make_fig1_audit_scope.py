"""Generate Fig. 1 — process chain + case-study scope (*Water Supply* vector figure)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from figure_style import OKABE_ITO, WIDTH_DOUBLE_IN, apply_rc, save_manuscript_figure

sys_path = Path(__file__).resolve().parent
PROJECT = sys_path.parent
FIG_DIR = PROJECT / "figures"
JSON_PATH = PROJECT / "outputs" / "analysis_summary.json"

W_IN = WIDTH_DOUBLE_IN
H_IN = 3.70

COLORS = {
    "edwards": OKABE_ITO["blue"],
    "coagopt": OKABE_ITO["bluish_green"],
    "stimela": OKABE_ITO["vermillion"],
    "replica": OKABE_ITO["reddish_purple"],
    "process_fill": "#f2f2f2",
    "text_muted": "#4b5563",
}


def _load_metrics() -> dict:
    with open(JSON_PATH, encoding="utf-8") as f:
        s = json.load(f)
    t1 = s["task1"]["primary_cv_rf"]
    logo = t1["logo_error_distribution"]
    boot = logo["cluster_bootstrap"]["pooled_r2"]
    rand = s["task1"]["random_5fold_rf_si"]["r2"]
    t2 = s["task2"]
    t3 = s["task3"]
    const_dose = t3["logo_sheets_constant_dose"]
    n_sheets = t3["logo_n_sheets"]
    trans = t3["scenario_transfer_primary"]
    r2_ext = trans[0]["r2"]
    r2_acc = trans[1]["r2"]
    imp_ext = trans[0]["rmse_improvement_vs_median"]
    imp_acc = trans[1]["rmse_improvement_vs_median"]
    with open(PROJECT / "tables" / "review_round2_summary.json", encoding="utf-8") as f:
        r2 = json.load(f)
    strata = {row["stratum"]: row for row in r2["edwards_logo_strata"]}
    return {
        "r2_single": strata["Single-coagulant fingerprints"]["r2_pooled"],
        "r2_multi": strata["Multi-coagulant fingerprints"]["r2_pooled"],
        "rho_within": r2["edwards_logo_vs_median_dummy"]["within_spearman_median"],
        "r2_random": rand,
        "r2_logo": t1["r2"],
        "ci_lo": boot["ci_low"],
        "ci_hi": boot["ci_high"],
        "r2_group": logo["r2_group_means_one_point_per_source_water"],
        "r2_within": logo["r2_within_group_median"],
        "n_const": const_dose,
        "n_sheets": n_sheets,
        "r2_ext": r2_ext,
        "r2_acc": r2_acc,
        "imp_ext": imp_ext,
        "imp_acc": imp_acc,
        "n_dose_levels": t2["n_unique_min_dose_levels"],
        "stimela_note": "k(dose) closed-form",
    }


def _box(ax, xy, w, h, title, subtitle=None, fc="#f2f2f2"):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=0.75,
        edgecolor="black",
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=8, fontweight="bold")
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.28,
            subtitle,
            ha="center",
            va="center",
            fontsize=7,
            color=COLORS["text_muted"],
        )


def main() -> None:
    apply_rc()
    m = _load_metrics()
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax_a = fig.add_axes([0.04, 0.40, 0.92, 0.56])
    ax_b = fig.add_axes([0.04, 0.04, 0.92, 0.33])
    for ax in (ax_a, ax_b):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    ax_a.text(0, 1.02, "(a)", transform=ax_a.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")

    stages = [
        ("Raw water", "inlet quality"),
        ("Coagulation", "dose"),
        ("Flocculation", "flocculated NTU"),
        ("Sedimentation", "settled NTU"),
        ("Filtration", "replica outlet NTU"),
    ]
    n = len(stages)
    bw, bh, gap = 0.155, 0.30, 0.026
    x0 = 0.03
    ys = 0.44
    xs = [x0 + i * (bw + gap) for i in range(n)]
    for i, (ti, sub) in enumerate(stages):
        _box(ax_a, (xs[i], ys), bw, bh, ti, sub)
        if i < n - 1:
            ax_a.annotate(
                "",
                xy=(xs[i + 1], ys + bh / 2),
                xytext=(xs[i] + bw, ys + bh / 2),
                arrowprops=dict(arrowstyle="-|>", lw=0.75, color="black"),
            )

    # Dataset callouts
    def callout(x, y, text, color, target, va="top"):
        ax_a.text(
            x,
            y,
            text,
            fontsize=7,
            color=color,
            ha="center",
            va=va,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=color, lw=0.7),
        )
        ax_a.plot([x, target[0]], [y, target[1]], ls="--", lw=0.6, color=color)

    coag_cx = xs[1] + bw / 2
    floc_cx = xs[2] + bw / 2
    sed_cx = xs[3] + bw / 2
    # CoagOpt and Stimela report simulated flocculated turbidity; Edwards reports settled turbidity.
    callout(
        floc_cx + 0.06,
        0.98,
        "NAIADES CoagOpt\n333 inlets · 14 doses",
        COLORS["coagopt"],
        target=(floc_cx, ys + bh),
        va="bottom",
    )
    callout(
        floc_cx - 0.08,
        0.34,
        "Stimela high turbidity\n1,620 runs",
        COLORS["stimela"],
        target=(floc_cx, ys),
    )
    callout(
        sed_cx,
        0.34,
        "Edwards jar\n1,093 jars · 101 fingerprints",
        COLORS["edwards"],
        target=(sed_cx, ys),
    )
    fil_cx = xs[4] + bw / 2
    callout(
        fil_cx + 0.02,
        0.34,
        "dWTP replica\noutlet turbidity",
        COLORS["replica"],
        target=(fil_cx, ys),
    )
    route_y = ys + bh + 0.08
    replica_x = coag_cx
    ax_a.text(
        replica_x,
        route_y + 0.06,
        "dWTP replica\n87 sheets · 6 dose levels",
        fontsize=7,
        color=COLORS["replica"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=COLORS["replica"], lw=0.7),
    )
    ax_a.annotate(
        "",
        xy=(coag_cx, ys + bh),
        xytext=(coag_cx, route_y + 0.02),
        arrowprops=dict(arrowstyle="-|>", lw=0.6, color=COLORS["replica"], ls="--"),
    )

    # Panel (b)
    ax_b.text(0, 1.05, "(b)", transform=ax_b.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
    pw = 0.28
    panels = [
        (
            "A. Cross-validation protocol",
            [
                f"Random 5-fold R² = {m['r2_random']:.2f}",
                f"LOGO R² = {m['r2_logo']:.2f} [{m['ci_lo']:.2f}, {m['ci_hi']:.2f}]",
                f"One-coagulant LOGO R² = {m['r2_single']:.2f}",
                f"Multi-coagulant LOGO R² = {m['r2_multi']:.2f}",
                f"Within-group median ρ = {m['rho_within']:.2f}",
            ],
        ),
        (
            "B. Label structure",
            [
                f"CoagOpt: {int(m['n_dose_levels'])}-level turbidity lookup",
                "Stimela: y = x · k(dose)",
                f"Replica: {m['n_const']}/{m['n_sheets']} sheets",
                "  constant dose per sheet",
            ],
        ),
        (
            "C. Supported claims",
            [
                "+ Within-fingerprint interpolation",
                "+ Partial transfer, one coagulant",
                "No transfer, multi-coagulant waters",
                "No cross-scenario dose or outlet NTU",
                "CoagOpt min dose is a grid lookup",
            ],
        ),
    ]
    for i, (title, lines) in enumerate(panels):
        x = 0.04 + i * (pw + 0.04)
        _box(ax_b, (x, 0.08), pw, 0.84, "", fc="white")
        ax_b.text(x + pw / 2, 0.88, title, fontsize=8, fontweight="bold", ha="center", va="top")
        yl = 0.72
        for line in lines:
            color = "black"
            if line.strip().startswith("+"):
                color = OKABE_ITO["bluish_green"]
            elif line.strip().startswith("No "):
                color = OKABE_ITO["vermillion"]
            ax_b.text(
                x + 0.03,
                yl,
                line,
                fontsize=7,
                va="top",
                ha="left",
                color=color,
            )
            yl -= 0.13

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    save_manuscript_figure(fig, FIG_DIR / "fig1_audit_scope.png")
    plt.close(fig)
    print(f"Wrote {FIG_DIR / 'fig1_audit_scope.png'}")


if __name__ == "__main__":
    main()
