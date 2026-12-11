"""Shared IWA *Water Supply* figure export: print-width figsize, 600 dpi, RGB, no alpha."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
from PIL import Image

FIG_DPI = 600
WIDTH_DOUBLE_IN = 7.48  # 190 mm full page / double-column span
WIDTH_SINGLE_IN = 3.54  # 90 mm single column

# Okabe–Ito colour-blind-safe hues (journal quantitative panels)
OKABE_ITO = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "bluish_green": "#009E73",
    "reddish_purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "grey": "#999999",
    "black": "#000000",
}
GRID_Y = "#E8E8E8"
_SKILL_SCRIPTS = (
    Path(__file__).resolve().parents[2] / ".cursor" / "skills" / "nature-figure" / "scripts"
)

FEATURE_LABEL_MAP = {
    "turbidity_ntu": "Inlet turbidity (NTU)",
    "ph": "pH",
    "doc_mg_l": r"Inlet DOC (mg L$^{-1}$)",
    "toc_in_mg_l": r"Inlet TOC (mg L$^{-1}$)",
    "uv254_in": r"UV254 (cm$^{-1}$)",
    "alkalinity_mg_caco3": r"Alkalinity (mg CaCO$_3$ L$^{-1}$)",
    "dose_mmol_l": r"Coagulant dose (mmol L$^{-1}$)",
    "settle_time_min": "Settling time (min)",
    "coagulant_code": "Coagulant type",
}


def apply_rc() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.minor.size": 1.5,
            "ytick.minor.size": 1.5,
            "xtick.minor.width": 0.6,
            "ytick.minor.width": 0.6,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "legend.borderpad": 0.25,
            "legend.handlelength": 1.4,
            "legend.handletextpad": 0.4,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "none",
            "savefig.transparent": False,
        }
    )


def add_y_grid(ax) -> None:
    ax.yaxis.grid(True, color=GRID_Y, linewidth=0.6)
    ax.xaxis.grid(False)


def panel_label(ax, letter: str, suffix: str = "") -> None:
    """(a)/(b)/(c) outside the plot area, top-left, 9 pt bold."""
    ax.text(
        0.0,
        1.04,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )
    if suffix:
        ax.text(
            0.09,
            1.04,
            suffix,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="normal",
            ha="left",
            va="bottom",
            clip_on=False,
        )


def align_panels(fig, out_png, **manifest_options) -> None:
    if not _SKILL_SCRIPTS.is_dir():
        return
    sys.path.insert(0, str(_SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    path = Path(out_png)
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(path.with_suffix(".alignment.json")),
        overlay_svg=str(path.with_suffix(".alignment.svg")),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
        **manifest_options,
    )


def labelled_features(cols: list[str]) -> list[str]:
    return [FEATURE_LABEL_MAP.get(c, c.replace("_", " ")) for c in cols]


def flatten_png_rgb(path: Path, dpi: int = FIG_DPI) -> None:
    """Force RGB (no alpha) so typesetters do not paint transparency as black."""
    im = Image.open(path)
    if im.mode == "P":
        im = im.convert("RGBA")
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", im.size, (255, 255, 255))
        alpha = im.split()[-1]
        bg.paste(im.convert("RGBA"), mask=alpha)
        bg.save(path, dpi=(dpi, dpi))
    elif im.mode != "RGB":
        im.convert("RGB").save(path, dpi=(dpi, dpi))
    else:
        im.save(path, dpi=(dpi, dpi))


def save_manuscript_figure(fig, path, *, dpi: int = FIG_DPI, also_pdf: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor("white")
    for ax in fig.get_axes():
        ax.set_facecolor("white")
    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
        edgecolor="none",
        transparent=False,
    )
    if also_pdf:
        fig.savefig(
            path.with_suffix(".pdf"),
            bbox_inches="tight",
            facecolor="white",
            edgecolor="none",
            transparent=False,
        )
    if path.suffix.lower() == ".png":
        flatten_png_rgb(path, dpi=dpi)
