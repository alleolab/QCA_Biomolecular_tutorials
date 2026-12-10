"""Shared figure style for the QCA biomolecular tutorials.

One place defines the palette, typography and export rules, so every figure in
both tutorials reads as part of the same system (requirement 11 of the course
specification).

The palette is the Okabe-Ito qualitative set, designed to stay distinguishable
under the common forms of colour vision deficiency:

    Okabe, M. & Ito, K. "Color Universal Design (CUD): How to make figures and
    presentations that are friendly to colorblind people" (2008).
    https://jfly.uni-koeln.de/color/

Use it like this::

    from qca_style import apply_style, COLORS, save_figure
    apply_style()
    fig, ax = plt.subplots()
    ax.plot(t, rmsd, color=COLORS["blue"])
    save_figure(fig, "rmsd_backbone")
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------
# Okabe-Ito. "black" is the neutral for raw data; the hues carry meaning.
COLORS: dict[str, str] = {
    "black": "#000000",
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#999999",
}

# Cycle order: the first colours must be the most distinguishable pairs, because
# most plots here show two or three series.
CYCLE = [
    COLORS["blue"],
    COLORS["vermillion"],
    COLORS["green"],
    COLORS["orange"],
    COLORS["purple"],
    COLORS["skyblue"],
    COLORS["yellow"],
    COLORS["black"],
]

# Fixed meanings reused across both tutorials, so a colour never changes
# meaning between figures.
ROLE: dict[str, str] = {
    "raw": COLORS["skyblue"],          # instantaneous time series
    "smooth": COLORS["blue"],          # running average over raw data
    "reference": COLORS["black"],      # experimental / crystallographic value
    "docked": COLORS["vermillion"],    # predicted (docked) quantity
    "protein": COLORS["blue"],
    "ligand": COLORS["vermillion"],
    "warning": COLORS["orange"],       # thresholds, caution lines
    "neutral": COLORS["grey"],
}


def apply_style(context: str = "notebook") -> None:
    """Install the tutorial-wide matplotlib defaults.

    Parameters
    ----------
    context:
        ``"notebook"`` for on-screen reading, ``"print"`` for slightly larger
        type and thinner lines suited to a printed handout.
    """
    scale = 1.0 if context == "notebook" else 1.15

    mpl.rcParams.update(
        {
            # --- typography: one family everywhere, sizes in a clear hierarchy
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
            "font.size": 11 * scale,
            "axes.titlesize": 12 * scale,
            "axes.labelsize": 11 * scale,
            "xtick.labelsize": 10 * scale,
            "ytick.labelsize": 10 * scale,
            "legend.fontsize": 10 * scale,
            "figure.titlesize": 13 * scale,
            "mathtext.fontset": "dejavusans",
            # --- closed frames: all four spines, ticks pointing in
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.linewidth": 0.9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "xtick.minor.size": 2.2,
            "ytick.minor.size": 2.2,
            "xtick.major.width": 0.9,
            "ytick.major.width": 0.9,
            # --- data ink
            "lines.linewidth": 1.4,
            "lines.markersize": 5,
            "axes.prop_cycle": mpl.cycler(color=CYCLE),
            # --- grid: off by default. Switch on only where it aids reading.
            "axes.grid": False,
            "grid.color": COLORS["grey"],
            "grid.alpha": 0.30,
            "grid.linewidth": 0.6,
            # --- legend: readable, unobtrusive
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": COLORS["grey"],
            "legend.borderpad": 0.45,
            "legend.handlelength": 1.8,
            # --- figures and export
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "figure.figsize": (6.2, 4.0),
            "figure.constrained_layout.use": True,
            "savefig.bbox": "tight",
            "savefig.transparent": False,
            "pdf.fonttype": 42,  # embed as TrueType: editable text in Illustrator
            "ps.fonttype": 42,
            "svg.fonttype": "none",  # keep text as text in SVG
        }
    )


def save_figure(
    fig,
    stem: str,
    outdir: str | Path = "figures",
    formats: tuple[str, ...] = ("png", "svg", "pdf"),
) -> list[Path]:
    """Write one figure to several publication-compatible formats.

    Returns the paths written, so a notebook cell can display them.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        path = outdir / f"{stem}.{fmt}"
        fig.savefig(path, format=fmt)
        written.append(path)
    return written


def annotate_threshold(ax, value: float, label: str, axis: str = "y", **kwargs) -> None:
    """Draw a labelled reference line for a physically meaningful value.

    Used for things like the 2 A redocking criterion or a target temperature,
    where the reader needs the number on the figure itself.
    """
    style = dict(color=ROLE["warning"], linestyle="--", linewidth=1.1, zorder=1.5)
    style.update(kwargs)
    if axis == "y":
        ax.axhline(value, **style)
        ax.annotate(
            label,
            xy=(0.995, value),
            xycoords=("axes fraction", "data"),
            ha="right",
            va="bottom",
            fontsize=9,
            color=style["color"],
        )
    else:
        ax.axvline(value, **style)
        ax.annotate(
            label,
            xy=(value, 0.98),
            xycoords=("data", "axes fraction"),
            ha="left",
            va="top",
            rotation=90,
            fontsize=9,
            color=style["color"],
        )


def running_mean(y, window: int):
    """Centred running mean, returned on the same length as the input.

    Smoothing is a reading aid, never a substitute for the raw data: always plot
    the raw series behind the smoothed one (see ``ROLE["raw"]``/``ROLE["smooth"]``).
    Edges are averaged over the available points, so the curve is not truncated.
    """
    import numpy as np

    y = np.asarray(y, dtype=float)
    if window <= 1 or y.size == 0:
        return y
    window = min(int(window), y.size)
    kernel = np.ones(window)
    counts = np.convolve(np.ones_like(y), kernel, mode="same")
    return np.convolve(y, kernel, mode="same") / counts
