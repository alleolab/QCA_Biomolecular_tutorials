"""Didactic figures for the docking tutorial.

Each function answers one question and puts the number the reader needs on the
figure itself. Nothing here smooths, truncates an axis, or decorates.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_COMMON = Path(__file__).resolve().parents[2] / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

import matplotlib.pyplot as plt  # noqa: E402

from qca_style import COLORS, ROLE, annotate_threshold, apply_style, save_figure  # noqa: E402,F401


def plot_score_distribution(results, ax=None):
    """All poses of all ligands, so the reader sees the spread, not just the best.

    The point of the figure: the best score of each ligand sits in a cloud of
    alternatives only a fraction of a kcal/mol away. That gap is what the
    ranking rests on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6.6, 4.0))

    order = sorted(results, key=lambda r: r.best_score)
    for i, r in enumerate(order):
        ax.scatter(np.full(len(r.scores) - 1, i), r.scores[1:], s=14,
                   color=ROLE["neutral"], alpha=0.7, zorder=2,
                   label="other poses" if i == 0 else None)
        ax.scatter([i], [r.best_score], s=46, color=ROLE["docked"], zorder=3,
                   edgecolor="white", linewidth=0.6,
                   label="best-scoring pose" if i == 0 else None)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([r.ligand for r in order], rotation=60, ha="right")
    ax.set_ylabel(r"Vina score  (kcal mol$^{-1}$)")
    ax.set_xlabel("Ligand, ordered by best score")
    ax.set_title("Docking scores: best pose and the alternatives")
    ax.legend(loc="lower right")
    ax.margins(x=0.02)
    return ax


def plot_redocking_rmsd(verdict, result, ax=None):
    """Pose rank against RMSD, with the acceptance threshold drawn.

    This is the figure that shows whether a failure is one of sampling or of
    scoring: if low-RMSD points exist but sit to the right of rank 1, the
    search found the answer and the score mis-ranked it.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 4.0))

    r = result.rmsd_to_reference
    ranks = np.arange(1, len(r) + 1)
    native = r <= verdict.threshold

    ax.scatter(ranks[~native], r[~native], s=52, color=ROLE["neutral"],
               edgecolor="white", linewidth=0.6, zorder=3, label="decoy pose")
    if native.any():
        ax.scatter(ranks[native], r[native], s=70, color=ROLE["docked"],
                   edgecolor="white", linewidth=0.6, zorder=4,
                   label=f"within {verdict.threshold:.0f} " + r"$\AA$")
    annotate_threshold(ax, verdict.threshold,
                       f"{verdict.threshold:.0f} " + r"$\AA$ criterion")

    ax.set_xlabel("Pose rank (1 = best Vina score)")
    ax.set_ylabel(r"RMSD to the crystal pose  ($\AA$)")
    ax.set_title(f"Redocking {verdict.ligand}: "
                 + ("top pose reproduces the crystal"
                    if verdict.passed else "top pose does NOT reproduce the crystal"))
    ax.set_xticks(ranks)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")

    if not verdict.passed and verdict.n_poses_within_threshold:
        ax.annotate(
            f"near-native pose at rank {verdict.best_pose_rank}\n"
            f"costs only {verdict.score_penalty_of_best_pose:+.2f} "
            + r"kcal mol$^{-1}$",
            xy=(verdict.best_pose_rank, verdict.best_pose_rmsd),
            xytext=(0.42, 0.62), textcoords="axes fraction",
            fontsize=9, color=ROLE["docked"],
            arrowprops=dict(arrowstyle="->", color=ROLE["docked"], linewidth=1.0),
        )
    return ax


def plot_score_vs_experiment(scores, experimental, labels, correlations=None, ax=None):
    """Predicted score against measured free energy.

    Both axes are "more negative is better", so perfect agreement would fall on
    a line of positive slope. The identity line is deliberately *not* drawn: a
    Vina score is not an estimate of a binding free energy, and inviting the
    reader to compare the two on a 1:1 line would teach the wrong thing.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5.6, 4.6))

    scores = np.asarray(scores, dtype=float)
    experimental = np.asarray(experimental, dtype=float)

    ax.scatter(experimental, scores, s=54, color=ROLE["docked"],
               edgecolor="white", linewidth=0.7, zorder=3)
    for x, y, lab in zip(experimental, scores, labels):
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=(5, 3),
                    fontsize=8, color=COLORS["grey"])

    # Least-squares trend, shown only as a visual aid to the ordering.
    if len(scores) >= 3:
        slope, intercept = np.polyfit(experimental, scores, 1)
        xs = np.linspace(experimental.min(), experimental.max(), 50)
        ax.plot(xs, slope * xs + intercept, color=ROLE["smooth"], linewidth=1.2,
                linestyle="-", zorder=2, label="least-squares trend")
        ax.legend(loc="best")

    ax.set_xlabel(r"Experimental $\Delta G^{\circ}$ from $K_\mathrm{i}$  (kcal mol$^{-1}$)")
    ax.set_ylabel(r"Vina score  (kcal mol$^{-1}$)")
    ax.set_title("Docking score versus measured affinity")

    if correlations:
        text = "\n".join(f"{c.kind}: {c.coefficient:+.2f} "
                         f"[{c.ci_low:+.2f}, {c.ci_high:+.2f}]" for c in correlations)
        ax.annotate(text, xy=(0.03, 0.03), xycoords="axes fraction",
                    fontsize=9, va="bottom", ha="left",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                              edgecolor=COLORS["grey"], alpha=0.9))
    return ax


def plot_water_effect(protocols: dict[str, float], threshold: float = 2.0, ax=None):
    """Redocking RMSD of the top pose for each receptor-preparation protocol.

    The single most consequential preparation choice in this system, made
    visible: the same docking protocol passes or fails depending on whether the
    structural waters were kept.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6.0, 3.8))

    names = list(protocols)
    values = [protocols[n] for n in names]
    colors = [ROLE["docked"] if v > threshold else ROLE["protein"] for v in values]

    bars = ax.bar(names, values, color=colors, edgecolor="black", linewidth=0.6,
                  width=0.62, zorder=2)
    annotate_threshold(ax, threshold, f"{threshold:.0f} " + r"$\AA$ criterion")

    for bar, v in zip(bars, values):
        ax.annotate(f"{v:.2f}", xy=(bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=9)

    ax.set_ylabel(r"Top-pose RMSD  ($\AA$)")
    ax.set_xlabel("Crystallographic waters retained in the receptor")
    ax.set_title("Receptor preparation decides whether redocking succeeds")
    ax.set_ylim(0, max(values) * 1.25)
    return ax


def plot_rank_agreement(df, ax=None):
    """Predicted rank against experimental rank.

    A ranking figure answers the question a medicinal chemist asks - "would
    this have told me which compound to make next?" - more directly than a
    scatter of the raw values.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5.0, 5.0))

    n = len(df)
    ax.plot([1, n], [1, n], color=ROLE["reference"], linewidth=1.0,
            linestyle="--", zorder=1, label="perfect agreement")
    ax.scatter(df["experimental_rank"], df["predicted_rank"], s=54,
               color=ROLE["docked"], edgecolor="white", linewidth=0.7, zorder=3)
    for _, row in df.iterrows():
        ax.annotate(row["ligand"], (row["experimental_rank"], row["predicted_rank"]),
                    textcoords="offset points", xytext=(5, 3), fontsize=8,
                    color=COLORS["grey"])

    ax.set_xlabel("Experimental rank (1 = strongest binder)")
    ax.set_ylabel("Predicted rank (1 = best Vina score)")
    ax.set_title("Does the score put the compounds in the right order?")
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(0.5, n + 0.5)
    ax.set_aspect("equal")
    ax.legend(loc="lower right")
    return ax


def plot_exhaustiveness_benchmark(records, ax=None):
    """Wall time and pose quality against exhaustiveness.

    Shows what more search effort does and does not buy. Where the RMSD curve
    is flat while the time curve climbs, the limitation is the scoring
    function, and spending more search effort is wasted.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6.2, 4.0))

    exh = [r["exhaustiveness"] for r in records]
    secs = [r["seconds"] for r in records]
    rmsd = [r["top_pose_rmsd"] for r in records]

    ax.plot(exh, secs, marker="o", color=ROLE["protein"], label="wall time")
    ax.set_xlabel("Exhaustiveness")
    ax.set_ylabel("Wall time per ligand  (s)", color=ROLE["protein"])
    ax.tick_params(axis="y", labelcolor=ROLE["protein"])
    ax.set_xscale("log", base=2)
    ax.set_xticks(exh)
    ax.set_xticklabels([str(e) for e in exh])

    ax2 = ax.twinx()
    ax2.plot(exh, rmsd, marker="s", color=ROLE["docked"], label="top-pose RMSD")
    ax2.set_ylabel(r"Top-pose RMSD  ($\AA$)", color=ROLE["docked"])
    ax2.tick_params(axis="y", labelcolor=ROLE["docked"])
    ax2.set_ylim(bottom=0)
    ax2.spines["top"].set_visible(True)

    ax.set_title("What extra search effort buys")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="center right")
    return ax
