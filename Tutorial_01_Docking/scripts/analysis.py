"""Analysis of docking results: ranking, pose quality, and the comparison with
experimental affinity.

The statistics here are deliberately conservative. A congeneric series spanning
four kcal/mol is the hardest possible test for a docking score, and small-sample
correlation coefficients are unstable: with sixteen compounds the 95% interval
on a correlation coefficient is roughly half a unit wide. Reporting a bare
``r = 0.4`` from such a sample invites a conclusion the data cannot support, so
every coefficient here comes with an interval and a sample size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Gas constant in kcal/(mol K), CODATA.
R_KCAL = 1.987204259e-3


# --------------------------------------------------------------------------
# Affinity conversions
# --------------------------------------------------------------------------

@dataclass
class AffinityQuantity:
    """What an experimental affinity number actually is.

    Kd, Ki and IC50 are not interchangeable:

    * **Kd** - the equilibrium dissociation constant of the binary complex.
      This is the quantity that goes into dG0 = R T ln(Kd/c0).
    * **Ki** - an inhibition constant. For competitive inhibition it estimates
      the same dissociation constant, which is why treating a Ki as a Kd is
      usually defensible; for other mechanisms it is not.
    * **IC50** - the concentration producing half-maximal inhibition under one
      particular set of assay conditions. It depends on substrate
      concentration and on the substrate's own Km (the Cheng-Prusoff relation),
      so IC50 values from different assays are not comparable, and converting
      one to a free energy without the assay conditions is not possible.

    The TYK2 series used in this tutorial carries standard binding free
    energies derived from Ki measurements. The accompanying check in
    ``tests/test_structures.py`` confirms that the tabulated value for the
    co-crystal ligand reproduces its reported Ki of 4.8 nM.
    """
    name: str
    convertible_to_dg: bool
    note: str


KD = AffinityQuantity("Kd", True, "equilibrium dissociation constant")
KI = AffinityQuantity("Ki", True,
                      "inhibition constant; equals Kd for competitive inhibition")
IC50 = AffinityQuantity("IC50", False,
                        "assay-dependent; needs Cheng-Prusoff and the assay "
                        "conditions before any thermodynamic interpretation")


def dg_from_constant(value_molar: float, temperature: float = 298.15) -> float:
    """dG0 = R T ln(K / c0), with c0 = 1 mol/L, in kcal/mol."""
    if value_molar <= 0:
        raise ValueError("the constant must be positive")
    return R_KCAL * temperature * math.log(value_molar)


def constant_from_dg(dg_kcal: float, temperature: float = 298.15) -> float:
    """Inverse of :func:`dg_from_constant`, returning mol/L."""
    return math.exp(dg_kcal / (R_KCAL * temperature))


# --------------------------------------------------------------------------
# Correlation with uncertainty
# --------------------------------------------------------------------------

@dataclass
class Correlation:
    kind: str
    coefficient: float
    p_value: float
    n: int
    ci_low: float
    ci_high: float

    def __str__(self) -> str:
        return (f"{self.kind} = {self.coefficient:+.3f} "
                f"[95% CI {self.ci_low:+.3f}, {self.ci_high:+.3f}], "
                f"p = {self.p_value:.3f}, n = {self.n}")

    @property
    def interval_width(self) -> float:
        return self.ci_high - self.ci_low


def _fisher_ci(r: float, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Confidence interval for a correlation coefficient via Fisher's z.

    The transform z = artanh(r) is approximately normal with standard error
    1/sqrt(n-3), which is what makes an interval possible at all for a
    quantity bounded on [-1, 1].
    """
    from scipy import stats

    if n < 5 or abs(r) >= 1.0:
        return (float("nan"), float("nan"))
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    crit = stats.norm.ppf(0.5 + confidence / 2)
    return (math.tanh(z - crit * se), math.tanh(z + crit * se))


def correlate(predicted, experimental, *, kind: str = "pearson",
              min_n: int = 10) -> Correlation:
    """Correlate docking scores with experimental free energies.

    Both quantities are "more negative is better", so a *positive* coefficient
    is the sign of agreement.

    Below ``min_n`` observations this refuses to return a number. That is not
    excess caution: for n = 5 the 95% interval on a correlation coefficient
    spans almost the entire possible range, so the value carries no information
    about whether the method works.
    """
    from scipy import stats

    predicted = np.asarray(predicted, dtype=float)
    experimental = np.asarray(experimental, dtype=float)
    mask = np.isfinite(predicted) & np.isfinite(experimental)
    predicted, experimental = predicted[mask], experimental[mask]
    n = len(predicted)

    if n < min_n:
        raise ValueError(
            f"only {n} paired observations: a correlation coefficient from a sample "
            f"this small is not interpretable (minimum set to {min_n}). Report the "
            f"individual values instead, or dock the full series."
        )

    if kind == "pearson":
        res = stats.pearsonr(predicted, experimental)
        r, p = float(res[0]), float(res[1])
    elif kind == "spearman":
        res = stats.spearmanr(predicted, experimental)
        r, p = float(res.statistic), float(res.pvalue)
    else:
        raise ValueError(f"unknown correlation kind: {kind!r}")

    low, high = _fisher_ci(r, n)
    return Correlation(kind=kind, coefficient=r, p_value=p, n=n,
                       ci_low=low, ci_high=high)


def interpret_correlation(c: Correlation, *, series_is_congeneric: bool = True) -> str:
    """Plain-language reading of a correlation, with the caveats attached."""
    lines = [str(c)]
    if not math.isnan(c.ci_low) and c.ci_low <= 0 <= c.ci_high:
        lines.append(
            "  The interval includes zero, so these data are compatible with no "
            "relationship at all between score and measured affinity."
        )
    elif c.coefficient > 0:
        lines.append(
            "  The interval excludes zero and the sign is right, so there is some "
            "signal - but note the width of the interval before quoting the number."
        )
    else:
        lines.append(
            "  The coefficient is negative: the scores rank the series in the "
            "opposite order to experiment."
        )
    if c.interval_width > 0.6:
        lines.append(
            f"  The 95% interval is {c.interval_width:.2f} units wide. A sample of "
            f"{c.n} cannot pin this down more tightly; treat the point estimate as "
            f"indicative only."
        )
    if series_is_congeneric:
        lines.append(
            "  This is a congeneric series: the compounds share a scaffold and differ "
            "by small substituents. Ranking within such a series is the hardest case "
            "for an empirical scoring function, because the differences in affinity "
            "arise from exactly the effects - desolvation, subtle electrostatics, "
            "entropy - that a fast docking score approximates most crudely. A poor "
            "correlation here is the expected result, not evidence of a broken setup."
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def ranking_table(results, experimental: dict[str, float] | None = None,
                  reference_rmsd: dict[str, float] | None = None):
    """Build the main results table, sorted by docking score.

    Includes the experimental rank next to the predicted one, because the
    interesting question is not the scores themselves but whether their *order*
    matches.
    """
    import pandas as pd

    rows = []
    for r in results:
        row = {
            "ligand": r.ligand,
            "vina_score_kcal_mol": round(r.best_score, 2),
            "n_poses": len(r.scores),
            "active_torsions": r.n_active_torsions,
            "seconds": round(r.seconds, 1),
        }
        if r.rmsd_to_reference is not None:
            row["top_pose_rmsd_A"] = round(float(r.rmsd_to_reference[0]), 2)
            row["best_pose_rmsd_A"] = round(float(r.rmsd_to_reference.min()), 2)
            row["best_pose_rank"] = int(np.argmin(r.rmsd_to_reference)) + 1
        if reference_rmsd and r.ligand in reference_rmsd:
            row["ref_rmsd_A"] = round(reference_rmsd[r.ligand], 2)
        if experimental and r.ligand in experimental:
            row["dG_exp_kcal_mol"] = experimental[r.ligand]
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("vina_score_kcal_mol").reset_index(drop=True)
    df.insert(1, "predicted_rank", np.arange(1, len(df) + 1))

    if "dG_exp_kcal_mol" in df.columns and df["dG_exp_kcal_mol"].notna().all():
        df["experimental_rank"] = df["dG_exp_kcal_mol"].rank(method="min").astype(int)
        df["rank_error"] = df["predicted_rank"] - df["experimental_rank"]
    return df


def score_spread_warning(scores, experimental) -> str | None:
    """Flag the case where the scores cannot resolve the experimental range.

    If the predicted values span much less than the measured ones, the method
    has no chance of reproducing the ranking regardless of correlation: the
    signal is below the method's resolution.
    """
    scores = np.asarray(scores, dtype=float)
    experimental = np.asarray(experimental, dtype=float)
    s_span = float(scores.max() - scores.min())
    e_span = float(experimental.max() - experimental.min())
    if s_span < 0.5 * e_span:
        return (
            f"The docking scores span {s_span:.2f} kcal/mol while the measured "
            f"affinities span {e_span:.2f} kcal/mol. The predictions are compressed "
            f"into a range narrower than the effect being predicted, so differences "
            f"between most of these compounds are not resolved by the score. "
            f"Vina's own documentation puts the scoring function's error at roughly "
            f"2-3 kcal/mol, which is comparable to the entire experimental range here."
        )
    return None


def pose_quality_summary(results, threshold: float = 2.0) -> dict:
    """Aggregate pose reproduction over a set of results."""
    top = np.array([float(r.rmsd_to_reference[0]) for r in results
                    if r.rmsd_to_reference is not None])
    best = np.array([float(r.rmsd_to_reference.min()) for r in results
                     if r.rmsd_to_reference is not None])
    if top.size == 0:
        return {}
    return {
        "n_ligands": int(top.size),
        "threshold_A": threshold,
        "top_pose_success": int((top <= threshold).sum()),
        "any_pose_success": int((best <= threshold).sum()),
        "median_top_pose_rmsd_A": float(np.median(top)),
        "median_best_pose_rmsd_A": float(np.median(best)),
        "top_pose_success_rate": float((top <= threshold).mean()),
        "any_pose_success_rate": float((best <= threshold).mean()),
    }
