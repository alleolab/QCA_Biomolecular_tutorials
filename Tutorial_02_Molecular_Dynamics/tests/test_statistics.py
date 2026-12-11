"""Tests for the trajectory statistics in `analysis_md`.

These are the functions that decide whether a number from the simulation is
worth quoting, so they are tested against series whose answers are known
analytically rather than against a trajectory.

The failure these guard against is specific: a correlated series analysed as
if it were independent produces an error bar several times too small, and
nothing in the output looks wrong. Every test below therefore checks a
quantity that would still *look* reasonable if the correlation handling were
removed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
TUTORIAL = HERE.parent
sys.path.insert(0, str(TUTORIAL / "scripts"))

import analysis_md as amd  # noqa: E402

SEED = 20261210


def white_noise(n=4000, mean=0.0, sigma=1.0, seed=SEED):
    """Uncorrelated samples: tau = 1 by construction."""
    return np.random.default_rng(seed).normal(mean, sigma, n)


def ar1(n=20000, phi=0.9, sigma=1.0, seed=SEED):
    """First-order autoregressive series.

    Its autocorrelation is rho(k) = phi**k, so the integrated autocorrelation
    time has a closed form, tau = (1 + phi) / (1 - phi). For phi = 0.9 that is
    19 sampling intervals: the series carries 19 times less information than
    its length suggests.
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, n)
    x = np.empty(n)
    x[0] = noise[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + noise[i]
    return x


def ar1_tau(phi):
    return (1.0 + phi) / (1.0 - phi)


# ------------------------------------------------------------ autocorrelation

def test_autocorrelation_starts_at_one():
    acf = amd.autocorrelation(white_noise())
    assert acf[0] == pytest.approx(1.0)


def test_autocorrelation_of_noise_decays_immediately():
    acf = amd.autocorrelation(white_noise(n=8000))
    assert np.all(np.abs(acf[1:50]) < 0.1)


def test_autocorrelation_matches_the_analytic_form():
    """rho(k) = phi**k for an AR(1) process."""
    phi = 0.8
    acf = amd.autocorrelation(ar1(n=200000, phi=phi))
    for lag in (1, 2, 5, 10):
        assert acf[lag] == pytest.approx(phi ** lag, abs=0.03)


def test_autocorrelation_survives_a_constant_series():
    """A quantity that never changes must not divide by zero."""
    acf = amd.autocorrelation(np.full(500, 3.7))
    assert np.all(np.isfinite(acf))


# ------------------------------------------- integrated autocorrelation time

def test_tau_is_about_one_for_independent_samples():
    tau, _ = amd.integrated_autocorrelation_time(white_noise(n=8000))
    assert 1.0 <= tau < 2.0


@pytest.mark.parametrize("phi", [0.5, 0.8, 0.9])
def test_tau_recovers_the_analytic_value(phi):
    tau, _ = amd.integrated_autocorrelation_time(ar1(n=200000, phi=phi))
    expected = ar1_tau(phi)
    assert tau == pytest.approx(expected, rel=0.25), (
        f"tau={tau:.2f} for phi={phi}, expected about {expected:.2f}")


def test_tau_is_never_below_one():
    """Below 1 would mean more information than samples."""
    for seed in range(5):
        tau, _ = amd.integrated_autocorrelation_time(white_noise(n=1000, seed=seed))
        assert tau >= 1.0


def test_tau_sum_is_truncated_not_run_to_the_end():
    """The cutoff is the point of the estimator; without it tau is noise."""
    _, cutoff = amd.integrated_autocorrelation_time(white_noise(n=8000))
    assert cutoff < 100, "an uncorrelated series should cut off almost at once"


# -------------------------------------------------------------------- estimate

def test_estimate_recovers_the_mean():
    est = amd.estimate(white_noise(n=5000, mean=2.5, sigma=0.4))
    assert est.mean == pytest.approx(2.5, abs=0.02)


def test_error_bar_widens_for_correlated_data():
    """The whole point: the same scatter, less information.

    Both series have comparable variance, but the correlated one holds far
    fewer independent samples, so its error bar must be substantially larger.
    """
    correlated = ar1(n=20000, phi=0.9)
    independent = white_noise(n=20000, sigma=correlated.std())

    est_c = amd.estimate(correlated)
    est_i = amd.estimate(independent)

    assert est_c.sem > 3 * est_i.sem
    naive = correlated.std(ddof=1) / np.sqrt(len(correlated))
    assert est_c.sem > 3 * naive, (
        "a correlated series analysed naively gets an error bar several times "
        "too small; that is the error this function exists to prevent")


def test_effective_sample_size_matches_the_analytic_tau():
    phi = 0.9
    series = ar1(n=20000, phi=phi)
    est = amd.estimate(series)
    assert est.n_effective == pytest.approx(len(series) / ar1_tau(phi), rel=0.3)
    assert est.n_effective < est.n_frames


def test_independent_samples_keep_their_sample_size():
    est = amd.estimate(white_noise(n=4000))
    assert est.independent_fraction > 0.5


def test_estimate_rejects_an_empty_series():
    with pytest.raises(ValueError):
        amd.estimate(np.array([]))


def test_estimate_is_printable_without_crashing():
    text = str(amd.estimate(white_noise(n=100)))
    assert "N_eff" in text and "tau" in text


# --------------------------------------------------------------- block average

def test_block_average_plateaus_at_the_correlated_error():
    """The block curve must climb to the correlation-corrected error."""
    series = ar1(n=20000, phi=0.9)
    blocks = amd.block_average(series)
    assert blocks["plateau_reached"], "a 20,000-point AR(1) series should plateau"
    assert blocks["plateau_sem"] > 2 * blocks["naive_sem"]


def test_block_average_agrees_with_the_tau_based_error():
    """Two independent routes to the same error bar should agree."""
    series = ar1(n=20000, phi=0.9)
    blocks = amd.block_average(series)
    est = amd.estimate(series)
    assert blocks["plateau_sem"] == pytest.approx(est.sem, rel=0.5)


def test_block_curve_is_flat_for_independent_data():
    blocks = amd.block_average(white_noise(n=8000))
    assert blocks["plateau_reached"]
    assert blocks["plateau_sem"] == pytest.approx(blocks["naive_sem"], rel=0.4)


def test_no_plateau_when_the_series_is_shorter_than_its_correlation_time():
    """The honest answer when the run is too short: no plateau.

    tau = 199 sampling intervals in a 2,000-point series leaves about ten
    independent samples. The block curve never flattens, and saying so is the
    point - a plateau reported here would be an error bar nobody should quote.
    """
    series = ar1(n=2000, phi=0.99)
    blocks = amd.block_average(series)
    assert not blocks["plateau_reached"]


def test_plateau_is_judged_only_where_the_curve_is_precise():
    """Flatness must not be decided by the noisiest points on the curve.

    An SEM from four blocks carries 41% uncertainty of its own. Judging a
    plateau against a fixed tolerance let that noise decide, and called
    genuinely independent data "still climbing" about half the time. This
    test pins the regression: across seeds, white noise must plateau every
    time.
    """
    for seed in range(8):
        blocks = amd.block_average(white_noise(n=8000, seed=seed))
        assert blocks["plateau_reached"], f"seed {seed} failed to plateau"
        assert blocks["plateau_sem"] == pytest.approx(
            blocks["naive_sem"], rel=0.3)


def test_block_curve_reports_how_many_blocks_each_point_used():
    blocks = amd.block_average(white_noise(n=8000))
    assert np.all(blocks["n_blocks"] >= 4)
    assert np.all(np.diff(blocks["n_blocks"]) <= 0)
    assert np.all(blocks["sem_uncertainty"] > 0)


def test_block_sizes_increase_and_errors_are_finite():
    blocks = amd.block_average(ar1(n=5000))
    assert np.all(np.diff(blocks["block_sizes"]) > 0)
    assert np.all(np.isfinite(blocks["sem"]))


# ---------------------------------------------------------------- equilibration

def test_equilibration_detected_in_a_drifting_series():
    """A ramp that flattens: the start index must fall after the ramp."""
    rng = np.random.default_rng(SEED)
    ramp = np.linspace(0.0, 5.0, 300)
    flat = np.full(700, 5.0)
    series = np.concatenate([ramp, flat]) + rng.normal(0, 0.05, 1000)

    result = amd.detect_equilibration(series)
    assert result["start_index"] >= 200, (
        f"start_index={result['start_index']} still sits inside the ramp")
    assert result["converged"]


def test_no_equilibration_needed_for_a_stationary_series():
    result = amd.detect_equilibration(white_noise(n=1000, mean=4.0))
    assert result["start_index"] == 0
    assert result["converged"]


def test_persistent_drift_is_reported_as_unconverged():
    """A series still climbing at the end must not be called equilibrated."""
    rng = np.random.default_rng(SEED)
    series = np.linspace(0.0, 10.0, 1000) + rng.normal(0, 0.05, 1000)
    result = amd.detect_equilibration(series)
    assert not result["converged"]
    assert "drifting" in result["note"]


def test_short_series_says_so_rather_than_guessing():
    result = amd.detect_equilibration(np.arange(5, dtype=float))
    assert not result["converged"]
    assert "too short" in result["note"]
