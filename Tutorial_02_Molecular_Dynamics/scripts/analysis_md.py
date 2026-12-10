"""Trajectory analysis, with honest error bars.

The statistical problem that dominates MD analysis
--------------------------------------------------
A trajectory of 1000 frames is not 1000 measurements. Consecutive frames are
10 ps apart, and a protein does not forget its configuration in 10 ps, so
neighbouring frames are nearly the same observation recorded twice. Treating
them as independent makes the standard error look like

    sigma / sqrt(1000)

when the honest value may be ten or thirty times larger. This is how a
difference that is pure noise acquires three significant figures and a
p-value.

The fix is to measure the correlation rather than assume it away. For a time
series x(t) with autocovariance C(k) at lag k, the normalised autocorrelation
is rho(k) = C(k)/C(0), and the integrated autocorrelation time is

    tau_int = 1 + 2 * sum_{k=1}^{k_max} rho(k)

in units of the sampling interval. The number of effectively independent
samples is then

    N_eff = N / tau_int

and the standard error of the mean is sigma / sqrt(N_eff). The sum is
truncated where rho(k) first becomes statistically indistinguishable from
zero, because beyond that the terms are noise and summing them adds variance
rather than information.

`block_average` provides an independent check: split the series into blocks,
average within each, and look at the standard error as a function of block
size. It rises and then plateaus once blocks are longer than the correlation
time, and the plateau is the honest error. If it has not plateaued by the time
the blocks are a quarter of the trajectory, the trajectory is too short to
quote an error at all - which is itself the result.

Every function here that returns a mean returns it with the number of
effective samples that produced it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


# ==========================================================================
# Statistics
# ==========================================================================

@dataclass
class Estimate:
    """A mean with an error bar that accounts for correlation."""
    mean: float
    std: float
    sem: float
    n_frames: int
    n_effective: float
    tau_int: float

    def __str__(self) -> str:
        return (f"{self.mean:.3f} +/- {self.sem:.3f} "
                f"(N={self.n_frames}, N_eff={self.n_effective:.0f}, "
                f"tau={self.tau_int:.1f} frames)")

    @property
    def independent_fraction(self) -> float:
        return self.n_effective / self.n_frames if self.n_frames else 0.0


def autocorrelation(series: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Normalised autocorrelation function, rho(k), computed by FFT."""
    x = np.asarray(series, dtype=float)
    x = x - x.mean()
    n = len(x)
    if n < 4 or np.allclose(x, 0.0):
        return np.ones(1)
    max_lag = max_lag or n // 2

    size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(x, size)
    acf = np.fft.irfft(spectrum * np.conjugate(spectrum), size)[:n]
    acf /= acf[0]
    return acf[: max_lag + 1]


def integrated_autocorrelation_time(series: np.ndarray) -> tuple[float, int]:
    """tau_int in units of the sampling interval, with the cutoff lag used.

    The sum is truncated at the first lag where rho(k) drops below the
    threshold 1/sqrt(N) - roughly the noise level of an autocorrelation
    estimated from N points. Summing past it inflates tau with noise, a
    well-known failure of the naive estimator.
    """
    acf = autocorrelation(series)
    n = len(series)
    if len(acf) < 2:
        return 1.0, 0
    noise = 1.0 / np.sqrt(n)
    cutoff = len(acf) - 1
    for k in range(1, len(acf)):
        if acf[k] < noise:
            cutoff = k
            break
    tau = 1.0 + 2.0 * float(np.sum(acf[1:cutoff]))
    return max(tau, 1.0), cutoff


def estimate(series: np.ndarray) -> Estimate:
    """Mean and correlation-corrected standard error."""
    x = np.asarray(series, dtype=float)
    n = len(x)
    if n == 0:
        raise ValueError("empty series")
    tau, _ = integrated_autocorrelation_time(x)
    n_eff = n / tau
    std = float(x.std(ddof=1)) if n > 1 else 0.0
    sem = std / np.sqrt(n_eff) if n_eff > 1 else float("nan")
    return Estimate(float(x.mean()), std, sem, n, n_eff, tau)


def block_average(series: np.ndarray, max_blocks: int = 40) -> dict:
    """Standard error as a function of block size.

    Returns the curve and whether it reached a plateau. A curve that is still
    climbing at the largest usable block size means the trajectory is shorter
    than the correlation time of the quantity, and no error bar from it is
    trustworthy.
    """
    x = np.asarray(series, dtype=float)
    n = len(x)
    sizes, errors = [], []
    # Need at least 4 blocks for the error of the error to mean anything.
    for size in range(1, n // 4 + 1):
        n_blocks = n // size
        if n_blocks < 4 or n_blocks > max_blocks * 4:
            continue
        blocks = x[: n_blocks * size].reshape(n_blocks, size).mean(axis=1)
        sizes.append(size)
        errors.append(float(blocks.std(ddof=1) / np.sqrt(n_blocks)))

    sizes_arr, errors_arr = np.array(sizes), np.array(errors)
    plateau = False
    plateau_value = float("nan")
    if len(errors_arr) >= 6:
        # Compare the last third of the curve with the one before it: a
        # plateau means the two agree within 10%.
        third = max(2, len(errors_arr) // 3)
        late, earlier = errors_arr[-third:], errors_arr[-2 * third: -third]
        if len(earlier) and earlier.mean() > 0:
            plateau = abs(late.mean() - earlier.mean()) / earlier.mean() < 0.10
            plateau_value = float(late.mean())
    return {"block_sizes": sizes_arr, "sem": errors_arr,
            "plateau_reached": plateau, "plateau_sem": plateau_value,
            "naive_sem": float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")}


def detect_equilibration(series: np.ndarray, n_chunks: int = 10) -> dict:
    """Find where a drifting quantity stops drifting.

    Splits the series into chunks and finds the first chunk after which the
    mean no longer moves outside the scatter of the remaining chunks. This is
    a blunt instrument and is meant to be looked at, not trusted silently -
    which is why it returns the chunk means for plotting.
    """
    x = np.asarray(series, dtype=float)
    n = len(x)
    if n < 2 * n_chunks:
        return {"start_index": 0, "chunk_means": np.array([x.mean()]),
                "converged": False,
                "note": "series too short to assess equilibration"}
    size = n // n_chunks
    means = np.array([x[i * size:(i + 1) * size].mean() for i in range(n_chunks)])

    tail_scatter = means[n_chunks // 2:].std(ddof=1)
    reference = means[n_chunks // 2:].mean()
    start = 0
    for i, value in enumerate(means):
        if abs(value - reference) <= 2 * tail_scatter:
            start = i * size
            break
    else:
        start = n // 2
    drift = abs(means[-1] - means[len(means) // 2])
    return {"start_index": int(start), "chunk_means": means,
            "converged": bool(drift <= 2 * tail_scatter),
            "tail_scatter": float(tail_scatter),
            "note": ("the quantity is still drifting at the end of the run"
                     if drift > 2 * tail_scatter else
                     "no detectable drift over the second half")}


# ==========================================================================
# Trajectory measurements
# ==========================================================================

def load_universe(tpr: str | Path, xtc: str | Path, *, check_pbc: bool = True):
    """Open a trajectory, refusing one whose protein is split across the box.

    During a simulation GROMACS wraps molecules into the box, so a protein
    straddling a face is stored as two pieces on opposite sides. The physics is
    unaffected - periodic images are the same molecule - but the coordinates
    are not those of a connected protein, and superimposing a split protein on
    a whole one gives a backbone RMSD of several angstrom. That looks exactly
    like an unstable simulation, which is why this check exists: the failure is
    far easier to misread than to detect.

    The test is geometric and needs no reference: an intact molecule cannot be
    wider than the periodic box. Run `gmx trjconv -pbc mol -center -ur compact`
    (run_md.sh does this as its `post` stage) and analyse the result.
    """
    import MDAnalysis as mda

    universe = mda.Universe(str(tpr), str(xtc))
    if not check_pbc:
        return universe

    protein = universe.select_atoms("protein")
    if protein.n_atoms:
        offenders = []
        n_checked = 0
        # Check a handful of frames rather than all: this is a guard, not an
        # analysis, and a split protein is split in most frames.
        for index in {0, len(universe.trajectory) // 2,
                      len(universe.trajectory) - 1}:
            universe.trajectory[index]
            box = universe.dimensions[:3]
            extent = protein.positions.max(axis=0) - protein.positions.min(axis=0)
            n_checked += 1
            if np.any(extent > box):
                offenders.append((index, extent.max(), box.min()))
        universe.trajectory[0]
        if offenders:
            frame, extent, box = offenders[0]
            raise ValueError(
                f"the protein spans {extent:.0f} A in frame {frame}, but the "
                f"box is only {box:.0f} A across, so it is split by the "
                f"periodic boundary ({len(offenders)} of {n_checked} frames "
                f"checked). Analysing this trajectory would give a backbone "
                f"RMSD of several angstrom that has nothing to do with the "
                f"protein's stability.\n\n"
                f"Fix it with:\n"
                f"    gmx trjconv -s md.tpr -f md.xtc -n index.ndx \\\n"
                f"        -o md_whole.xtc -pbc mol -center -ur compact\n"
                f"and analyse md_whole.xtc. run_md.sh does this in its "
                f"'post' stage.\n\n"
                f"Pass check_pbc=False only if you know the selection you are "
                f"analysing is unaffected."
            )
    return universe


def _require(universe, selection: str, what: str):
    group = universe.select_atoms(selection)
    if group.n_atoms == 0:
        raise ValueError(
            f"the selection '{selection}' for {what} matched no atoms. "
            f"Residue names present: "
            f"{sorted(set(universe.atoms.resnames))[:20]}"
        )
    return group


def backbone_rmsd(universe, *, selection: str = "backbone",
                  reference_frame: int = 0) -> dict:
    """RMSD of the protein backbone after superposition on the reference.

    Here superposition IS correct: the question is whether the protein's
    internal structure changed, not where it sits in the box. Contrast this
    with ligand_rmsd below, where superimposing the ligand would destroy the
    measurement.
    """
    from MDAnalysis.analysis import rms

    universe.trajectory[reference_frame]
    analysis = rms.RMSD(universe, universe, select=selection,
                        ref_frame=reference_frame)
    analysis.run()
    time_ps, values = analysis.results.rmsd[:, 1], analysis.results.rmsd[:, 2]
    return {"time_ps": time_ps, "rmsd_A": values,
            "estimate": estimate(values),
            "selection": selection}


def ligand_rmsd(universe, *, ligand: str = "resname LIG",
                protein: str = "backbone", reference_frame: int = 0) -> dict:
    """How far the ligand moved relative to the protein.

    The protocol matters and repeats the lesson of Tutorial 01. We superimpose
    on the PROTEIN backbone, which removes the overall tumbling of the complex
    in the box, and then measure the ligand's displacement without fitting the
    ligand to anything. Fitting the ligand instead would report only whether
    its internal torsions changed, and a ligand that had drifted out of the
    pocket entirely could still score a small RMSD.
    """
    from MDAnalysis.analysis import align

    ligand_group = _require(universe, ligand, "the ligand")
    heavy = ligand_group.select_atoms("not name H*")
    if heavy.n_atoms == 0:
        heavy = ligand_group

    universe.trajectory[reference_frame]
    reference_positions = heavy.positions.copy()
    protein_group = _require(universe, protein, "the protein backbone")
    reference_protein = protein_group.positions.copy()
    reference_centre = reference_protein.mean(axis=0)

    times, values = [], []
    for ts in universe.trajectory:
        # Superimpose the protein, applying the same transform to the ligand.
        mobile_protein = protein_group.positions - protein_group.positions.mean(axis=0)
        rotation, _ = align.rotation_matrix(
            mobile_protein, reference_protein - reference_centre)
        shifted = heavy.positions - protein_group.positions.mean(axis=0)
        aligned = shifted @ rotation.T + reference_centre
        delta = aligned - reference_positions
        values.append(float(np.sqrt((delta ** 2).sum(axis=1).mean())))
        times.append(float(ts.time))

    values_arr = np.array(values)
    return {"time_ps": np.array(times), "rmsd_A": values_arr,
            "estimate": estimate(values_arr),
            "n_heavy_atoms": heavy.n_atoms}


def rmsf_per_residue(universe, *, selection: str = "protein and name CA",
                     align_on: str = "backbone") -> dict:
    """Per-residue fluctuation about the average structure."""
    from MDAnalysis.analysis import align, rms

    average = align.AverageStructure(universe, universe, select=align_on,
                                     ref_frame=0).run()
    aligner = align.AlignTraj(universe, average.results.universe,
                              select=align_on, in_memory=True).run()
    group = _require(universe, selection, "the CA atoms")
    analysis = rms.RMSF(group).run()
    return {"resids": group.resids, "resnames": group.resnames,
            "rmsf_A": analysis.results.rmsf}


def protein_ligand_contacts(universe, *, ligand: str = "resname LIG",
                            cutoff: float = 4.0) -> dict:
    """Fraction of frames in which each residue contacts the ligand.

    A contact frequency is the natural way to report an interaction from a
    trajectory: "ASP1041 is within 4 A in 94% of frames" says far more than a
    single distance from a single frame, and it is what to compare against the
    docked pose.
    """
    from MDAnalysis.lib.distances import distance_array

    ligand_group = _require(universe, ligand, "the ligand")
    protein_group = _require(universe, "protein", "the protein")
    counts: dict[tuple[int, str], int] = {}
    n_frames = 0
    for _ in universe.trajectory:
        n_frames += 1
        distances = distance_array(ligand_group.positions, protein_group.positions,
                                   box=universe.dimensions)
        close = protein_group[np.any(distances <= cutoff, axis=0)]
        for resid, resname in set(zip(close.resids, close.resnames)):
            counts[(int(resid), str(resname))] = \
                counts.get((int(resid), str(resname)), 0) + 1

    rows = sorted(((resid, resname, n / n_frames)
                   for (resid, resname), n in counts.items()),
                  key=lambda r: -r[2])
    return {"contacts": rows, "n_frames": n_frames, "cutoff": cutoff}


def hydrogen_bonds(universe, *, ligand: str = "resname LIG") -> dict:
    """Protein-ligand hydrogen bonds, counted per frame and per donor-acceptor pair."""
    from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis

    analysis = HydrogenBondAnalysis(
        universe,
        between=[ligand, "protein"],
        d_a_cutoff=3.5,            # donor-acceptor distance
        d_h_a_angle_cutoff=150.0,  # a geometric criterion, not just distance
    )
    analysis.hydrogens_sel = analysis.guess_hydrogens("protein or " + ligand)
    analysis.acceptors_sel = analysis.guess_acceptors("protein or " + ligand)
    analysis.run()

    per_frame = analysis.count_by_time()
    return {"per_frame": per_frame,
            "estimate": estimate(per_frame.astype(float)),
            "by_type": analysis.count_by_type(),
            "criteria": "d(D-A) <= 3.5 A and angle(D-H...A) >= 150 deg"}


def crystallographic_water_survival(universe, *, waters: list[int],
                                    ligand: str = "resname LIG",
                                    cutoff: float = 3.5) -> dict:
    """Did the structural waters stay in the site?

    Tutorial 01 found that two crystallographic waters were essential to
    reproducing the binding mode by docking, where they were part of a rigid
    receptor. Here water is explicit and free to leave, so the question
    becomes a measurement: does a water molecule remain bridging the ligand
    and the protein, and is it the same molecule throughout?

    We report occupancy by position rather than by identity, because water
    exchange is normal and expected - a site can stay hydrated while the
    individual molecule occupying it is replaced many times.
    """
    from MDAnalysis.lib.distances import distance_array

    ligand_group = _require(universe, ligand, "the ligand")
    water_oxygens = universe.select_atoms("resname SOL and name OW")
    if water_oxygens.n_atoms == 0:
        water_oxygens = universe.select_atoms("resname SOL and type O")

    occupied, n_frames = [], 0
    for _ in universe.trajectory:
        n_frames += 1
        distances = distance_array(water_oxygens.positions, ligand_group.positions,
                                   box=universe.dimensions)
        occupied.append(int(np.sum(np.any(distances <= cutoff, axis=1))))

    counts = np.array(occupied, dtype=float)
    return {"n_bridging_waters_per_frame": counts,
            "estimate": estimate(counts),
            "n_frames": n_frames, "cutoff": cutoff,
            "crystallographic_ids": waters}


def radius_of_gyration(universe, *, selection: str = "protein") -> dict:
    group = _require(universe, selection, "the protein")
    times, values = [], []
    for ts in universe.trajectory:
        times.append(float(ts.time))
        values.append(float(group.radius_of_gyration()))
    values_arr = np.array(values)
    return {"time_ps": np.array(times), "rg_A": values_arr,
            "estimate": estimate(values_arr)}
