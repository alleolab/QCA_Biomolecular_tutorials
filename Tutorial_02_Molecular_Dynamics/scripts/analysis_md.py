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


# Below this many blocks, an SEM estimated from them is too noisy to say
# anything about flatness: at 4 blocks its own relative uncertainty is 41%.
MIN_BLOCKS_FOR_PLATEAU = 32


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
    counts_arr = n // np.maximum(sizes_arr, 1)

    # How precise is each point on the curve? An SEM estimated from B blocks
    # carries a relative uncertainty of about 1/sqrt(2(B-1)): 13% at 32
    # blocks, but 41% at the 4 blocks the largest block sizes leave. Judging
    # flatness against a fixed tolerance therefore calls a perfectly flat
    # curve "still climbing" whenever the noisiest points happen to scatter -
    # which, measured on independent data where a plateau certainly exists,
    # happened about half the time.
    #
    # So the plateau is judged only where the curve is precise enough to be
    # judged, and against that precision rather than a fixed percentage.
    uncertainty = errors_arr / np.sqrt(2 * np.maximum(counts_arr - 1, 1))
    reliable = counts_arr >= MIN_BLOCKS_FOR_PLATEAU

    plateau = False
    plateau_value = float("nan")
    if reliable.sum() >= 6:
        region = errors_arr[reliable]
        relative_noise = float(np.mean(
            1.0 / np.sqrt(2 * np.maximum(counts_arr[reliable] - 1, 1))))
        half = len(region) // 2
        early, late = region[:half], region[half:]
        if early.mean() > 0:
            difference = abs(late.mean() - early.mean()) / early.mean()
            plateau = bool(difference <= 2 * relative_noise)
        plateau_value = float(late.mean())

    return {"block_sizes": sizes_arr, "sem": errors_arr,
            "n_blocks": counts_arr, "sem_uncertainty": uncertainty,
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

def restore_crystallographic_resids(universe, coordinates: str | Path) -> dict:
    """Put the crystallographic residue numbers back, from a coordinate file.

    A `.tpr` does not carry them. GROMACS numbers residues 1..N in the
    topology, so `MDAnalysis.Universe(tpr, xtc)` reports the TYK2 kinase
    domain as residues 1-288 even though every structure file, every figure
    axis and Tutorial 01's binding-site list use the crystallographic
    numbering, 890-1177.

    Nothing fails when this is wrong. `resid 1041` simply selects no atoms,
    a contact list comes back labelled with numbers that look plausible, and
    a comparison against the docked site shows zero residues in common - all
    without an error. So the numbering is restored here, from a `.gro` written
    alongside the trajectory, and the transfer is checked before it is made.
    """
    import MDAnalysis as mda

    reference = mda.Universe(str(coordinates))
    if reference.residues.n_residues != universe.residues.n_residues:
        raise ValueError(
            f"{coordinates} has {reference.residues.n_residues} residues but "
            f"the trajectory has {universe.residues.n_residues}: these are "
            f"not the same system, so the numbering cannot be transferred."
        )
    if not np.array_equal(reference.residues.resnames,
                          universe.residues.resnames):
        raise ValueError(
            f"{coordinates} and the trajectory disagree on residue names, so "
            f"they are not the same system in the same order."
        )

    before = universe.select_atoms("protein").residues.resids
    universe.residues.resids = reference.residues.resids
    after = universe.select_atoms("protein").residues.resids
    return {"source": str(coordinates), "n_residues": len(after),
            "protein_first": int(after[0]), "protein_last": int(after[-1]),
            "changed": not np.array_equal(before, after)}


def load_universe(tpr: str | Path, xtc: str | Path, *, check_pbc: bool = True,
                  resids_from: str | Path | None = None):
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

    # Residue numbering: see restore_crystallographic_resids. Unless told
    # otherwise, look for a .gro written beside the trajectory.
    candidates = ([Path(resids_from)] if resids_from is not None else
                  [Path(xtc).with_suffix(".gro"),
                   Path(xtc).parent / "md.gro",
                   Path(xtc).parent / "npt.gro"])
    for candidate in candidates:
        if candidate.is_file():
            restore_crystallographic_resids(universe, candidate)
            break
    else:
        first = universe.select_atoms("protein").residues
        if first.n_residues and first.resids[0] == 1:
            print(
                "WARNING: residue numbering runs from 1, not the "
                "crystallographic 890-1177, and no .gro was found beside the "
                "trajectory to restore it from. Selections such as "
                "'resid 1041' will match nothing. Pass resids_from=<file.gro> "
                "to load_universe."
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


def _count_by_type(universe, table) -> np.ndarray:
    """count_by_type, but for a table already filtered by angle.

    MDAnalysis's own `count_by_type` re-reads the unfiltered results, so it
    would report pairs that the angular criterion excluded.
    """
    if table.size == 0:
        return np.empty((0, 3), dtype=object)
    donors = universe.atoms[table[:, 1].astype(int)]
    acceptors = universe.atoms[table[:, 3].astype(int)]
    labels = [f"{d.resname}:{d.type}\t{a.resname}:{a.type}"
              for d, a in zip(donors, acceptors)]
    unique, totals = np.unique(labels, return_counts=True)
    rows = []
    for label, total in zip(unique, totals):
        donor, acceptor = label.split("\t")
        rows.append([donor, acceptor, str(int(total))])
    rows.sort(key=lambda row: -int(row[2]))
    return np.array(rows, dtype=object)


def polar_selections(universe, region: str) -> dict:
    """Donor, hydrogen and acceptor selections, defined by chemistry not charge.

    MDAnalysis's `guess_hydrogens` keeps hydrogens whose partial charge exceeds
    0.3 e. In ff14SB the **backbone amide hydrogen carries 0.272 e**, so it
    falls below that threshold and every protein N-H disappears from the
    donor list. The analysis then runs, reports a number, and silently cannot
    see any hydrogen bond the protein donates - which for a kinase hinge
    binder is most of the interesting ones.

    A polar hydrogen is one bonded to nitrogen or oxygen. That is the
    definition used here, read from the bonds in the `.tpr`, and it does not
    depend on a force field's charge conventions. Masses identify the heavy
    atoms (N 14.01, O 16.00) without relying on atom-type names, which differ
    between the protein (ff14SB: N, O) and the ligand (GAFF2: ns, nb, o).
    """
    heavy = f"{region} and mass 13.5 to 16.5"
    return {
        "hydrogens": f"{region} and mass 0.9 to 1.2 and bonded ({heavy})",
        "donors": f"{heavy} and bonded ({region} and mass 0.9 to 1.2)",
        "acceptors": heavy,
    }


def hydrogen_bonds(universe, *, ligand: str = "resname LIG",
                   d_a_cutoff: float = 3.5,
                   angle_cutoff: float = 150.0,
                   angle_sensitivity: tuple = (120.0, 130.0, 140.0, 150.0)) -> dict:
    """Protein-ligand hydrogen bonds, counted per frame and per donor-acceptor pair.

    `angle_sensitivity` repeats the count at other angular criteria. That is
    not padding: for this system the hinge hydrogen bonds sit almost exactly
    at the conventional 150 degree cutoff, so the occupancy you report is
    decided as much by the criterion as by the trajectory. A single number
    would hide that.
    """
    from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis

    region = f"(protein or {ligand})"
    selections = polar_selections(universe, region)

    # One pass, at the loosest criterion asked for, and the stricter ones are
    # obtained by filtering its table. Each pass reads all 1001 frames and
    # searches 50,000 atoms, so running it once per criterion made this the
    # slowest cell in the notebook for no reason: MDAnalysis already records
    # the D-H...A angle of every bond it finds, in column 5 of
    # `results.hbonds`. Filtering that is exact, not an approximation - a bond
    # at 152 degrees is in the 150 degree set by definition.
    loosest = min(list(angle_sensitivity) + [angle_cutoff])
    analysis = HydrogenBondAnalysis(
        universe,
        between=[ligand, "protein"],
        donors_sel=selections["donors"],
        hydrogens_sel=selections["hydrogens"],
        acceptors_sel=selections["acceptors"],
        d_a_cutoff=d_a_cutoff,
        d_h_a_angle_cutoff=loosest,
    )
    analysis.run()

    table = analysis.results.hbonds
    frames = np.unique(analysis.frames)
    n_frames = len(analysis.frames)

    def counts_at(angle):
        """Hydrogen bonds per frame, for bonds at or above `angle`."""
        if table.size == 0:
            return np.zeros(n_frames)
        kept = table[table[:, 5] >= angle]
        per_frame = np.zeros(n_frames)
        if kept.size:
            found, totals = np.unique(kept[:, 0], return_counts=True)
            index = np.searchsorted(frames, found.astype(int))
            per_frame[index] = totals
        return per_frame

    per_frame = counts_at(angle_cutoff)
    sensitivity = {angle: float(counts_at(angle).mean())
                   for angle in angle_sensitivity}

    kept_at_cutoff = (table[table[:, 5] >= angle_cutoff]
                      if table.size else table)
    by_type = _count_by_type(universe, kept_at_cutoff)

    return {"per_frame": per_frame,
            "estimate": estimate(per_frame.astype(float)),
            "by_type": by_type,
            "n_donors": universe.select_atoms(selections["donors"]).n_atoms,
            "n_polar_hydrogens": universe.select_atoms(selections["hydrogens"]).n_atoms,
            "angle_sensitivity": sensitivity,
            "criteria": (f"d(D-A) <= {d_a_cutoff} A and "
                         f"angle(D-H...A) >= {angle_cutoff} deg")}


def bridging_waters(universe, *, ligand: str = "resname LIG",
                    cutoff: float = 3.5,
                    track_resids: list[int] | None = None) -> dict:
    """Waters that bridge the ligand to the protein, frame by frame.

    Tutorial 01 kept two crystallographic waters because docking could not
    reproduce the binding mode without them, in a model where the receptor
    and its waters were rigid. Here water is explicit and free to leave, so
    the claim becomes testable - but only if the right thing is measured.

    **Counting waters near the ligand is not that measurement.** A partly
    exposed ligand has a dozen waters within 3.5 A of it at any instant,
    almost all of them bulk solvent passing by. What Tutorial 01 relied on is
    a water simultaneously in contact with the ligand *and* the protein, so
    that is what is counted here.

    A note on identity, because it is an easy and invisible mistake: the
    crystallographic water numbering does **not** survive into the
    simulation. `gmx pdb2gmx` and `gmx solvate` renumber every water
    sequentially, so the SOL residue numbered 1340 in the trajectory is an
    arbitrary bulk water, not crystallographic water 1340. Selecting by those
    ids yields plausible-looking numbers about the wrong molecules. Pass
    `track_resids` only with ids in *simulation* numbering.

    Occupancy is reported by position rather than identity: exchange is
    normal, and a site can stay occupied while the molecule in it is
    replaced many times.
    """
    from MDAnalysis.lib.distances import distance_array

    ligand_group = _require(universe, ligand, "the ligand")
    protein = _require(universe, "protein", "the protein")
    oxygens = universe.select_atoms("resname SOL and name OW")
    if oxygens.n_atoms == 0:
        oxygens = universe.select_atoms("resname SOL and type O")

    bridging, near_ligand, tracked = [], [], []
    tracked_group = None
    if track_resids:
        selection = " or ".join(f"resid {r}" for r in track_resids)
        tracked_group = universe.select_atoms(f"resname SOL and ({selection}) and name OW")

    n_frames = 0
    for _ in universe.trajectory:
        n_frames += 1
        to_ligand = distance_array(oxygens.positions, ligand_group.positions,
                                   box=universe.dimensions).min(axis=1)
        close_to_ligand = to_ligand <= cutoff
        near_ligand.append(int(close_to_ligand.sum()))

        if close_to_ligand.any():
            candidates = oxygens[close_to_ligand]
            to_protein = distance_array(candidates.positions, protein.positions,
                                        box=universe.dimensions).min(axis=1)
            bridging.append(int(np.sum(to_protein <= cutoff)))
        else:
            bridging.append(0)

        if tracked_group is not None and tracked_group.n_atoms:
            d = distance_array(tracked_group.positions, ligand_group.positions,
                               box=universe.dimensions).min(axis=1)
            tracked.append(d)

    counts = np.array(bridging, dtype=float)
    result = {"n_bridging_per_frame": counts,
              "n_near_ligand_per_frame": np.array(near_ligand, dtype=float),
              "estimate": estimate(counts),
              "occupancy_at_least_one": float(np.mean(counts >= 1)),
              "occupancy_at_least_two": float(np.mean(counts >= 2)),
              "n_frames": n_frames, "cutoff": cutoff}
    if tracked:
        result["tracked_distances_A"] = np.array(tracked)
        result["tracked_resids"] = list(track_resids)
    return result


def map_crystallographic_waters(protein_waters_pdb, universe) -> dict:
    """Crystallographic HOH id -> the SOL residue id it became in the simulation.

    This mapping has to be built, not assumed, and it is the part everyone
    gets wrong. `gmx pdb2gmx` and `gmx solvate` renumber every water
    sequentially, so a crystallographic id such as HOH 1340 does not appear
    anywhere in the trajectory. Selecting "resid 1340" there picks up an
    unrelated bulk water that happens to land on that number, and every
    measurement about it looks completely normal.

    What makes the mapping recoverable is order. The retained crystallographic
    waters are merged ahead of the bulk solvent - `topol.top` lists them as a
    separate, earlier SOL block - so the n-th water in `protein_waters.pdb` is
    the n-th SOL residue in the system.
    """
    first_sol = int(universe.select_atoms("resname SOL").residues.resids.min())

    order = []
    with open(protein_waters_pdb) as handle:
        for line in handle:
            if line.startswith(("ATOM", "HETATM")) and line[17:20].strip() == "HOH":
                resid = int(line[22:27])
                if not order or order[-1] != resid:
                    order.append(resid)

    return {crystal_id: first_sol + index
            for index, crystal_id in enumerate(order)}


def water_site_occupancy(universe, *, site_resids: list[int],
                         ligand: str = "resname LIG",
                         protein: str = "backbone",
                         site_radius: float = 1.5,
                         reference_frame: int = 0) -> dict:
    """Does a water stay where a given water started, in the protein's frame?

    This is the measurement that can come out negative, which is what makes
    it worth doing. Counting waters near the ligand, or even waters bridging
    ligand and protein, cannot fail in a pocket lined by protein: the answer
    is a dozen whatever happens. Asking whether one particular SITE is still
    occupied has an answer that is sometimes no.

    Two numbers are reported per site, and the difference between them is the
    point:

    `occupancy` asks whether ANY water oxygen is within `site_radius` of the
    site. That is what mattered to Tutorial 01, which needed a water at that
    position to reproduce the binding mode and did not care which one.

    `original_retained` asks whether the water that started there is the one
    still there. Water exchanges on a picosecond to nanosecond timescale, so
    a site can stay filled throughout while its occupant is replaced many
    times. A high occupancy with a low retention is the normal, and
    interesting, result.

    Positions are compared in the protein's frame, by the same superposition
    `ligand_rmsd` uses: the complex tumbles in the box, so a site fixed in
    laboratory coordinates would drift away from the protein and report an
    empty site for purely geometric reasons. The site is carried into each
    frame rather than the waters carried out of it, which keeps the periodic
    boundary handling valid.
    """
    from MDAnalysis.analysis import align
    from MDAnalysis.lib.distances import distance_array

    oxygens = universe.select_atoms("resname SOL and name OW")
    if oxygens.n_atoms == 0:
        oxygens = universe.select_atoms("resname SOL and type O")

    # Check the site ids before anything else. This is the specific mistake
    # the function exists to prevent - a crystallographic id passed straight
    # through - so its message has to be the one that surfaces, not a generic
    # complaint about some other selection.
    tracked = {}
    for resid in site_resids:
        group = universe.select_atoms(f"resname SOL and resid {resid} and name OW")
        if group.n_atoms != 1:
            raise ValueError(
                f"SOL resid {resid} does not select exactly one water oxygen "
                f"({group.n_atoms} found). Pass resids in SIMULATION "
                f"numbering - see map_crystallographic_waters.")
        tracked[resid] = group

    ligand_group = _require(universe, ligand, "the ligand")
    protein_group = _require(universe, protein, "the protein backbone")

    universe.trajectory[reference_frame]
    reference_protein = protein_group.positions.copy()
    reference_centre = reference_protein.mean(axis=0)
    site_positions = {resid: group.positions[0].copy()
                      for resid, group in tracked.items()}

    nearest = {resid: [] for resid in site_resids}
    original = {resid: [] for resid in site_resids}
    to_ligand = {resid: [] for resid in site_resids}
    times = []

    for ts in universe.trajectory:
        centre = protein_group.positions.mean(axis=0)
        rotation, _ = align.rotation_matrix(
            protein_group.positions - centre, reference_protein - reference_centre)
        # Carry each site forward into this frame, the inverse of the
        # superposition applied in ligand_rmsd.
        for resid, site in site_positions.items():
            here = ((site - reference_centre) @ rotation + centre).reshape(1, 3)
            nearest[resid].append(float(distance_array(
                here, oxygens.positions, box=universe.dimensions).min()))
            original[resid].append(float(distance_array(
                here, tracked[resid].positions, box=universe.dimensions)[0, 0]))
            to_ligand[resid].append(float(distance_array(
                tracked[resid].positions, ligand_group.positions,
                box=universe.dimensions).min()))
        times.append(float(ts.time))

    sites = {}
    for resid in site_resids:
        near_arr = np.array(nearest[resid])
        own_arr = np.array(original[resid])
        sites[resid] = {
            "distance_to_nearest_water_A": near_arr,
            "distance_of_original_water_A": own_arr,
            "original_water_to_ligand_A": np.array(to_ligand[resid]),
            "occupancy": float(np.mean(near_arr <= site_radius)),
            "original_retained": float(np.mean(own_arr <= site_radius)),
        }

    return {"time_ps": np.array(times), "sites": sites,
            "site_radius": site_radius, "n_frames": len(times)}


def radius_of_gyration(universe, *, selection: str = "protein") -> dict:
    group = _require(universe, selection, "the protein")
    times, values = [], []
    for ts in universe.trajectory:
        times.append(float(ts.time))
        values.append(float(group.radius_of_gyration()))
    values_arr = np.array(values)
    return {"time_ps": np.array(times), "rg_A": values_arr,
            "estimate": estimate(values_arr)}
