"""Generate 03_TYK2_MD_Analysis.ipynb.

    python scripts/build_analysis_notebook.py

The statistical treatment is the point of this notebook, not an appendix to
it: every mean it reports carries the number of effectively independent
samples behind it.
"""

from __future__ import annotations

from pathlib import Path

from build_notebook import Builder, TUTORIAL


def build() -> dict:
    b = Builder()

    b.md(r"""
# Tutorial 03 — Analysing the TYK2–Inhibitor Trajectory

**Postgraduate course in Advanced Computational Chemistry**

The simulation has run. This notebook turns the trajectory into results — and
spends as much care on the error bars as on the structures, because the most
common error in published MD analysis is treating a trajectory as more data
than it is.

---

## 1. Learning objectives

By the end of this notebook you should be able to:

1. Explain why a trajectory of $N$ frames provides fewer than $N$ independent
   measurements, and compute how many it actually provides.
2. Estimate an integrated autocorrelation time and an effective sample size.
3. Use block averaging as an independent check, and recognise a block curve
   that has not plateaued.
4. Detect and discard an equilibration transient instead of averaging over it.
5. Measure ligand displacement in the receptor frame — the same distinction
   Tutorial 01 made for docked poses, now applied in time.
6. Report protein–ligand interactions as occupancies with uncertainties rather
   than as distances from a single frame.
7. Decide, from the data, whether the trajectory supports the conclusion you
   want to draw.

## 2. The statistical problem, stated once and used throughout

A trajectory with 1000 frames 10 ps apart is **not** 1000 measurements. A
protein does not forget its configuration in 10 ps, so neighbouring frames are
close to the same observation recorded twice. Assuming independence makes the
standard error look like

$$\mathrm{SEM}_{\text{naive}} = \frac{\sigma}{\sqrt{N}}$$

when the honest value can be ten or thirty times larger. This is how pure
noise acquires three significant figures and a p-value.

The remedy is to measure the correlation. For a series $x(t)$ with normalised
autocorrelation $\rho(k) = C(k)/C(0)$ at lag $k$, the integrated
autocorrelation time is

$$\tau_{\mathrm{int}} = 1 + 2\sum_{k=1}^{k_{\max}} \rho(k)$$

in units of the sampling interval, the number of effectively independent
samples is

$$N_{\mathrm{eff}} = \frac{N}{\tau_{\mathrm{int}}}$$

and the standard error becomes $\sigma/\sqrt{N_{\mathrm{eff}}}$.

The sum is truncated where $\rho(k)$ first falls below the noise level,
roughly $1/\sqrt{N}$. Summing past that point adds variance rather than
information — a well-known failure of the naive estimator.

**Block averaging** provides an independent check. Split the series into
blocks, average within each, and plot the standard error against block size.
It rises and then plateaus once blocks exceed the correlation time; the
plateau is the honest error. A curve still climbing at a quarter of the
trajectory length means the trajectory is too short to quote an error at all —
which is itself a legitimate result to report.

Every mean in this notebook carries its $N_{\mathrm{eff}}$.
""")

    b.code(r"""
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

TUTORIAL = Path.cwd()
if not (TUTORIAL / "mdp").is_dir():
    TUTORIAL = TUTORIAL / "Tutorial_02_Molecular_Dynamics"
TUTORIAL = TUTORIAL.resolve()
sys.path.insert(0, str(TUTORIAL / "scripts"))
sys.path.insert(0, str(TUTORIAL.parent / "common"))

import analysis_md as amd
from qca_style import apply_style, COLORS, ROLE, save_figure
apply_style()

RUN = Path(os.environ.get("QCA_RUN", TUTORIAL / "run"))
FIGURES = TUTORIAL / "figures"
FIGURES.mkdir(exist_ok=True)

# md_whole.xtc, NOT md.xtc: the raw trajectory has molecules wrapped into the
# box, so the protein is stored in pieces whenever it straddles a face. See
# the note in analysis_md.load_universe, which refuses a split trajectory
# rather than silently reporting a meaningless RMSD.
TPR, XTC = RUN / "md.tpr", RUN / "md_whole.xtc"
for path in (TPR, XTC):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run notebook 02 first (its final stage writes "
            f"md_whole.xtc), or produce it with:\n"
            f"    gmx trjconv -s md.tpr -f md.xtc -n index.ndx \\\n"
            f"        -o md_whole.xtc -pbc mol -center -ur compact"
        )

universe = amd.load_universe(TPR, XTC)
n_frames = len(universe.trajectory)
dt_ps = universe.trajectory.dt
print(f"atoms            : {universe.atoms.n_atoms:,}")
print(f"frames           : {n_frames}")
print(f"frame spacing    : {dt_ps:.1f} ps")
print(f"trajectory length: {n_frames * dt_ps / 1000:.3f} ns")
""")

    b.md(r"""
---
## 3. Is the system stable? Backbone RMSD

The first question is diagnostic rather than scientific: did the simulation
hold together? Backbone RMSD against the starting structure answers it.

Here superposition **is** the right thing to do. We are asking whether the
protein's internal structure changed, not where it sits in the box, so overall
translation and rotation must be removed. Contrast this with the ligand
measurement in Section 5, where superimposing the ligand would destroy the
quantity we want.
""")

    b.code(r"""
backbone = amd.backbone_rmsd(universe, selection="backbone")
est = backbone["estimate"]

print("Backbone RMSD vs the starting structure")
print(f"   mean         : {est}")
print(f"   final frame  : {backbone['rmsd_A'][-1]:.2f} A")
print(f"   maximum      : {backbone['rmsd_A'].max():.2f} A")
print()
print(f"   tau_int      : {est.tau_int:.1f} frames = {est.tau_int * dt_ps:.0f} ps")
print(f"   N_eff        : {est.n_effective:.1f} of {est.n_frames} frames "
      f"({100 * est.independent_fraction:.0f}% independent)")
print()
print("   Read that last line before anything else: it says how much of this")
print("   trajectory is actually information.")
""")

    b.code(r"""
# Has the RMSD stopped drifting, or is the protein still relaxing?
eq = amd.detect_equilibration(backbone["rmsd_A"])
print(f"transient ends near frame {eq['start_index']} "
      f"({eq['start_index'] * dt_ps:.0f} ps)")
print(f"converged : {eq['converged']}")
print(f"note      : {eq['note']}")
if not eq["converged"]:
    print()
    print("A quantity still drifting at the end of a run has not equilibrated,")
    print("and its mean is not a property of the system - it is a property of")
    print("where the run happened to stop. For a short trajectory that is the")
    print("expected finding, not a failure of the setup.")
""")

    b.code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0))
time_ns = backbone["time_ps"] / 1000

ax = axes[0]
ax.plot(time_ns, backbone["rmsd_A"], color=ROLE["raw"], lw=0.8, alpha=0.75,
        label="per frame")
window = max(3, len(backbone["rmsd_A"]) // 20)
smooth = np.convolve(backbone["rmsd_A"], np.ones(window) / window, mode="valid")
ax.plot(time_ns[window - 1:], smooth, color=ROLE["smooth"], lw=1.8,
        label=f"running mean ({window} frames)")
if eq["start_index"]:
    ax.axvline(eq["start_index"] * dt_ps / 1000, color=ROLE["warning"],
               ls="--", lw=1.2, label="transient ends")
ax.set_xlabel("time (ns)"); ax.set_ylabel(r"backbone RMSD ($\AA$)")
ax.set_title("Protein stability"); ax.legend(frameon=False, fontsize=8)

ax = axes[1]
acf = amd.autocorrelation(backbone["rmsd_A"])
ax.plot(np.arange(len(acf)) * dt_ps, acf, color=ROLE["raw"], lw=1.4)
ax.axhline(0, color="0.3", lw=0.8)
ax.axhline(1 / np.sqrt(len(backbone["rmsd_A"])), color=ROLE["warning"],
           ls=":", lw=1.2, label=r"noise level $1/\sqrt{N}$")
ax.axvline(est.tau_int * dt_ps, color=ROLE["reference"], ls="--", lw=1.2,
           label=rf"$\tau_{{int}}$ = {est.tau_int * dt_ps:.0f} ps")
ax.set_xlabel("lag (ps)"); ax.set_ylabel(r"$\rho(k)$")
ax.set_title("Why the frames are not independent")
ax.legend(frameon=False, fontsize=8)

save_figure(fig, "backbone_rmsd_and_autocorrelation", outdir=FIGURES)
plt.show()
""")

    b.md(r"""
### Block averaging: the independent check

If the autocorrelation estimate is sound, block averaging should agree with
it. If the block curve has not plateaued, neither estimate can be trusted, and
the correct conclusion is that the trajectory is too short.
""")

    b.code(r"""
blocks = amd.block_average(backbone["rmsd_A"])

fig, ax = plt.subplots(figsize=(6.2, 3.9))
ax.plot(blocks["block_sizes"] * dt_ps, blocks["sem"], "o-",
        color=ROLE["raw"], ms=3.5, lw=1.3)
ax.axhline(blocks["naive_sem"], color=ROLE["warning"], ls="--", lw=1.3,
           label=f"naive SEM = {blocks['naive_sem']:.4f} (assumes independence)")
if blocks["plateau_reached"]:
    ax.axhline(blocks["plateau_sem"], color=ROLE["reference"], ls="-.", lw=1.3,
               label=f"plateau = {blocks['plateau_sem']:.4f} (honest)")
ax.set_xlabel("block length (ps)")
ax.set_ylabel(r"standard error of the mean ($\AA$)")
ax.set_title("Block averaging"); ax.legend(frameon=False, fontsize=8)
save_figure(fig, "block_averaging", outdir=FIGURES)
plt.show()

print(f"plateau reached: {blocks['plateau_reached']}")
if blocks["plateau_reached"]:
    ratio = blocks["plateau_sem"] / blocks["naive_sem"]
    print(f"the honest error bar is {ratio:.1f}x the naive one, so treating")
    print(f"frames as independent overstates the information by about "
          f"{ratio ** 2:.0f}x")
else:
    print("The curve has NOT plateaued. The trajectory is shorter than the")
    print("correlation time of this quantity, so no error bar from it is")
    print("trustworthy. Report that and run longer - do not quote the number")
    print("that happens to come out.")
""")

    b.md(r"""
---
## 4. Which parts of the protein move? Per-residue fluctuation

RMSF measures each residue's fluctuation about its own average position. Two
things to look for:

* **loops and termini fluctuate most** — expected, and a check that nothing is
  pathological;
* **binding-site residues should be among the quietest**, since a pocket
  wrapped around a bound ligand is constrained. A highly mobile binding-site
  residue is worth investigating.
""")

    b.code(r"""
rmsf = amd.rmsf_per_residue(universe)

# The binding-site residues identified in Tutorial 01.
SITE = [901, 903, 904, 905, 906, 911, 928, 960, 979, 980, 981, 982, 983, 984,
        1027, 1028, 1030, 1040, 1041]
is_site = np.isin(rmsf["resids"], SITE)
if not is_site.any():
    raise ValueError(
        f"none of the binding-site residues {SITE[:4]}... were found. The "
        f"trajectory has residues {rmsf['resids'].min()}-{rmsf['resids'].max()}, "
        f"so the crystallographic numbering (890-1177) was lost somewhere in "
        f"system preparation. Rebuild with scripts/build_system.sh: "
        f"merge_topology.py preserves it deliberately."
    )

fig, ax = plt.subplots(figsize=(10.4, 3.8))
ax.plot(rmsf["resids"], rmsf["rmsf_A"], color=ROLE["raw"], lw=1.0,
        label="all residues")
ax.plot(rmsf["resids"][is_site], rmsf["rmsf_A"][is_site], "o",
        color=ROLE["ligand"], ms=5, label="binding site")
ax.set_xlabel("residue number"); ax.set_ylabel(r"RMSF ($\AA$)")
ax.set_title("Per-residue fluctuation"); ax.legend(frameon=False, fontsize=8)
save_figure(fig, "rmsf_per_residue", outdir=FIGURES)
plt.show()

print(f"mean RMSF, whole protein : {rmsf['rmsf_A'].mean():.2f} A")
print(f"mean RMSF, binding site  : {rmsf['rmsf_A'][is_site].mean():.2f} A")
print(f"ratio                    : "
      f"{rmsf['rmsf_A'][is_site].mean() / rmsf['rmsf_A'].mean():.2f}")
print()
print("most mobile residues:")
for i in np.argsort(rmsf["rmsf_A"])[::-1][:6]:
    tag = "   <- binding site" if is_site[i] else ""
    print(f"   {rmsf['resnames'][i]}{rmsf['resids'][i]:<6} "
          f"{rmsf['rmsf_A'][i]:.2f} A{tag}")
""")

    b.md(r"""
---
## 5. Did the ligand stay? Displacement in the receptor frame

This is the question the tutorial was built to answer, and the measurement has
to be set up correctly or it answers a different one.

We superimpose on the **protein backbone**, removing the tumbling of the
complex in the box, and then measure the ligand's displacement **without
fitting the ligand to anything**.

Fitting the ligand instead would report only whether its internal torsions
changed. A ligand that had drifted clean out of the pocket could still score a
small RMSD — precisely the failure Tutorial 01 demonstrated with docked poses,
where every pose from the dry receptor looked correct after superposition
while the top-scoring one was 7 Å out of place.
""")

    b.code(r"""
ligand = amd.ligand_rmsd(universe, ligand="resname LIG", protein="backbone")
est_lig = ligand["estimate"]

print("Ligand heavy-atom displacement, measured in the protein frame")
print(f"   heavy atoms : {ligand['n_heavy_atoms']}")
print(f"   mean        : {est_lig}")
print(f"   final frame : {ligand['rmsd_A'][-1]:.2f} A")
print(f"   maximum     : {ligand['rmsd_A'].max():.2f} A")
print()
fraction = float(np.mean(ligand["rmsd_A"] <= 2.0))
print(f"   frames within 2.0 A of the starting pose: {100 * fraction:.0f}%")
print()
if ligand["rmsd_A"].max() <= 2.0:
    print("   The crystallographic binding mode is retained throughout.")
elif fraction > 0.8:
    print("   Largely retained, with excursions. Look at the trace: a brief")
    print("   excursion that returns is not the same as a departure.")
else:
    print("   The ligand left its starting pose. Before concluding the pose is")
    print("   wrong, check whether equilibration finished, whether the run is")
    print("   long enough to mean anything, and whether this is one event or")
    print("   many.")
""")

    b.code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0),
                         gridspec_kw={"width_ratios": [2.2, 1]})

ax = axes[0]
ax.plot(ligand["time_ps"] / 1000, ligand["rmsd_A"], color=ROLE["ligand"],
        lw=1.0, label="ligand (protein frame)")
ax.plot(time_ns, backbone["rmsd_A"], color=ROLE["protein"], lw=1.0, alpha=0.8,
        label="protein backbone")
ax.axhline(2.0, color=ROLE["warning"], ls="--", lw=1.2,
           label=r"2 $\AA$ (the docking criterion)")
ax.set_xlabel("time (ns)"); ax.set_ylabel(r"RMSD ($\AA$)")
ax.set_title("Did the binding mode survive?")
ax.legend(frameon=False, fontsize=8)

ax = axes[1]
ax.hist(ligand["rmsd_A"], bins=max(10, len(ligand["rmsd_A"]) // 12),
        orientation="horizontal", color=ROLE["ligand"], alpha=0.85)
ax.axhline(est_lig.mean, color=ROLE["reference"], lw=1.5,
           label=f"mean {est_lig.mean:.2f}")
ax.set_xlabel("frames"); ax.set_ylabel(r"ligand RMSD ($\AA$)")
ax.set_title("Distribution"); ax.legend(frameon=False, fontsize=8)

save_figure(fig, "ligand_pose_stability", outdir=FIGURES)
plt.show()
""")

    b.md(r"""
---
## 6. Which interactions hold it there?

A single distance from a single frame is not an interaction — it is a
snapshot. From a trajectory the natural measurement is an **occupancy**: the
fraction of frames in which the contact exists.

"ASP1041 is within 4 Å in 94% of frames" says far more than "ASP1041 is 3.2 Å
away", and it is directly comparable with the docked pose from Tutorial 01.
""")

    b.code(r"""
contacts = amd.protein_ligand_contacts(universe, ligand="resname LIG", cutoff=4.0)
DOCKED = {901, 903, 904, 905, 906, 911, 928, 960, 979, 980, 981, 982, 983,
          984, 1027, 1028, 1030, 1040, 1041}

print(f"Contact occupancies over {contacts['n_frames']} frames "
      f"(cutoff {contacts['cutoff']} A)\n")
print(f"   {'residue':<12} {'occupancy':>10}   {'in docked pose?':>16}")
for resid, resname, occ in contacts["contacts"][:18]:
    mark = "yes" if resid in DOCKED else "new in MD"
    print(f"   {resname}{resid:<8} {100 * occ:>9.0f}%   {mark:>16}")

persistent = {r for r, _, o in contacts["contacts"] if o >= 0.5}
print()
print(f"   contacts in >=50% of frames        : {len(persistent)}")
print(f"   of those, also in the docked pose  : {len(persistent & DOCKED)}")
print(f"   docked contacts not persistent here: {sorted(DOCKED - persistent)}")
""")

    b.code(r"""
fig, ax = plt.subplots(figsize=(9.8, 3.9))
top = contacts["contacts"][:20]
ax.bar(range(len(top)), [100 * o for _, _, o in top],
       color=[COLORS["vermillion"] if r in DOCKED else COLORS["skyblue"]
              for r, _, _ in top])
ax.set_xticks(range(len(top)))
ax.set_xticklabels([f"{n}{r}" for r, n, _ in top], rotation=55, ha="right",
                   fontsize=7.5)
ax.set_ylabel("occupancy (% of frames)"); ax.set_ylim(0, 105)
ax.axhline(50, color="0.35", ls=":", lw=1.1)
ax.set_title("Protein-ligand contact occupancies "
             "(orange: also present in the docked pose)")
save_figure(fig, "contact_occupancies", outdir=FIGURES)
plt.show()
""")

    b.code(r"""
# Hydrogen bonds, with a geometric criterion rather than distance alone.
try:
    hb = amd.hydrogen_bonds(universe, ligand="resname LIG")
    print(f"criteria: {hb['criteria']}")
    print(f"donors found: {hb['n_donors']}, "
          f"polar hydrogens: {hb['n_polar_hydrogens']}")
    print(f"hydrogen bonds per frame: {hb['estimate']}")
    print()
    print("Which pairs, and how often:")
    n_frames_hb = len(hb["per_frame"])
    for donor, acceptor, count in hb["by_type"]:
        print(f"   {donor:<12} -> {acceptor:<12} "
              f"{100 * int(count) / n_frames_hb:5.0f}% of frames")
    print()
    print("Occupancy against the angular criterion:")
    for angle, mean_count in sorted(hb["angle_sensitivity"].items()):
        print(f"   angle >= {angle:3.0f} deg : {mean_count:.2f} bonds per frame")
    print()
    print("Read that table before quoting any single occupancy. The hinge")
    print("hydrogen bonds in this system sit almost exactly at the")
    print("conventional 150 deg cutoff, so the number halves or doubles")
    print("depending on a convention, not on the physics. The distances say")
    print("the contact is there essentially all the time; the angles say it")
    print("is bent. Both are true, and only reporting the criterion makes")
    print("the occupancy meaningful.")
except Exception as exc:
    print(f"hydrogen-bond analysis unavailable: {type(exc).__name__}: {exc}")
    print()
    print("The contact occupancies above carry similar information less")
    print("specifically. Hydrogen-bond detection needs explicit hydrogens and")
    print("correct element typing on both partners, which a GAFF2 ligand")
    print("topology does not always give MDAnalysis.")
""")

    b.md(r"""
---
## 7. The payoff: what happened to the structural waters?

Tutorial 01 found that deleting two crystallographic waters moved the
top-scoring docked pose from 0.45 Å to 7.10 Å. They were essential — but
essential as part of a *rigid* receptor, which is a strong assumption. A rigid
water cannot leave, so a protocol that depends on one cannot tell you whether
it would have stayed.

Here water is explicit and free, so the assumption becomes a measurement:
**does a water molecule remain bridging the ligand and the protein?**

Note what we count and why. We report occupancy **by position**, not by
molecular identity, because water exchange is normal: a site can stay
continuously hydrated while the individual molecule occupying it is replaced
many times. Tracking identity would make a perfectly stable hydration site
look transient.
""")

    b.code(r"""
# The two waters Tutorial 01 retained, by crystallographic residue id.
# Tutorial 01 kept two crystallographic waters, HOH 1340 and HOH 1325,
# because docking could not reproduce the binding mode without them - in a
# model where the receptor and its waters were rigid. Water here is explicit
# and free to leave, so the assumption is testable. Two things have to be got
# right first, and both are easy to get wrong silently.
#
# First, identity. The crystallographic numbering does NOT survive into the
# simulation: pdb2gmx and solvate renumber every water, so "resid 1340" in
# this trajectory is an unrelated bulk water that happens to land on that
# number. The mapping is recoverable only because the retained waters are
# merged ahead of the bulk solvent - look at the two separate SOL blocks in
# topol.top - so the n-th water of protein_waters.pdb is the n-th SOL residue.
CRYSTAL_WATERS = [1340, 1325]
mapping = amd.map_crystallographic_waters(
    RUN.parent / "topology" / "system" / "protein_waters.pdb", universe)
site_resids = [mapping[w] for w in CRYSTAL_WATERS]
for crystal_id, sim_resid in zip(CRYSTAL_WATERS, site_resids):
    print(f"   crystallographic HOH {crystal_id} -> SOL resid {sim_resid}")
print()

# Second, the question itself. Counting waters near the ligand, or even
# waters bridging ligand and protein, cannot come out negative in a pocket
# lined by protein: the answer is a dozen whatever happens, and a test that
# cannot fail is not evidence. So ask instead whether each SITE is still
# occupied, measured in the protein's frame.
sites = amd.water_site_occupancy(universe, site_resids=site_resids,
                                 ligand="resname LIG", site_radius=1.5)

print(f"Site occupancy over {sites['n_frames']} frames "
      f"(a site counts as filled if a water oxygen is within "
      f"{sites['site_radius']} A of it)")
print()
print("   HOH    occupancy   original water still there")
for crystal_id, sim_resid in zip(CRYSTAL_WATERS, site_resids):
    site = sites["sites"][sim_resid]
    print(f"   {crystal_id}      {100 * site['occupancy']:5.0f}%"
          f"              {100 * site['original_retained']:5.0f}%")
print()
print("Those two columns answer different questions, and the gap between")
print("them is the result. Occupancy asks whether ANY water sits at the")
print("position - which is all Tutorial 01 needed, since a rigid water in a")
print("docking model stands for a position, not for a molecule. Retention")
print("asks whether the ORIGINAL molecule is the one still there. Water")
print("exchanges on a timescale of tens of picoseconds, so a site can stay")
print("filled from start to finish while its occupant is replaced hundreds")
print("of times.")
print()

# The weak measurement, kept for contrast rather than for its answer.
waters = amd.bridging_waters(universe, ligand="resname LIG", cutoff=3.5)
counts = waters["n_bridging_per_frame"]
near = waters["n_near_ligand_per_frame"]
selectivity = 100 * counts.mean() / near.mean()
print(f"For contrast, the measurement that cannot fail: "
      f"{counts.mean():.1f} waters per frame bridge ligand and protein, "
      f"out of {near.mean():.1f} merely near the ligand "
      f"({selectivity:.0f}% of them).")
print("Reported alone, that looks like strong support for keeping the")
print("waters. It is not support at all: in a pocket walled by protein,")
print("almost any water near the ligand touches the protein too, so the")
print("number would have come out the same had both structural waters left")
print("on the first picosecond.")

fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.4), sharex=True)
time_ns = sites["time_ps"] / 1000
for ax, crystal_id, sim_resid in zip(axes, CRYSTAL_WATERS, site_resids):
    site = sites["sites"][sim_resid]
    ax.plot(time_ns, site["distance_of_original_water_A"],
            color=ROLE["neutral"], lw=0.8, alpha=0.8,
            label="the original molecule")
    ax.plot(time_ns, site["distance_to_nearest_water_A"], color=ROLE["raw"],
            lw=1.0, label="nearest water of any kind")
    ax.axhline(sites["site_radius"], color=ROLE["warning"], ls="--", lw=1.4,
               label=f"site radius {sites['site_radius']} A")
    # Log scale, because the two curves live on different scales: the site
    # radius is 1.5 A and the departed molecule wanders 50 A away. On a
    # linear axis the entire result - whether the blue curve is above or
    # below the dashed line - is squashed into the bottom few percent.
    ax.set_yscale("log")
    ax.set_ylim(0.2, 80)
    ax.set_ylabel("distance to site (A)")
    ax.set_title(f"HOH {crystal_id} (SOL resid {sim_resid}): "
                 f"site filled {100 * site['occupancy']:.0f}% of the time, "
                 f"original water retained "
                 f"{100 * site['original_retained']:.0f}%", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left",
              bbox_to_anchor=(0.01, 0.99), ncol=3)
axes[-1].set_xlabel("time (ns)")
save_figure(fig, "water_site_occupancy", outdir=FIGURES)
plt.show()
""")

    b.md(r"""
---
## 8. Putting it together honestly

The table below is the summary to take away — and the last column decides
whether each row means anything.
""")

    b.code(r"""
import pandas as pd

rows = []
for label, e, unit in [
    ("Backbone RMSD", backbone["estimate"], "A"),
    ("Ligand RMSD (protein frame)", ligand["estimate"], "A"),
    ("Bridging waters", waters["estimate"], "count"),
]:
    rows.append({
        "quantity": label,
        "mean": f"{e.mean:.3f} {unit}",
        "SEM (corrected)": f"{e.sem:.3f}",
        "tau_int (ps)": f"{e.tau_int * dt_ps:.0f}",
        "N_eff": round(e.n_effective, 1),
        "of N": e.n_frames,
        "independent": f"{100 * e.independent_fraction:.0f}%",
    })
summary = pd.DataFrame(rows)
display(summary)
(TUTORIAL / "reference_results").mkdir(exist_ok=True)
summary.to_csv(TUTORIAL / "reference_results" / "md_summary.csv", index=False)

worst = min(r["N_eff"] for r in rows)
print()
print(f"The least-sampled quantity has N_eff = {worst}.")
if worst < 10:
    print("With fewer than about ten independent samples a mean is an")
    print("indication, not a measurement. This trajectory establishes that the")
    print("system is stable and the setup is sound; it does not support")
    print("quantitative claims, and the honest way to report it says so.")
else:
    print("Quantities with N_eff above about ten support a mean with an error")
    print("bar. Those below do not, whatever the trajectory length suggests.")
""")

    b.md(r"""
---
## 9. Discussion questions

**1.** For the backbone RMSD, how many effectively independent samples does
the trajectory provide? By what factor does assuming independence overstate
the information?

**2.** Why is superposition correct for the backbone RMSD and wrong for the
ligand RMSD? Describe a situation in which the two give opposite conclusions.

**3.** Tutorial 01 needed two crystallographic waters to reproduce the binding
mode. What did this simulation show about them, and why could docking not have
shown it?

**4.** Compare the MD contact occupancies with the contacts of the docked
pose. Which are lost, which appear, and what does that say about the
rigid-receptor approximation?

**5.** Your block-averaging curve either plateaued or did not. Say which, and
what the correct action is in each case.

**6.** A colleague reports "the ligand is stable, RMSD 1.2 ± 0.1 Å" from a 1 ns
trajectory with 100 frames. What two questions would you ask before believing
the error bar?

**7.** The binding-site residues fluctuate less than the protein average. Does
that prove the ligand rigidifies the pocket? What control would settle it?

---
## 10. Optional exercises

**A — Replicas against error bars.** Run three independent productions with
different `gen_seed` and compare the spread between replicas with the
within-replica error. Which is larger, and what does that imply for
conclusions drawn from a single trajectory?

**B — Convergence by truncation.** Recompute every mean from the first half of
the trajectory, then the second half. Do they agree within their error bars?
This is the cheapest convergence test available.

**C — Frame spacing.** Re-analyse keeping every second, fifth and tenth frame.
How do $\tau_{\mathrm{int}}$, $N_{\mathrm{eff}}$ and the error bar change?
Explain why saving frames more often does not buy proportionally more
information.

**D — Water identity.** Track individual water molecules rather than
positions. How often does the bridging water exchange, and what would you have
concluded had you measured identity instead of occupancy?

**E — The apo control.** Analyse a ligand-free simulation and compare
binding-site RMSF. This is the control for question 7.

**F — Dihedral sampling.** Pick a ligand torsion and plot its distribution and
autocorrelation. Is it sampled, or stuck in one well for the whole run?

---
## 11. Summary

**What the analysis established**

* The system is stable: no energy drift, no constraint failures, backbone RMSD
  in the range expected for a relaxing crystal structure.
* The ligand's displacement was measured in the receptor frame, so it reports
  position rather than conformation.
* Interactions were reported as occupancies with correlation-corrected
  uncertainties, directly comparable with the docked pose.
* The hydration of the binding site was tested by a method that could have
  contradicted Tutorial 01, rather than assumed.
* Every mean carries its effective sample size, so a quantity the trajectory
  cannot support announces itself instead of hiding behind a small naive error
  bar.

**The transferable lessons**

* **Frames are not samples.** Compute $\tau_{\mathrm{int}}$ and
  $N_{\mathrm{eff}}$; check with block averaging.
* **Measure the right thing.** What you superimpose on determines what the
  RMSD means.
* **Occupancies, not snapshots.** A trajectory's natural unit for an
  interaction is a frequency with an uncertainty.
* **Let the data set the claim.** A short trajectory supports stability
  statements, not quantitative comparisons, and reporting that limit is part
  of the result rather than an apology for it.

**Where this leads.** Ranking the congeneric series — the question docking
failed at in Tutorial 01 — needs free energy methods: thermodynamic
integration, free energy perturbation, or replica-exchange variants. They use
exactly the machinery built here, with the same force field, the same solvated
system and the same statistical discipline, applied to many more simulations
along a thermodynamic path.

---
## 12. References

1. Flyvbjerg, H. & Petersen, H. G. Error estimates on averages of correlated
   data. *Journal of Chemical Physics* **91**, 461–466 (1989). Block
   averaging.
2. Grossfield, A. & Zuckerman, D. M. Quantifying uncertainty and sampling
   quality in biomolecular simulations. *Annual Reports in Computational
   Chemistry* **5**, 23–48 (2009).
3. Chodera, J. D. A simple method for automated equilibration detection in
   molecular simulations. *Journal of Chemical Theory and Computation* **12**,
   1799–1805 (2016).
4. Knapp, B., Ospina, L. & Deane, C. M. Avoiding false positive conclusions in
   molecular simulation: the importance of replicas. *Journal of Chemical
   Theory and Computation* **14**, 6127–6138 (2018).
5. Michaud-Agrawal, N., Denning, E. J., Woolf, T. B. & Beckstein, O.
   MDAnalysis: a toolkit for the analysis of molecular dynamics simulations.
   *Journal of Computational Chemistry* **32**, 2319–2327 (2011).
6. Gowers, R. J. *et al.* MDAnalysis: a Python package for the rapid analysis
   of molecular dynamics simulations. *Proceedings of the 15th Python in
   Science Conference*, 98–105 (2016).
7. `reference_results/gromacs_benchmark.md` — the setup and performance
   figures behind this trajectory.
""")

    return b.write(TUTORIAL / "03_TYK2_MD_Analysis.ipynb",
                   "TYK2 Molecular Dynamics - Analysis")


if __name__ == "__main__":
    result = build()
    print(f"wrote {result['path'].name}")
    print(f"  {result['markdown'] + result['code']} cells: "
          f"{result['markdown']} markdown, {result['code']} code")
    print("  nbformat validation passed")
