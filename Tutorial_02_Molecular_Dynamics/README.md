# Tutorial 02 — Molecular Dynamics of the TYK2–Inhibitor Complex

A 60-minute practical: parameterise a drug-like ligand, build a solvated
protein–ligand system, equilibrate it, size the production run from a measured
benchmark, and analyse the trajectory with error bars that account for
correlation.

**CPU only. No GPU anywhere in this tutorial.** It runs on the course cluster,
which has no job scheduler, so the scripts are written to share the machine
politely.

Tutorial 01 is the prerequisite: its data files and its validated binding pose
are the starting point here.

---

## Start here

From this directory:

```bash
export QCA_ENV=/path/to/QCA_Biomolecular_tutorials/env

bash scripts/build_system.sh        # ~5 min: ligand, protein, solvate, ions
bash scripts/run_md.sh all          # ~50 min: EM, NVT, NPT, benchmark, MD
```

`QCA_ENV` is the prefix of the micromamba environment described under
**Environment** below; the scripts take `$QCA_ENV/gmx2026/bin/gmx` and
`$QCA_ENV/gmx/bin/python` from it. If GROMACS and Python are already on your
`PATH` — a module load, an activated conda environment, a system install —
leave `QCA_ENV` unset and they will be used. To point at one binary without
building the whole environment, set `GMX` and `PYTHON` directly; they take
precedence over `QCA_ENV`.

Nothing in the scripts assumes a particular machine: each finds the tutorial
directory from its own location, so a checkout works wherever it is placed.

Or follow the notebooks, which explain every decision before making it:

| Notebook | What it covers |
|---|---|
| `02_TYK2_MD_Setup.ipynb` | theory, parameterisation, system building, running |
| `03_TYK2_MD_Analysis.ipynb` | trajectory analysis and the statistics of it |

Unattended, overnight, including the long reference trajectory:

```bash
setsid nohup bash scripts/overnight.sh > overnight.log 2>&1 < /dev/null &
```

---

## What the session covers

| Stage | Minutes | What happens |
|---|---:|---|
| What MD computes, and what a force field is not | 10 | the potential energy function, read for what it omits |
| Ligand parameterisation | 10 | GAFF2 types, AM1-BCC charges, and why that charge model |
| Protein preparation | 10 | pKa calculation, construct substitutions, the water decision |
| System building and equilibration | 15 | box, solvent, ions, four staged simulations |
| Analysis | 15 | pose stability, contacts, and honest error bars |

Measured timings are in `reference_results/gromacs_benchmark.md`.

---

## The three decisions worth arguing about

**1. The crystal structure is not the protein.** PDB 4GIH carries seven
substitutions introduced to make it crystallise — two cysteine removals, a
run of three alanines for surface-entropy reduction, and two more. Checked
against UniProt P29597, the deposited structure matches the wild-type sequence
at 281 of 288 modelled positions. We revert all seven, taking the missing side
chains from the course's prepared reference, and verify the result matches
288/288.

**2. All the crystallographic waters are kept — the opposite of Tutorial 01.**
This looks like a contradiction and is not. Docking's receptor is rigid, so
every retained water is a permanent fixture and keeping a loose one distorts
the site. In MD water is explicit and mobile: one that does not belong
diffuses away on its own. Keeping them is better starting information, and
*whether each stays* becomes a measurement.

**3. Protonation states come from a calculation.** PROPKA at pH 7.4 puts all
thirteen histidines in the neutral form (pKa 5.16–6.80) and the hydrogen-bond
optimisation picks ten δ tautomers and three ε. GLU947 and GLU1093, at
pKa 6.41 and 6.66, are flagged as the two closest to the working pH rather
than buried.

---

## What students find out

**The setup is sound and the equilibration converges.** Temperature within
0.2 K of target, density settling just above pure water, maximum force below
the minimisation criterion. These are checks, and the notebook says what to
look at and why.

**Performance scales sublinearly, and that sets the science.** Measured on the
shared machine: 5.83, 10.02, 17.93 and 31.16 ns/day at 4, 8, 16 and 32
threads — 67% parallel efficiency by 32 threads, which is what PME on CPU
does. The trajectory length follows from that number, not from convention,
and the prediction held: a run planned on the 16-thread figure achieved
18.58 ns/day against 17.93 predicted.

Benchmarking the same system twice at different machine loads moved the
16-thread figure by 6%, in the opposite direction to the 32-thread figure.
That is contention from other users, not chemistry, and the log says so — a
useful caution against reading small differences as real.

**A trajectory of N frames is not N measurements.** The analysis notebook
computes an integrated autocorrelation time and an effective sample size for
every quantity it reports, and checks them against block averaging. When the
block curve has not plateaued, it says so and declines to quote an error bar.
For the in-session trajectory it frequently has not — and that is the lesson,
not a failure.

**The water question comes back, and this time the method could say no.**
Tutorial 01 needed two crystallographic waters to reproduce the binding mode,
but as part of a rigid receptor: a water that cannot leave tells you nothing
about whether it would. Here it can leave. Whether the site stays hydrated is
measured, by position rather than by molecular identity, because water
exchange is normal.

---

## Layout

```
Tutorial_02_Molecular_Dynamics/
├── 02_TYK2_MD_Setup.ipynb           building and running
├── 03_TYK2_MD_Analysis.ipynb        analysing
├── mdp/
│   ├── em.mdp                       minimisation
│   ├── nvt.mdp                      100 ps, restrained, constant volume
│   ├── npt.mdp                      100 ps, restrained, constant pressure
│   └── md.mdp                       production; every parameter commented
├── scripts/
│   ├── prepare_ligand.py            RDKit -> Open Babel -> acpype -> GROMACS
│   ├── prepare_protein.py           pKa states, construct reversion, waters
│   ├── merge_topology.py            ff14SB + GAFF2, and why they combine
│   ├── build_system.sh              the eight building steps, each printed
│   ├── run_md.sh                    EM, NVT, NPT, benchmark, MD, PBC fix
│   ├── overnight.sh                 unattended rebuild + long run
│   ├── analysis_md.py               measurements, and the statistics
│   ├── export_trajectory.py         the PyMOL viewing bundle
│   └── build_notebook.py            regenerates the notebooks
├── tests/
│   ├── test_statistics.py           correlation, error bars, equilibration
│   ├── test_selections.py           polar-atom selection for hydrogen bonds
│   ├── test_merge_topology.py       force-field mixing, residue numbering
│   ├── test_prepare_protein.py      construct reversion, displaced waters
│   └── test_export_trajectory.py    the generated PyMOL script
├── topology/                        the built system, with its own README
│   ├── LIG.acpype/                  what acpype and antechamber produced
│   └── system/                      structures and topologies, step by step
├── run/                             generated: the teaching trajectory
├── run_reference/                   generated: the long reference trajectory
└── reference_results/
    └── gromacs_benchmark.md         every measurement, with its conditions
```

Run the tests with `python -m pytest tests/ -v`: 114 where MDAnalysis is
installed, 96 elsewhere (the tests that need a trajectory skip). They cover the parts
that can be wrong without being obvious — an error bar that ignores
correlation, a plateau criterion fooled by its own noise, a polar hydrogen
dropped because of a charge threshold, residue numbering lost in a merge, a
side chain restored without its atoms. None of them needs a trajectory,
GROMACS or acpype: the inputs are a few lines of text.

The two regression tests were checked against the defects they describe, by
reintroducing each one and confirming the test fails. A test that cannot
fail proves nothing, which this tutorial has learnt the hard way more than
once.

---

## Looking at the trajectory

`scripts/export_trajectory.py` writes a bundle you can open in PyMOL without
a plugin and hand to students as a zip:

```bash
QCA_RUN=$PWD/run_reference python scripts/export_trajectory.py --zip
cd results/md_trajectory && pymol view_trajectory.py
```

It opens with the protein as a translucent cartoon, the binding-site side
chains as sticks, and the ligand as spheres; type `md_help` for the rest.

Three things are done to the trajectory on the way out, and each is the
difference between something watchable and something not. The solvent is
dropped, which is 45,195 of the 49,891 atoms. Every frame is superimposed on
the first by the protein backbone, because a molecule in a periodic box
translates and rotates freely and that global motion otherwise hides all the
local motion behind it. And it is sampled every fifth frame, giving 201
states 50 ps apart — still far finer than the 615 ps correlation time the
analysis measured for the backbone.

---

## Two trajectories, on purpose

| | `run/` | `run_reference/` |
|---|---|---|
| Length | sub-nanosecond | 10 ns |
| Wall time | ~20 minutes | ~13 hours |
| What it supports | the system is stable; the setup works | pose stability with usable error bars |
| Role | what students run in the session | what students analyse |

Keeping both is deliberate. Comparing the effective sample sizes from the two
is the clearest demonstration available of what trajectory length actually
buys, and it is listed as an exercise.

---

## Traps this tutorial walks you into on purpose

Both of these were hit during development, and both are in the material
because the failure is far easier to misread than to detect.

**Periodic images.** GROMACS wraps molecules into the box, so a protein
straddling a face is stored in two pieces. Backbone RMSD then comes out at
several ångström, which looks exactly like an unstable simulation. The
giveaway is geometric: an intact protein cannot be wider than its box. Fix it
with `gmx trjconv -pbc mol -center -ur compact`; `run_md.sh` does this as its
`post` stage, and `analysis_md.load_universe` refuses a trajectory that is
still split.

**Residue renumbering.** If the coordinate file's residue numbers are
renumbered from 1, every residue-based selection in the project silently
returns nothing — `resid 1041` for the DFG aspartate, the binding-site list
from Tutorial 01, every figure axis — and the analysis reports `nan` without
raising. `merge_topology.py` preserves the crystallographic numbering
deliberately, and the analysis notebook checks for it.

---

## Environment

Built with micromamba on the cluster. Contents that matter:

| Package | Version |
|---|---|
| GROMACS | 2026.3, conda-forge, AVX2_256, mixed precision, CPU |
| AmberTools (antechamber, parmchk2, sqm) | 26.0 |
| acpype | 2023.10.27 |
| RDKit | 2026.09.3 |
| Open Babel | 3.1.1 |
| MDAnalysis | 2.11.0 |
| pdb2pqr / PROPKA | 3.7.1 |

GROMACS 2026.3 rather than 2024.5 for one reason: it ships the **official**
`amber14sb.ff` and `amber19sb.ff` ports. A third-party `amber14sb.ff.tar.gz`
from an old FTP mirror was rejected — the archive is uncompressed tar despite
its `.gz` name, was packaged by an unidentified third party in 2015, and has
no provenance worth trusting for teaching material.

**One cluster-specific trap:** `OMP_NUM_THREADS=8` is set globally in the
shared profile, and GROMACS refuses to start when it disagrees with `-ntomp`.
`run_md.sh` exports it to match.

### The machine these numbers come from

Every measurement in `reference_results/gromacs_benchmark.md` was made on the
course's shared workstation, with the environment at
`<course root>/QCA_Biomolecular_tutorials/env` under the account that hosts
it. The exact prefix is a property of that machine, not of this tutorial, so
it is not written into any script: export `QCA_ENV` to it before running, or
ask whoever administers the machine what it is. Everything here runs
identically on any Linux host with the packages above.

---

## Sharing the machine

There is no scheduler. `run_md.sh` therefore:

- reads `/proc/loadavg` and **refuses to start above 90%** load or memory;
- warns between 70% and 90% that timings will fall short of the benchmark;
- uses a fixed thread count (16 by default, ~12% of the machine) rather than
  every core;
- pins threads with `-pin on`, which matters on a two-socket machine.

`overnight.sh` additionally waits for load to fall below 85% before starting
the long run, checking every ten minutes for up to six hours.

---

## Known limitations

- **One ligand, one replica.** `ejm_46` from its crystallographic pose. No
  statistics across starting conditions; replicas are exercise C.
- **Four side chains are modelled, not observed.** The sequence is wild type,
  but the restored rotamers at 936, 969, 971, 972 and 1177 are a modelling
  choice. All are solvent-exposed and outside the site.
- **One crystallographic water discarded**, displaced by the restored GLN1177.
  Recorded in the structure's REMARK records.
- **Fixed protonation** at pH 7.4; no constant-pH sampling, so GLU947 and
  GLU1093 are frozen in one state each.
- **Non-polarisable force field**, fixed point charges, no bond breaking.
- **TIP3P** under-structures water and gives roughly twice the experimental
  diffusion coefficient. It is the model ff14SB was parameterised with, so it
  is the consistent choice rather than the most accurate one available.

---

## For instructors

See `../instructor/` for expected outputs, answers to the discussion
questions, timing guidance and troubleshooting.
