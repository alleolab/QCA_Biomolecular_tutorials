# Tutorial 02 — measured performance and equilibration diagnostics

Every number quoted in `02_TYK2_MD_Setup.ipynb` appears here with the
conditions that produced it. Nothing in this file is estimated.

> **Which system the numbers come from.** All measurements below were made on
> the wild-type system, i.e. with the seven crystallisation-construct
> substitutions reverted (Section 4b). Section 8 also records an earlier
> benchmark of the construct build, kept deliberately as a caution about
> benchmarking on a shared machine.

## 1. Software

| Component | Version | Source |
|---|---|---|
| GROMACS | 2026.3 | conda-forge, `AVX2_256` build, mixed precision, CPU only |
| Force field | ff14SB | `amber14sb.ff`, the official GROMACS port shipped with 2026.3 |
| Ligand force field | GAFF2 | AmberTools 26.0 |
| Charges | AM1-BCC | `sqm` via `antechamber` |
| acpype | 2023.10.27 | conda-forge |
| Open Babel | 3.1.1 | conda-forge |
| pdb2pqr / PROPKA | 3.7.1 | PyPI |
| Water model | TIP3P | as distributed with `amber14sb.ff` |
| Ions | Joung–Cheatham | `amber14sb.ff/ions.itp` |

GROMACS 2026.3 was chosen over the 2024.5 build in the same environment for
one reason: it ships the **official** `amber14sb.ff` and `amber19sb.ff` ports.
A third-party `amber14sb.ff.tar.gz` circulating from an old FTP mirror was
rejected — the archive is an uncompressed tar despite its `.gz` name, was
packaged by an unidentified third party in 2015, and carries no provenance
worth trusting for a teaching workflow.

## 2. Machine

Shared interactive workstation, **no job scheduler** (no SLURM, PBS or
equivalent).

| | |
|---|---|
| CPU | 128 logical cores (64 physical, 2 threads each, 2 NUMA nodes) |
| Memory | 124 GB |
| OS | Oracle Linux 9.8 |
| Load during these runs | 92–98 (72–76% busy) |

All timings below were measured **while the machine was ~72% loaded by other
users**. On an idle machine they would be better. They are reported as
measured, because that is the condition students will actually meet.

One environment trap, recorded because it stops GROMACS outright:
`OMP_NUM_THREADS=8` is set globally in the shared profile. GROMACS refuses to
start when it disagrees with `-ntomp`. `run_md.sh` exports it to match.

## 3. System composition

| Component | Count |
|---|---|
| Protein atoms (ff14SB, with hydrogens) | 4,643 |
| Protein residues | 288 (890–1177, continuous) |
| Ligand atoms (GAFF2) | 36 (23 heavy, 13 H) |
| Crystallographic waters retained | 118 of 119 (see Section 4b) |
| Bulk waters added by `gmx solvate` | 14,915 |
| Na⁺ | 50 |
| Cl⁻ | 46 |
| **Total atoms** | **49,891** |

Box: dodecahedron, 1.2 nm solute-to-boundary.
Net charge before ions: **−4 e**; the 50/46 ion split cancels it exactly,
at an ionic strength of 0.15 M.
Ligand partial charges sum to **−0.000000 e**.

**The net charge is a check on the reversion, not just a number.** Reverting
the construct took the system from −2 e to −4 e, and the four restored
charged residues account for exactly that: GLU971 (−1), LYS972 (+1),
ASP1023 (−1), and ARG1177 → GLN1177 (−1). They sum to −2, which is the
observed shift. A net charge that had *not* moved by −2 would have meant a
side chain was missing or mis-assigned — and in fact an earlier build failed
precisely that way (Section 12).

GAFF2 atom types assigned: `c, ca, cl, cx, h4, ha, hc, hn, nb, ns, o`
(11 types, 38 bonds, 64 angles, 113 dihedrals, 76 1-4 pairs).

## 4. Protonation states (PROPKA, pH 7.4)

| Group | Count | Predicted pKa range | State at pH 7.4 |
|---|---|---|---|
| Histidine | 13 | 5.16 – 6.80 | all **neutral** |
| Aspartate | 15 | 1.74 – 4.24 | all deprotonated |
| Glutamate | 22 | 3.23 – 6.66 | all deprotonated |
| Cysteine | 8 | 9.73 – 14.07 | all neutral thiols |
| Lysine | 12 | 9.88 – 12.94 | all protonated |
| Tyrosine | 18 | 9.71 – 13.46 | all neutral |

Histidine tautomers from the hydrogen-bond optimisation: **10 × HID** (δ),
**3 × HIE** (ε) — HIE at 1015, 1021 and 1097.

HIS1021, the histidine nearest the binding site, has pKa **5.38**: neutral,
not borderline.

**Closest to the working pH:** GLU1093 at 6.66 and GLU947 at 6.41. Both are
deprotonated at pH 7.4, but a study centred on either residue should test
both states. Flagged rather than buried.

**No disulfide bridges.** No cysteine pair has sulfur atoms within 6 Å, which
is consistent with an intracellular kinase domain. This was checked, not
assumed — `pdb2gmx` would otherwise need explicit disulfide handling.

## 4b. Sequence: construct versus wild type

PDB 4GIH is not wild-type TYK2. It carries seven substitutions introduced to
make the protein crystallise. Verified residue by residue against UniProt
**P29597** (retrieved from the UniProt Knowledgebase; see
`.licenses/uniprot_database_LICENSE.txt`):

| Source | Agreement with P29597 over the 288 modelled positions |
|---|---|
| 4GIH, as deposited | **281 / 288** |
| The course's prepared reference (`tyk2_4gih_reference_prepared.pdb`) | **288 / 288** |
| This tutorial's prepared structure, after reversion | **288 / 288** |

The seven positions, and what they are for:

| Substitution | Purpose in the construct |
|---|---|
| C936A, C1142A | remove free cysteines, which scramble disulfides and promote aggregation during expression |
| Q969A, E971A, K972A | a contiguous alanine patch — surface-entropy reduction, a standard trick for obtaining crystals |
| D1023N | aspartate to asparagine |
| Q1177R | at the last modelled residue |

All seven lie outside the ATP pocket, which Tutorial 01 verified
independently. We revert them anyway, for two reasons: the reference material
the students work from reverts them, so the tutorial should reproduce its
source; and the object of study is TYK2, not the construct used to
crystallise it.

**Numbering validation.** The DFG motif reads D-F-G at positions 1041-1043 in
P29597, in 4GIH and in the prepared reference, confirming that the PDB
numbering and the UniProt numbering coincide. Without this check the whole
comparison above would be meaningless.

### How the side chains were restored

Four of the seven positions are alanine in the crystal, so the wild-type
side-chain atoms were never observed and had to come from somewhere. Rather
than model them independently — producing a third answer, different from both
the crystal and the course material — they were **transplanted from the
prepared reference structure**, each placed by superimposing that residue's
own backbone (N, CA, C) onto the crystal's.

A local fit, not the global one. The global alignment between the two files is
excellent (0.178 Å over 281 CA atoms), but a side chain is a local object: a
local fit places it correctly relative to its own backbone, which is what
decides whether it collides with its neighbours. The crystal backbone is kept
untouched throughout, so the experimentally observed coordinates survive
wherever they exist.

| Position | Side-chain atoms transplanted | Local backbone fit (Å) |
|---|---:|---:|
| A936C | 2 | 0.041 |
| A969Q | 5 | 0.010 |
| A971E | 5 | 0.031 |
| A972K | 5 | 0.026 |
| N1023D | 4 | 0.023 |
| A1142C | 2 | 0.012 |
| R1177Q | 5 | 0.035 |

Fits of 0.01–0.04 Å mean the two structures agree essentially exactly at these
positions, so the transplanted geometry is not being distorted to fit.

### What the reversion changed, and what had to be checked

**One crystallographic water was removed.** The restored GLN1177 amide lands
0.90 Å from HOH1418. A water position and a protein side chain cannot both be
occupied; the side chain is part of the protein we mean to study, whereas a
surface water at a truncated terminus is freely exchangeable and `gmx solvate`
re-hydrates the region in the next step. So 118 of the 119 waters are kept,
and the one removed is recorded in the structure's own REMARK records. Note
that HOH1418 is unrelated to the binding-site waters of Tutorial 01 (1340,
1325, 1318, 1328).

**No clashes anywhere else.** The closest approach of a restored atom to
another residue is **2.87 Å** (CYS936:SG to LYS933:CE) — a tight but ordinary
van der Waals contact. One contact is worth pointing out as a positive
indication: ASP1023:OD2 sits 2.94 Å from ASN1028:ND2, which is a hydrogen
bond. A transplanted side chain that lands in a hydrogen bond with its
neighbour has landed somewhere sensible.

**No disulfide was created.** Restoring C936 and C1142 brings the protein to
**10 free cysteines**, and no pair of sulfur atoms is within 4 Å. Had one
formed, `pdb2gmx` would have to be told about it explicitly or the simulated
molecule would differ from the intended one. This was checked, not assumed.

**Option to simulate the construct instead.** `prepare_protein.py
--keep-construct` builds 4GIH as deposited. Comparing the two is a worthwhile
exercise and is listed as one.

## 5. Energy minimisation

| | |
|---|---|
| Integrator | steepest descent, `emtol = 1000` kJ/mol/nm |
| Steps to convergence | 768 |
| Final potential energy | −7.81122 × 10⁵ kJ/mol |
| Maximum force | 885.6 kJ/mol/nm, on atom 2326 |
| Verdict | **converged** — max force below `emtol` |

The maximum force is the number that matters. A single surviving clash is
invisible in a total energy of order 10⁶ kJ/mol but destroys the first
dynamics step.

## 6. NVT equilibration — 100 ps, restrained

Statistics over 50,001 steps using 501 frames.

| Quantity | Mean | Error estimate | RMS fluctuation | Drift |
|---|---|---|---|---|
| Temperature (K) | **299.879** | 0.17 | 2.877 | 0.743 |

Target 300 K. The mean is within 0.2 K and the drift over the stage is
sub-kelvin, so the thermostat has converged.

## 7. NPT equilibration — 100 ps, restrained

Statistics over 50,001 steps using 501 frames.

| Quantity | Mean | Error estimate | RMS fluctuation | Drift |
|---|---|---|---|---|
| Density (kg/m³) | **1025.81** | 0.98 | 3.674 | 3.564 |
| Pressure (bar) | **16.49** | 17 | 145.7 | 78.8 |

The density sits slightly above pure water, as expected for a system
containing a protein.

**The density drift deserves comment rather than a pass mark.** At 3.56 kg/m³
over 100 ps it is the same size as the RMS fluctuation (3.67), which is the
boundary case: the box has essentially stopped contracting, but it has not
convincingly plateaued either. For this tutorial that is acceptable, because
the production run continues under the same barostat and the quantities being
measured are structural rather than volumetric. For a study where density or
partial molar volume is the observable, the correct response is to extend NPT
until the drift is small compared with the fluctuation, and the notebook says
so. Students should be shown this number and asked whether they would accept
it — it is a better teaching case than a clean plateau.

The pressure mean is within one standard error of nothing in particular, which
is normal and not a problem: instantaneous pressure in a system this size
fluctuates by well over 100 bar (RMS 146 confirms it), so a 100 ps mean cannot
pin 1 bar. Density is the quantity to judge NPT by, not pressure.

## 8. Performance benchmark

Production settings (`md.mdp`, no restraints), pure OpenMP
(`-ntmpi 1 -ntomp N -pin on -nb cpu`), measured with `-resethway` so startup
cost is excluded. Machine ~84% loaded by other users at the time of measurement.

| Threads | ns/day | Speedup vs 4 threads | Parallel efficiency |
|---:|---:|---:|---:|
| 4 | 5.83 | 1.00× | 100% |
| 8 | 10.02 | 1.72× | 86% |
| 16 | 17.93 | 3.07× | 77% |
| 32 | 31.16 | 5.34× | 67% |

Scaling is sublinear and falls off clearly by 32 threads. This is the expected
behaviour for PME on CPU: the reciprocal-space part does not parallelise as
well as the real-space part, and on a two-socket machine 32 threads spans both
NUMA nodes.

**PME mesh load estimate** reported by `grompp`: 0.27.

**The benchmark validated itself.** The teaching production run, launched on
16 threads on the basis of the 17.935 ns/day measurement, achieved
**18.584 ns/day**. Predicting a run's duration to within 4% is the whole point
of measuring instead of guessing.

### A caution about benchmarking on a shared machine

The same system was benchmarked twice, on builds differing by about 20 atoms
out of 49,891, at different machine loads:

| Threads | ~72% load | ~84% load |
|---:|---:|---:|
| 4 | 5.65 | 5.83 |
| 8 | 10.07 | 10.02 |
| 16 | **19.14** | **17.93** |
| 32 | 29.67 | 31.16 |

The 16-thread figure moved by 6% and the 32-thread figure by 5%, in opposite
directions. **These differences are contention from other users, not anything
about the system or the force field.** The practical consequences are worth
stating plainly: benchmark on the machine and at the time you intend to run;
expect single-run figures on a shared machine to carry several percent of
noise; and do not read a 6% difference between two such measurements as a real
effect. This is also why `run_md.sh` reads the benchmark for *the thread count
it will actually use* rather than the best figure in the table — an earlier
version took the best, planned a run at 32-thread speed, and executed it on 16.

### What this means for trajectory length

| Thread count | 20 min of wall time | 1 hour | 12 hours |
|---:|---:|---:|---:|
| 16 | 0.25 ns | 0.75 ns | 9.0 ns |
| 32 | 0.43 ns | 1.30 ns | 15.6 ns |

These are the honest numbers, and they set what the tutorial can claim.

## 9. Reference trajectory — 10 ns, unrestrained production

Run overnight on 2026-12-10 by `scripts/overnight.sh`, which rebuilds the
system from scratch, re-equilibrates, re-benchmarks, and only then seeds this
run from the equilibrated state (`npt.gro`, `npt.cpt`). Output in
`run_reference/`.

| | |
|---|---|
| Length | **10 ns** — 5,000,000 steps of 2 fs |
| Threads | 16 (pure OpenMP, `-pin on -nb cpu`) |
| Wall time | **13 h 20 min** (started 06:51, finished 20:12) |
| Achieved performance | **17.991 ns/day** |
| Predicted from the benchmark | 17.935 ns/day → "about 13.4 hours" |
| Frames written | 1001, one every 10 ps (`nstxout-compressed = 5000`) |
| `md_whole.xtc` | 182 MB |

The prediction landed within **0.3%** of the achieved rate. That is better
agreement than Section 8's teaching run (4%), and for the same reason it is
not a cause for celebration: both are single measurements on a shared machine
whose load varies by several percent (Section 8's caution).

### Production settings

Continued from NPT with `gen_vel = no`, so the velocities carry over rather
than being redrawn.

| | |
|---|---|
| Integrator | leap-frog `md`, `dt = 2 fs` |
| Constraints | LINCS on h-bonds |
| Thermostat | V-rescale, `tau_t = 0.1 ps`, 300 K, two groups |
| Barostat | Parrinello–Rahman, isotropic, `tau_p = 2.0 ps`, 1 bar |
| Electrostatics | PME, `rcoulomb = 1.0 nm`, `fourierspacing = 0.12` |
| Van der Waals | cutoff, `rvdw = 1.0 nm`, Verlet, `nstlist = 20` |
| Position restraints | **none** — this is free production |

### Stability over the 10 ns

Statistics over 5,000,001 steps, 50,001 sampled points.

| Quantity | Mean | Error estimate | RMS fluctuation | Total drift |
|---|---|---|---|---|
| Temperature (K) | **300.012** | 0.0092 | 1.486 | −0.004 |
| Density (kg/m³) | **1024.23** | 0.12 | 2.255 | −0.739 |
| Pressure (bar) | 1.267 | 0.57 | 124.2 | −1.129 |
| Potential energy (kJ/mol) | −674,813 | 6 | 901.2 | **+8.6** |

Three things to read here. The temperature drift is **4 millikelvin over
10 ns**, so the thermostat is doing its job and not slowly heating the system.
The potential-energy drift of 8.6 kJ/mol is 0.001% of the total and an order
of magnitude below the RMS fluctuation, which is what rules out the
integration failures a 2 fs step with h-bond constraints could in principle
produce. And the density drift that was borderline after 100 ps of NPT
(Section 7, +3.56 kg/m³) has **resolved**: over 10 ns it is −0.74 kg/m³
against an RMS of 2.26, which is the plateau the equilibration had not yet
demonstrated.

Pressure continues to fluctuate by over 100 bar RMS, as it must in a system
of 49,891 atoms, and the mean is again not informative on its own.

### Post-processing

`md.xtc` is the raw output and `md_whole.xtc` is the one to analyse:

```
gmx trjconv -pbc mol -center -ur compact    (centred on Protein_LIG, output System)
```

Both are kept. The raw file is the primary record; the processed one is what
the analysis notebook reads, for the reason recorded in Section 12 — an
uncorrected trajectory gave a 6.6 Å backbone RMSD that looked exactly like an
unstable simulation and was nothing of the kind.

### A discrepancy worth knowing about before you audit this

`mdp/md.mdp` and the archived `run_reference/md.tpr` both record
`nsteps = 2500000`, which is 5 ns. **The run is 10 ns.** Nothing is wrong, but
the two files disagree, so here is why.

`run_md.sh` sizes the run from the benchmark at the thread count it will
actually use, then passes the result on the command line:

```
mdrun -deffnm md -nsteps 5000000
```

`mdrun -nsteps` overrides the value compiled into the `.tpr`. The `.mdp`
value is a placeholder, labelled as such in the file itself, because the right
length depends on the machine and is not knowable when the `.mdp` is written.
`overnight.sh` sets `NS=10` for this reference run; the teaching run instead
takes whatever fits in 20 minutes.

The authoritative record of what ran is `md.log`, which reports the step count
and the time reached, and the trajectory itself, which ends at 10,000 ps.
Treat the `.tpr` value as the requested default and the command line as the
instruction that won.

## 10. Trajectory length — what is and is not supported

The in-session teaching run is **sub-nanosecond**. Stated plainly, that is
enough to:

* confirm the system is stable — no exploding energies, no LINCS failures;
* watch the solvent finish relaxing once restraints are released;
* see whether the crystallographic binding mode survives the first
  relaxation.

It is **not** enough for:

* binding free energies of any kind;
* comparing two ligands;
* side-chain rearrangement in the pocket, loop motion, or any conformational
  change beyond local relaxation;
* any quantity whose correlation time exceeds the trajectory, which the
  analysis notebook tests explicitly rather than assuming.

A trajectory long enough for pose-stability conclusions needs tens of
nanoseconds and, properly, independent replicas. The analysis notebook
computes the effective sample size for every quantity it reports, so a
too-short trajectory announces itself in the error bars instead of hiding.

**The 10 ns reference trajectory (Section 9) moves this line, but not as far
as it looks.** Ten nanoseconds is enough to ask whether the crystallographic
binding mode is retained over a timescale where it could plausibly be lost,
and to measure local fluctuations — backbone and ligand RMSD, per-residue
RMSF, the persistence of the hinge hydrogen bonds — with error bars that
account for correlation. That is a real result and it is the one the analysis
notebook is built around.

It is still **one replica of one ligand**. Anything that depends on sampling
distinct conformational states remains out of reach: the trajectory may simply
not have visited the alternatives, and a single run cannot distinguish "this
state is stable" from "this run did not leave it". Nothing in the list above
becomes available because the run got longer, with the single exception of
pose stability, and that one is a statement about 10 ns, not about the
complex in general. Where a quantity's correlation time approaches the
trajectory length, the effective sample size will say so — read it before
quoting the mean.

## 11. Known limitations of this setup

- **One ligand, one replica.** `ejm_46`, the crystal ligand, from its
  crystallographic pose. No statistics across starting conditions — this is
  as true of the 10 ns reference trajectory as of the teaching run.
- **Rigid protonation.** Fixed at pH 7.4 throughout; no constant-pH sampling,
  so GLU947 and GLU1093 are frozen in one state each.
- **Non-polarisable force field.** Fixed point charges, with the limits set
  out in the notebook.
- **Four side chains are modelled, not observed.** The sequence is wild type
  (288/288 against P29597), but the side chains at 936, 969, 971, 972 and 1177
  were built from the course's prepared reference rather than seen in density.
  Their rotamers are a modelling choice. All are solvent-exposed and outside
  the binding site, and the simulation relaxes them immediately, but they are
  not experimental coordinates.
- **One crystallographic water was discarded** to make room for the restored
  GLN1177 side chain. Recorded above and in the structure's REMARK records.
- **TIP3P** under-structures water and gives diffusion roughly twice the
  experimental value. It is the model ff14SB was parameterised with, so it is
  the consistent choice, not the most accurate water model available.
- **Benchmarked on a loaded shared machine.** Timings are reproducible as
  conditions, not as hardware limits.
- **NPT density drift is borderline**, not clean. 3.56 kg/m³ over 100 ps
  against an RMS fluctuation of 3.67 (Section 7). Acceptable here; not
  acceptable if density were the observable. The 10 ns reference run shows
  the box does settle (−0.74 kg/m³ over 10 ns, Section 9), which vindicates
  the decision but does not retrospectively make the 100 ps equilibration
  long enough to have demonstrated it.

## 12. Errors found during development, and what caught them

Recorded because each was caught by a specific check, and because the failure
modes are more instructive than the final numbers. None of these were found by
reading the code.

### An entire side chain silently missing

The first wild-type build failed at `pdb2gmx`:

```
Residue 82 named GLU of a molecule in the input file was mapped
to an entry in the topology database, but the atom CB used in
that entry is not found in the input file.
```

Residues 971 and 972 are **adjacent**, and both are reverted. The routine that
emitted restored side chains flushed the pending one only when the *next*
residue was an ordinary residue, so when residue 972 immediately followed 971
the pending side chain was overwritten without ever being written out. GLU971
was emitted with backbone atoms only.

What makes this worth recording is that the verification in place **did not
catch it**. The sequence check compares residue names derived from CA atoms, so
a residue missing its entire side chain still reads as the correct residue:
288/288 passed. The clash check ran on the written file and found nothing
wrong, because there was nothing there to clash.

Two checks were added, both of which fail on that build:

1. **Heavy-atom counting per restored residue** against the known count for
   each amino acid. This is the direct test, and the only one of the two that
   localises the fault.
2. **Net charge as an arithmetic check** (Section 3). The reversion must move
   the net charge by exactly −2 e; the broken build gave −3 e, because the
   missing GLU971 carboxylate was one of the four charges being restored.

The general lesson, which belongs in the teaching material: *a check that reads
one atom per residue cannot detect a fault in the other atoms.* Identity and
completeness are different properties and need different tests.

### Benchmark read at the wrong thread count

`run_production` originally took the best ns/day in the benchmark table —
29.67, measured at 32 threads — while launching the run on 16. A trajectory
planned for 20 minutes would have taken 30. Fixed to read the benchmark for
the thread count actually used, and the corrected prediction now lands within
4% (Section 8).

### Residue numbering silently lost

An early `merge_gro` renumbered residues from 1, so the structure ran 1–288
instead of 890–1177. Every residue-based selection downstream — the DFG
aspartate, the binding-site list inherited from Tutorial 01, every figure axis
— then matched nothing and returned `nan` **without raising**. Caught by
printing `universe.residues.resids` and finding `resid 901` absent. The
numbering is now preserved verbatim, and the analysis notebook checks for it.

### Protein split across the periodic boundary

Backbone RMSD came out at 6.6 Å, which reads exactly like an unstable
simulation. Diagnosed geometrically: the backbone spanned 132.7 Å inside an
89.1 Å box, which an intact protein cannot do. Fixed with
`trjconv -pbc mol -center -ur compact`, and `load_universe` now refuses a
trajectory whose protein is wider than its box, checking the first, middle and
last frames.

### Position restraints applied to hydrogens

`genrestr` restrained all 36 ligand atoms, hydrogens included, which puts the
restraint algorithm in competition with LINCS. Replaced with heavy-atom
selection by mass: **23 restrained, 13 hydrogens free.**
