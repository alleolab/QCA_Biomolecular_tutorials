# Tutorial 01 — benchmark and validation log

Everything in this file was produced by running the pipeline, not estimated.
It is the evidence behind the parameter choices in `config/docking_config.yaml`
and behind the claims the notebook makes.

## Software actually used

| Component | Version |
|---|---|
| AutoDock Vina (Python bindings) | 1.2.7 |
| Meeko | 0.8.0 (requires `gemmi`, which it does not declare) |
| RDKit | 2026.09.3 |
| NumPy / SciPy | 2.4.6 / 1.17.1 |
| Python | 3.11.18 |
| Platform | Oracle Linux 9.8, x86-64, 4 CPU threads allocated |

## System

- Receptor: **4GIH** chain A, TYK2 JH1 kinase domain, X-ray 2.00 Å.
  289 resolved residues, 119 waters, co-crystal ligand **0X5** (23 heavy atoms).
  PDB header declares `MUTATION: YES`.
- One residue carries alternate conformations: **GLN1102**, occupancies
  A = 0.39 / B = 0.61. Resolved by occupancy (B kept), altloc column cleared.
  It lies outside the binding site.
- Ligands: 16-compound congeneric series, 2,6-dichlorobenzamide–aminopyridine
  scaffold, 21–26 heavy atoms, 3–5 rotatable bonds (strict definition),
  4 compounds with 2 stereocentres each, all neutral.
- **ejm_46 is chemically identical to 0X5.** After reconciling the coordinate
  frames, its benchmark pose reproduces the crystal pose to within
  0.08 Å mean / 0.50 Å maximum per-atom displacement.

## Coordinate frames

`tyk2_4gih_reference_prepared.pdb` and `tyk2_ligands.sdf` are in a *different*
frame from the deposited 4GIH entry.

- CA superposition of the prepared receptor onto 4GIH chain A:
  **RMSD 0.178 Å over 281 matched residues** — the same protein, rigidly moved.
- Seven side chains differ, the engineered positions of the crystal construct
  restored to the reference sequence NP_003322:
  936 A→C, 969 A→Q, 971 A→E, 972 A→K, 1023 N→D, 1142 A→C, 1177 R→Q.
- Using the two files together without applying the transform places the
  ligands on the protein surface, in steric overlap. The test
  `test_ligands_sdf_lives_in_the_prepared_frame_not_the_crystal_frame` pins
  this down.

## Docking box

Centre **(−7.53, −8.67, −17.95)** Å in the deposited 4GIH frame; cube of
**22 Å**.

| Criterion | Measurement |
|---|---|
| All 16 experimental reference poses enclosed | yes, tightest clearance **+5.16 Å** |
| Largest intramolecular heavy-atom distance in the series | 12.77 Å (ejm_49) |
| Box side exceeds that span, so the biggest ligand can rotate | 22 > 12.77 ✓ |
| Fraction of chain A enclosed | **15.2%** (356 atoms, 62 residues) |
| Residues enclosed | the ATP site and its immediate lobes only |

Box size was also shown *not* to be the cause of the redocking failure below:
16, 18, 20 and 22 Å boxes all give a top-pose RMSD of 7.05–7.10 Å on the dry
receptor.

## Crystallographic waters in the binding site

Four waters lie within 4.0 Å of the crystal ligand. All have occupancy 1.00.

| Water | Distance to ligand | Protein polar neighbours | B |
|---|---|---|---|
| HOH 1340 | **2.65 Å** to ligand N12 | LEU903:O 4.30, SER985:N 4.53 | 41.8 |
| HOH 1325 | 3.49 Å to ligand O18 | SER985:N 2.85, ASP988:OD2 2.95 | 38.5 |
| HOH 1318 | 3.52 Å to ligand C8 | ASN1028:OD1 2.57, **ASP1041:OD1 2.59** | 36.7 |
| HOH 1328 | 3.56 Å to ligand C8 | ARG1027:O 2.65, SER985:OG 3.64 | 43.2 |

HOH 1318 bridges the catalytic asparagine and the DFG aspartate — a water
position conserved across the protein kinase family.

**Clash check against the whole series.** HOH 1340 sits 2.63 Å from a
*nitrogen* of every one of the 16 ligands, because it hydrogen-bonds to the
amide nitrogen of the shared scaffold. HOH 1325 is 3.17–3.67 Å from all of
them. Neither clashes with any ligand, including the bulkiest (ejm_49,
ejm_44), so retaining them does not bias the series.

## Redocking validation — the central result

Co-crystal ligand redocked into 4GIH. Vina scoring, exhaustiveness 16, 22 Å
box, 20 poses, seed 20261209. RMSD is symmetry-corrected and computed **in
place**, with no superposition of the poses onto the reference.

| Waters retained | Top-pose RMSD | Rank of near-native pose | Score cost of that pose |
|---|---|---|---|
| none | **7.10 Å** | 3 | +0.21 kcal/mol |
| HOH 1340 only | **0.46 Å** | 1 | — |
| HOH 1340 + 1325 (≤3.5 Å) | **0.45 Å** | 1 | — |
| all 119 | **0.44 Å** | 1 | — |

### Why the dry receptor fails

It is **not** a sampling failure. The near-native pose is generated every
time, at rank 3, and the result is stable across five random seeds
(top-pose RMSD 7.09–7.11 Å). It is a **scoring** failure: with the site
dehydrated, a decoy outscores the right answer by 0.21 kcal/mol.

What the decoy does: the aminopyridine moves **6.29 Å** and the cyclopropyl
4.38 Å, while the dichlorophenyl shifts only 3.05 Å — the ligand rotates into
the space the waters had occupied. It loses contact with ARG901, GLY906,
LEU983, GLY1040 and ASP1041, and gains contacts with SER985, ARG987, ASP988.

Controls ruling out other explanations:

- **Box size** — 16/18/20/22 Å all fail identically (7.05–7.10 Å).
- **Scoring function** — Vinardo fails too (7.38 Å), so this is not specific
  to the Vina function.
- **Search effort** — exhaustiveness 8, 16 and 32 give the same top pose
  (7.08/7.10/7.10 Å) at 12.6/26.0/43.0 s. More search does not help, which is
  exactly what a scoring failure looks like.

### The 2 Å criterion, and why it must be measured in place

For the dry receptor, every pose has an RMSD of ~1.2–1.3 Å **after
superposition** onto the reference, while the in-place values run from 1.4 Å to
8.2 Å. Superimposing first asks whether the internal conformation is right —
and for this fairly rigid scaffold it almost always is. Validation asks a
different question: is the ligand in the right place in the receptor? Reporting
the superposed number would have declared success for every pose of a run whose
top pose is 7 Å out of position.

## Full series, both protocols

Exhaustiveness 16, 22 Å box, 20 poses, seed 20261209, 4 CPU threads.
Reference poses are the benchmark set, transformed into the crystal frame.

| Protocol | Top pose ≤ 2 Å | Any pose ≤ 2 Å | Median top-pose RMSD | Pearson r | Spearman ρ |
|---|---|---|---|---|---|
| dry | **0 / 16** | 16 / 16 | 7.28 Å | +0.047 (p = 0.86) | +0.118 (p = 0.66) |
| hydrated (1340 + 1325) | **16 / 16** | 16 / 16 | **0.56 Å** | +0.115 (p = 0.67) | +0.241 (p = 0.37) |

Per-ligand values are in `series_dry.csv` and `series_hydrated.csv`.

### The two results to teach

1. **Pose prediction succeeds, decisively.** With the structural waters in
   place, all 16 top-scoring poses land within 0.84 Å of the experimental
   binding mode (median 0.56 Å). Docking is doing what it is good at.

2. **Ranking fails, completely.** The scores span **0.94 kcal/mol** while the
   measured affinities span **4.28 kcal/mol** — the predictions are compressed
   into a quarter of the range of the effect they are meant to predict.
   Spearman ρ = +0.24 with p = 0.37 and a 95% interval that comfortably
   includes zero: these data are consistent with no relationship at all.
   The strongest binder in the series (jmc_23, −11.70 kcal/mol) is ranked
   below ejm_49, the *weakest* (−7.75 kcal/mol).

This is the expected outcome for a congeneric series, not a broken setup. The
affinity differences here come from desolvation, subtle electrostatics and
entropy — precisely what an empirical scoring function tuned for speed
approximates most crudely. AutoDock Vina's own documentation puts the scoring
error at roughly 2–3 kcal/mol, comparable to the entire experimental range of
this set.

## Timings (4 CPU threads)

| Operation | Time |
|---|---|
| Receptor PDBQT (Meeko) | ~20 s |
| Ligand PDBQT (Meeko), per ligand | < 1 s |
| Vina map computation, 22 Å box | 1–2 s |
| Docking, exhaustiveness 8 | 12.6 s |
| Docking, exhaustiveness 16 | 23–43 s (median ~29 s) |
| Docking, exhaustiveness 32 | 43 s |
| **Teaching subset, 5 ligands, exh 16** | **~2.5 min** |
| **Full series, 16 ligands, exh 16** | **~8 min** |

Both fit the 20-minute execution slot in the lesson plan with room for a
slower Colab allocation.

## Known limitations of this validation

- A single target and a single congeneric series. Nothing here generalises to
  other systems without redoing the work.
- Retaining waters was tested *after* observing the dry-receptor failure. The
  physical criterion (a direct polar contact with the reference ligand) is
  stated independently of the docking outcome, and the choice was then checked
  against all 16 ligands for clashes — but selecting waters by what improves
  redocking is a known route to self-deception, and the dry case is kept in the
  notebook so students see both.
- The receptor is rigid. Side-chain and backbone response to each ligand is
  absent by construction, which is one reason the scores cannot resolve this
  series.
- Reference poses for the 15 non-crystal ligands are modelled members of a
  benchmark set, not independent crystal structures. Only ejm_46 is compared
  against a genuine experimental pose.
