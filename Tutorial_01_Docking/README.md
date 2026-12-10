# Tutorial 01 — Structure-Based Molecular Docking of TYK2 Inhibitors

A 60-minute practical: prepare an experimental protein structure and a series
of sixteen inhibitors, dock them with AutoDock Vina, validate the protocol
against a crystal structure, and test the predictions against measured
affinities.

Runs on a standard CPU-only Google Colab session. No licences, no GPU, no
administrator privileges.

---

## Start here

**In Colab** — open `01_TYK2_Molecular_Docking.ipynb` and run the cells in
order from a fresh runtime. The first cell installs everything.

**Locally** — from this directory:

```bash
pip install -r ../environments/docking_requirements.txt
python scripts/fetch_data.py
jupyter lab 01_TYK2_Molecular_Docking.ipynb
```

**Check it works before teaching with it:**

```bash
python -m pytest tests/ -v
```

---

## What the session covers

| Stage | Minutes | What happens |
|---|---:|---|
| Biology and docking theory | 10 | why TYK2, what docking computes, why a score is not a free energy |
| Structure and ligand preparation | 10 | reading a PDB entry critically; the water decision; chemical identity checks |
| Computation | 20 | redocking validation, then the ligand series |
| Analysis | 15 | pose accuracy, ranking, correlation with experiment |
| Discussion | 5 | guided questions |

Measured timings are in `reference_results/benchmark_log.md`. The five-ligand
teaching subset docks in about three minutes on four CPU threads; the full
sixteen take about eight.

---

## The system

**Receptor** — PDB [4GIH](https://www.rcsb.org/structure/4GIH), the TYK2 JH1
kinase domain at 2.00 Å, with the inhibitor `0X5` bound.

**Ligands** — sixteen congeneric 2,6-dichlorobenzamide–aminopyridines with
published binding free energies derived from $K_\mathrm{i}$, spanning
−7.42 to −11.70 kcal/mol.

**A useful coincidence** — ligand `ejm_46` of the series *is* the crystal
ligand `0X5`. Protocol validation and series ranking therefore involve the
same molecule.

---

## What students find out

The tutorial is built around a result we measured rather than assumed, and it
does not go the way a textbook workflow would suggest.

**Deleting the crystallographic waters breaks the protocol.** Redocking the
crystal ligand into a dry receptor puts the top-scoring pose **7.10 Å** from
the experimental one. Retaining the two waters that make direct polar contact
with the ligand brings it to **0.45 Å**.

**And the failure is one of scoring, not sampling.** In the dry receptor the
correct pose is still generated — at rank 3, only 0.21 kcal/mol below the top
score, reproducibly across five random seeds. Raising exhaustiveness from 8 to
32 does not help. Neither does changing the box size or the scoring function.
Students see the diagnosis being made, and learn why the distinction decides
what to do next.

**Pose prediction then succeeds completely, and ranking fails completely.**
With the waters in place, all 16 top poses land within 2 Å (median 0.56 Å).
The correlation with measured affinity is Spearman ρ = +0.24, p = 0.37, with a
confidence interval containing zero — the scores span 0.94 kcal/mol while the
measurements span 4.28 kcal/mol.

This is the honest outcome for a congeneric series, and it motivates
Tutorial 02.

---

## Layout

```
Tutorial_01_Docking/
├── 01_TYK2_Molecular_Docking.ipynb    the student-facing notebook
├── config/
│   └── docking_config.yaml            every parameter, with its justification
├── data/
│   ├── 4GIH.pdb                       downloaded by scripts/fetch_data.py
│   ├── tyk2_ligands.sdf               the 16-compound series + affinities
│   └── tyk2_4gih_reference_prepared.pdb   benchmark receptor (other frame!)
├── scripts/
│   ├── structures.py                  PDB parsing, frame reconciliation, box, RMSD
│   ├── ligands.py                     series validation, identity, 3D generation
│   ├── receptor.py                    water analysis, PDBQT preparation
│   ├── docking.py                     Vina drivers (bindings and executable), verdicts
│   ├── analysis.py                    affinity conversions, correlations with intervals
│   ├── figures.py                     the didactic plots
│   ├── fetch_data.py                  input retrieval with integrity checks
│   ├── export_results.py              downloadable results bundle + PyMOL script
│   └── build_notebook.py              regenerates the notebook
├── reference_results/
│   ├── benchmark_log.md               every measurement behind the claims
│   ├── series_dry.csv                 full series, dry receptor
│   └── series_hydrated.csv            full series, waters retained
└── tests/
    ├── test_structures.py
    ├── test_ligands.py
    └── test_export_results.py
```

Section 14 of the notebook writes `results/docking_results/` and zips it: the
tables, the poses as one SDF per rank, the receptor, and `view_results.py`, a
PyMOL session that loads the lot and adds `poses_of`, `only` and
`figure_view`. In Colab the cell offers the zip as a download, which is how
students get their work off the runtime before it is deleted. That directory
is generated, so it is not in version control.

The notebook is generated from `scripts/build_notebook.py`. Edit the script
and re-run it rather than editing the `.ipynb` by hand, so prose and code stay
reviewable in a diff.

---

## Configuration

Everything a student might want to change is in
`config/docking_config.yaml`, not in the notebook. Values marked
`[MEASURED]` were derived from the structures; the derivation is in `scripts/`
and is re-checked by `tests/`.

The settings most worth experimenting with:

| Key | Default | Effect |
|---|---|---|
| `vina.exhaustiveness` | 16 | search effort; benchmarked, see the log |
| `receptor_preparation.water_policy` | `retain_ligand_contacts` | the decisive choice |
| `docking_box.size` | 22 Å cube | justified by three measurements |
| `execution.teaching_subset` | 5 ligands | set `run_full_series: true` for all 16 |
| `vina.seed` | 20261209 | fixed, because docking is stochastic |

---

## Dependency notes

Two things that will otherwise cost you debugging time:

**Meeko needs `gemmi`.** Meeko 0.8.0 imports it without declaring it as a
dependency, so `pip install meeko` alone raises `ModuleNotFoundError` later.
Install `meeko gemmi` together.

**The `vina` wheel covers CPython 3.8–3.12 only.** On a newer interpreter
`pip install vina` tries to compile from source and fails. The notebook detects
this and falls back to the official statically linked Linux executable, which
is version-independent. Both backends were tested and give equivalent results
(0.44 Å and 0.47 Å top-pose RMSD on the validation case).

---

## Known limitations

- The receptor is rigid. Side-chain and backbone response to each ligand is
  absent by construction — one reason the scores cannot resolve this series.
- The waters were chosen by a physical criterion stated in advance, and then
  checked against all sixteen ligands for clashes. But the criterion was
  applied *after* the dry-receptor failure was observed. Selecting waters by
  what improves redocking is a known route to self-deception, so the dry case
  stays in the notebook as a control.
- Reference poses for the fifteen non-crystal ligands come from a modelled
  benchmark set, not from independent crystal structures. Only `ejm_46` is
  compared against a genuine experimental pose.
- One target, one series. Nothing here generalises without redoing the work.

---

## For instructors

See `../instructor/` for expected outputs, answers to the discussion
questions, timing guidance and troubleshooting.
