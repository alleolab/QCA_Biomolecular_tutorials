# Computational Structural Biology — Two Practical Tutorials

Graduate teaching material for **Advanced Computational Chemistry**
(Química Computacional Avançada), Postgraduate Programme in Materials Science.

Two sessions of about an hour each, on one system: the kinase **TYK2** and a
series of sixteen inhibitors with published binding affinities.

| | Tutorial | Method | Where it runs |
|---|---|---|---|
| **01** | [Structure-based molecular docking](Tutorial_01_Docking/) | AutoDock Vina | Google Colab, CPU |
| **02** | [Protein–ligand molecular dynamics](Tutorial_02_Molecular_Dynamics/) | GROMACS, ff14SB + GAFF2 | course cluster, CPU only |

No licences, no GPU, no administrator privileges anywhere.

---

## Why one system across both tutorials

Because it lets the second tutorial answer a question the first one raised.

Tutorial 01 ends with two findings. Docking reproduces the experimental
binding mode of all sixteen inhibitors to within 0.56 Å — but only if two
crystallographic water molecules are retained, and it ranks the series no
better than chance. Both trace to the same approximations: a rigid receptor,
implicit solvent, an empirical score.

Tutorial 02 removes those approximations and the water question returns in a
form that can be answered. In docking those waters mattered as part of a
*rigid* receptor — a water that cannot leave tells you nothing about whether
it would stay. In molecular dynamics it can leave. So the assumption becomes a
measurement.

Students see the same system through two methods, and see what each can and
cannot establish.

---

## The scientific spine

Both tutorials are built around results that were measured, not assumed, and
they do not go the way a textbook workflow suggests.

**Deleting the crystallographic waters breaks the docking.** Redocking the
crystal ligand into a dry receptor puts the top pose **7.10 Å** from the
experimental one. Retaining the two waters that hydrogen-bond the ligand gives
**0.45 Å**.

**And it is a scoring failure, not a sampling failure.** In the dry receptor
the correct pose is still generated, at rank 3, only 0.21 kcal/mol below the
top score, reproducibly across five seeds. Raising exhaustiveness from 8 to 32
does not help; neither does changing the box size or the scoring function.
Students watch the diagnosis being made and learn why the distinction decides
what to do next.

**Pose prediction then succeeds completely, and ranking fails completely.**
16/16 top poses within 2 Å, median 0.56 Å. Correlation with measured affinity:
Spearman ρ = +0.24, p = 0.37, confidence interval containing zero — the scores
span 0.94 kcal/mol while the measurements span 4.28. This is the honest result
for a congeneric series, and it is what motivates Tutorial 02.

**The crystal structure is not the protein.** PDB 4GIH carries seven
substitutions that exist to make it crystallise. Checked against UniProt
P29597 it matches wild-type TYK2 at 281 of 288 modelled positions. Tutorial 02
reverts all seven and verifies 288/288.

**A trajectory of N frames is not N measurements.** Every mean in the analysis
notebook carries an integrated autocorrelation time and an effective sample
size, cross-checked with block averaging. When the block curve has not
plateaued the notebook says so and declines to quote an error bar.

---

## Repository layout

```
QCA_Biomolecular_tutorials/
├── README.md                        this file
├── common/
│   └── qca_style.py                 shared figure style, colourblind-safe
├── environments/
│   └── docking_requirements.txt     pinned versions for Tutorial 01
├── instructor/                      expected outputs, answers, troubleshooting
├── Tutorial_01_Docking/
│   ├── 01_TYK2_Molecular_Docking.ipynb
│   ├── config/docking_config.yaml   every parameter, with its justification
│   ├── data/                        4GIH, the ligand series, the reference
│   ├── scripts/                     parsing, preparation, docking, analysis
│   ├── tests/                       37 tests; run them before teaching
│   ├── figures/                     generated, in PNG, SVG and PDF
│   └── reference_results/
│       └── benchmark_log.md         every measurement, with its conditions
└── Tutorial_02_Molecular_Dynamics/
    ├── 02_TYK2_MD_Setup.ipynb
    ├── 03_TYK2_MD_Analysis.ipynb
    ├── mdp/                         four stages, every parameter commented
    ├── scripts/                     parameterisation, building, running, analysis
    └── reference_results/
        └── gromacs_benchmark.md     every measurement, with its conditions
```

The two `reference_results/*.md` files are the evidence base. Every number the
notebooks assert appears there with the conditions that produced it. If you
read nothing else before teaching from this, read those.

---

## Getting started

**Tutorial 01**, in Colab — open
`Tutorial_01_Docking/01_TYK2_Molecular_Docking.ipynb` and run the cells in
order from a fresh runtime. The first cell installs everything.

**Tutorial 01**, locally:

```bash
pip install -r environments/docking_requirements.txt
cd Tutorial_01_Docking
python scripts/fetch_data.py
python -m pytest tests/ -v          # 37 tests
jupyter lab 01_TYK2_Molecular_Docking.ipynb
```

**Tutorial 02**, on the cluster — see
[`Tutorial_02_Molecular_Dynamics/README.md`](Tutorial_02_Molecular_Dynamics/README.md).
It needs GROMACS, AmberTools and acpype, and about an hour of CPU time for the
session plus overnight for the reference trajectory.

---

## The system

**Target** — [PDB 4GIH](https://www.rcsb.org/structure/4GIH), the TYK2 JH1
kinase domain at 2.00 Å with inhibitor `0X5` bound, from a medicinal-chemistry
campaign published in *European Journal of Medicinal Chemistry* in 2013.

**Ligands** — sixteen congeneric 2,6-dichlorobenzamide–aminopyridines with
binding free energies derived from $K_\mathrm{i}$, spanning −7.42 to
−11.70 kcal/mol. Congeneric series are the realistic case in drug discovery
and the hardest case for computation, because the differences you are asked to
predict are small.

**A useful coincidence** — ligand `ejm_46` of the series *is* the crystal
ligand `0X5`. Protocol validation and series ranking therefore concern the
same molecule.

**Why TYK2** — the four human Janus kinases have closely similar ATP pockets,
and inhibiting JAK2 causes anaemia. A useful TYK2 inhibitor must discriminate
between binding sites differing by a few residues: exactly the regime where
fast computational methods struggle, and a good place to find out how much to
trust them.

---

## What is deliberately not claimed

- **One target, one series.** Nothing here generalises without redoing the
  work.
- **The waters were chosen after the dry-receptor failure was observed.** The
  criterion is physical and was stated before being applied, but the order of
  events is a known route to self-deception, so the dry case stays in the
  notebook as a control.
- **Reference poses for fifteen of the sixteen ligands** come from a modelled
  benchmark set, not independent crystal structures. Only `ejm_46` is compared
  against a genuine experimental pose.
- **The MD trajectories are short.** The in-session run supports stability
  statements and nothing quantitative. The analysis notebook computes the
  effective sample size so that a too-short trajectory announces itself rather
  than hiding behind a small naive error bar.
- **No free energy calculations.** Ranking the series — the thing docking
  failed at — needs them, and they are named as the next step rather than
  gestured at.

---

## Verification status

Everything below was executed, not assumed.

| | Status |
|---|---|
| Tutorial 01 unit tests | 37 passed |
| `01_TYK2_Molecular_Docking.ipynb` | executed from a clean kernel: 37/37 code cells, no errors |
| `02_TYK2_MD_Setup.ipynb` | `nbformat` valid; its scripts executed on the cluster |
| `03_TYK2_MD_Analysis.ipynb` | `nbformat` valid; executed from a clean kernel (13/13 cells) against an earlier build. **Re-execution against the wild-type trajectory is pending** — see below |
| Docking pipeline | run end to end on Linux with both Vina backends, which agree to 0.03 Å |
| MD pipeline | system built, equilibrated and run; equilibration diagnostics in the benchmark log |
| Wild-type sequence | verified 288/288 against UniProt P29597, retrieved from the API |
| References | **partially verified.** The software URLs and release downloads were checked by retrieval; the journal DOIs in the Tutorial 02 and 03 reference lists have not yet been checked one by one |

### Outstanding before this is taught from

1. **Re-execute `03_TYK2_MD_Analysis.ipynb`** against the wild-type reference
   trajectory. The notebook gained two validation checks after its last
   successful run (it now refuses a trajectory split by the periodic boundary,
   and raises if the crystallographic residue numbering was lost), so the
   earlier "no errors" result does not carry over to the current version.
2. **Re-measure the equilibration and performance figures** in
   `Tutorial_02_Molecular_Dynamics/reference_results/gromacs_benchmark.md`.
   Those currently published were measured on a first build that still carried
   the crystallisation-construct substitutions, and are labelled as such.
3. **Verify the remaining journal DOIs** in the Tutorial 02 and 03 reference
   lists.
4. **Export HTML versions** of the three notebooks.

---

## Acknowledgements and sources

The dataset and the general shape of the exercise come from the course's
workshop material. Conceptual references: the
[pb3lab docking tutorial](https://colab.research.google.com/github/pb3lab/ibm3202/blob/master/tutorials/lab06_docking.ipynb)
and Justin Lemkul's
[GROMACS protein–ligand tutorial](http://www.mdtutorials.com/gmx/complex/).
Neither is reproduced; both are cited where the workflow follows them.

Sequence data from the UniProt Knowledgebase, entry P29597
(terms: https://www.uniprot.org/help/license). Structural data from the RCSB
PDB. Figure colours follow the Okabe–Ito colourblind-safe palette.

Full reference lists are in each notebook.
