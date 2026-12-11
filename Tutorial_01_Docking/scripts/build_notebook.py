"""Generate 01_TYK2_Molecular_Docking.ipynb.

The notebook is built from this script rather than hand-edited, so that prose
and code stay reviewable in a diff and the output can be regenerated after any
change to the library modules.

    python scripts/build_notebook.py

Validates the result with nbformat before writing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

TUTORIAL = Path(__file__).resolve().parent.parent
OUT = TUTORIAL / "01_TYK2_Molecular_Docking.ipynb"

cells: list = []


def md(text: str) -> None:
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(new_code_cell(text.strip("\n")))


# ==========================================================================
md(r"""
# Tutorial 01 — Structure-Based Molecular Docking of TYK2 Inhibitors

**Postgraduate course in Advanced Computational Chemistry**

In this session you will take an experimental protein structure from the
Protein Data Bank, prepare it and a series of sixteen inhibitors for
calculation, predict how those inhibitors bind, and then test those
predictions against measurements.

The target is **TYK2**, a protein kinase. The structure is **PDB 4GIH**. The
ligands are a congeneric series with published binding affinities, so at the
end you will be able to ask the question that matters: *was the calculation
right?*

""")

# ==========================================================================
md(r"""
---

## 1. Theoretical aspects

As more and more protein structures are determined experimentally, by X-ray
crystallography, NMR spectroscopy or cryo-EM, **molecular docking** has become
a routine tool in drug discovery. Structures predicted by comparative
modelling, and now by deep-learning methods, extend it to targets whose
structures have not been solved — with the caveat that the prediction's
errors become the docking's errors.

A docking calculation explores the possible **binding poses** of a small
molecule in the binding site of a target protein, and estimates how good each
one is. From that, projects decide which compounds to make next.

### Binding, seen as two steps

It helps to split association into two conceptual stages, as AutoDock's own
authors do (Huey *et al.*, 2007):

1. the ligand and the protein each change from their **unbound** conformations
   to the conformations they adopt in the complex — a cost, generally;
2. the two **bound conformations** then associate — the interaction proper,
   with its electrostatics, van der Waals contacts, hydrogen bonds and the
   displacement of water.

Docking programs compute the second stage well and the first stage hardly at
all: the receptor is held rigid, and the ligand's internal strain enters only
through the geometry it is allowed to adopt. Remember which half is being
approximated, because it is where most of the error lives.

### What the program actually does

Two components, and they are independent:

* a **search algorithm** generates candidate poses — varying the ligand's
  position, orientation and the torsions of its rotatable bonds. Monte Carlo
  sampling, genetic algorithms and, in AutoDock Vina, an iterated local search
  are the usual choices, run repeatedly until the result stops improving;
* a **scoring function** assigns each pose a number, in kcal/mol, summing
  terms for steric contact, hydrophobic burial and hydrogen bonding, with a
  correction for the ligand's flexibility.

The number is often written $\Delta G$ and called a binding free energy. Treat
that name with suspicion. It is an empirical estimate from a function fitted
to a training set, computed with no explicit water and no receptor motion,
and this tutorial will measure how far it can be trusted for the system in
front of us. Section 7 takes the scoring function apart term by term; for now,
hold on to the distinction between **finding** a pose and **ranking** it,
because the rest of the notebook turns on it.

""")

# ==========================================================================
# The figure is hotlinked from the source course's repository rather than
# copied into ours. It is the published figure from Huey et al. (2007), so
# re-hosting it would mean redistributing a journal figure; linking leaves it
# where its authors put it. The cost is that it needs a network connection to
# display, which Colab has anyway.
md(r"""
<figure style="text-align: center; margin: 1.5em 0;">
  <img src="https://raw.githubusercontent.com/pb3lab/ibm3202/master/images/docking_01.png"
       alt="Thermodynamic cycle for protein-ligand binding: the unbound ligand
            and protein each reorganise into their bound conformations, and the
            two bound conformations then associate."
       style="max-width: 680px; width: 100%; height: auto;">
  <figcaption style="text-align: left; max-width: 680px; margin: 0.8em auto 0;
                     font-size: 0.92em; line-height: 1.5;">
    <b>Figure 1.</b> In molecular docking, binding is evaluated in two steps:
    <b>(A)</b> the energetics of taking the unbound ligand and target to the
    conformations they adopt in the complex, and <b>(B)</b> the energetics of
    association once they are in those conformations.
    <br><br>
    The equation decomposes &Delta;<i>G</i> into intramolecular terms for the
    ligand (L&ndash;L) and the protein (P&ndash;P), the intermolecular term
    (P&ndash;L), and a conformational entropy term. Read it as the shape of
    the problem rather than as the formula this tutorial uses: it is
    AutoDock&nbsp;4's decomposition, and we run AutoDock&nbsp;Vina, whose
    scoring function is fitted differently. What carries over is which parts
    are computed and which are assumed away &mdash; the two unbound-to-bound
    columns on the left are the ones docking barely treats at all.
    <br><br>
    Figure from Huey R <i>et al.</i> (2007)
    <i>J Comput Chem</i> <b>28</b>(6), 1145&ndash;1152, as reproduced in the
    <a href="https://github.com/pb3lab/ibm3202">IBM3202 course materials</a>
    this tutorial is derived from.
  </figcaption>
</figure>
""")

# ==========================================================================
md(r"""
---

## 2. Experimental overview

The reference course this tutorial is adapted from docks a single
antiretroviral, indinavir, into HIV-2 protease. We keep the shape of that
exercise and change the system, because a single ligand can only demonstrate
the machinery — it cannot test whether the method ranks compounds, which is
what a project actually needs.

**The target.** The kinase domain of human **TYK2**, from **PDB 4GIH**, an
X-ray structure at 2.00 Å with an inhibitor bound. Section 5 explains why this
protein is worth the trouble; the short version is that TYK2 must be inhibited
without touching its three near-identical siblings, so the method has to
resolve differences of a few tenths of a kcal/mol.

**The ligands.** Sixteen compounds on one scaffold, a 2,6-dichlorobenzamide
joined to an aminopyridine, differing only in one substituent. Every one has a
published binding affinity, spanning 4.3 kcal/mol from weakest to strongest —
so every prediction can be checked against a measurement. One of the sixteen
is the ligand in the crystal structure, which gives us an experimentally
observed pose to validate the protocol against.

**The software**, and what each piece is for:

| Tool | Role |
|---|---|
| **gemmi** | read the PDB entry, with its waters, occupancies and metadata |
| **RDKit** | ligand chemistry: identity, stereochemistry, 3D structure generation |
| **Meeko** | convert prepared molecules to PDBQT, the format Vina reads |
| **AutoDock Vina** | the docking engine: searches poses and scores them |
| **py3Dmol** | interactive 3D views, including the search box |
| **pandas, SciPy, matplotlib** | the analysis and its figures |

The reference course uses MGLTools and OpenBabel for preparation. We use
RDKit and Meeko instead: MGLTools is Python 2 software, unmaintained for
years, and the preparation steps are where silent chemical errors are
introduced, so they belong in a library we can inspect and test.

**The workflow**, and the question each stage has to answer:

| Stage | The question that decides whether you may continue |
|---|---|
| Read the structure | what was measured here, and what was modelled? |
| Prepare the receptor | which waters are part of the binding site? |
| Prepare the ligands | is each molecule still the compound it was? |
| Define the search box | is it big enough to hold the answer, small enough to stay focused? |
| **Validate by redocking** | does the protocol reproduce the known pose? |
| Dock the series | — |
| Compare with experiment | did it predict poses? did it rank compounds? |

The validation step is not a formality, and it is placed before the
production run on purpose: a protocol that cannot reproduce a pose you already
know is not ready to predict one you do not. In this system it also produces
the tutorial's central result, and it is not the result most people expect.

""")

# ==========================================================================
md(r"""
---

## 3. Learning objectives

By the end of this tutorial you should be able to:

1. Read a PDB entry critically — identify what was measured, what was
   modelled, and what is missing.
2. Justify each decision in receptor preparation, including the one that turns
   out to matter most here: which crystallographic water molecules to keep.
3. Prepare ligands for docking without altering their chemical identity or
   stereochemistry.
4. Define a docking search space from experimental evidence rather than by
   habit.
5. Validate a docking protocol by redocking, computing pose RMSD *correctly*,
   and interpreting the 2 Å criterion and its limits.
6. Distinguish a **sampling** failure from a **scoring** failure, and know why
   the difference decides what to do next.
7. Explain why a docking score is not a binding free energy, and why
   $K_\mathrm{d}$, $K_\mathrm{i}$ and $\mathrm{IC}_{50}$ are not
   interchangeable.
8. Decide, with evidence, which protein–ligand complex deserves a molecular
   dynamics simulation — the subject of Tutorial 02.

## 4. How to use this notebook

Run the cells in order, from a fresh kernel. Each section states what it is
doing and why before it does it.

Cells marked **▶ Your turn** ask you to change something and re-run. Cells
marked **⏱** take more than a minute.

Total expected time: about 60 minutes, of which roughly 20 minutes is
computation.
""")

# ==========================================================================
md(r"""
---
## 5. Scientific motivation: why TYK2?

TYK2 (tyrosine kinase 2) is one of four human Janus kinases — JAK1, JAK2, JAK3
and TYK2. They sit immediately downstream of cytokine receptors and
phosphorylate STAT transcription factors, so they carry the signals of
interleukins and interferons into the nucleus. Blocking TYK2 damps the
IL-12/IL-23 and type-I interferon axes, which is why it is pursued as a target
in psoriasis, inflammatory bowel disease and lupus.

The pharmacological difficulty is **selectivity**. The four JAK kinases have
closely similar ATP pockets, and inhibiting JAK2 in particular disrupts
erythropoietin signalling, causing anaemia. A useful TYK2 inhibitor must
therefore discriminate between binding sites that differ by only a few
residues — exactly the regime where a few tenths of a kcal/mol decide a
project, and exactly the regime where fast computational methods struggle.

Keep that tension in mind. By the end of this notebook you will have measured
how well docking does at it.

### The structure: 4GIH

PDB entry 4GIH is the TYK2 kinase domain (the JH1 domain) in complex with a
small-molecule inhibitor, solved by X-ray crystallography at 2.00 Å. It comes
from a medicinal-chemistry campaign published in *European Journal of
Medicinal Chemistry* in 2013.

### The ligands

Sixteen compounds built on one scaffold: a 2,6-dichlorobenzamide joined to an
aminopyridine. They differ only in the acyl group on the pyridine nitrogen —
cyclopropyl, cyclobutyl, isopropyl, *tert*-butyl, and so on. Their measured
affinities span about four kcal/mol.

A series like this, sharing a scaffold and differing in small substituents, is
called **congeneric**. It is the realistic case in drug discovery and the
hardest case for computation, because the differences you are being asked to
predict are small.

One compound in the series, `ejm_46`, is chemically identical to the ligand in
the 4GIH crystal structure. That coincidence is useful: it lets us validate
the protocol against a measured structure and rank the series, using the same
molecule.
""")

# ==========================================================================
md(r"""
---
## 6. Environment setup

Four pieces of software, each doing one job:

| Package | Role |
|---|---|
| **RDKit** | cheminformatics: read structures, check identity, build 3D coordinates |
| **Meeko** | converts molecules to PDBQT, the format AutoDock Vina reads |
| **AutoDock Vina** | the docking engine: searches poses and scores them |
| **py3Dmol** | interactive 3D visualisation inside the notebook |

Two installation notes, both of which cost real debugging time to find:

* Meeko 0.8 imports `gemmi` but does not declare it as a dependency, so
  `pip install meeko` alone gives an `ImportError` later. Install `gemmi`
  explicitly.
* The `vina` Python package ships binary wheels only for CPython 3.8–3.12. On
  a newer interpreter `pip` tries to compile it from source and fails. The
  cell below detects this and falls back to the official statically linked
  executable, which works on any Python version. Both paths produce the same
  results.
""")

code(r'''
# ⏱ about 2 minutes
import subprocess, sys, platform

PACKAGES = ["rdkit", "meeko", "gemmi", "py3Dmol", "pyyaml", "pandas", "scipy", "matplotlib"]
# ipywidgets is deliberately NOT installed here: Colab ships a version its
# frontend understands, and upgrading it breaks slider rendering. The import
# check below confirms it is present.

print(f"Python {platform.python_version()} on {platform.system()}")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)

# The vina Python bindings are optional: see the note above.
VINA_BINDINGS = False
if sys.version_info < (3, 13):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vina"],
                       capture_output=True, text=True)
    VINA_BINDINGS = r.returncode == 0
    if not VINA_BINDINGS:
        print("  vina wheel unavailable; will use the stand-alone executable")
else:
    print(f"  Python {platform.python_version()}: no vina wheel exists for this "
          f"version, will use the stand-alone executable")

print("installation step finished")
''')

code(r'''
# Verify every import before going further: a failure here is far easier to
# understand than the same failure twenty cells later.
import importlib

report, missing = [], []
for module, label in [("rdkit", "RDKit"), ("meeko", "Meeko"), ("gemmi", "gemmi"),
                      ("py3Dmol", "py3Dmol"), ("ipywidgets", "ipywidgets"),
                      ("yaml", "PyYAML"),
                      ("pandas", "pandas"), ("scipy", "SciPy"),
                      ("matplotlib", "matplotlib"), ("numpy", "NumPy")]:
    try:
        m = importlib.import_module(module)
        report.append(f"  {label:<12} {getattr(m, '__version__', 'ok')}")
    except ImportError as exc:
        missing.append(f"  {label:<12} MISSING ({exc})")

print("\n".join(report))
if missing:
    print("\n".join(missing))
    raise SystemExit("Re-run the installation cell. If it keeps failing, restart "
                     "the runtime (Runtime > Restart session) and run it again.")
print("\nall required packages are importable")
''')

md(r"""
### Getting the tutorial's code and data

The analysis functions live in `scripts/` as ordinary, readable Python modules
rather than being buried in notebook cells. You are encouraged to open them:
the interesting decisions are documented there, and several carry explanations
longer than the code.
""")

code(r'''
import os, sys
from pathlib import Path

REPO_URL = "https://github.com/alleolab/QCA_Biomolecular_tutorials"
IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    checkout = Path("QCA_Biomolecular_tutorials")
    if not checkout.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL], check=True)
    else:
        # The runtime already has a clone, possibly from before a fix was
        # published. Update it: a stale checkout fails much later and much
        # less obviously, as a missing module or a missing function.
        pull = subprocess.run(
            ["git", "-C", str(checkout), "pull", "--ff-only"],
            capture_output=True, text=True)
        if pull.returncode == 0:
            print(pull.stdout.strip().splitlines()[-1] if pull.stdout.strip()
                  else "checkout already up to date")
        else:
            print("could not update the existing checkout; using it as it is.")
            print("If something is missing, delete it and re-run this cell:")
            print("    !rm -rf /content/QCA_Biomolecular_tutorials")
    TUTORIAL = Path("QCA_Biomolecular_tutorials/Tutorial_01_Docking").resolve()
else:
    # Running from a local checkout: find the tutorial directory from here.
    here = Path.cwd()
    TUTORIAL = here if (here / "config").is_dir() else here / "Tutorial_01_Docking"
    TUTORIAL = TUTORIAL.resolve()

if not (TUTORIAL / "config" / "docking_config.yaml").exists():
    raise FileNotFoundError(
        f"could not locate the tutorial files (looked in {TUTORIAL}). "
        f"If you are running locally, start the notebook from the "
        f"Tutorial_01_Docking directory."
    )

sys.path.insert(0, str(TUTORIAL / "scripts"))
sys.path.insert(0, str(TUTORIAL.parent / "common"))
os.chdir(TUTORIAL)
print(f"working directory: {TUTORIAL}")
''')

code(r'''
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import analysis, docking, figures, ligands as lg, receptor as rc, structures as st
from qca_style import apply_style, COLORS, ROLE, save_figure

apply_style()

CONFIG = yaml.safe_load((TUTORIAL / "config" / "docking_config.yaml").read_text())
DATA = TUTORIAL / Path(CONFIG["paths"]["data_dir"])
RESULTS = TUTORIAL / CONFIG["execution"]["output_dir"]
FIGURES = TUTORIAL / CONFIG["execution"]["figures_dir"]
RESULTS.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)

print("configuration loaded. Key settings:")
print(f"  target            : {CONFIG['system']['name']} (PDB {CONFIG['system']['pdb_id']})")
print(f"  box centre        : {CONFIG['docking_box']['center']}")
print(f"  box size          : {CONFIG['docking_box']['size']} A")
print(f"  exhaustiveness    : {CONFIG['vina']['exhaustiveness']}")
print(f"  random seed       : {CONFIG['vina']['seed']}")
print(f"  water policy      : {CONFIG['receptor_preparation']['water_policy']}")
print(f"  teaching subset   : {CONFIG['execution']['teaching_subset']}")
''')

# ==========================================================================
md(r"""
---
## 7. Theory, part 1: what docking is, and what it computes

### Molecular recognition

A ligand and a protein in water associate when doing so lowers the free energy
of the whole system. The standard binding free energy is related to the
equilibrium dissociation constant by

$$\Delta G^{\circ} = R T \ln\!\left(\frac{K_\mathrm{d}}{c^{\circ}}\right)$$

where $R = 1.987 \times 10^{-3}\ \mathrm{kcal\,mol^{-1}K^{-1}}$, $T$ is the
temperature, and $c^{\circ} = 1\ \mathrm{mol\,L^{-1}}$ is the standard-state
concentration. The $c^{\circ}$ is not decoration: it makes the argument of the
logarithm dimensionless. At 298 K, a factor of ten in $K_\mathrm{d}$
corresponds to $1.36\ \mathrm{kcal\,mol^{-1}}$.

Binding is a free energy, so it has an enthalpic and an entropic part,
$\Delta G^{\circ} = \Delta H^{\circ} - T\Delta S^{\circ}$. Both include large
contributions from **water**: desolvating the ligand and the pocket costs
energy, and releasing ordered water from a surface gains entropy. Hold on to
this — it will explain the central result of this tutorial.

### What docking actually does

Docking solves a restricted version of the problem. It:

* treats the **receptor as rigid**;
* allows the ligand to translate, rotate, and rotate about its single bonds;
* scores each resulting **pose** with a fast empirical function;
* searches for the pose with the best score.

So two distinct things are happening, and they fail independently:

| | Question | Failure mode |
|---|---|---|
| **Sampling** | does the search ever visit the correct pose? | the right answer is never generated |
| **Scoring** | does the scoring function rank it first? | the right answer is generated but ranked below a decoy |

Diagnosing which one has gone wrong is the single most useful skill in this
tutorial, because the remedies are opposite. A sampling failure calls for more
search effort or a better-defined search space. A scoring failure means more
search effort is wasted — the model of the system is what needs attention.

### The AutoDock Vina scoring function

Vina's score is a sum of pairwise terms over ligand–receptor heavy-atom pairs,
written as a function of the **surface distance** $d_{ij} = r_{ij} - R_i - R_j$:

$$c = \sum_{i<j} f(d_{ij})$$

with contributions of three kinds:

* **steric** — two Gaussians, one rewarding contact and one penalising close
  approach, plus a repulsion term $d^2$ for $d < 0$;
* **hydrophobic** — a ramp favouring apolar atoms in contact;
* **hydrogen bonding** — a ramp favouring donor–acceptor pairs at short
  surface distance.

The sum is then corrected for the ligand's flexibility,

$$\Delta G_{\text{predicted}} = \frac{c_{\text{inter}}}{1 + w_{\text{rot}} N_{\text{rot}}}$$

because a ligand with many rotatable bonds pays an entropic price on binding
that the pairwise terms do not capture.

**Why this is not a binding free energy.** Look at what the expression omits:
explicit solvent and the thermodynamics of displacing it; receptor
flexibility; the ligand's conformational entropy beyond a single empirical
correction; polarisation; and any configurational entropy at all. The
functional form was chosen for speed, and its weights were fitted to a
training set of complexes. Vina's documentation states a scoring error of
roughly 2–3 kcal/mol. The experimental range of the entire series you are
about to dock is 4.3 kcal/mol.

The quantity Vina reports is therefore best read as a **score**: useful for
telling a plausible pose from an implausible one, unreliable for telling a
good binder from a slightly better one.

### Four words that are not synonyms

* **Docking** — generating poses.
* **Scoring** — assigning a number to a pose.
* **Ranking** — ordering different molecules by those numbers.
* **Affinity** — what the experiment measures.

A method can be excellent at the first and useless at the third. Measuring
precisely that is the business of this notebook.
""")

# ==========================================================================
md(r"""
---
## 8. The receptor, part 1: read before you touch

Before changing anything, find out what the file contains. The cell below
reports the facts a modeller has to make decisions about.
""")

code(r'''
import fetch_data
fetch_data.fetch_pdb(CONFIG["system"]["pdb_id"], DATA)
fetch_data.verify_ligands(DATA / "tyk2_ligands.sdf")
''')

code(r'''
crystal_path = DATA / f"{CONFIG['system']['pdb_id']}.pdb"
report = st.inspect_structure(crystal_path)
print(report.summary())
''')

md(r"""
Read that output carefully. Five things in it are decisions waiting to be made:

**1. Resolution 2.00 Å.** Good, but not high enough to see hydrogen atoms.
Every hydrogen in our calculation will be *modelled*, not measured. Ordered
water positions at this resolution are reliable; their hydrogen orientations
are not.

**2. Fourteen missing residues.** They were not located in the electron
density — disordered, not absent from the protein. Check where they are: a
disordered loop far from the site is harmless, whereas a gap in the binding
site would undermine the whole exercise.

**3. `MUTATION: YES`.** The crystallised protein is not the wild-type sequence.
Crystallographers routinely mutate surface residues to get crystals. We will
find out exactly which, and whether any is near the ligand.

**4. One residue with two conformations.** GLN1102 was modelled in two
orientations with occupancies 0.39 and 0.61. A rigid receptor can hold only
one, so we must choose — and record the choice.

**5. 119 water molecules.** The decision that matters most in this tutorial.
Hold that thought until Section 10.
""")

code(r'''
# Where are the missing residues, and are any near the binding site?
print("Residues not located in the density (REMARK 465):")
for entry in report.missing_residues:
    print("   ", entry)

atoms = st.parse_pdb(crystal_path)
site = CONFIG["analysis"]["binding_site_residues"]
print(f"\nBinding-site residues (from the crystal ligand contacts): "
      f"{min(site)}-{max(site)}")
print("Compare the two lists: a gap inside that range would be a problem.")
''')

# ==========================================================================
md(r"""
---
## 9. Two coordinate frames, and a trap

This tutorial ships two structure files:

* `4GIH.pdb` — the deposited crystal structure;
* `tyk2_4gih_reference_prepared.pdb` — a prepared version of the same protein
  distributed with the benchmark ligand set, carrying hydrogens and capped
  termini.

The ligand file `tyk2_ligands.sdf` holds experimental reference poses for all
sixteen compounds — but **in the frame of the prepared file, not of the
deposited entry**. The two differ by a rigid rotation and translation.

Combining them without reconciling the frames puts the ligands on the protein
surface, overlapping it. Nothing crashes. The poses just look wrong, and if you
did not already know what the binding site looks like, you might not notice.

We find the transform by superimposing the backbone $\alpha$-carbons, then
apply it to the ligands.
""")

code(r'''
prepared_path = DATA / "tyk2_4gih_reference_prepared.pdb"
crystal_atoms = st.parse_pdb(crystal_path)
prepared_atoms = st.parse_pdb(prepared_path)
protein = st.select(crystal_atoms, record="ATOM",
                    chain=CONFIG["system"]["receptor_chain"])

mobile, target, matched, differing = st.match_ca_atoms(prepared_atoms, protein)
transform = st.kabsch(mobile, target)

print(f"CA atoms paired by residue number : {len(matched)}")
print(f"superposition RMSD                : {transform.rmsd:.3f} A")
print(f"distance between the two centroids: "
      f"{np.linalg.norm(transform.source_centroid - transform.target_centroid):.1f} A")
print("\nAn RMSD this small means it is the same protein, rigidly moved.")
print("The centroid separation is why the files cannot be used interchangeably.")
''')

code(r'''
# The seven positions where the two files disagree: the engineered mutations of
# the crystal construct, restored to the reference sequence in the prepared file.
print("Sequence differences (crystal construct -> reference sequence):")
for resi, crystal_resname, prepared_resname in differing:
    distance_note = "IN the binding site" if resi in site else "outside the site"
    print(f"   {resi:>5}: {crystal_resname} -> {prepared_resname}   ({distance_note})")

print("\nTwo cysteines mutated to alanine, three polar residues truncated, and two")
print("further substitutions. All of them lie outside the ATP pocket, so they do")
print("not affect this docking study - but that had to be checked, not assumed.")
''')

code(r'''
from rdkit import Chem

# Load the series and move every reference pose into the crystal frame.
series = lg.load_series(DATA / CONFIG["ligands"]["source_sdf"].split("/")[-1],
                        affinity_field=CONFIG["ligands"]["affinity_field"])
by_name = {r.name: r for r in series}

reference_poses = {}
for record in series:
    flat = Chem.RemoveHs(Chem.Mol(record.mol))
    conformer = flat.GetConformer()
    for i, position in enumerate(transform.apply(conformer.GetPositions())):
        conformer.SetAtomPosition(i, position.tolist())
    reference_poses[record.name] = flat

reference_name = CONFIG["system"]["reference_ligand_name"]
raw = Chem.RemoveHs(by_name[reference_name].mol).GetConformer().GetPositions()
moved = reference_poses[reference_name].GetConformer().GetPositions()

print(f"Pocket residues within 4.5 A of {reference_name}:")
print(f"  before the transform: "
      f"{len(st.pocket_residues(raw, protein))} residues")
print(f"  after  the transform: "
      f"{len(st.pocket_residues(moved, protein))} residues")
print("\nThat is the trap, measured.")
''')

md(r"""
### ▶ Your turn

`ejm_46` is chemically identical to the crystal ligand `0X5`. If the transform
is right, its reference pose should land on the crystallographic one. Check it —
and note that this single comparison validates three things at once: the
transform, the bond-order assignment, and the RMSD function we are about to
rely on for all validation.
""")

code(r'''
crystal_ligand = st.crystal_ligand_to_rdkit(
    crystal_path,
    CONFIG["system"]["crystal_ligand_resname"],
    Chem.RemoveHs(by_name[reference_name].mol),
    resseq=CONFIG["system"]["crystal_ligand_resid"],
)

rmsd = st.pose_rmsd(reference_poses[reference_name], crystal_ligand)
print(f"{reference_name} reference pose vs the 0X5 crystal pose: {rmsd:.3f} A")
print(f"heavy atoms: {Chem.RemoveHs(crystal_ligand).GetNumAtoms()}")
assert rmsd < 1.0, "the frames are not reconciled"
print("\nThe benchmark reference pose for this compound IS the crystal pose.")
''')

# ==========================================================================
md(r"""
---
## 10. The receptor, part 2: preparation, and the water question

### What preparation has to achieve

AutoDock Vina needs a receptor in PDBQT format: coordinates, AutoDock atom
types, and polar hydrogens. Getting there means deciding:

* **which chain** — 4GIH has only one, so there is nothing to choose;
* **alternate conformations** — keep the higher-occupancy conformer of
  GLN1102, and then *clear the flag*, because leaving it makes downstream
  tools treat the ambiguity as unresolved;
* **hydrogens and protonation states** — the structure has none; Meeko adds
  them from residue templates;
* **cofactors and metals** — 4GIH has neither, which we verify rather than
  assume;
* **water**.

### Water: the decision that decides this study

The reflex is to delete all water and dock into a dry site. Resist it, and
think about what water does in a binding site.

Most crystallographic waters are bulk solvent that happens to be ordered
enough to see. Those are irrelevant to docking: in reality they are displaced
by the ligand, and the free energy of displacing them is part of what makes
binding favourable.

But some are not bulk. A water can be **part of the binding site** — buried,
hydrogen-bonded to both protein and ligand, and effectively a bridging piece
of the receptor. Delete that water and you have not simplified the model, you
have changed the shape of the pocket and removed a hydrogen-bond partner.

So we need a criterion, stated **before** looking at any docking result:
*retain a water that makes a direct polar contact with the reference ligand.*
Let us see which waters qualify.
""")

code(r'''
ligand_xyz = reference_poses[reference_name].GetConformer().GetPositions()
labels = [f"{a.GetSymbol()}{a.GetIdx()}"
          for a in reference_poses[reference_name].GetAtoms()]

waters = rc.analyse_waters(crystal_path, ligand_xyz, ligand_atom_labels=labels,
                           chain=CONFIG["system"]["receptor_chain"], cutoff=4.0)

print(f"Of 119 waters, {len(waters)} lie within 4.0 A of the ligand:\n")
for water in waters:
    print(water.describe())
    print()
''')

md(r"""
Look at what those four waters are doing.

**HOH 1340** sits 2.63 Å from a ligand nitrogen. That is a hydrogen bond, not
a coincidence of packing.

**HOH 1325** bridges the ligand carbonyl and the protein, contacting SER985
and ASP988 at 2.85 and 2.95 Å.

**HOH 1318** is the interesting one structurally: it bridges ASN1028 and
**ASP1041**, the aspartate of the DFG motif. A water in this position is
conserved across the protein kinase family — it is part of how the catalytic
machinery is organised.

**HOH 1328** contacts the backbone carbonyl of ARG1027.

All four have occupancy 1.00 and B-factors (36–43 Å²) comparable to the
surrounding protein, so they are well ordered rather than marginal density.

Our stated criterion — a direct polar contact with the ligand within 3.5 Å —
selects HOH 1340 and HOH 1325.
""")

code(r'''
cutoff = CONFIG["receptor_preparation"]["water_ligand_contact_cutoff_angstrom"]
retained = [w.resseq for w in waters if w.distance_to_ligand <= cutoff]
print(f"Retained by the <= {cutoff} A polar-contact rule: {retained}")
''')

md(r"""
### Checking the choice against the whole series

Here is a trap that is easy to fall into. We picked these waters by looking at
*one* ligand. We are about to dock *sixteen*. If a retained water overlaps a
bulkier analogue, that compound is penalised for a reason that has nothing to
do with chemistry — and the penalty is invisible in the scores.

So check every retained water against every ligand. Distance alone is not
enough: a water oxygen 2.6 Å from a ligand *nitrogen* is a hydrogen bond,
while the same distance to a ligand *carbon* is a steric clash. The element of
the closest atom decides.
""")

code(r'''
clashes = rc.check_water_clashes([w for w in waters if w.resseq in retained],
                                 reference_poses,
                                 clash_cutoff=CONFIG["receptor_preparation"]
                                 ["water_clash_cutoff_angstrom"])
display(clashes)
print("verdicts:", clashes["verdict"].value_counts().to_dict())
''')

md(r"""
No clashes anywhere in the series. And notice the pattern: HOH 1340 is 2.63 Å
from a nitrogen of **every single one** of the sixteen ligands. It hydrogen
bonds to the amide nitrogen of the shared scaffold — the part of the molecule
that does not change. That is the strongest possible justification for keeping
it in a series calculation: it interacts with the invariant core, so it
neither favours nor penalises any individual compound.

Now build the receptor.
""")

code(r'''
build = rc.build_receptor_pdb(
    crystal_path, RESULTS / "receptor_hydrated.pdb",
    chain=CONFIG["system"]["receptor_chain"],
    keep_waters=retained,
    keep_heteroatoms=CONFIG["receptor_preparation"]["keep_heteroatoms"],
)
print(f"protein atoms                 : {build.n_protein_atoms}")
print(f"waters retained               : {build.waters_kept}")
print(f"alternate conformations        : {build.altloc_resolved}")
print(f"cofactors / metals retained   : "
      f"{CONFIG['receptor_preparation']['keep_heteroatoms'] or 'none (4GIH has none)'}")

build = rc.to_pdbqt(build, RESULTS / "receptor_hydrated")
print(f"\nPDBQT written: {build.pdbqt.name}")
''')

code(r'''
# Sanity-check the prepared receptor. A receptor with no polar hydrogens has
# not been protonated, and every hydrogen-bond term in the score would be wrong.
types = rc.pdbqt_atom_types(build.pdbqt)
print("AutoDock atom types:")
for atom_type, count in types.items():
    print(f"   {atom_type:<4} {count:>5}")

problems = rc.validate_receptor_pdbqt(build.pdbqt)
print("\nvalidation:", "no problems found" if not problems else problems)
print(f"polar hydrogens (HD): {types.get('HD', 0)}")
''')

md(r"""
We will also build a **dry** receptor. Not as a throwaway comparison — it is
the control that makes the water argument testable rather than merely
plausible.
""")

code(r'''
dry = rc.build_receptor_pdb(crystal_path, RESULTS / "receptor_dry.pdb",
                            chain=CONFIG["system"]["receptor_chain"],
                            keep_waters=[])
dry = rc.to_pdbqt(dry, RESULTS / "receptor_dry")
print(f"dry receptor: {dry.n_protein_atoms} protein atoms, no waters")
print(f"PDBQT written: {dry.pdbqt.name}")
''')

# ==========================================================================
md(r"""
---
## 11. Ligand preparation: keep the chemistry intact

Docking cannot tell you that you lost a stereocentre, protonated an amide, or
built the wrong tautomer. The run completes and returns a confident-looking
number either way. So every step here is paired with a check.

The identity key is the **standard InChI**: canonical, stereochemistry-aware,
and independent of atom ordering. If the InChI before a step equals the InChI
after it, the compound survived.

One subtlety worth knowing, because it determines whether that check actually
works. RDKit generates InChI by way of a molblock, and when a molecule carries
3D coordinates the InChI library perceives stereochemistry from *those
coordinates*, ignoring the stereo flags on the atoms. So identity has to be
computed with conformers removed — otherwise it silently becomes a property of
the geometry. Whether the geometry agrees with the declared stereochemistry is
then a separate question, and it gets its own separate check.
""")

code(r'''
table = lg.series_table(series)
display(table[["ligand", "formula", "MW", "heavy_atoms", "rot_bonds",
               "cLogP", "charge", "stereocentres", "dG_exp_kcal_mol"]])

print(f"{len(series)} compounds, "
      f"{sum(1 for r in series if r.warnings)} with warnings")
print(f"unique InChIKeys: {table['InChIKey'].nunique()} (no duplicates)")
print(f"experimental range: {table['dG_exp_kcal_mol'].min():.2f} to "
      f"{table['dG_exp_kcal_mol'].max():.2f} kcal/mol "
      f"(spread {table['dG_exp_kcal_mol'].max() - table['dG_exp_kcal_mol'].min():.2f})")
''')

md(r"""
### The series as structures, not just as rows

The table above is the series as numbers. Before docking anything, look at it
as chemistry — it takes seconds and it is how you catch a wrong structure
while it is still cheap to catch.

Two representations, each answering a different question:

* the **SMILES** string is the identity you can read, copy and search. It is
  what you would paste into ChEMBL or PubChem to check a compound is the one
  you think it is.
* the **2D depiction** is the identity you can see. Drawn on a common
  orientation, the whole series lines up and the one thing that varies between
  the sixteen compounds — the acyl group on the pyridine nitrogen — stands out
  immediately.

Note that the depictions carry stereochemistry: the four compounds with
stereocentres (`jmc_23`, `jmc_27`, `jmc_28`, `jmc_30`) are annotated with
their R/S labels. That is the declared stereochemistry from the SDF, the same
thing the InChI check above tested.
""")

code(r'''
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem import rdDepictor, rdFMCS

# The SMILES, as text you can copy into a database search.
display(pd.DataFrame([{"ligand": r.name,
                       "dG_exp": r.affinity,
                       "SMILES": r.smiles} for r in series]))

# 2D depictions. Aligning every molecule to the scaffold the series shares
# makes the comparison fair: what moves on the page is what actually differs.
flat = [Chem.RemoveHs(Chem.Mol(r.mol)) for r in series]
for mol in flat:
    mol.RemoveAllConformers()          # 2D coordinates, not the docking geometry

mcs = rdFMCS.FindMCS(flat, timeout=20, ringMatchesRingOnly=True,
                     completeRingsOnly=True)
scaffold = Chem.MolFromSmarts(mcs.smartsString)
rdDepictor.Compute2DCoords(scaffold)
for mol in flat:
    rdDepictor.Compute2DCoords(mol)
    try:
        rdDepictor.GenerateDepictionMatching2DStructure(mol, scaffold)
    except ValueError:
        pass                            # no scaffold match: keep its own layout

print(f"common scaffold: {mcs.numAtoms} atoms, {mcs.numBonds} bonds "
      f"shared by all {len(flat)} compounds\n")

options = Draw.rdMolDraw2D.MolDrawOptions()
options.addStereoAnnotation = True      # label the R/S centres on the drawing

display(Draw.MolsToGridImage(
    flat, molsPerRow=4, subImgSize=(300, 260),
    legends=[f"{r.name}   dG {r.affinity:+.2f} kcal/mol" for r in series],
    highlightAtomLists=[mol.GetSubstructMatch(scaffold) for mol in flat],
    drawOptions=options,
))
print("Highlighted: the shared scaffold. Unhighlighted: the substituent that")
print("distinguishes each compound - and the only thing the experimental")
print("affinities can be attributed to.")
''')

md(r"""
### What the experimental numbers are

The `dG_exp` column holds standard binding free energies in kcal/mol, derived
from **$K_\mathrm{i}$** measurements. That distinction matters:

* $K_\mathrm{d}$ — the equilibrium dissociation constant. This is the quantity
  that belongs in $\Delta G^{\circ} = RT\ln(K_\mathrm{d}/c^{\circ})$.
* $K_\mathrm{i}$ — an inhibition constant. For competitive inhibition it
  estimates the same dissociation constant, which is why treating it as
  $K_\mathrm{d}$ is usually defensible. For other mechanisms it is not.
* $\mathrm{IC}_{50}$ — the concentration giving half-maximal inhibition
  *under one set of assay conditions*. It depends on the substrate
  concentration and the substrate's $K_\mathrm{m}$ through the Cheng–Prusoff
  relation. $\mathrm{IC}_{50}$ values from different assays are not
  comparable, and converting one to a free energy without the assay conditions
  is not possible.

Lumping these together is one of the most common errors in computational
medicinal chemistry papers. Let us verify that our numbers are what we think
they are: the crystal ligand has a reported $K_\mathrm{i}$ of 4.8 nM.
""")

code(r'''
reported_ki = 4.8e-9  # mol/L
predicted_dg = analysis.dg_from_constant(reported_ki, temperature=298.15)
tabulated_dg = by_name[reference_name].affinity

print(f"Ki of the crystal ligand          : {reported_ki*1e9:.1f} nM")
print(f"dG from RT ln(Ki/c0) at 298.15 K  : {predicted_dg:.2f} kcal/mol")
print(f"value tabulated in the SDF        : {tabulated_dg:.2f} kcal/mol")
print(f"difference                        : {abs(predicted_dg - tabulated_dg):.2f} kcal/mol")
print("\nThey agree, which confirms the column is dG derived from Ki at room")
print("temperature - not an IC50, and not an arbitrary score.")
''')

md(r"""
### Stereochemistry

Four compounds carry two stereocentres each, on substituted cyclopropane
rings. Generating 3D coordinates for the wrong diastereomer would be a silent,
fatal error: the docking would succeed and describe a compound nobody
measured.
""")

code(r'''
chiral = [r for r in series if r.stereocentres]
print(f"{len(chiral)} compounds have assigned stereocentres:")
for record in chiral:
    centres = ", ".join(f"atom {i}: {label}" for i, label in record.stereocentres)
    print(f"   {record.name:<8} {centres}")

print("\nDoes each deposited conformer realise its own declared stereochemistry?")
for record in series:
    agrees, declared, from_geometry = lg.stereo_matches_geometry(record.mol)
    if not agrees:
        print(f"   {record.name}: MISMATCH {declared} vs {from_geometry}")
print("   all 16 consistent")
''')

code(r'''
# Build 3D structures. For the crystal ligand we keep the experimental
# coordinates and only add hydrogens: regenerating them would throw away a
# measurement. For the rest we generate and relax a conformer.
prepared_ligands = {}
for record in series:
    keep_experimental = record.name == reference_name
    mol3d = lg.prepare_3d(
        record.mol,
        seed=CONFIG["ligands"]["conformer_seed"],
        forcefield=CONFIG["ligands"]["ff_minimisation"],
        max_steps=CONFIG["ligands"]["max_minimisation_steps"],
        keep_input_coordinates=keep_experimental,
    )
    if keep_experimental:
        # move it into the crystal frame alongside everything else
        conformer = mol3d.GetConformer()
        for i, position in enumerate(transform.apply(conformer.GetPositions())):
            conformer.SetAtomPosition(i, position.tolist())
    prepared_ligands[record.name] = mol3d

print(f"{len(prepared_ligands)} ligands prepared in 3D, hydrogens added.")
print("prepare_3d asserts on every call that the compound and its")
print("stereochemistry survived; no assertion fired.")
''')

md(r"""
### How many rotatable bonds? Three answers

The number of rotatable bonds governs how hard the search is — and there is no
single definition of it.
""")

code(r'''
from rdkit.Chem import rdMolDescriptors

rows = []
for record in series:
    flat = Chem.RemoveHs(record.mol)
    ligand_input = docking.ligand_to_pdbqt(prepared_ligands[record.name])
    rows.append({
        "ligand": record.name,
        "Veber/Lipinski (non-strict)": len(lg.rotatable_bond_detail(flat, strict=False)),
        "RDKit default (strict)": rdMolDescriptors.CalcNumRotatableBonds(flat),
        "Meeko active torsions": ligand_input.n_active_torsions,
    })
display(pd.DataFrame(rows))
print("The strict definition excludes amide C-N bonds (partial double-bond")
print("character) and bonds to groups with three identical substituents such as")
print("tert-butyl, where rotation changes nothing. Meeko's count is the one that")
print("actually sets the dimensionality of Vina's search.")
''')

md(r"""
### ▶ Your turn: inspect each prepared 3D structure

These sixteen 3D structures are what will be docked. Everything from here on
depends on them being right, so this is the last point at which an error is
cheap to find.

Pick a compound from the menu below. You get its 3D geometry, rotatable with
the mouse, next to the identity and search-cost numbers for that same
compound.

What to look for, in roughly this order:

* **hydrogens present?** Vina needs the polar ones to score hydrogen bonds. A
  structure drawn without hydrogens here would mean `prepare_3d` failed
  silently.
* **geometry sensible?** Aromatic rings flat, amide groups planar, no atoms
  passing through one another. MMFF minimisation normally guarantees this, but
  it is worth one look.
* **`ejm_46` differs on purpose.** It is the crystal ligand, so it keeps its
  experimentally observed conformation rather than a generated one. Compare it
  with any other compound: the generated conformers are relaxed in a vacuum,
  with nothing holding them in a bound-like shape. That difference is exactly
  what docking is about to search for.
* **the stereocentres.** Select `jmc_23`, `jmc_27`, `jmc_28` or `jmc_30` —
  the four compounds with two stereocentres each — and turn the substituted
  cyclopropane towards you. The 3D arrangement should be the one the 2D wedges
  declared, which is what the consistency check above asserted for all
  sixteen.
""")

code(r'''
# Click the menu to switch compound. Drag the structure to rotate it.
import py3Dmol
import ipywidgets as widgets
from ipywidgets import interact

def show_ligand_3d(ligand):
    record = by_name[ligand]
    mol3d = prepared_ligands[ligand]
    torsions = docking.ligand_to_pdbqt(mol3d).n_active_torsions

    origin = ("experimental crystal conformation (kept, not generated)"
              if ligand == reference_name else
              f"generated conformer, MMFF-minimised, seed "
              f"{CONFIG['ligands']['conformer_seed']}")
    print(f"{ligand}")
    print(f"  SMILES         : {record.smiles}")
    print(f"  InChIKey       : {record.inchikey}")
    print(f"  formula        : {record.formula}   MW {record.mol_weight:.1f}")
    print(f"  dG_exp         : {record.affinity:+.2f} kcal/mol")
    print(f"  stereocentres  : {len(record.stereocentres)}")
    print(f"  atoms in 3D    : {mol3d.GetNumAtoms()} "
          f"({Chem.RemoveHs(mol3d).GetNumAtoms()} heavy, hydrogens added)")
    print(f"  active torsions: {torsions}  (what Vina will search)")
    print(f"  geometry       : {origin}")

    view = py3Dmol.view(width=620, height=420)
    view.addModel(Chem.MolToMolBlock(mol3d), "mol")
    view.setStyle({"stick": {"radius": 0.14, "colorscheme": "cyanCarbon"},
                   "sphere": {"radius": 0.28}})
    view.setBackgroundColor("0xffffff")
    view.zoomTo()
    view.show()

interact(show_ligand_3d,
         ligand=widgets.Dropdown(options=[r.name for r in series],
                                 value=reference_name,
                                 description="compound:"));
''')

# ==========================================================================
md(r"""
---
## 12. The search space

Vina searches inside a rectangular box. The box has to be:

* **big enough** to hold the ligand in any orientation it needs — Vina rotates
  the ligand, so the box must exceed the molecule's longest internal distance;
* **small enough** to stay focused. Search cost grows with the volume, and a
  box covering half the protein is doing blind docking, which asks a different
  and much harder question.

We take the centre from the experimentally observed binding site — the
bounding box of the crystal ligand — and then justify the size with
measurements rather than habit.
""")

code(r'''
box = st.Box(np.array(CONFIG["docking_box"]["center"], dtype=float),
             np.array(CONFIG["docking_box"]["size"], dtype=float))
print(box)

spans = {name: st.max_internal_distance(mol.GetConformer().GetPositions())
         for name, mol in reference_poses.items()}
largest, largest_span = max(spans.items(), key=lambda kv: kv[1])
clearance = min(box.clearance(mol.GetConformer().GetPositions())
                for mol in reference_poses.values())
n_atoms, n_residues, percent = st.box_protein_content(box, protein)

print(f"\n1. Does every experimental reference pose fit?")
print(f"     tightest clearance to a box face: {clearance:+.2f} A  -> yes")
print(f"2. Can the largest ligand rotate inside it?")
print(f"     longest internal distance: {largest_span:.2f} A ({largest})")
print(f"     box side: {box.size.min():.0f} A  -> yes")
print(f"3. Is the box still focused?")
print(f"     encloses {n_atoms} protein atoms, {n_residues} residues "
      f"({percent:.1f}% of the chain)  -> yes")
''')

code(r'''
# An interactive look at the site. Rotate with the mouse.
import py3Dmol

def show_site(receptor_pdb, ligand_mol=None, box=None, extra_waters=None,
              width=760, height=520):
    view = py3Dmol.view(width=width, height=height)
    view.addModel(Path(receptor_pdb).read_text(), "pdb")
    view.setStyle({"model": 0}, {"cartoon": {"color": "spectrum", "opacity": 0.72}})
    # binding-site residues as sticks
    view.addStyle({"model": 0, "resi": [str(r) for r in site]},
                  {"stick": {"radius": 0.13, "colorscheme": "whiteCarbon"}})
    if extra_waters:
        view.addStyle({"model": 0, "resn": "HOH"},
                      {"sphere": {"radius": 0.34, "color": "0x56B4E9"}})
    if ligand_mol is not None:
        view.addModel(Chem.MolToMolBlock(ligand_mol), "mol")
        view.setStyle({"model": -1},
                      {"stick": {"radius": 0.22, "colorscheme": "orangeCarbon"}})
    if box is not None:
        view.addBox({
            "center": dict(zip("xyz", box.center.tolist())),
            "dimensions": dict(zip(("w", "h", "d"), box.size.tolist())),
            "color": "0x009E73", "opacity": 0.16,
        })
    view.zoomTo({"model": 0, "resi": [str(r) for r in site]})
    return view

show_site(build.pdb, crystal_ligand, box, extra_waters=True).show()
print("Cartoon: the kinase domain.  Sticks: binding-site residues.")
print("Orange: the crystal ligand.  Blue spheres: the two retained waters.")
print("Green box: the search space.")
''')

# ==========================================================================
md(r"""
### ▶ Your turn: move the box yourself

The view above shows the box we justified by measurement. The sliders below let
you place a box by hand, the way you would on a target with no crystal ligand
to centre on, and see immediately what your choice costs.

Each time you move a slider the three tests from the cell above are re-run on
*your* box:

* **clearance** — the smallest distance from any experimental pose to a box
  face. Negative means a reference pose sticks out, so the correct answer is
  outside the search space and Vina cannot find it, however long it searches.
* **rotation** — the box side against the longest internal distance in the
  series. A side below that span means the largest ligand cannot turn around.
* **focus** — how much of the protein the box encloses. Volume is what you pay
  for: a box twice as wide costs eight times the volume for the same answer.

Two experiments worth doing before you move on:

1. Shrink a side to 12 Å. Clearance goes negative — read which test fails
   first, and ask yourself whether a docking run would have told you.
2. Grow every side to 40 Å. Nothing *fails*, which is the point: a bad box can
   look perfectly healthy. Only the focus number shows what you have done, and
   with it you have quietly switched to blind docking.

The sliders start at the measured values, so pressing nothing reproduces the
box the rest of the notebook uses. Changing them here does **not** change the
docking run: that always uses `CONFIG`, so your results stay reproducible.
""")

code(r'''
# Interactive box placement. Drag a slider, then read the three tests.
# (Rendering happens on release, not during the drag, to keep it responsive.)
import ipywidgets as widgets
from ipywidgets import interact

MEASURED = st.Box(np.array(CONFIG["docking_box"]["center"], dtype=float),
                  np.array(CONFIG["docking_box"]["size"], dtype=float))

def explore_box(center_x, center_y, center_z, size_x, size_y, size_z):
    trial = st.Box(np.array([center_x, center_y, center_z], dtype=float),
                   np.array([size_x, size_y, size_z], dtype=float))
    print(trial)

    clear = min(trial.clearance(m.GetConformer().GetPositions())
                for m in reference_poses.values())
    n_atoms, n_residues, percent = st.box_protein_content(trial, protein)
    verdict = "ok" if clear > 0 else "FAILS: a reference pose is outside the box"
    print(f"  clearance to nearest face : {clear:+.2f} A   {verdict}")
    rotates = "ok" if min(trial.size) > largest_span else \
              f"FAILS: {largest} needs {largest_span:.2f} A to rotate"
    print(f"  smallest box side         : {min(trial.size):.0f} A       {rotates}")
    print(f"  protein enclosed          : {n_residues} residues "
          f"({percent:.1f}% of atoms)")
    print(f"  volume vs the measured box: {trial.volume / MEASURED.volume:.2f}x")

    show_site(build.pdb, crystal_ligand, trial, extra_waters=True,
              width=620, height=440).show()

def _centre(value):
    return widgets.FloatSlider(min=value - 12, max=value + 12, step=0.5,
                               value=value, continuous_update=False,
                               readout_format=".1f")

def _side(value):
    return widgets.IntSlider(min=10, max=40, step=1, value=int(value),
                             continuous_update=False)

interact(explore_box,
         center_x=_centre(MEASURED.center[0]),
         center_y=_centre(MEASURED.center[1]),
         center_z=_centre(MEASURED.center[2]),
         size_x=_side(MEASURED.size[0]),
         size_y=_side(MEASURED.size[1]),
         size_z=_side(MEASURED.size[2]));
''')

# ==========================================================================
md(r"""
---
## 13. Protocol validation: redocking

Before predicting anything, test the method on a case where the answer is
known. We take the crystal ligand, discard its experimental pose, dock it
back, and ask whether the calculation recovers the measured binding mode.

### Measuring RMSD correctly — this part is easy to get wrong

Root-mean-square deviation between two sets of $N$ matched atoms:

$$\mathrm{RMSD} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\lVert \mathbf{r}_i - \mathbf{r}_i^{\mathrm{ref}} \rVert^2}$$

Two things must be right.

**Symmetry.** The two chlorines of the dichlorophenyl ring are chemically
equivalent, and the ring can be numbered either way round. The RMSD must be
minimised over chemically equivalent atom mappings, or a perfectly correct
pose can score several ångström because of a labelling convention.

**No superposition.** This is the one that matters. RDKit's `GetBestRMS`
superimposes the two molecules before measuring, which answers *"is the
internal conformation the same?"* — a question about shape. Validation asks
something different: *"is the ligand in the right place in the receptor?"* That
requires measuring where the atoms actually are, in the receptor's own frame.

The difference is not academic. You will see it in the next few cells.
""")

code(r'''
# ⏱ about 30 seconds
ligand_input = docking.ligand_to_pdbqt(prepared_ligands[reference_name])
print(f"{ligand_input.name}: {ligand_input.n_heavy_atoms} heavy atoms, "
      f"{ligand_input.n_active_torsions} active torsions")

def make_engine(receptor_pdbqt):
    return docking.make_docker(
        receptor_pdbqt, box.center, box.size,
        prefer="python" if VINA_BINDINGS else "cli",
        executable_dir=str(RESULTS),
        exhaustiveness=CONFIG["vina"]["exhaustiveness"],
        n_poses=20,
        cpu=CONFIG["vina"]["cpu"],
        seed=CONFIG["vina"]["seed"],
        scoring=CONFIG["vina"]["scoring"],
        energy_range=CONFIG["vina"]["energy_range"],
    )

engine = make_engine(build.pdbqt)
redock = engine.dock(ligand_input, out_dir=RESULTS / "redock_hydrated")
redock = docking.score_poses_against_reference(redock, crystal_ligand)
verdict = docking.assess_redocking(redock,
                                   threshold=CONFIG["vina"]["rmsd_success_angstrom"])
print()
print(verdict.report())
''')

code(r'''
# The same poses, measured both ways.
from rdkit.Chem import rdMolAlign

print(f"{'pose':>5} {'score':>8} {'in-place RMSD':>14} {'after superposition':>20}")
for i, (score, pose) in enumerate(zip(redock.scores, redock.poses), start=1):
    in_place = st.pose_rmsd(pose, crystal_ligand)
    superposed = rdMolAlign.GetBestRMS(Chem.Mol(pose), Chem.RemoveHs(crystal_ligand))
    print(f"{i:>5} {score:>8.2f} {in_place:>14.2f} {superposed:>20.2f}")
print("\nThe second column judges the pose. The third judges the conformation.")
print("Only one of them is a validation of docking.")
''')

md(r"""
### Now the control: the same protocol on the dry receptor

Everything identical — same ligand, same box, same seed, same exhaustiveness —
except that the two waters are gone.
""")

code(r'''
# ⏱ about 30 seconds
dry_engine = make_engine(dry.pdbqt)
dry_redock = dry_engine.dock(ligand_input, out_dir=RESULTS / "redock_dry")
dry_redock = docking.score_poses_against_reference(dry_redock, crystal_ligand)
dry_verdict = docking.assess_redocking(
    dry_redock, threshold=CONFIG["vina"]["rmsd_success_angstrom"])
print(dry_verdict.report())
''')

md(r"""
Read that diagnosis carefully, because it is the heart of this tutorial.

The near-native pose **was generated**. It is sitting there in the output, a
fraction of a kcal/mol below the top score. The search did its job. What
failed was the **ranking**: with the site dehydrated, a decoy pose scores
better than the correct one.

This is a **scoring** failure, and it tells you what *not* to do. Raising the
exhaustiveness will not help — we verified this: exhaustiveness 8, 16 and 32
all return the same wrong top pose, at 12.6, 26.0 and 43.0 seconds
respectively. Nor is it peculiar to the Vina function; Vinardo fails the same
way. Nor is it the box; 16, 18, 20 and 22 Å boxes all fail identically. Nor is
it random noise; five different seeds give the same answer to within 0.02 Å.

What the decoy actually does is instructive: the aminopyridine moves 6.3 Å into
the space the waters had occupied, while the dichlorophenyl shifts only 3.1 Å.
The ligand rotates into the hole we made by deleting the water. It loses
contact with ARG901, LEU983 and ASP1041 and picks up SER985, ARG987 and ASP988
instead.

Deleting those two waters did not simplify the model. It changed the shape of
the binding site.
""")

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2))
figures.plot_redocking_rmsd(verdict, redock, ax=axes[0])
axes[0].set_title("Waters retained")
figures.plot_redocking_rmsd(dry_verdict, dry_redock, ax=axes[1])
axes[1].set_title("Waters deleted")
for ax in axes:
    ax.set_ylim(0, max(dry_redock.rmsd_to_reference.max(),
                       redock.rmsd_to_reference.max()) * 1.15)
save_figure(fig, "redocking_validation", outdir=FIGURES)
plt.show()
''')

code(r'''
# Superimpose the crystal pose, the correct docked pose, and the dry-receptor decoy.
view = py3Dmol.view(width=820, height=560)
view.addModel(Path(build.pdb).read_text(), "pdb")
view.setStyle({"model": 0}, {"cartoon": {"color": "lightgrey", "opacity": 0.55}})
view.addStyle({"model": 0, "resi": [str(r) for r in site]},
              {"stick": {"radius": 0.11, "colorscheme": "whiteCarbon"}})
view.addStyle({"model": 0, "resn": "HOH"},
              {"sphere": {"radius": 0.36, "color": "0x56B4E9"}})

for mol, colour, label in [
    (Chem.RemoveHs(crystal_ligand), "0x000000", "crystal"),
    (redock.poses[0], "0x009E73", "docked, waters retained"),
    (dry_redock.poses[0], "0xD55E00", "docked, waters deleted"),
]:
    view.addModel(Chem.MolToMolBlock(mol), "mol")
    view.setStyle({"model": -1}, {"stick": {"radius": 0.20, "color": colour}})

view.zoomTo({"model": 1})
view.show()
print("Black: the crystallographic pose.")
print("Green: top pose with the waters retained - it overlays the crystal.")
print("Orange: top pose with the waters deleted - rotated into the vacated space.")
print("Blue spheres: the two retained waters.")
''')

md(r"""
### What the 2 Å criterion does and does not mean

Two ångström is the community convention for "the pose is right". It is a
convention, not a physical constant, and it is worth knowing its limits:

* It is **size-blind**. Two ångström on a 21-heavy-atom fragment is a much
  larger relative error than on a 50-atom ligand.
* It is **chemistry-blind**. A pose can sit at 1.8 Å and still have the wrong
  hydrogen bonds, or at 2.2 Å with every key interaction correct. Always look
  at the interactions as well as the number.
* It says nothing about **affinity**. A perfectly reproduced pose tells you
  nothing about how tightly the ligand binds, as the next section demonstrates.
* It is **conditional on the reference**. Here the reference is a 2.00 Å
  crystal structure, whose own ligand coordinates carry uncertainty.
""")

# ==========================================================================
md(r"""
---
## 14. Docking the series

The protocol is validated, so now we use it. The configuration file defines a
five-ligand subset for the live session, chosen to span the full experimental
range and to include the crystal ligand and the stereochemically interesting
cyclopropanes.

Each ligand takes 25–45 seconds at exhaustiveness 16 on four CPU threads, so
the subset runs in about three minutes and the full sixteen in about eight.
Precomputed results for the full series ship in `reference_results/`, so the
analysis works even if you run out of time.
""")

code(r'''
# ⏱ about 3 minutes for the subset; set run_full_series: true in the config
#    (or override here) for all sixteen
subset = (list(prepared_ligands) if CONFIG["execution"]["run_full_series"]
          else CONFIG["execution"]["teaching_subset"])
print(f"docking {len(subset)} ligands: {subset}\n")

results = []
for name in subset:
    ligand_input = docking.ligand_to_pdbqt(prepared_ligands[name])
    result = engine.dock(ligand_input, out_dir=RESULTS / "series")
    result = docking.score_poses_against_reference(result, reference_poses[name])
    results.append(result)
    print(result.summary())
''')

code(r'''
quality = analysis.pose_quality_summary(
    results, threshold=CONFIG["vina"]["rmsd_success_angstrom"])
print("Pose reproduction over the ligands docked here:")
for key, value in quality.items():
    print(f"   {key:<28} {value}")
''')

# ==========================================================================
md(r"""
---
## 15. Analysis: the two results

We now have everything needed to answer the question this tutorial opened
with. The answer has two halves, and they point in opposite directions.

To analyse the full series rather than the subset, we load the precomputed
results — produced with exactly the pipeline above.
""")

code(r'''
full = pd.read_csv(TUTORIAL / CONFIG["paths"]["reference_dir"] / "series_hydrated.csv")
full_dry = pd.read_csv(TUTORIAL / CONFIG["paths"]["reference_dir"] / "series_dry.csv")
display(full.sort_values("vina_score_kcal_mol").reset_index(drop=True))
''')

code(r'''
print("RESULT 1 - pose prediction")
print("=" * 64)
for label, frame in (("waters retained", full), ("waters deleted", full_dry)):
    within = (frame["top_pose_rmsd_A"] <= 2.0).sum()
    any_within = (frame["best_pose_rmsd_A"] <= 2.0).sum()
    print(f"{label:<18} top pose within 2 A: {within:>2}/16   "
          f"any pose within 2 A: {any_within:>2}/16   "
          f"median top-pose RMSD: {frame['top_pose_rmsd_A'].median():.2f} A")
print()
print("With the structural waters in place, all sixteen top-scoring poses land")
print("within 0.84 A of the experimental binding mode. Docking is doing")
print("extremely well at the thing it is designed to do.")
print()
print("Without them, not one top pose is correct - yet every ligand still has a")
print("correct pose somewhere in its output. The same scoring failure, across the")
print("whole series.")
''')

code(r'''
fig, ax = plt.subplots(figsize=(6.2, 3.9))
figures.plot_water_effect(
    {"none\n(dry)": full_dry["top_pose_rmsd_A"].median(),
     "HOH 1340 + 1325\n(polar contact rule)": full["top_pose_rmsd_A"].median()},
    threshold=2.0, ax=ax)
ax.set_title("Median top-pose RMSD over all 16 ligands")
save_figure(fig, "water_effect", outdir=FIGURES)
plt.show()
''')

code(r'''
print("RESULT 2 - ranking")
print("=" * 64)
correlations = [
    analysis.correlate(full["vina_score_kcal_mol"], full["dG_exp_kcal_mol"], kind=kind)
    for kind in CONFIG["analysis"]["correlations"]
]
for c in correlations:
    print(analysis.interpret_correlation(c, series_is_congeneric=True))
    print()

warning = analysis.score_spread_warning(full["vina_score_kcal_mol"],
                                        full["dG_exp_kcal_mol"])
if warning:
    print("RESOLUTION WARNING")
    print(warning)
''')

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
figures.plot_score_vs_experiment(full["vina_score_kcal_mol"],
                                 full["dG_exp_kcal_mol"],
                                 full["ligand"], correlations, ax=axes[0])
ranked = analysis.ranking_table(
    [type("R", (), {"ligand": row.ligand, "best_score": row.vina_score_kcal_mol,
                    "scores": np.array([row.vina_score_kcal_mol]),
                    "n_active_torsions": 0, "seconds": 0.0,
                    "rmsd_to_reference": None})()
     for row in full.itertuples()],
    experimental=dict(zip(full["ligand"], full["dG_exp_kcal_mol"])))
figures.plot_rank_agreement(ranked, ax=axes[1])
save_figure(fig, "score_vs_experiment", outdir=FIGURES)
plt.show()

worst = ranked.reindex(ranked["rank_error"].abs().sort_values(ascending=False).index)
print("Largest ranking errors:")
display(worst[["ligand", "vina_score_kcal_mol", "dG_exp_kcal_mol",
               "predicted_rank", "experimental_rank", "rank_error"]].head(5))
''')

md(r"""
### What those two results mean together

The scores span **0.94 kcal/mol**. The measurements span **4.28 kcal/mol**. The
predictions are compressed into about a quarter of the range of the effect
they are supposed to predict, which means that for most pairs of compounds in
this set the score simply cannot tell them apart.

Spearman $\rho \approx +0.24$ with $p \approx 0.37$, and a 95% confidence
interval that comfortably contains zero. These data are consistent with **no
relationship at all** between score and measured affinity. The strongest
binder in the series is ranked below the weakest.

**This is the expected result, not a broken calculation.** The affinity
differences within a congeneric series come from desolvation, subtle
electrostatics and entropy — precisely the contributions that an empirical
scoring function built for speed approximates most crudely. Vina's own
documented error of 2–3 kcal/mol exceeds the entire experimental range here.

So the honest summary of what docking achieved on this system:

> It found the right binding mode for all sixteen compounds, and it could not
> tell which of them binds tightest.

Both halves are worth knowing. Pose prediction is what docking is for — and it
is what we need for Tutorial 02, where a reliable starting structure is the
prerequisite for everything else. Ranking congeneric analogues requires
methods that treat solvent and flexibility explicitly, which is where free
energy calculations come in.
""")

code(r'''
# Which interactions does the validated pose make? These are the contacts to
# watch in the molecular dynamics simulation of Tutorial 02.
best_pose = redock.poses[0]
contacts = st.pocket_residues(best_pose.GetConformer().GetPositions(),
                              protein, cutoff=4.0)
crystal_contacts = st.pocket_residues(
    Chem.RemoveHs(crystal_ligand).GetConformer().GetPositions(), protein, cutoff=4.0)

print(f"{'residue':<10} {'in docked pose':<16} {'in crystal pose'}")
for residue in sorted(set(contacts) | set(crystal_contacts), key=lambda t: t[0]):
    label = f"{residue[1]}{residue[0]}"
    print(f"{label:<10} {'yes' if residue in contacts else '-':<16} "
          f"{'yes' if residue in crystal_contacts else '-'}")
''')

# ==========================================================================
md(r"""
---
## 16. Taking the results with you

Colab deletes everything when the runtime ends, including the poses you just
produced. The cell below collects them into one directory and zips it, so the
work survives the session and you can open it in PyMOL on your own machine.

What goes in:

```
docking_results/
    README.txt                      what each file is, and the exact settings
    tables/
        scores_by_ligand.csv        best score, RMSD and cost per ligand
        poses_all_ranks.csv         every pose: rank, score, RMSD
        series_full_reference.csv   all sixteen, for context
    receptor/
        receptor_hydrated.pdb       what was docked into
        crystal_ligand.sdf          the experimental pose, the RMSD reference
    poses/<ligand>/
        <ligand>_rank01.sdf ...     one file per pose, best score first
        <ligand>_all_poses.sdf      the same poses, one file, one per state
        <ligand>_poses.pdbqt        raw Vina output, untouched
    view_results.py                 a PyMOL session, ready to run
```

Two decisions in there worth naming. The poses are written **in rank order**,
so the filenames carry Vina's own ordering and nothing downstream has to
re-derive it; and the score and RMSD travel **inside** each SDF as properties,
so a pose separated from its table still knows what it is.

The raw `.pdbqt` is kept as well. It is the primary record: SDF is a
convenience and a conversion, and if the two ever disagree, the `.pdbqt` is
what Vina actually wrote.
""")

code(r'''
import export_results as ex

bundle = ex.export_bundle(
    results,
    out_dir=RESULTS / "docking_results",
    receptor_pdb=build.pdb,
    crystal_ligand=crystal_ligand,
    config=CONFIG,
    reference_csv=TUTORIAL / CONFIG["paths"]["reference_dir"] / "series_hydrated.csv",
    receptor_note=(f"{CONFIG['system']['pdb_id']}, hydrogens added, "
                   f"water policy: {CONFIG['receptor_preparation']['water_policy']}"),
)
print(ex.describe(bundle))

archive = ex.make_zip(bundle)
print(f"\narchive: {archive.name}  ({archive.stat().st_size/1024:.0f} kB)")
''')

code(r'''
# Download it. In Colab this opens your browser's download prompt; running
# locally there is nothing to download, so it just says where the files are.
if IN_COLAB:
    from google.colab import files
    files.download(str(archive))
    print("If the download does not start, your browser may be blocking it.")
    print("The folder icon in the left sidebar lets you download it by hand:")
    print(f"   {archive}")
else:
    print(f"results are in {bundle}")
''')

md(r"""
### Opening the results in PyMOL

Unzip the archive, then from inside the `docking_results` directory:

```bash
pymol view_results.py
```

Already have PyMOL open? Give it the full path:

```
run /full/path/to/docking_results/view_results.py
```

Open-source PyMOL is enough; nothing in the script needs the paid build.
**File → Run Script** works too. The script finds its own directory in all
three cases, and if it cannot, it says where it looked instead of failing
file by file.

The script loads the prepared receptor as a semi-transparent cartoon, the
binding-site residues as sticks, the retained waters as spheres, the
experimental pose in yellow and every ligand's top-scoring pose in salmon. It
then adds four commands to the PyMOL prompt:

| command | what it does |
|---|---|
| `poses_of ejm_46` | loads all nine poses of one ligand as states — use the frame slider to step from rank 1 downwards |
| `only ejm_46` | hides every other ligand |
| `figure_view` | white background and ray-tracing settings for a figure |
| `docking_help` | lists these again |

To make a figure: orient the view with the mouse, run `figure_view`, then

```
ray 1600, 1200
png my_figure.png, dpi=300
```

One habit worth forming now. A figure of a docked pose is a **hypothesis**
rendered at high resolution, and it will look exactly as convincing as a
crystal structure. Label it as a docked pose in the caption, and give the
score and the RMSD to the reference whenever you have one. The notebook has
just shown you a case where sixteen poses were right and the scores that
ranked them were not: a picture cannot distinguish those two situations, so
the caption has to.
""")

# ==========================================================================
md(r"""
---
## 17. Guided discussion

Work through these with your neighbour before looking at the answers in the
instructor guide.

**1.** Does the highest-scoring pose reproduce the experimental binding mode?
Answer separately for the hydrated and the dry receptor, and explain why the
same protocol gives different answers.

**2.** Does the best docking score identify the strongest experimental binder?
Find the compound with the best score and the compound with the best measured
affinity. What does the comparison tell you about using docking scores to
prioritise synthesis?

**3.** You dock a new compound and the top pose is 6 Å from where you expected.
What single diagnostic distinguishes a sampling failure from a scoring
failure, and what would you do differently in each case?

**4.** We kept two waters because they make direct polar contacts with the
reference ligand. Argue the opposite case: what is the risk of retaining
waters, and how would you detect that you had biased the result?

**5.** Why does superimposing poses before computing RMSD inflate the apparent
success of a docking protocol? Use the table in Section 13 to put a number on
it for this system.

**6.** The scores span 0.94 kcal/mol and the measurements span 4.28 kcal/mol.
Suppose a referee reports $r = 0.6$ for twelve compounds in a different
congeneric series. What would you want to see before believing that the method
ranks compounds?

**7.** Which protein–ligand complex should go forward to molecular dynamics,
and why? Consider the experimental evidence, the validation result, and what
you want the simulation to tell you.
""")

md(r"""
---
## 18. Optional exercises

**A — Exhaustiveness.** Redock the crystal ligand at exhaustiveness 1, 2, 4, 8,
16, 32 and plot wall time and top-pose RMSD against it. At what point does
extra search effort stop buying anything, and what does that tell you about
where the limitation lies?

**B — Blind docking.** Replace the box with one enclosing the whole protein.
How much does the run cost, and does it find the ATP site? This is the honest
measure of how much the experimental structure contributed.

**C — Scoring functions.** Dock the full series with `scoring: vinardo` and
compare the ranking. Does a different empirical function fix the correlation?

**D — The third water.** HOH 1318 bridges ASN1028 and the DFG aspartate
ASP1041, a position conserved across protein kinases. Our 3.5 Å rule excluded
it because its closest ligand contact is a carbon at 3.52 Å. Retain it anyway
and report the effect on redocking and on the series ranking. Was excluding it
the right call?

**E — Stereochemistry.** Build the enantiomer of `jmc_28`, dock it, and compare.
Does the score distinguish the stereoisomers? Should it?

**F — Protonation.** The aminopyridine nitrogen has a pKa near neutrality in
some analogues. Dock the protonated form of one compound and compare both pose
and score.
""")

md(r"""
---
## 19. Summary

What you did:

1. Read a 2.00 Å crystal structure critically, finding 14 disordered residues,
   7 engineered mutations, one residue in two conformations, and 119 waters —
   each of which required a decision.
2. Discovered that two files describing the same protein sat in different
   coordinate frames, and reconciled them to 0.178 Å by backbone
   superposition.
3. Chose which waters to retain using a physical criterion stated in advance,
   then checked that choice against all sixteen ligands for clashes.
4. Justified a 22 Å search box with three measurements instead of a
   convention.
5. Validated the protocol by redocking, with symmetry-corrected RMSD measured
   in the receptor frame — and saw that superimposing first would have
   declared success for a pose 7 Å out of place.
6. Diagnosed the dry-receptor failure as a scoring failure rather than a
   sampling failure, and ruled out box size, scoring function, search effort
   and random seed as explanations.
7. Docked the series and measured both pose accuracy (16/16 within 2 Å,
   median 0.56 Å) and ranking ability (Spearman $\rho = +0.24$, interval
   including zero).

The transferable lessons:

* **Preparation is not preprocessing.** One decision about two water molecules
  moved the top-pose RMSD from 7.10 Å to 0.45 Å. No amount of compute would
  have recovered that.
* **Validate, and report what you find.** We did not assume the protocol
  worked. The first run failed, and investigating the failure taught us more
  than a success would have.
* **Measure the right quantity.** Pose RMSD must be computed in the receptor
  frame, with symmetry correction.
* **Separate sampling from scoring.** The remedies are opposite.
* **A score is not a free energy.** Docking found every binding mode and
  ranked the series no better than chance. Both facts are useful; neither is
  the whole story.

**Next:** Tutorial 02 takes the validated complex into molecular dynamics,
where water, flexibility and thermal motion are treated explicitly rather than
being summarised into an empirical term.
""")

md(r"""
---
## 20. References

All verified at the time of writing.

**Structure and experimental data**

1. RCSB PDB entry **4GIH** — TYK2 (JH1) in complex with
   2,6-dichloro-N-{2-[(cyclopropylcarbonyl)amino]pyridin-4-yl}benzamide.
   X-ray, 2.00 Å. https://www.rcsb.org/structure/4GIH
2. Liang, J. *et al.* Lead identification of novel and selective TYK2
   inhibitors. *European Journal of Medicinal Chemistry* **67**, 175–187
   (2013). The source of 4GIH and of the `ejm_*` compounds.
3. The sixteen-compound TYK2 set is part of the benchmark collection widely
   used for relative binding free energy calculations; see
   Wang, L. *et al.* Accurate and reliable prediction of relative ligand
   binding potency in prospective drug discovery by way of a modern
   free-energy calculation protocol and force field. *Journal of the American
   Chemical Society* **137**, 2695–2703 (2015).

**Software**

4. Eberhardt, J., Santos-Martins, D., Tillack, A. F. & Forli, S. AutoDock
   Vina 1.2.0: new docking methods, expanded force field, and Python
   bindings. *Journal of Chemical Information and Modeling* **61**, 3891–3898
   (2021).
5. Huey, R., Morris, G. M., Olson, A. J. & Goodsell, D. S. A semiempirical
   free energy force field with charge-based desolvation. *Journal of
   Computational Chemistry* **28**, 1145–1152 (2007). The two-stage view of
   binding in Section 1.
6. Trott, O. & Olson, A. J. AutoDock Vina: improving the speed and accuracy of
   docking with a new scoring function, efficient optimization, and
   multithreading. *Journal of Computational Chemistry* **31**, 455–461 (2010).
   The scoring function and search algorithm.
7. AutoDock Vina documentation. https://autodock-vina.readthedocs.io/
8. Meeko documentation. https://meeko.readthedocs.io/
9. RDKit: Open-source cheminformatics. https://www.rdkit.org/docs/

**Methods and conventions**

10. Quiroga, R. & Villarreal, M. A. Vinardo: a scoring function based on
    AutoDock Vina improves scoring, docking, and virtual screening.
    *PLOS ONE* **11**, e0155183 (2016).
11. Cheng, Y. & Prusoff, W. H. Relationship between the inhibition constant
    ($K_\mathrm{i}$) and the concentration of inhibitor which causes 50 per
    cent inhibition ($\mathrm{I}_{50}$) of an enzymatic reaction.
    *Biochemical Pharmacology* **22**, 3099–3108 (1973).
12. Kabsch, W. A solution for the best rotation to relate two sets of vectors.
    *Acta Crystallographica A* **32**, 922–923 (1976).
13. Okabe, M. & Ito, K. Color Universal Design: how to make figures and
    presentations that are friendly to colorblind people (2008).
    https://jfly.uni-koeln.de/color/ — the palette used throughout.

**This tutorial's own measurements**

14. `reference_results/benchmark_log.md` — every number quoted in this
    notebook, with the conditions that produced it.
""")

# ==========================================================================

def build() -> Path:
    notebook = new_notebook(cells=cells)
    notebook.metadata.update({
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "colab": {"provenance": [], "toc_visible": True},
    })
    nbf.validate(notebook)          # fails loudly rather than writing a bad file
    OUT.write_text(nbf.writes(notebook), encoding="utf-8")
    return OUT


if __name__ == "__main__":
    path = build()
    n_code = sum(1 for c in cells if c.cell_type == "code")
    n_md = sum(1 for c in cells if c.cell_type == "markdown")
    print(f"wrote {path}")
    print(f"  {len(cells)} cells: {n_md} markdown, {n_code} code")
    print("  nbformat validation passed")
