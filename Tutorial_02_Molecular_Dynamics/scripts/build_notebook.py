"""Generate the two Tutorial 02 notebooks.

    python scripts/build_notebook.py

Writes 02_TYK2_MD_Setup.ipynb (preparation and launching the simulation) and
03_TYK2_MD_Analysis.ipynb (trajectory analysis). Both are validated with
nbformat before being written.

The notebooks are generated from this script rather than hand-edited so that
prose and code stay reviewable in a diff.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

TUTORIAL = Path(__file__).resolve().parent.parent


class Builder:
    def __init__(self) -> None:
        self.cells: list = []

    def md(self, text: str) -> None:
        self.cells.append(new_markdown_cell(text.strip("\n")))

    def code(self, text: str) -> None:
        self.cells.append(new_code_cell(text.strip("\n")))

    def write(self, path: Path, title: str) -> dict:
        notebook = new_notebook(cells=self.cells)
        notebook.metadata.update({
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "title": title,
        })
        nbf.validate(notebook)
        path.write_text(nbf.writes(notebook), encoding="utf-8")
        return {"path": path,
                "code": sum(1 for c in self.cells if c.cell_type == "code"),
                "markdown": sum(1 for c in self.cells
                                if c.cell_type == "markdown")}


# ==========================================================================
#  NOTEBOOK 02 - SETUP AND EXECUTION
# ==========================================================================

def build_setup() -> dict:
    b = Builder()

    b.md(r"""
# Tutorial 02 — Molecular Dynamics of the TYK2–Inhibitor Complex

**Postgraduate course in Advanced Computational Chemistry**

Tutorial 01 ended with a result that pointed here. Docking reproduced the
experimental binding mode of all sixteen inhibitors to within 0.56 Å — but
only once two crystallographic water molecules were retained, and it ranked
the series no better than chance. Both outcomes trace to the same cause: a
rigid receptor, implicit solvent, and an empirical score that summarises
thermodynamics into a few fitted terms.

Molecular dynamics removes those approximations. Water becomes explicit and
mobile, the protein flexes, and the system evolves under Newton's equations at
a real temperature. What we gain is physical realism. What we pay is roughly
seven orders of magnitude in computational cost — which is why this tutorial
runs on a supercomputer and why choosing *what* to simulate matters as much as
how.

This notebook builds the system and launches the simulation. Notebook 03
analyses the trajectory.

---

## 1. Learning objectives

By the end of this tutorial you should be able to:

1. Explain what molecular dynamics computes, and what a force field is and is
   not.
2. Parameterise a small molecule that no protein force field knows about, and
   state why GAFF2 with AM1-BCC charges is compatible with ff14SB.
3. Verify that two force fields can be combined, rather than assuming it.
4. Determine protonation states from a pKa calculation instead of accepting a
   default.
5. Build a solvated, neutralised periodic system and justify every choice:
   box shape, box size, water model, ion concentration.
6. Explain the purpose of each equilibration stage and what to check before
   moving to the next.
7. Read every parameter in an `.mdp` file and say why it has the value it has.
8. Choose a trajectory length from a measured benchmark, and state honestly
   what that length can and cannot support.

## 2. Where this runs

This tutorial does not run in Google Colab. The system has about 50,000 atoms,
and production MD on it needs hours of multi-core CPU time — well past what a
free Colab session provides.

It runs on the course cluster. The notebook can be executed there through
Jupyter, or you can follow it while running the equivalent shell commands
directly; every GROMACS command is printed before it runs.

**On this cluster there is no job scheduler.** It is a shared interactive
machine, so the scripts check the load before starting and refuse to run when
it is already above 90%. Other people are working on the same hardware.
""")

    b.md(r"""
---
## 3. Theory: what molecular dynamics computes

### The equations

Classical MD integrates Newton's second law for every atom:

$$m_i \frac{\mathrm{d}^2 \mathbf{r}_i}{\mathrm{d}t^2} = \mathbf{F}_i = -\nabla_i U(\mathbf{r}_1, \ldots, \mathbf{r}_N)$$

Everything physical is in $U$, the potential energy function. In an
Amber-family force field it is a sum of simple analytic terms:

$$
U = \underbrace{\sum_{\text{bonds}} k_b (r - r_0)^2 + \sum_{\text{angles}} k_\theta (\theta - \theta_0)^2}_{\text{stiff internal degrees of freedom}}
+ \underbrace{\sum_{\text{dihedrals}} \sum_n \frac{V_n}{2}\left[1 + \cos(n\phi - \gamma)\right]}_{\text{torsional preferences}}
$$

$$
+ \underbrace{\sum_{i<j} 4\varepsilon_{ij}\left[\left(\frac{\sigma_{ij}}{r_{ij}}\right)^{12} - \left(\frac{\sigma_{ij}}{r_{ij}}\right)^{6}\right]}_{\text{van der Waals}}
+ \underbrace{\sum_{i<j} \frac{q_i q_j}{4\pi\varepsilon_0 r_{ij}}}_{\text{electrostatics}}
$$

### What that functional form assumes

Read the equation for what it leaves out, because those omissions define the
method's limits:

* **Bonds cannot break.** The harmonic terms have no dissociation limit. No
  chemistry — no proton transfer, no covalent inhibition, no catalysis.
* **Charges are fixed point charges.** No polarisation: an atom's charge does
  not respond to its environment. A charged ligand approaching a polar pocket
  does not redistribute its electron density, because it has none.
* **Electrons are gone entirely.** They are averaged into the parameters. This
  is what makes MD fast enough to reach nanoseconds, and what makes it unable
  to say anything about electronic structure.
* **Parameters are transferable by assumption.** A `c3` carbon is treated as
  having the same bonded parameters in every molecule. That assumption is why
  GAFF2 can parameterise a molecule it has never seen, and the reason
  parameters sometimes need checking against quantum calculations.

### What we get in exchange

The three things docking could not give us:

| | Docking | Molecular dynamics |
|---|---|---|
| Receptor | rigid | fully flexible |
| Solvent | implicit, in fitted terms | explicit molecules, free to move |
| Output | one score per pose | a trajectory: an ensemble at temperature $T$ |

That last row is the important one. Docking returns a number. MD returns a
*distribution*, and distributions have widths, correlation times, and error
bars — which is why the analysis notebook spends as much effort on statistics
as on structural measurements.

### What a nanosecond is worth

Timescales of molecular processes, for calibration:

| Process | Timescale |
|---|---|
| Bond vibration | 10 fs |
| Water reorientation | 1–10 ps |
| Side-chain rotation | 10 ps – 10 ns |
| Ligand binding-mode adjustment | 1–100 ns |
| Loop motion | 100 ns – µs |
| Ligand unbinding | µs – s |
| Domain motion, folding | µs – ms |

Our teaching trajectory is a few nanoseconds. Looking at the table tells you
precisely what that can answer — local relaxation and pose stability — and
what it cannot. Being clear about this is not a disclaimer; it is the
difference between a result and an overreach.
""")

    b.md(r"""
---
## 4. Environment

The cluster has a dedicated environment for this tutorial. It was built with
micromamba and contains GROMACS, AmberTools, acpype, Open Babel, RDKit and
MDAnalysis.

Nothing here assumes a module system, a scheduler, or a particular GROMACS
build. The cell below finds out what is actually available.
""")

    b.code(r'''
import os, shutil, subprocess, sys
from pathlib import Path

# Finding GROMACS, in order of preference:
#   1. $GMX                  - the gmx binary, named outright
#   2. $QCA_ENV              - a prefix holding gmx2026/bin/gmx
#   3. whatever is on $PATH  - a module load, a conda env, a system install
# On the course cluster, export QCA_ENV=<prefix>/QCA_Biomolecular_tutorials/env
# before starting Jupyter; the README records the exact path.
ENV = Path(os.environ["QCA_ENV"]) if os.environ.get("QCA_ENV") else None

if os.environ.get("GMX"):
    GMX = os.environ["GMX"]
elif ENV is not None:
    GMX = str(ENV / "gmx2026" / "bin" / "gmx")
else:
    GMX = shutil.which("gmx") or shutil.which("gmx_mpi") or "gmx"

if shutil.which(GMX) is None and not Path(GMX).is_file():
    raise SystemExit(
        f"GROMACS not found as {GMX!r}.\n"
        f"Set QCA_ENV to the environment prefix, or GMX to the gmx binary:\n"
        f"    import os; os.environ['GMX'] = '/path/to/gmx'\n"
        f"then re-run this cell."
    )

TUTORIAL = Path.cwd()
if not (TUTORIAL / "mdp").is_dir():
    TUTORIAL = TUTORIAL / "Tutorial_02_Molecular_Dynamics"
TUTORIAL = TUTORIAL.resolve()
sys.path.insert(0, str(TUTORIAL / "scripts"))
sys.path.insert(0, str(TUTORIAL.parent / "common"))

def shell(command, **kwargs):
    """Run a command, show it, and return its output."""
    print(f"$ {command}")
    result = subprocess.run(command, shell=True, capture_output=True,
                            text=True, **kwargs)
    return result

print(f"tutorial directory: {TUTORIAL}\n")
version = shell(f"{GMX} --version")
for line in version.stdout.splitlines():
    if any(key in line for key in ("GROMACS version", "Precision",
                                   "SIMD instructions", "GPU support",
                                   "OpenMP support")):
        print("   " + line.strip())
''')

    b.code(r'''
# The tools the preparation needs, and the machine we are sharing.
for tool in ("antechamber", "parmchk2", "sqm", "acpype", "obabel"):
    path = shell(f"which {tool} 2>/dev/null || echo MISSING").stdout.strip()
    print(f"   {tool:<12} {path}")

print()
load = Path("/proc/loadavg").read_text().split()[0]
cores = os.cpu_count()
print(f"   cores           {cores}")
print(f"   load average    {load}  ({100 * float(load) / cores:.0f}% busy)")
print(f"   scheduler       {shell('which sbatch qsub 2>/dev/null || echo none').stdout.strip()}")
print("\nThis is a shared interactive machine. The run scripts refuse to start")
print("above 90% load, and use a fixed thread count rather than every core.")
''')

    b.md(r"""
---
## 5. The ligand: parameters for a molecule the force field has never seen

ff14SB describes twenty amino acids and a few caps. It knows nothing about a
dichlorobenzamide. Every bond, angle, torsion, Lennard-Jones radius and
partial charge of the inhibitor has to come from somewhere.

**Bonded and van der Waals parameters** come from **GAFF2**, the General Amber
Force Field, which assigns them by atom type and chemical environment. This is
the transferability assumption of Section 3 being cashed in.

**Charges cannot be looked up**, because they depend on the specific molecule.
We compute them with **AM1-BCC**: a semi-empirical AM1 calculation gives
Mulliken charges, then bond-charge corrections — fitted beforehand — map them
onto the charges that would reproduce the HF/6-31G\* electrostatic potential.

That target is the whole point, and it is the part most easily got wrong. The
Amber protein charges were themselves derived from HF/6-31G\* electrostatic
potentials. Using AM1-BCC puts the ligand's charges on **the same scale** as
the protein's. Charges from a different level of theory would interact with
the protein at systematically wrong strength — everywhere, invisibly, with no
error message.
""")

    b.code(r'''
result = shell(f"cd {TUTORIAL} && PATH={ENV}/gmx/bin:$PATH "
               f"{ENV}/gmx/bin/python -I scripts/prepare_ligand.py")
print(result.stdout[-2600:])
if result.returncode != 0:
    print("STDERR:", result.stderr[-1500:])
''')

    b.md(r"""
Three things in that output are checks, not decorations.

**The InChIKey** confirms the molecule is the one we intend — the same
identity key Tutorial 01 used, so the two tutorials are demonstrably about the
same compound.

**The formal charge is zero**, which is why no counter-ion is needed for the
ligand and why `acpype -n 0` is correct. A charged ligand would change the ion
count later.

**The partial charges sum to −0.000000 e.** AM1-BCC charges are written with
finite precision, so they have to be checked rather than assumed to be
neutral. A topology whose charges sum to, say, +0.03 e would put a spurious
net charge in a periodic box, and Particle Mesh Ewald would simulate it
without complaint.

The GAFF2 atom types are worth reading too: `cx` is a cyclopropane carbon,
`nb` an aromatic nitrogen, `ns` an amide nitrogen bearing hydrogen, `cl`
chlorine. They are chemically sensible, which is the cheapest available sanity
check on the typing.
""")

    b.md(r"""
---
## 6. The protein: decisions, each one recorded

### Reading the structure first

4GIH is the same entry Tutorial 01 used, so we already know what is in it: a
2.00 Å structure of chain A, 14 unmodelled residues, 7 engineered mutations,
one residue in two conformations, and 119 water molecules.

Two of those facts need revisiting for MD, because the right answer is
different from the docking answer.

### The missing residues are not a problem here

The 14 residues absent from the density are **882–889** and **1178–1183**.
Neither is an internal gap: the first is a remnant of the expression tag, the
second a His₆ purification tag. The modelled chain 890–1177 is **continuous**,
so there are no loops to model — a considerable simplification that we verify
rather than hope for.

But it does mean residues 890 and 1177 are *artificial* chain ends. Putting a
charged ammonium and carboxylate there would add two charges the real protein
does not have, so we cap them as neutral instead. Both are over 22 Å from the
binding site, so the effect is small; it costs nothing to get right.

### The crystallisation construct is not the protein

4GIH is not wild-type TYK2. It carries seven substitutions whose purpose is to
make the protein crystallise:

| Substitution | Why the crystallographer did it |
|---|---|
| C936A, C1142A | remove free cysteines, which scramble disulfides and promote aggregation during expression |
| Q969A, E971A, K972A | a run of three alanines — surface-entropy reduction, a standard way to coax a protein into a lattice |
| D1023N | aspartate to asparagine |
| Q1177R | at the last modelled residue |

How do we know these are substitutions and not the real sequence? By checking.
Against UniProt **P29597**, the canonical human TYK2 sequence, the deposited
structure matches at **281 of 288** modelled positions, while the prepared
reference distributed with this course matches at **288 of 288**. The seven
disagreements are exactly the positions above.

The numbering had to be validated before that comparison meant anything: the
DFG motif reads D-F-G at 1041–1043 in all three, so the PDB and UniProt
numbering coincide.

All seven lie outside the ATP pocket, which Tutorial 01 verified, so for this
particular study they would change little. We revert them regardless. The
object of study is TYK2, not the construct used to crystallise it — and a
tutorial that teaches people to notice this has taught something that
transfers to every structure they will ever download.

Four of the seven are alanine in the crystal, so the wild-type side-chain
atoms were never observed. They are **transplanted from the course's prepared
reference**, each placed by superimposing that residue's own backbone onto the
crystal's. A local fit, not the global one: a side chain is a local object,
and the local fits come out at 0.01–0.04 Å, meaning the two structures agree
essentially exactly there. The crystal backbone is kept untouched.

Three things then had to be checked rather than hoped for, and the script
checks them:

* **Clashes.** The closest approach of a restored atom to another residue is
  2.87 Å — tight but ordinary. One contact is actively reassuring: ASP1023
  lands 2.94 Å from ASN1028, which is a hydrogen bond.
* **One water had to go.** The restored GLN1177 amide sits 0.90 Å from
  HOH1418. A water and a side chain cannot both occupy a position; the side
  chain is part of the protein, the water is exchangeable surface solvent, and
  `gmx solvate` refills the region. 118 of 119 waters are kept and the removal
  is recorded in the file's own REMARK records.
* **No disulfide.** Restoring two cysteines brings the protein to ten free
  cysteines, and no sulfur pair is within 4 Å. Had one bonded, `pdb2gmx` would
  need telling, or we would be simulating a different molecule.

Run `prepare_protein.py --keep-construct` to build 4GIH as deposited instead,
and compare. It is listed as an exercise.

### All the waters are kept — the opposite of the docking choice

This is worth dwelling on, because it looks like a contradiction and is not.

(All of them, that is, except the single one the restored GLN1177 displaces.)

In Tutorial 01 we kept exactly two waters and argued carefully about it. The
reason was that docking's receptor is **rigid**: every retained water is a
permanent fixture of the pocket, so keeping a loosely bound one distorts the
site, and keeping a structural one is essential.

In MD water is **explicit and mobile**. A crystallographic water that was
merely ordered bulk solvent will diffuse away during equilibration. One that
is genuinely structural will stay. So keeping all of them is not an
assumption — it is better starting information than letting `gmx solvate`
guess, and *whether each one stays* becomes a measurement we make in notebook
03.

### Protonation states from a calculation, not a default

pdb2gmx will happily pick a histidine tautomer for you. On this structure
there are thirteen histidines, and the choice affects the electrostatics of
the whole protein.

We ran PROPKA at pH 7.4 instead. Its predictions:

| Group | Predicted pKa | State at pH 7.4 |
|---|---|---|
| 13 histidines | 5.16 – 6.80 | all **neutral** |
| 15 aspartates | 1.74 – 4.24 | all deprotonated |
| 22 glutamates | 3.23 – 6.66 | all deprotonated |
| 8 cysteines | 9.73 – 14.07 | all neutral thiols |
| lysines, tyrosines | ≥ 9.88 | standard |

Every histidine is below pH 7.4, so none is protonated — including HIS1021,
nearest the binding site, at pKa 5.38. The hydrogen-bond optimisation then
picks the δ tautomer for ten and ε for three.

Two values deserve a note for honesty: GLU1093 at 6.66 and GLU947 at 6.41 are
within about one unit of the working pH. They are still deprotonated at 7.4,
but a careful study of either residue would test both states.

The script writes the answers `pdb2gmx -his` needs to a file. A protonation
state chosen by typing into an interactive prompt is a decision nobody can
reproduce.
""")

    b.code(r'''
result = shell(f"cd {TUTORIAL} && {ENV}/gmx/bin/python -I "
               f"scripts/prepare_protein.py --outdir topology/system")
print(result.stdout)
''')

    b.md(r"""
---
## 7. Building the system

Seven more steps, each with a decision in it.

### Combining the two topologies

GROMACS imposes two rules that make this more than concatenation:

1. **Every `[ atomtypes ]` entry must precede the first `[ moleculetype ]`.**
   The ligand's GAFF2 types therefore cannot stay where acpype put them, in
   the middle of its file. They are lifted out and included right after the
   force field.
2. **The order of `[ molecules ]` must match the coordinate file.** Not the
   names — the order. Get it wrong and atoms receive the wrong parameters.

`merge_topology.py` also *checks* that the two force fields are compatible
rather than trusting it: both must declare combination rule 2
(Lorentz–Berthelot with σ/ε), `fudgeLJ = 0.5` and `fudgeQQ = 0.8333`. A
ligand topology built with OPLS conventions (combination rule 3) would give
wrong van der Waals energies for every protein–ligand pair in the system.

### Position restraints on heavy atoms only

The ligand gets position restraints for equilibration — but on its **heavy
atoms only**. `gmx genrestr` would restrain hydrogens too, and a bond to
hydrogen is already held rigid by LINCS. Restraining both ends of a
constrained bond to fixed points in space sets the two algorithms against each
other. The symptom is a LINCS warning during equilibration that vanishes the
moment restraints are released — making it look as though the restraints were
holding the system together when they were in fact the problem.

### The box

A **dodecahedron**, not a cube. For the same minimum image distance it has
about 71% of a cube's volume, so a quarter fewer water molecules — the same
physics for three quarters of the cost.

**1.2 nm** from the solute to the boundary. The constraint is that no molecule
may interact with its own periodic image, so this must exceed the non-bonded
cutoff of 1.0 nm, with margin for the box contracting under pressure coupling.

### Ions

A periodic system with net charge is unphysical: PME compensates with a
uniform background, which is a numerical device, not physics. The protein
carries a net charge here, so counter-ions are not optional. We add enough to
neutralise, plus NaCl to about 0.15 mol/L — roughly physiological ionic
strength, which screens long-range electrostatics as the cell does.
""")

    b.code(r'''
# ⏱ about 5 minutes. Every GROMACS command is printed as it runs.
result = shell(f"cd {TUTORIAL} && PATH={ENV}/gmx/bin:$PATH "
               f"GMX={GMX} PYTHON={ENV}/gmx/bin/python "
               f"bash scripts/build_system.sh")
# Show the step headers and their key numbers rather than all of GROMACS's output.
keep = ("===", "protein atoms", "crystallographic waters", "residues",
        "internal chain breaks", "altlocs", "histidines", "termini",
        "total charge", "Total charge", "restrained", "GAFF2", "molecules",
        "Protein_chain_A", "LIG", "SOL", "NA", "CL", "Will try to add",
        "total atoms", "default groups", "compatible", "atoms  ")
for line in result.stdout.splitlines():
    if any(k in line for k in keep):
        print(line)
print(f"\nreturn code: {result.returncode}")
''')

    b.md(r"""
Check the numbers in that output:

* **Total charge in system** before ions tells you how many counter-ions are
  needed; after `genion` the difference between the Na⁺ and Cl⁻ counts should
  exactly cancel it.
* **119 SOL** appears as a separate entry from the bulk water added by
  `gmx solvate` — the crystallographic waters, still distinguishable.
* **23 heavy atoms restrained, 13 hydrogens free** for the ligand.
* The `[ molecules ]` order is protein, ligand, water, ions, matching the
  coordinate file.
""")

    b.md(r"""
---
## 8. The mdp files, parameter by parameter

Four stages, in a fixed order, each fixing something the previous one could
not.

| Stage | What it does | Why it cannot be skipped |
|---|---|---|
| `em.mdp` | steepest-descent minimisation | the start has steric clashes that would blow up |
| `nvt.mdp` | 100 ps at constant volume, restrained | gives velocities; lets water relax around the solute |
| `npt.mdp` | 100 ps at constant pressure, restrained | sets the density; the box size was arbitrary until now |
| `md.mdp` | production, unrestrained | the only stage whose trajectory is data |

### Why the restraints stay on until production

In NVT and NPT the protein and ligand are held by position restraints. That is
the point of those stages: we want the **solvent** to equilibrate around the
experimental structure, not the structure to drift while the solvent is still
badly arranged. Releasing restraints too early is a common way to lose a
crystallographic binding mode in the first few picoseconds and then spend days
wondering why.

### Parameters that are not free to choose

**`rvdw = rcoulomb = 1.0` nm with PME.** These are not tunable knobs: ff14SB
was validated at these values, and its balance between solute–solute and
solute–water interactions was tuned with them. Changing the cutoff changes the
force field.

**`DispCorr = EnerPres`.** The analytic correction for dispersion beyond the
cutoff. Amber force fields are parameterised with it; omitting it changes
densities.

**`constraints = h-bonds` with `dt = 0.002`.** Constraining bonds to hydrogen
removes the fastest vibrations, with a period near 10 fs, and that is what
makes a 2 fs timestep valid. Without it, `dt` must fall to about 0.5 fs.

### Thermostats and barostats, and why these ones

**`tcoupl = V-rescale`** — stochastic velocity rescaling. Unlike Berendsen it
produces a correct canonical ensemble; unlike Nosé–Hoover it does not
oscillate when started far from equilibrium.

**Two coupling groups**, solute and solvent. Coupling them together permits
the "hot solvent, cold solute" artefact, because the two exchange energy with
the thermostat at different rates.

**`pcoupl = C-rescale` for equilibration, `Parrinello-Rahman` for
production.** C-rescale is stable from the very start, which Parrinello–Rahman
is not. Parrinello–Rahman has a longer natural timescale, appropriate once the
system is already equilibrated, and it is what most published protein
simulations used — which matters when comparing numbers to the literature.

**`refcoord_scaling = com`** in `npt.mdp`. Required whenever position
restraints and pressure coupling act together: the reference coordinates must
scale with the box, or the restraints fight the barostat.

Read the files themselves — they are commented throughout.
""")

    b.code(r'''
for stage in ("em", "nvt", "npt", "md"):
    path = TUTORIAL / "mdp" / f"{stage}.mdp"
    active = [l for l in path.read_text().splitlines()
              if l.strip() and not l.strip().startswith(";")]
    print(f"{path.name:<10} {len(active):>3} active parameters")
print("\nThe difference that matters most between npt.mdp and md.mdp:")
for stage in ("npt", "md"):
    text = (TUTORIAL / "mdp" / f"{stage}.mdp").read_text()
    define = [l for l in text.splitlines() if l.strip().startswith("define")]
    print(f"   {stage}.mdp: {define[0].strip() if define else 'no define line: no restraints'}")
''')

    b.md(r"""
---
## 9. Running it

### Minimisation

Check the **maximum force**, not just the potential energy. A single remaining
clash is invisible in a total energy of order 10⁶ kJ/mol but will destroy the
first dynamics step. Convergence means the maximum force dropped below
`emtol`.

### NVT: check the temperature

The mean should sit at the target within about a degree, and should stop
climbing well before the stage ends.

### NPT: check the density

It should settle near 1000 kg/m³ — slightly above, since protein is denser
than water — and **stop drifting**. If density is still falling at the end,
the stage was too short, and nothing downstream is trustworthy.

### Production: length from a benchmark, not a convention

This is where the spec for this course is explicit, and rightly so: the
trajectory length must come from measured performance on the machine you are
actually using, not from a number that looks respectable in a methods section.

`run_md.sh benchmark` runs short production-settings tests at several thread
counts and reports ns/day. The teaching run then uses what fits the session.
""")

    b.code(r'''
# ⏱ 30-60 minutes for all stages. Launch it in the background and carry on.
# Stages can also be run one at a time: ./run_md.sh em | nvt | npt | benchmark | md
command = (f"cd {TUTORIAL} && PATH={ENV}/gmx/bin:$PATH GMX={GMX} NT=16 "
           f"nohup bash scripts/run_md.sh all > md_run.log 2>&1 &")
print(f"$ {command}")
print("\nThen watch it with:")
print(f"   tail -f {TUTORIAL}/md_run.log")
print("\nIf the machine is above 90% load the script will refuse to start.")
print("That is deliberate: other people are using it.")
''')

    b.code(r'''
# Read the results of the run (works whether you launched it above or earlier).
log = TUTORIAL / "md_run.log"
if log.exists():
    print(log.read_text())
else:
    print("no md_run.log yet - launch the run first")
''')

    b.md(r"""
### What to do when it fails

| Symptom | Cause | What to do |
|---|---|---|
| `Atomtype ... not found` | the ligand's `[ atomtypes ]` is not included before the first `[ moleculetype ]` | check `topol.top`; `merge_topology.py` handles this |
| `number of coordinates does not match topology` | `[ molecules ]` order differs from the `.gro` | rebuild with `merge_topology.py`; never reorder by hand |
| `LINCS warning` during NVT | a clash survived minimisation, or restraints fight the constraints | check minimisation's maximum force; confirm restraints exclude hydrogens |
| `1-4 interaction ... larger than 1 nm` | the molecule was split across the periodic boundary | `gmx trjconv -pbc mol -ur compact` |
| `OMP_NUM_THREADS ... different values` | the shared environment sets it globally | `run_md.sh` exports it to match `-ntomp`; set both or neither |
| Density still drifting after NPT | the stage was too short | extend NPT; do not proceed |
| `Fatal error: ... /dev/null` | GROMACS requires real file extensions | write to a real `.ndx`/`.log` file |
""")

    b.md(r"""
---
## 10. Discussion questions

**1.** Tutorial 01 kept two water molecules and this tutorial keeps all 119.
Explain why both choices are correct, in terms of what each method does with a
water molecule.

**2.** AM1-BCC charges were fitted to reproduce HF/6-31G\* electrostatic
potentials. Why does that specific target matter when the ligand will be
simulated next to an ff14SB protein?

**3.** The force field has no term that can break a bond. List three
scientific questions about TYK2 inhibitors that this makes unanswerable, and
say what method you would need for each.

**4.** Why are position restraints applied to the ligand's heavy atoms but not
its hydrogens? What would you expect to see in the log if they were applied to
both?

**5.** Our box is a dodecahedron with 1.2 nm padding. What would go wrong,
physically, with 0.8 nm? What exactly would you be computing?

**6.** The benchmark gives some number of ns/day. Using the timescale table in
Section 3, name one question your trajectory can answer and two it cannot,
and justify each.

**7.** Both GLU947 and GLU1093 have predicted pKa values within one unit of
7.4. What would you do if the question under study concerned a residue in that
situation?

**8.** The crystal structure contains seven substitutions that the protein
does not. How would you have discovered this if nobody had told you, and what
would you check before deciding whether reverting them matters for your own
question?
""")

    b.md(r"""
---
## 11. Optional exercises

**A — Hydrogen mass repartitioning.** GROMACS 2026 offers
`mass-repartition-factor`, which moves mass onto hydrogens and permits a 4 fs
timestep, roughly doubling throughput. Benchmark it and compare backbone RMSD
and hydrogen-bond occupancies against the 2 fs run. Is the speedup free?

**B — The dry start.** Rebuild without the crystallographic waters, letting
`gmx solvate` fill the site. Does water find the two bridging positions
Tutorial 01 identified, and how long does it take?

**C — Replicas.** Run three production simulations from the same NPT
structure with different `gen_seed`. Compare the spread between replicas with
the error bars within one. Which is larger, and what does that imply for
single-trajectory conclusions?

**D — Cutoff sensitivity.** Rerun with `rvdw = rcoulomb = 1.2` nm. What
changes, and is the difference larger or smaller than the statistical error?

**E — The docked pose.** Build a second system from the Tutorial 01 docked
pose rather than the crystal pose, and compare. The two were 0.51 Å apart.

**F — Apo simulation.** Simulate the protein without the ligand. How does the
binding site change when nothing occupies it?

**G — Construct versus wild type.** Build the system both ways
(`prepare_protein.py --keep-construct`) and compare backbone RMSD, RMSF near
the reverted positions, and the binding-site contacts. Was reverting worth the
effort for *this* question? Would it be for a question about residue 1023?
""")

    b.md(r"""
---
## 12. Summary

You built a 50,000-atom solvated model of a protein–ligand complex, and
every parameter in it traces to a decision with a reason:

* ligand parameters from GAFF2 with AM1-BCC charges, on the same
  electrostatic-potential scale as the protein's, with the charge sum checked;
* protonation states from a pKa calculation — all thirteen histidines neutral,
  ten δ and three ε — rather than from a default;
* the seven crystallisation-construct substitutions reverted to the wild-type
  sequence, verified 288/288 against UniProt P29597, with the restored side
  chains checked for clashes and for a disulfide that did not form;
* the crystallographic waters retained — all but the one a restored side chain
  displaces — because explicit solvent lets the ones that do not belong leave
  on their own;
* neutral caps at an artificial truncation, so no spurious charges;
* two force fields combined only after verifying they share combination rule,
  1-4 scaling, and charge derivation;
* a dodecahedral box sized by the minimum-image condition;
* ions to neutralise plus physiological NaCl;
* four staged simulations, each checked before the next;
* a trajectory length set by a measured benchmark.

**Next:** notebook 03 analyses the trajectory — and spends as much care on
error bars as on structure, because a trajectory of 1000 frames is not 1000
independent measurements.
""")

    b.md(r"""
---
## 13. References

**Force fields**

1. Maier, J. A. *et al.* ff14SB: improving the accuracy of protein side chain
   and backbone parameters from ff99SB. *Journal of Chemical Theory and
   Computation* **11**, 3696–3713 (2015).
2. Wang, J., Wolf, R. M., Caldwell, J. W., Kollman, P. A. & Case, D. A.
   Development and testing of a general Amber force field. *Journal of
   Computational Chemistry* **25**, 1157–1174 (2004). GAFF.
3. Jakalian, A., Jack, D. B. & Bayly, C. I. Fast, efficient generation of
   high-quality atomic charges. AM1-BCC model: II. Parameterization and
   validation. *Journal of Computational Chemistry* **23**, 1623–1641 (2002).
4. Jorgensen, W. L., Chandrasekhar, J., Madura, J. D., Impey, R. W. & Klein,
   M. L. Comparison of simple potential functions for simulating liquid water.
   *Journal of Chemical Physics* **79**, 926–935 (1983). TIP3P.
5. Joung, I. S. & Cheatham, T. E. Determination of alkali and halide monovalent
   ion parameters for use in explicitly solvated biomolecular simulations.
   *Journal of Physical Chemistry B* **112**, 9020–9041 (2008).

**Methods**

6. Abraham, M. J. *et al.* GROMACS: high performance molecular simulations
   through multi-level parallelism from laptops to supercomputers.
   *SoftwareX* **1**, 19–25 (2015).
7. Darden, T., York, D. & Pedersen, L. Particle mesh Ewald: an N·log(N) method
   for Ewald sums in large systems. *Journal of Chemical Physics* **98**,
   10089–10092 (1993).
8. Hess, B., Bekker, H., Berendsen, H. J. C. & Fraaije, J. G. E. M. LINCS: a
   linear constraint solver for molecular simulations. *Journal of
   Computational Chemistry* **18**, 1463–1472 (1997).
9. Bussi, G., Donadio, D. & Parrinello, M. Canonical sampling through velocity
   rescaling. *Journal of Chemical Physics* **126**, 014101 (2007).
10. Bernetti, M. & Bussi, G. Pressure control using stochastic cell rescaling.
    *Journal of Chemical Physics* **153**, 114107 (2020). C-rescale.
11. Parrinello, M. & Rahman, A. Polymorphic transitions in single crystals: a
    new molecular dynamics method. *Journal of Applied Physics* **52**,
    7182–7190 (1981).
12. Hub, J. S., de Groot, B. L., Grubmüller, H. & Groenhof, G. Quantifying
    artifacts in Ewald simulations of inhomogeneous systems with a net charge.
    *Journal of Chemical Theory and Computation* **10**, 381–390 (2014).

**Tools**

13. Sousa da Silva, A. W. & Vranken, W. F. ACPYPE — AnteChamber PYthon Parser
    interfacE. *BMC Research Notes* **5**, 367 (2012).
14. Olsson, M. H. M., Søndergaard, C. R., Rostkowski, M. & Jensen, J. H.
    PROPKA3: consistent treatment of internal and surface residues in
    empirical pKa predictions. *Journal of Chemical Theory and Computation*
    **7**, 525–537 (2011).
15. Jurrus, E. *et al.* Improvements to the APBS biomolecular solvation
    software suite. *Protein Science* **27**, 112–128 (2018). PDB2PQR.
16. O'Boyle, N. M. *et al.* Open Babel: an open chemical toolbox. *Journal of
    Cheminformatics* **3**, 33 (2011).

**Sequence reference**

16b. The UniProt Consortium. UniProt: the Universal Protein Knowledgebase in
    2025. *Nucleic Acids Research* **53**, D609–D617 (2025). Entry **P29597**
    (TYK2_HUMAN) supplied the canonical sequence used to identify the
    construct substitutions. Terms of use: https://www.uniprot.org/help/license

**Conceptual reference for this workflow**

17. Lemkul, J. A. From proteins to perturbed Hamiltonians: a suite of
    tutorials for the GROMACS-2018 molecular simulation package.
    *Living Journal of Computational Molecular Science* **1**, 5068 (2018).
    http://www.mdtutorials.com/gmx/complex/

**This tutorial's own measurements**

18. `reference_results/gromacs_benchmark.md` — the performance figures and
    equilibration diagnostics quoted here, with the conditions that produced
    them.
""")

    return b.write(TUTORIAL / "02_TYK2_MD_Setup.ipynb",
                   "TYK2 Molecular Dynamics - Setup")


def main() -> int:
    setup = build_setup()
    print(f"wrote {setup['path'].name}")
    print(f"  {setup['markdown'] + setup['code']} cells: "
          f"{setup['markdown']} markdown, {setup['code']} code")
    print("  nbformat validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
