# The built system, step by step

These are the files `scripts/build_system.sh` produced for the reference
system, kept so the build can be read and shown without running it. They are
outputs, not inputs: `build_system.sh` regenerates all of them from the
crystal structure and the force field.

The inputs are Tutorial 01's, not duplicated here — `prepare_protein.py` and
`prepare_ligand.py` read `../../Tutorial_01_Docking/data/4GIH.pdb` and
`tyk2_ligands.sdf`. The two tutorials deliberately model the same system from
the same coordinates, so that what Tutorial 01 predicted can be checked
against what Tutorial 02 simulates.

Read them in the order the script makes them — each one is the input to the
next, and the interesting mistakes are visible in the hand-off between steps.

## 1. Protein and crystallographic waters

| file | |
|---|---|
| `system/protein_waters.pdb` | the 118 crystallographic waters kept, with their 4GIH numbering |
| `system/protein_preparation.json` | what `prepare_protein.py` decided, and why |
| `system/his_answers.txt`, `system/ter_answers.txt` | the answers fed to `pdb2gmx`, so the run is not interactive |

`protein_preparation.json` records the seven construct substitutions reverted
to wild type, the histidine protonation states, and any crystallographic
water displaced by a restored side chain. It is the audit trail for a step
that otherwise leaves no trace.

`protein_waters.pdb` is also used at analysis time, and not only for the
record: it is the only way to recover which simulation water was which
crystallographic one. See `map_crystallographic_waters` in
`scripts/analysis_md.py`.

## 2. Protein topology

| file | |
|---|---|
| `system/protein_processed.gro` | the protein after `pdb2gmx`, hydrogens added |
| `system/topol_protein.top` | ff14SB topology, before the ligand exists |
| `system/posre.itp` | position restraints on protein heavy atoms |
| `system/pdb2gmx.log` | what `pdb2gmx` was asked and what it answered |

## 3. Ligand parameters

| file | |
|---|---|
| `LIG.sdf`, `LIG.mol2` | the ligand as it entered parameterisation |
| `LIG.acpype/` | everything acpype and antechamber produced |
| `LIG.acpype/sqm.out` | the AM1 calculation the BCC charges are derived from |
| `LIG.acpype/LIG_GMX.itp` | acpype's GROMACS topology, before it is split |

`sqm.out` is worth opening at least once. The charges that end up in the
topology are not read off a table: they come from this semi-empirical
calculation plus the bond-charge corrections, and its convergence is
something that can fail.

## 4. Merging the two force fields

| file | |
|---|---|
| `system/LIG_atomtypes.itp` | the GAFF2 atom types, lifted out |
| `system/LIG.itp` | the ligand molecule definition, with its types removed |
| `system/posre_ligand.itp` | restraints on the ligand's heavy atoms only |
| `system/complex.gro` | protein, then ligand, then crystallographic waters |
| `system/topol.top` | the combined topology |

Two things to look at here, both of which have broken this system before and
are now covered by `tests/test_merge_topology.py`.

**The split.** GROMACS requires every `[ atomtypes ]` entry to be defined
before the first `[ moleculetype ]`, so the types cannot stay inside the
ligand's own `.itp`. Compare `LIG.acpype/LIG_GMX.itp` with the pair
`LIG_atomtypes.itp` and `LIG.itp` to see exactly what moved.

**The numbering.** Open `complex.gro` and look at the first column: it starts
at **890**, not at 1. That is the crystallographic numbering, and keeping it
is what lets `resid 1041` select the DFG aspartate and the binding-site list
from Tutorial 01 mean anything. An earlier version of the merge renumbered
from 1, and every residue-based selection downstream returned nothing without
raising an error.

Also open the end of `topol.top`:

```
[ molecules ]
Protein_chain_A     1
LIG              1
SOL               118
SOL         14915
NA               50
CL               46
```

Two `SOL` blocks, not one. The first 118 are the crystallographic waters, the
rest came from `gmx solvate`. GROMACS reads coordinates positionally, so that
order is also the order of atoms in the `.gro` — which is how the
crystallographic waters remain identifiable at all.

## 5–7. Box, solvent, ions

| file | |
|---|---|
| `system/boxed.gro` | after `editconf`: the box, before any solvent |
| `system/solvated.gro` | after `solvate`: TIP3P added |
| `system/solvated_ions.gro` | after `genion`: 50 Na⁺ and 46 Cl⁻, the structure the simulation starts from |
| `system/genion.log`, `system/make_ndx.log`, `system/groups_probe.log` | the decisions those steps made |

`solvated_ions.gro` is the one to load in a viewer if you want to see what is
actually being simulated: 49,891 atoms, of which 45,195 are solvent and ions.

## What is deliberately not here

`.tpr` files and `index.ndx` are regenerable in seconds and add several
megabytes of binary or index data; `grompp` and `make_ndx` rebuild them.
`LIG.pkl` is acpype's internal state. GROMACS backup files (`#topol.top.1#`
and the like) are noise.

The trajectories are not here either — `md_whole.xtc` alone is 182 MB. See
the main `README.md` for how to obtain them, and `scripts/export_trajectory.py`
for the viewing bundle built from them.
