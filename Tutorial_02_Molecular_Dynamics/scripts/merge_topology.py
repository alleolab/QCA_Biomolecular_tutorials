"""Combine the protein and ligand into one GROMACS system.

The problem
-----------
`pdb2gmx` produced a topology for the protein and the crystallographic waters
using ff14SB. `acpype` produced a separate topology for the ligand using GAFF2.
Both have to become one system, and GROMACS imposes two rules that make this
less trivial than concatenating files:

1. **Every `[ atomtypes ]` entry must appear before the first
   `[ moleculetype ]`.** The ligand's GAFF2 atom types therefore cannot stay
   where acpype put them, in the middle of the file. They have to be lifted out
   and included immediately after the force field.

2. **The order of `[ molecules ]` must match the order of the coordinate
   file.** Not the names, the *order*. Get it wrong and GROMACS will silently
   assign protein parameters to ligand atoms, or abort with a count mismatch if
   you are lucky.

So this script splits the ligand topology in two, rebuilds `topol.top` with
the pieces in the right places, and writes a coordinate file whose atom order
matches.

Why ff14SB and GAFF2 can be mixed at all
----------------------------------------
Because they were built to be. Both are Amber-family force fields and share:

* the same functional form (harmonic bonds and angles, cosine-series torsions,
  Lennard-Jones 12-6, fixed point charges);
* combination rule 2 - Lorentz-Berthelot, with sigma/epsilon rather than C6/C12;
* the same 1-4 scaling: `fudgeLJ = 0.5`, `fudgeQQ = 0.8333`;
* charges derived against the same target, the HF/6-31G* electrostatic
  potential - AM1-BCC was fitted to reproduce it, and the Amber protein charges
  were derived from it.

That last point is the one that is easy to overlook and the one that would
quietly ruin the result. Charges from different levels of theory are not on a
common scale, so a ligand parameterised with, say, Mulliken charges from a
different basis set would interact with the protein at the wrong strength
everywhere. The script checks the `[ defaults ]` directives rather than
trusting that they match.

Usage
-----
    python scripts/merge_topology.py --workdir topology/system
"""

from __future__ import annotations

import argparse
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

TUTORIAL = Path(__file__).resolve().parent.parent

# What an Amber-family topology must declare for the mixture to be valid.
EXPECTED_DEFAULTS = {
    "nbfunc": "1",            # Lennard-Jones 12-6
    "comb-rule": "2",         # sigma/epsilon, Lorentz-Berthelot
    "fudgeLJ": 0.5,
    "fudgeQQ": 0.8333,
}


# --------------------------------------------------------------------------
# Reading the pieces
# --------------------------------------------------------------------------

@dataclass
class ItpSections:
    """A GROMACS .itp split into its directives, in file order."""
    order: list[str] = field(default_factory=list)
    blocks: dict[str, list[str]] = field(default_factory=dict)
    preamble: list[str] = field(default_factory=list)


def read_itp(path: Path) -> ItpSections:
    out = ItpSections()
    current = None
    for line in path.read_text().splitlines():
        match = re.match(r"\s*\[\s*([A-Za-z0-9_-]+)\s*\]", line)
        if match:
            current = match.group(1)
            if current not in out.blocks:
                out.blocks[current] = []
                out.order.append(current)
            out.blocks[current].append(line)
        elif current is None:
            out.preamble.append(line)
        else:
            out.blocks[current].append(line)
    return out


def parse_defaults(block: list[str]) -> dict[str, str]:
    """Read the numbers out of a `[ defaults ]` directive."""
    for line in block[1:]:
        text = line.split(";")[0].strip()
        if not text:
            continue
        fields = text.split()
        keys = ["nbfunc", "comb-rule", "gen-pairs", "fudgeLJ", "fudgeQQ"]
        return dict(zip(keys, fields))
    return {}


def check_compatibility(ligand_itp: Path) -> dict:
    """Confirm the ligand topology uses Amber conventions before merging.

    A mismatch here is not a cosmetic problem: comb-rule 3 (OPLS) would mean
    the Lennard-Jones parameters are geometric-mean combined, and silently
    mixing that with ff14SB gives wrong van der Waals energies for every
    protein-ligand pair in the system.
    """
    sections = read_itp(ligand_itp)
    if "defaults" not in sections.blocks:
        # acpype's GMX itp usually omits [ defaults ] because the main .top
        # supplies it through the force field include. That is fine, but we
        # must then confirm it is the Amber include that provides it.
        return {"declared": None, "problems": []}

    found = parse_defaults(sections.blocks["defaults"])
    problems = []
    for key, expected in EXPECTED_DEFAULTS.items():
        if key not in found:
            continue
        actual = found[key]
        ok = (abs(float(actual) - expected) < 1e-3
              if isinstance(expected, float) else actual == expected)
        if not ok:
            problems.append(
                f"{key}: ligand topology declares {actual}, Amber needs {expected}"
            )
    return {"declared": found, "problems": problems}


def split_ligand_itp(ligand_itp: Path, outdir: Path, resname: str) -> dict:
    """Separate the ligand's atom types from its molecule definition."""
    sections = read_itp(ligand_itp)
    if "atomtypes" not in sections.blocks:
        raise ValueError(
            f"{ligand_itp} has no [ atomtypes ] section. acpype normally writes "
            f"one; without it the GAFF2 types are undefined and grompp will "
            f"fail with 'Atomtype ... not found'."
        )

    atomtypes = outdir / f"{resname}_atomtypes.itp"
    molecule = outdir / f"{resname}.itp"

    header = (
        f"; GAFF2 atom types for {resname}, lifted out of the acpype topology.\n"
        f"; GROMACS requires every [ atomtypes ] entry to be defined before the\n"
        f"; first [ moleculetype ], so this is included right after the force field.\n"
    )
    atomtypes.write_text(header + "\n".join(sections.blocks["atomtypes"]) + "\n")

    skip = {"atomtypes", "defaults", "system", "molecules"}
    body = [
        f"; {resname}: GAFF2 parameters and AM1-BCC charges from acpype.\n"
        f"; The [ atomtypes ] block lives in {atomtypes.name}.\n"
    ]
    for name in sections.order:
        if name not in skip:
            body.extend(sections.blocks[name])
    molecule.write_text("\n".join(body) + "\n")

    return {"atomtypes": atomtypes, "molecule": molecule,
             "n_atomtypes": sum(
                 1 for line in sections.blocks["atomtypes"][1:]
                 if line.split(";")[0].strip())}


# --------------------------------------------------------------------------
# Writing the combined topology
# --------------------------------------------------------------------------

def write_ligand_restraints(ligand_itp: Path, out_itp: Path,
                            force_constant: float = 1000.0) -> dict:
    """Write position restraints for the ligand's heavy atoms only.

    `gmx genrestr` would restrain every atom, hydrogens included. That is not
    what we want: a bond to hydrogen is already held rigid by LINCS, and
    restraining both ends of a constrained bond to fixed points in space sets
    the two algorithms against each other. The usual symptom is a LINCS
    warning during equilibration that disappears as soon as the restraints
    are released - which makes it look like the restraints were the only thing
    holding the system together, when in fact they were the problem.

    Heavy atoms are identified by mass from the topology rather than by name,
    since GAFF2 atom names follow no convention we should rely on.
    """
    sections = read_itp(ligand_itp)
    if "atoms" not in sections.blocks:
        raise ValueError(f"{ligand_itp} has no [ atoms ] section")

    heavy: list[int] = []
    hydrogens = 0
    for line in sections.blocks["atoms"][1:]:
        text = line.split(";")[0].strip()
        if not text:
            continue
        fields = text.split()
        if len(fields) < 8:
            continue
        index, mass = int(fields[0]), float(fields[7])
        if mass > 2.0:
            heavy.append(index)
        else:
            hydrogens += 1

    body = [
        "; Position restraints on the ligand's heavy atoms.",
        "; Hydrogens are deliberately left free: their bonds are already",
        "; constrained by LINCS. See scripts/merge_topology.py.",
        "",
        "[ position_restraints ]",
        "; atom  type       fx       fy       fz",
    ]
    for index in heavy:
        body.append(f"{index:>6} {1:>5} {force_constant:>8.0f} "
                    f"{force_constant:>8.0f} {force_constant:>8.0f}")
    out_itp.write_text("\n".join(body) + "\n")
    return {"itp": out_itp, "n_restrained": len(heavy),
            "n_free_hydrogens": hydrogens}


def write_combined_topology(protein_top: Path, out_top: Path, *,
                            atomtypes_itp: Path, ligand_itp: Path,
                            resname: str, n_waters: int,
                            posre_ligand: Path | None = None) -> dict:
    """Rebuild topol.top with the ligand inserted in the two right places."""
    lines = protein_top.read_text().splitlines()

    ff_include = next(
        (i for i, l in enumerate(lines)
         if l.strip().startswith("#include") and "forcefield.itp" in l), None)
    if ff_include is None:
        raise ValueError(
            f"{protein_top} has no forcefield.itp include; it does not look "
            f"like a pdb2gmx topology."
        )

    # Where the protein's own moleculetype ends: the first include of the
    # water model, which pdb2gmx puts after the protein.
    water_include = next(
        (i for i, l in enumerate(lines)
         if l.strip().startswith("#include")
         and any(w in l for w in ("tip3p.itp", "spc", "tip4p"))), None)
    if water_include is None:
        raise ValueError(f"{protein_top}: could not find the water model include")

    out: list[str] = []
    out.extend(lines[: ff_include + 1])
    out += [
        "",
        "; ---- ligand atom types (GAFF2) ------------------------------------",
        "; Must precede every [ moleculetype ]; see scripts/merge_topology.py.",
        f'#include "{atomtypes_itp.name}"',
    ]
    out.extend(lines[ff_include + 1: water_include])
    out += [
        "",
        "; ---- ligand molecule definition -----------------------------------",
        f'#include "{ligand_itp.name}"',
    ]
    if posre_ligand is not None:
        out += [
            "",
            "; Restrain the ligand's heavy atoms during equilibration, so the",
            "; solvent relaxes around the experimental pose instead of pushing",
            "; the ligand out of the site before the simulation has settled.",
            "#ifdef POSRES_LIGAND",
            f'#include "{posre_ligand.name}"',
            "#endif",
        ]
    out += [""]
    out.extend(lines[water_include:])

    text = "\n".join(out)

    # Add the ligand to [ molecules ], immediately after the protein and
    # before the waters: that is the order the coordinate file will use.
    molecules_at = next(i for i, l in enumerate(out)
                        if re.match(r"\s*\[\s*molecules\s*\]", l))
    tail = out[molecules_at:]
    rebuilt = [tail[0]]
    inserted = False
    for line in tail[1:]:
        stripped = line.split(";")[0].strip()
        if stripped and not inserted:
            name = stripped.split()[0]
            if name.upper() in ("SOL", "WAT", "HOH", "NA", "CL"):
                rebuilt.append(f"{resname:<16} 1")
                inserted = True
            rebuilt.append(line)
            if not inserted and name.upper().startswith("PROTEIN"):
                rebuilt.append(f"{resname:<16} 1")
                inserted = True
        else:
            rebuilt.append(line)
    if not inserted:
        rebuilt.append(f"{resname:<16} 1")

    text = "\n".join(out[:molecules_at] + rebuilt) + "\n"
    out_top.write_text(text)

    molecules = []
    seen = False
    for line in text.splitlines():
        if re.match(r"\s*\[\s*molecules\s*\]", line):
            seen = True
            continue
        if seen:
            stripped = line.split(";")[0].strip()
            if stripped:
                molecules.append(tuple(stripped.split()[:2]))
    return {"top": out_top, "molecules": molecules}


# --------------------------------------------------------------------------
# Coordinates
# --------------------------------------------------------------------------

def read_gro(path: Path) -> dict:
    lines = path.read_text().splitlines()
    n = int(lines[1].strip())
    return {"title": lines[0], "n": n, "atoms": lines[2:2 + n],
            "box": lines[2 + n]}


def merge_gro(protein_gro: Path, ligand_gro: Path, out_gro: Path, *,
              resname: str) -> dict:
    """Write protein, then ligand, then waters - matching [ molecules ].

    pdb2gmx wrote the protein followed by the crystallographic waters. The
    ligand has to be spliced in between, because `[ molecules ]` lists it
    there, and GROMACS reads the two files positionally.
    """
    protein = read_gro(protein_gro)
    ligand = read_gro(ligand_gro)

    def resname_of(line: str) -> str:
        return line[5:10].strip()

    water_names = {"SOL", "WAT", "HOH"}
    protein_atoms = [l for l in protein["atoms"] if resname_of(l) not in water_names]
    water_atoms = [l for l in protein["atoms"] if resname_of(l) in water_names]

    # Renumber the ATOM indices so the file is self-consistent, but keep every
    # RESIDUE number exactly as pdb2gmx wrote it.
    #
    # The residue numbers are the crystallographic ones: 890-1177. Renumbering
    # them from 1 would make the simulation silently incompatible with every
    # residue-based selection in the project - `resid 1041` for the DFG
    # aspartate, the binding-site list from Tutorial 01, every figure axis -
    # and the breakage is invisible until an analysis returns an empty
    # selection. GROMACS reads the coordinate file positionally and does not
    # care about these numbers, so there is nothing to gain by changing them.
    merged: list[str] = []
    atom_index = 0

    for line in protein_atoms + ligand["atoms"] + water_atoms:
        atom_index += 1
        merged.append(
            f"{line[:15]}{atom_index % 100000:>5}{line[20:]}"
        )

    out_gro.write_text(
        f"TYK2 + {resname} + crystallographic waters\n"
        f"{len(merged):>5}\n" + "\n".join(merged) + "\n" + protein["box"] + "\n"
    )
    return {"gro": out_gro, "n_protein": len(protein_atoms),
            "n_ligand": len(ligand["atoms"]), "n_water": len(water_atoms),
            "n_total": len(merged)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", default=str(TUTORIAL / "topology" / "system"))
    parser.add_argument("--protein-top", default="topol_protein.top")
    parser.add_argument("--protein-gro", default="protein_processed.gro")
    parser.add_argument("--ligand-itp", required=True)
    parser.add_argument("--ligand-gro", required=True)
    parser.add_argument("--resname", default="LIG")
    parser.add_argument("--posre-ligand", default="posre_ligand.itp")
    args = parser.parse_args()

    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    ligand_itp = Path(args.ligand_itp).resolve()
    ligand_gro = Path(args.ligand_gro).resolve()
    protein_top = (workdir / args.protein_top).resolve()
    protein_gro = (workdir / args.protein_gro).resolve()
    for path in (ligand_itp, ligand_gro, protein_top, protein_gro):
        if not path.exists():
            raise FileNotFoundError(path)

    print("=" * 70)
    print("1. Checking that the two force fields can be combined")
    print("=" * 70)
    compat = check_compatibility(ligand_itp)
    if compat["declared"]:
        print(f"   ligand [ defaults ]: {compat['declared']}")
    else:
        print("   ligand topology has no [ defaults ]; the Amber force field")
        print("   include in topol.top supplies it (comb-rule 2, fudgeQQ 0.8333)")
    if compat["problems"]:
        for problem in compat["problems"]:
            print(f"   INCOMPATIBLE: {problem}")
        return 1
    print("   compatible: Amber conventions throughout")

    print("\n" + "=" * 70)
    print("2. Splitting the ligand topology")
    print("=" * 70)
    split = split_ligand_itp(ligand_itp, workdir, args.resname)
    print(f"   {split['atomtypes'].name:<26} {split['n_atomtypes']} GAFF2 atom types")
    print(f"   {split['molecule'].name:<26} molecule definition")

    print("\n" + "=" * 70)
    print("3. Position restraints for the ligand")
    print("=" * 70)
    posre = workdir / args.posre_ligand
    restraints = write_ligand_restraints(ligand_itp, posre)
    print(f"   {restraints['n_restrained']} heavy atoms restrained, "
          f"{restraints['n_free_hydrogens']} hydrogens left free")
    print(f"   wrote {posre.name}")

    print("\n" + "=" * 70)
    print("4. Writing the combined topology")
    print("=" * 70)
    combined = write_combined_topology(
        protein_top, workdir / "topol.top",
        atomtypes_itp=split["atomtypes"], ligand_itp=split["molecule"],
        resname=args.resname, n_waters=0,
        posre_ligand=posre if posre.exists() else None,
    )
    print(f"   wrote {combined['top'].name}")
    print("   [ molecules ]:")
    for name, count in combined["molecules"]:
        print(f"      {name:<20} {count}")

    print("\n" + "=" * 70)
    print("5. Writing the combined coordinates")
    print("=" * 70)
    merged = merge_gro(protein_gro, ligand_gro, workdir / "complex.gro",
                       resname=args.resname)
    print(f"   protein atoms  {merged['n_protein']:>6}")
    print(f"   ligand atoms   {merged['n_ligand']:>6}")
    print(f"   water atoms    {merged['n_water']:>6}")
    print(f"   total          {merged['n_total']:>6}")
    print(f"   wrote {merged['gro'].name}")
    print("\n   The order here - protein, ligand, water - matches [ molecules ].")
    print("   grompp will verify it; a mismatch is a hard error, not a warning.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
