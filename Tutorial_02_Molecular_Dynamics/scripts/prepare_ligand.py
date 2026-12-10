"""Generate GAFF2/AM1-BCC parameters for the TYK2 ligand, in GROMACS format.

Why a ligand needs this at all
------------------------------
A protein force field such as ff14SB covers twenty amino acids and a handful of
caps. It knows nothing about a dichlorobenzamide. Every bond, angle, torsion,
Lennard-Jones radius and partial charge of the ligand has to come from
somewhere, and that somewhere is a *general* force field - here GAFF2, the
General Amber Force Field, which assigns parameters by atom type and chemical
environment.

Charges are the part that cannot be looked up. GAFF2 supplies bonded and
Lennard-Jones parameters but not partial charges, because charges depend on the
specific molecule. We use **AM1-BCC**: a fast semi-empirical AM1 calculation
gives Mulliken charges, then bond-charge corrections (BCC) are applied, which
were fitted to reproduce charges from the HF/6-31G* electrostatic potential.
That target is deliberate - it is the same level of theory the Amber protein
charges were derived at, so ligand and protein charges are on the same scale.

Chain of tools
--------------
    RDKit        build the 3D structure with hydrogens, keeping the crystal pose
    Open Babel   SDF -> MOL2, carrying bond orders across
    antechamber  AM1-BCC charges + GAFF2 atom types        (via acpype)
    parmchk2     fill any missing parameters               (via acpype)
    acpype       write the result as GROMACS .itp/.top/.gro

Run from the Tutorial_02 directory:

    python scripts/prepare_ligand.py
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

TUTORIAL = Path(__file__).resolve().parent.parent
TUTORIAL_01 = TUTORIAL.parent / "Tutorial_01_Docking"


# --------------------------------------------------------------------------
# Step 1: the 3D structure
# --------------------------------------------------------------------------

def build_ligand_sdf(out_sdf: Path, *, ligand_name: str = "ejm_46",
                     resname: str = "LIG") -> dict:
    """Write the ligand in its crystallographic pose, with hydrogens.

    The heavy-atom coordinates come from the 4GIH crystal structure, so the
    simulation starts from a measured geometry rather than a model. Hydrogen
    positions are generated - they were never observed at 2.00 Å resolution -
    and the whole molecule is then relaxed with hydrogens only free to move,
    which fixes bond lengths to hydrogen without disturbing the measured
    heavy-atom frame.
    """
    sys.path.insert(0, str(TUTORIAL_01 / "scripts"))
    import structures as st
    from rdkit import Chem
    from rdkit.Chem import AllChem

    crystal = TUTORIAL_01 / "data" / "4GIH.pdb"
    ligands_sdf = TUTORIAL_01 / "data" / "tyk2_ligands.sdf"
    for path in (crystal, ligands_sdf):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Run Tutorial 01's scripts/fetch_data.py first."
            )

    template = next(
        Chem.RemoveHs(m) for m in Chem.SDMolSupplier(str(ligands_sdf))
        if m is not None and m.GetProp("_Name") == ligand_name
    )
    mol = st.crystal_ligand_to_rdkit(crystal, "0X5", template, resseq=1201)

    charge = Chem.GetFormalCharge(mol)
    if charge != 0:
        raise ValueError(
            f"the ligand carries formal charge {charge:+d}. The workflow below "
            f"assumes a neutral ligand; pass -n {charge} to acpype and revisit "
            f"the ion count when neutralising the box."
        )

    # Add hydrogens with coordinates, then relax only the hydrogens.
    mol_h = Chem.AddHs(mol, addCoords=True)
    field = AllChem.MMFFGetMoleculeForceField(
        mol_h, AllChem.MMFFGetMoleculeProperties(mol_h))
    for atom in mol_h.GetAtoms():
        if atom.GetAtomicNum() > 1:
            field.AddFixedPoint(atom.GetIdx())
    field.Minimize(maxIts=2000)

    # Name every atom uniquely: antechamber and GROMACS both need that.
    counts: dict[str, int] = {}
    info_template = mol_h.GetAtomWithIdx(0).GetPDBResidueInfo()
    for atom in mol_h.GetAtoms():
        symbol = atom.GetSymbol().upper()
        counts[symbol] = counts.get(symbol, 0) + 1
        info = Chem.AtomPDBResidueInfo()
        info.SetName(f"{symbol}{counts[symbol]}".ljust(4)[:4])
        info.SetResidueName(resname)
        info.SetResidueNumber(1)
        info.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(info)

    mol_h.SetProp("_Name", resname)
    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(out_sdf))
    writer.write(mol_h)
    writer.close()

    heavy = Chem.RemoveHs(mol_h)
    return {
        "ligand": ligand_name,
        "resname": resname,
        "formula": Chem.rdMolDescriptors.CalcMolFormula(heavy),
        "n_atoms": mol_h.GetNumAtoms(),
        "n_heavy": heavy.GetNumAtoms(),
        "formal_charge": charge,
        "inchikey": Chem.MolToInchiKey(heavy),
        "smiles": Chem.MolToSmiles(heavy),
        "sdf": out_sdf,
    }


# --------------------------------------------------------------------------
# Step 2: SDF -> MOL2
# --------------------------------------------------------------------------

def sdf_to_mol2(sdf: Path, mol2: Path, obabel: str | None = None) -> Path:
    """Convert with Open Babel, which carries the SDF bond orders across.

    Going through a PDB instead would lose them, forcing antechamber to guess
    the bond orders from geometry - the kind of silent error that produces a
    plausible-looking topology for the wrong molecule.
    """
    obabel = obabel or shutil.which("obabel")
    if obabel is None:
        raise RuntimeError(
            "obabel not found. It ships with the tutorial's conda environment; "
            "activate it, or pass --obabel /path/to/obabel."
        )
    proc = subprocess.run(
        [obabel, "-isdf", str(sdf), "-omol2", "-O", str(mol2)],
        capture_output=True, text=True, timeout=600)
    if not mol2.exists() or mol2.stat().st_size == 0:
        raise RuntimeError(
            f"Open Babel failed to write {mol2}\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
    return mol2


# --------------------------------------------------------------------------
# Step 3: acpype
# --------------------------------------------------------------------------

def rename_residue(acpype_dir: Path, resname: str) -> str | None:
    """Give the ligand residue the name we asked for.

    antechamber does not carry a residue name through the MOL2 conversion and
    labels the molecule `UNL` ("unknown ligand"). The name is cosmetic to
    GROMACS - it matches on the `[ moleculetype ]`, which acpype does set
    correctly - but it is not cosmetic to everything downstream: index groups,
    MDAnalysis selections and anything a student types as `resname LIG` all
    key on it. Renaming once here avoids a trail of confusing selections
    later.

    Returns the old name, or None if it was already correct.
    """
    itp = acpype_dir / f"{resname}_GMX.itp"
    gro = acpype_dir / f"{resname}_GMX.gro"

    # Read the current residue name out of the topology's [ atoms ] section.
    old: str | None = None
    lines = itp.read_text().splitlines()
    in_atoms = False
    for line in lines:
        stripped = line.split(";")[0].strip()
        if line.strip().startswith("["):
            in_atoms = "atoms" in line
            continue
        if in_atoms and stripped:
            fields = stripped.split()
            if len(fields) >= 4:
                old = fields[3]
                break
    if old is None or old == resname:
        return None

    out: list[str] = []
    in_atoms = False
    for line in lines:
        if line.strip().startswith("["):
            in_atoms = "atoms" in line
            out.append(line)
            continue
        stripped = line.split(";")[0].strip()
        if in_atoms and stripped:
            # Replace only the residue field, by column, so charges and masses
            # are untouched even if the ligand contains the old name as a
            # substring somewhere else.
            fields = line.split()
            index = line.index(fields[3], line.index(fields[2]) + len(fields[2]))
            line = line[:index] + resname.ljust(len(fields[3])) + \
                line[index + len(fields[3]):]
        out.append(line)
    itp.write_text("\n".join(out) + "\n")

    if gro.exists():
        gro_lines = gro.read_text().splitlines()
        n = int(gro_lines[1].strip())
        for i in range(2, 2 + n):
            row = gro_lines[i]
            if row[5:10].strip() == old:
                gro_lines[i] = row[:5] + resname.ljust(5)[:5] + row[10:]
        gro.write_text("\n".join(gro_lines) + "\n")

    return old


def run_acpype(mol2: Path, workdir: Path, *, charge: int = 0,
               atom_type: str = "gaff2", basename: str = "LIG",
               acpype: str | None = None, timeout: int = 3600) -> dict:
    """Assign GAFF2 types and AM1-BCC charges, and write GROMACS files.

    The AM1 step is the only quantum-mechanical calculation in this tutorial.
    For a molecule this size it takes seconds; for a much larger ligand it is
    the step that would dominate.
    """
    acpype = acpype or shutil.which("acpype")
    if acpype is None:
        raise RuntimeError(
            "acpype not found. It ships with the tutorial's conda environment "
            "together with AmberTools (antechamber, parmchk2, sqm)."
        )
    workdir.mkdir(parents=True, exist_ok=True)
    target = workdir / mol2.name
    if target.resolve() != mol2.resolve():
        shutil.copy(mol2, target)

    cmd = [acpype, "-i", target.name, "-c", "bcc", "-n", str(charge),
           "-a", atom_type, "-b", basename, "-o", "gmx"]
    proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True,
                          timeout=timeout)

    produced = workdir / f"{basename}.acpype"
    itp = produced / f"{basename}_GMX.itp"
    gro = produced / f"{basename}_GMX.gro"
    top = produced / f"{basename}_GMX.top"

    if itp.exists():
        renamed = rename_residue(produced, basename)
        if renamed:
            print(f"   renamed the ligand residue {renamed} -> {basename} "
                  f"in the topology and coordinates")

    if not itp.exists():
        raise RuntimeError(
            f"acpype did not produce {itp}.\n"
            f"command: {' '.join(cmd)} (in {workdir})\n"
            f"return code: {proc.returncode}\n"
            f"--- stdout (tail) ---\n{proc.stdout[-3000:]}\n"
            f"--- stderr (tail) ---\n{proc.stderr[-2000:]}\n"
            "Common causes: a charge mismatch between -n and the actual molecule, "
            "an element antechamber has no GAFF type for, or a MOL2 file whose "
            "bond orders were lost in conversion."
        )
    return {"dir": produced, "itp": itp, "gro": gro, "top": top,
            "stdout": proc.stdout, "returncode": proc.returncode}


# --------------------------------------------------------------------------
# Step 4: verify the topology
# --------------------------------------------------------------------------

def check_topology(itp: Path, expected_atoms: int, expected_charge: float = 0.0,
                   charge_tolerance: float = 1e-3) -> dict:
    """Read the generated .itp and confirm it describes what we asked for.

    The total charge check matters more than it looks. AM1-BCC charges are
    written to a finite number of decimals, so they must still sum to the
    formal charge within rounding. A topology whose charges sum to, say,
    +0.03 e puts a spurious net charge in a periodic box, and Particle Mesh
    Ewald will happily simulate it.
    """
    text = itp.read_text()
    sections: dict[str, list[str]] = {}
    current = None
    for raw in text.splitlines():
        line = raw.split(";")[0].strip()
        if not line:
            continue
        if line.startswith("["):
            current = line.strip("[] ").strip()
            sections.setdefault(current, [])
        elif current:
            sections[current].append(line)

    charges, types = [], []
    for row in sections.get("atoms", []):
        fields = row.split()
        if len(fields) >= 7:
            types.append(fields[1])
            charges.append(float(fields[6]))

    total = sum(charges)
    result = {
        "n_atoms": len(charges),
        "total_charge": total,
        "atom_types": sorted(set(types)),
        "n_bonds": len(sections.get("bonds", [])),
        "n_angles": len(sections.get("angles", [])),
        "n_dihedrals": len(sections.get("dihedrals", [])),
        "n_pairs": len(sections.get("pairs", [])),
        "has_atomtypes": "atomtypes" in sections,
        "problems": [],
    }
    if result["n_atoms"] != expected_atoms:
        result["problems"].append(
            f"topology has {result['n_atoms']} atoms, expected {expected_atoms}")
    if abs(total - expected_charge) > charge_tolerance:
        result["problems"].append(
            f"charges sum to {total:+.6f} e, expected {expected_charge:+.1f} e")
    if result["n_bonds"] == 0:
        result["problems"].append("no bonds in the topology")
    if result["n_dihedrals"] == 0:
        result["problems"].append("no dihedrals in the topology")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ligand", default="ejm_46")
    parser.add_argument("--resname", default="LIG")
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--obabel", default=None)
    parser.add_argument("--acpype", default=None)
    args = parser.parse_args()

    outdir = Path(args.outdir) if args.outdir else TUTORIAL / "topology"
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("1. Building the ligand in its crystallographic pose")
    print("=" * 70)
    info = build_ligand_sdf(outdir / f"{args.resname}.sdf",
                            ligand_name=args.ligand, resname=args.resname)
    for key in ("ligand", "formula", "n_atoms", "n_heavy", "formal_charge",
                "inchikey", "smiles"):
        print(f"   {key:<14} {info[key]}")

    print("\n" + "=" * 70)
    print("2. SDF -> MOL2 (bond orders preserved)")
    print("=" * 70)
    mol2 = sdf_to_mol2(info["sdf"], outdir / f"{args.resname}.mol2",
                       obabel=args.obabel)
    print(f"   wrote {mol2.name} ({mol2.stat().st_size:,} bytes)")

    print("\n" + "=" * 70)
    print("3. acpype: GAFF2 types + AM1-BCC charges -> GROMACS")
    print("=" * 70)
    out = run_acpype(mol2, outdir, charge=info["formal_charge"],
                     basename=args.resname, acpype=args.acpype)
    print(f"   acpype returned {out['returncode']}")
    for path in sorted(out["dir"].glob("*_GMX*")):
        print(f"   {path.name:<28} {path.stat().st_size:>8,} bytes")

    print("\n" + "=" * 70)
    print("4. Verifying the topology")
    print("=" * 70)
    check = check_topology(out["itp"], expected_atoms=info["n_atoms"],
                           expected_charge=float(info["formal_charge"]))
    print(f"   atoms        {check['n_atoms']}")
    print(f"   bonds        {check['n_bonds']}")
    print(f"   angles       {check['n_angles']}")
    print(f"   dihedrals    {check['n_dihedrals']}")
    print(f"   1-4 pairs    {check['n_pairs']}")
    print(f"   GAFF2 types  {', '.join(check['atom_types'])}")
    print(f"   total charge {check['total_charge']:+.6f} e")
    if check["problems"]:
        print("\n   PROBLEMS:")
        for problem in check["problems"]:
            print(f"     - {problem}")
        return 1
    print("\n   no problems found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
