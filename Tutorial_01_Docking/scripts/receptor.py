"""Receptor preparation for the TYK2 docking tutorial.

The decisions made here are the ones that turned out to matter most in this
system. In particular: which crystallographic waters to keep.

Benchmarked on 4GIH with AutoDock Vina 1.2.7 (exhaustiveness 16, 22 A box,
fixed seed), redocking the co-crystal ligand:

    waters retained   top-pose RMSD   rank of the near-native pose
    ---------------   -------------   ----------------------------
    none                   7.10 A     3  (+0.21 kcal/mol from the top score)
    HOH 1340 only          0.46 A     1
    within 3.5 A           0.45 A     1
    all 119                0.44 A     1

Stripping the waters does not stop Vina from *finding* the crystallographic
pose - it is there at rank 3 every time, across five random seeds. What breaks
is the *ranking*. With the site dehydrated, a pose that slides the
aminopyridine 6.3 A into the vacated water positions scores 0.2 kcal/mol
better than the right answer.

That is why the default policy below is to retain the waters that make a
direct polar contact with the reference ligand, and why the notebook has the
student run the dry case too.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from structures import Atom, parse_pdb, select


# --------------------------------------------------------------------------
# Water analysis
# --------------------------------------------------------------------------

@dataclass
class WaterSite:
    resseq: int
    xyz: np.ndarray
    distance_to_ligand: float
    nearest_ligand_atom: str
    protein_polar_contacts: list[tuple[str, float]] = field(default_factory=list)
    occupancy: float = 1.0
    bfactor: float = 0.0

    @property
    def bridges_protein_and_ligand(self) -> bool:
        """True when the water is within hydrogen-bonding range of both."""
        return (self.distance_to_ligand <= 3.5
                and bool(self.protein_polar_contacts)
                and self.protein_polar_contacts[0][1] <= 3.5)

    def describe(self) -> str:
        contacts = ", ".join(f"{label} {d:.2f} A"
                             for label, d in self.protein_polar_contacts[:3])
        role = "bridges protein and ligand" if self.bridges_protein_and_ligand \
            else "contacts the ligand only"
        return (f"HOH {self.resseq:>4}  {self.distance_to_ligand:.2f} A to "
                f"{self.nearest_ligand_atom}  (B = {self.bfactor:.1f})\n"
                f"           protein polar neighbours: {contacts}\n"
                f"           -> {role}")


def analyse_waters(pdb_path: str | Path, ligand_xyz: np.ndarray, *,
                   ligand_atom_labels: list[str] | None = None,
                   chain: str = "A", cutoff: float = 4.0) -> list[WaterSite]:
    """Characterise crystallographic waters near a reference ligand.

    Being near the ligand is not by itself a reason to keep a water. What makes
    a water worth retaining is evidence that it is part of the binding site:
    a short polar contact to the ligand, a second one to the protein, full
    occupancy and a B-factor comparable to its surroundings.
    """
    atoms = parse_pdb(pdb_path)
    ligand_xyz = np.atleast_2d(np.asarray(ligand_xyz, dtype=float))

    protein_polar = [a for a in atoms
                     if a.record == "ATOM" and a.chain == chain
                     and a.element in ("N", "O")]
    polar_xyz = np.array([a.xyz for a in protein_polar])

    sites: list[WaterSite] = []
    for a in atoms:
        if a.resname != "HOH" or a.name.strip() not in ("O", "OW"):
            continue
        d_lig = np.linalg.norm(ligand_xyz - a.xyz, axis=1)
        if d_lig.min() > cutoff:
            continue
        nearest = int(np.argmin(d_lig))
        label = (ligand_atom_labels[nearest] if ligand_atom_labels
                 else f"ligand atom {nearest}")
        d_pol = np.linalg.norm(polar_xyz - a.xyz, axis=1)
        order = np.argsort(d_pol)[:4]
        sites.append(
            WaterSite(
                resseq=a.resseq,
                xyz=a.xyz,
                distance_to_ligand=float(d_lig.min()),
                nearest_ligand_atom=label,
                protein_polar_contacts=[
                    (f"{protein_polar[i].resname}{protein_polar[i].resseq}:"
                     f"{protein_polar[i].name}", float(d_pol[i])) for i in order
                ],
                occupancy=a.occupancy,
                bfactor=a.bfactor,
            )
        )
    sites.sort(key=lambda s: s.distance_to_ligand)
    return sites


def check_water_clashes(waters: list[WaterSite], reference_poses: dict,
                        clash_cutoff: float = 2.4,
                        hbond_range: tuple[float, float] = (2.4, 3.5)) -> "object":
    """Would a retained water overlap any other ligand of the series?

    A water chosen to suit one ligand can penalise a bulkier analogue, which
    corrupts the ranking in a way that is invisible in the scores. Every water
    kept for a series run must therefore be checked against every ligand, not
    only against the reference compound.

    Short contacts are classified rather than merely measured, because distance
    alone does not distinguish a problem from a feature. A water oxygen 2.6 A
    from a ligand *nitrogen or oxygen* is a hydrogen bond - the very reason to
    keep the water. The same 2.6 A to a ligand *carbon* is a steric overlap. So
    the nearest ligand atom's element decides the verdict:

    ``hbond``   short contact to a polar atom - a favourable, expected interaction
    ``clash``   short contact to an apolar atom - the water blocks this ligand
    ``close``   apolar contact just outside the clash cutoff; worth a look
    ``ok``      no short contact

    ``reference_poses`` maps ligand name to an RDKit molecule whose conformer is
    in the receptor frame.
    """
    import pandas as pd

    rows = []
    for name, mol in reference_poses.items():
        xyz = mol.GetConformer().GetPositions()
        elements = [a.GetSymbol() for a in mol.GetAtoms()]
        row = {"ligand": name}
        verdicts = []
        for w in waters:
            d = np.linalg.norm(xyz - w.xyz, axis=1)
            nearest = int(np.argmin(d))
            dist = float(d[nearest])
            element = elements[nearest]
            polar = element in ("N", "O", "S", "F")
            row[f"HOH{w.resseq}"] = round(dist, 2)
            row[f"HOH{w.resseq}_atom"] = f"{element}{nearest}"
            if dist <= hbond_range[1] and polar:
                verdict = "hbond"
            elif dist < clash_cutoff:
                verdict = "clash"
            elif dist < hbond_range[1] and not polar:
                verdict = "close"
            else:
                verdict = "ok"
            verdicts.append(verdict)
        # The worst case over all retained waters decides the row.
        for level in ("clash", "close", "hbond", "ok"):
            if level in verdicts:
                row["verdict"] = level
                break
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Receptor assembly
# --------------------------------------------------------------------------

@dataclass
class ReceptorBuild:
    pdb: Path
    pdbqt: Path | None
    n_protein_atoms: int
    waters_kept: list[int]
    altloc_resolved: dict[str, dict[str, float]]
    log: str = ""


def build_receptor_pdb(pdb_path: str | Path, out_pdb: str | Path, *,
                       chain: str = "A", keep_waters: list[int] | None = None,
                       keep_heteroatoms: list[str] | None = None
                       ) -> ReceptorBuild:
    """Assemble the receptor coordinates to be converted to PDBQT.

    Steps, each of which is a decision rather than a default:

    * keep one protein chain - 4GIH holds a single copy, so there is no
      crystallographic dimer to choose between;
    * resolve alternate conformations by occupancy, then *clear the altloc
      column*. Leaving the flag behind makes downstream tools treat the
      ambiguity as unresolved, and Meeko refuses the file;
    * retain only the waters passed in explicitly;
    * retain named heteroatoms. 4GIH has no cofactor and no metal, but the
      check is made rather than assumed.
    """
    atoms = parse_pdb(pdb_path)
    keep_waters = list(keep_waters or [])
    keep_heteroatoms = list(keep_heteroatoms or [])

    altloc: dict[str, dict[str, float]] = {}
    for a in atoms:
        if a.record == "ATOM" and a.chain == chain and a.altloc:
            altloc.setdefault(f"{a.resname}{a.resseq}", {})[a.altloc] = a.occupancy

    protein = select(atoms, record="ATOM", chain=chain, highest_occupancy_altloc=True)

    extras: list[Atom] = []
    for a in atoms:
        if a.resname == "HOH" and a.resseq in keep_waters:
            extras.append(a)
        elif a.resname in keep_heteroatoms:
            extras.append(a)

    out_pdb = Path(out_pdb)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    with out_pdb.open("w") as fh:
        for a in protein + extras:
            # Blank column 17 (the altloc indicator): the choice is now made.
            fh.write((a.line[:16] + " " + a.line[17:]).rstrip() + "\n")
        fh.write("END\n")

    return ReceptorBuild(pdb=out_pdb, pdbqt=None, n_protein_atoms=len(protein),
                         waters_kept=sorted(keep_waters), altloc_resolved=altloc)


def to_pdbqt(build: ReceptorBuild, out_basename: str | Path,
             *, allow_bad_residues: bool | None = None,
             python_executable: str | None = None, timeout: int = 1800
             ) -> ReceptorBuild:
    """Convert the receptor PDB to PDBQT with Meeko's receptor preparation.

    Meeko builds each residue from a chemical template, which is what supplies
    the hydrogens and the partial charges. Waters are not in the standard
    protein templates, so when any are retained Meeko must be told to tolerate
    residues it cannot template (``-a``); it then adds them as the generic
    species they are.

    A note on charges: the standard Vina scoring function is typed, not
    charge-based - it reads AutoDock atom types and does not use receptor
    partial charges. Correct typing and the presence of polar hydrogens are
    what matter here.
    """
    python_executable = python_executable or sys.executable
    out_basename = Path(out_basename)
    out_basename.parent.mkdir(parents=True, exist_ok=True)
    if allow_bad_residues is None:
        allow_bad_residues = bool(build.waters_kept)

    cmd = [python_executable, "-m", "meeko.cli.mk_prepare_receptor",
           "--read_pdb", str(build.pdb), "-o", str(out_basename), "-p"]
    if allow_bad_residues:
        cmd.append("-a")

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    build.log = (proc.stdout or "") + (proc.stderr or "")

    produced = sorted(out_basename.parent.glob(out_basename.name + "*.pdbqt"))
    rigid = next((p for p in produced if "rigid" in p.name), None)
    build.pdbqt = rigid or (produced[0] if produced else None)

    if build.pdbqt is None:
        raise RuntimeError(
            "receptor PDBQT was not produced.\n"
            f"command: {' '.join(cmd)}\n"
            f"return code: {proc.returncode}\n"
            f"--- output ---\n{build.log[-3000:]}\n"
            "Common causes: unresolved alternate conformations (clear the altloc "
            "column), a residue Meeko has no template for (pass "
            "allow_bad_residues=True), or a missing gemmi dependency "
            "(pip install gemmi)."
        )
    return build


def pdbqt_atom_types(pdbqt_path: str | Path) -> dict[str, int]:
    """Count AutoDock atom types in a PDBQT file.

    A quick sanity check on the receptor: polar hydrogens must be present
    (type ``HD``), and nitrogens/oxygens must be typed as acceptors
    (``NA``/``OA``) where appropriate. A receptor with no ``HD`` atoms has not
    been protonated, and every hydrogen-bond term in the score is then wrong.
    """
    counts: dict[str, int] = {}
    for line in Path(pdbqt_path).read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            t = line[77:].strip()
            counts[t] = counts.get(t, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def validate_receptor_pdbqt(pdbqt_path: str | Path) -> list[str]:
    """Return a list of problems found, empty when the receptor looks usable."""
    problems: list[str] = []
    types = pdbqt_atom_types(pdbqt_path)
    total = sum(types.values())
    if total == 0:
        problems.append("no atoms in the PDBQT file")
        return problems
    if types.get("HD", 0) == 0:
        problems.append("no polar hydrogens (type HD): the receptor is not protonated")
    if types.get("OA", 0) == 0:
        problems.append("no hydrogen-bond-accepting oxygens (type OA): check the typing")
    if total < 500:
        problems.append(f"only {total} atoms: this looks like a fragment, not a receptor")
    return problems
