"""Structure handling for the TYK2 docking tutorial.

Three jobs, kept apart from the docking engine so each can be tested on its own:

1. Read and *inspect* a deposited PDB entry, reporting what a modeller needs to
   decide about: missing residues, alternate conformations, heteroatoms,
   engineered mutations.
2. Reconcile the two coordinate frames in this dataset. The benchmark files
   ``protein.pdb``/``ligands.sdf`` sit in a different frame from the deposited
   4GIH entry; combining them naively puts the ligands outside the pocket.
3. Compute pose RMSD the way validation requires: symmetry-corrected, and
   *in place* in the receptor frame, with no superposition of the compared
   ligands onto each other.

Nothing here needs AutoDock Vina, Meeko or Open Babel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# PDB reading
# --------------------------------------------------------------------------
# A deliberately small, explicit parser. Students can read it and see exactly
# which columns the PDB format puts where, which is hard to learn from a
# library call that hides it.

PDB_COLUMNS = """
    record    1-6     ATOM / HETATM
    serial    7-11    atom serial number
    name     13-16    atom name
    altloc   17       alternate location indicator
    resname  18-20    residue name
    chain    22       chain identifier
    resseq   23-26    residue sequence number
    icode    27       insertion code
    x        31-38    orthogonal coordinates, angstrom
    y        39-46
    z        47-54
    occup    55-60    occupancy
    bfactor  61-66    temperature factor
    element  77-78    element symbol
"""


@dataclass
class Atom:
    record: str
    serial: int
    name: str
    altloc: str
    resname: str
    chain: str
    resseq: int
    icode: str
    xyz: np.ndarray
    occupancy: float
    bfactor: float
    element: str
    line: str

    @property
    def key(self) -> tuple[str, int, str]:
        """Residue identity: chain, number, insertion code."""
        return (self.chain, self.resseq, self.icode)


def parse_pdb(path: str | Path) -> list[Atom]:
    """Parse ATOM/HETATM records. Keeps the original line for faithful re-export."""
    atoms: list[Atom] = []
    for line in Path(path).read_text().splitlines():
        if line[:6] not in ("ATOM  ", "HETATM"):
            continue
        element = line[76:78].strip()
        if not element:
            # Fall back to the atom name when the element column is absent, as
            # it is in some older or hand-edited files.
            element = line[12:16].strip().lstrip("0123456789")[:1]
        atoms.append(
            Atom(
                record=line[:6].strip(),
                serial=int(line[6:11]),
                name=line[12:16].strip(),
                altloc=line[16].strip(),
                resname=line[17:20].strip(),
                chain=line[21],
                resseq=int(line[22:26]),
                icode=line[26].strip(),
                xyz=np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]),
                occupancy=float(line[54:60] or 1.0),
                bfactor=float(line[60:66] or 0.0),
                element=element,
                line=line,
            )
        )
    return atoms


def pdb_header_fields(path: str | Path, prefixes: tuple[str, ...]) -> list[str]:
    """Return header lines whose record name matches any given prefix."""
    return [
        ln for ln in Path(path).read_text().splitlines()
        if any(ln.startswith(p) for p in prefixes)
    ]


# --------------------------------------------------------------------------
# Inspection
# --------------------------------------------------------------------------

@dataclass
class StructureReport:
    pdb_id: str = ""
    title: str = ""
    method: str = ""
    resolution: float | None = None
    chains: dict[str, int] = field(default_factory=dict)
    n_residues: dict[str, int] = field(default_factory=dict)
    heteroatoms: dict[str, int] = field(default_factory=dict)
    waters: int = 0
    missing_residues: list[str] = field(default_factory=list)
    missing_atoms: list[str] = field(default_factory=list)
    altloc_residues: dict[str, dict[str, float]] = field(default_factory=dict)
    header_mutation_flag: bool = False
    residue_range: tuple[int, int] | None = None

    def summary(self) -> str:
        lines = [
            f"PDB entry      : {self.pdb_id}",
            f"Title          : {self.title}",
            f"Method         : {self.method}"
            + (f"   resolution {self.resolution:.2f} A" if self.resolution else ""),
            f"Protein chains : "
            + ", ".join(f"{c} ({n} atoms, {self.n_residues.get(c, 0)} residues)"
                        for c, n in sorted(self.chains.items())),
            f"Residue range  : {self.residue_range[0]}-{self.residue_range[1]}"
            if self.residue_range else "Residue range  : n/a",
            f"Water molecules: {self.waters}",
            f"Other hetero   : "
            + (", ".join(f"{k} x{v}" for k, v in sorted(self.heteroatoms.items())) or "none"),
            f"Missing residues (REMARK 465): {len(self.missing_residues)}",
            f"Missing atoms    (REMARK 470): {len(self.missing_atoms)}",
            "Alternate conformations      : "
            + (", ".join(
                f"{res} ({'/'.join(f'{k} {v:.2f}' for k, v in sorted(occ.items()))})"
                for res, occ in sorted(self.altloc_residues.items()))
               or "none"),
            f"Header declares MUTATION     : {'yes' if self.header_mutation_flag else 'no'}",
        ]
        return "\n".join(lines)


def inspect_structure(path: str | Path) -> StructureReport:
    """Report the structural facts a modeller must decide about.

    This does not change anything and does not judge: it surfaces the issues so
    the decisions can be made explicitly.
    """
    path = Path(path)
    atoms = parse_pdb(path)
    rep = StructureReport()

    for ln in pdb_header_fields(path, ("HEADER", "TITLE", "EXPDTA", "REMARK   2 RESOLUTION",
                                       "COMPND", "HET   ", "HETNAM")):
        if ln.startswith("HEADER"):
            rep.pdb_id = ln[62:66].strip()
        elif ln.startswith("TITLE"):
            rep.title += (" " if rep.title else "") + ln[10:].strip()
        elif ln.startswith("EXPDTA"):
            rep.method = ln[10:].strip()
        elif "RESOLUTION" in ln:
            for tok in ln.split():
                try:
                    rep.resolution = float(tok)
                    break
                except ValueError:
                    continue
        elif ln.startswith("COMPND") and "MUTATION" in ln.upper():
            rep.header_mutation_flag = "YES" in ln.upper()

    prot_res: dict[str, set] = {}
    for a in atoms:
        if a.record == "ATOM":
            rep.chains[a.chain] = rep.chains.get(a.chain, 0) + 1
            prot_res.setdefault(a.chain, set()).add(a.key)
            if a.altloc:
                # Group by residue, recording the occupancy of each conformer, so
                # the report says "one residue with two conformers" rather than
                # miscounting the conformers as separate residues.
                res = f"{a.resname}{a.resseq}{a.chain}"
                rep.altloc_residues.setdefault(res, {})[a.altloc] = a.occupancy
        elif a.resname == "HOH":
            rep.waters += 1
        else:
            rep.heteroatoms[a.resname] = rep.heteroatoms.get(a.resname, 0) + 1
    rep.n_residues = {c: len(v) for c, v in prot_res.items()}

    nums = [a.resseq for a in atoms if a.record == "ATOM"]
    if nums:
        rep.residue_range = (min(nums), max(nums))

    # REMARK 465 lists residues absent from the model; REMARK 470 lists
    # residues whose side chains are incomplete.
    in465 = in470 = False
    for ln in Path(path).read_text().splitlines():
        if ln.startswith("REMARK 465"):
            body = ln[10:].strip()
            if body.startswith("M RES C SSSEQI"):
                in465 = True
                continue
            if in465 and body:
                rep.missing_residues.append(body)
        elif ln.startswith("REMARK 470"):
            body = ln[10:].strip()
            if body.startswith("M RES CSSEQI"):
                in470 = True
                continue
            if in470 and body:
                rep.missing_atoms.append(body)
    return rep


def select(atoms: list[Atom], *, record: str | None = None, chain: str | None = None,
           resname: str | None = None, exclude_resnames: tuple[str, ...] = (),
           highest_occupancy_altloc: bool = False) -> list[Atom]:
    """Filter atoms. Small helper so selections in the notebook read as English."""
    out = [
        a for a in atoms
        if (record is None or a.record == record)
        and (chain is None or a.chain == chain)
        and (resname is None or a.resname == resname)
        and a.resname not in exclude_resnames
    ]
    if highest_occupancy_altloc:
        best: dict[tuple, Atom] = {}
        for a in out:
            k = (a.chain, a.resseq, a.icode, a.name)
            if k not in best or a.occupancy > best[k].occupancy:
                best[k] = a
        out = sorted(best.values(), key=lambda a: a.serial)
    return out


def write_pdb(atoms: list[Atom], path: str | Path, *, renumber: bool = False) -> Path:
    """Write atoms back out, preserving the original formatting of each record."""
    path = Path(path)
    with path.open("w") as fh:
        for i, a in enumerate(atoms, start=1):
            line = a.line
            if renumber:
                line = f"{line[:6]}{i:5d}{line[11:]}"
            fh.write(line.rstrip() + "\n")
        fh.write("END\n")
    return path


# --------------------------------------------------------------------------
# Coordinate-frame reconciliation
# --------------------------------------------------------------------------

@dataclass
class RigidTransform:
    """A rotation plus translation: ``y = R (x - x0) + y0``."""
    rotation: np.ndarray
    source_centroid: np.ndarray
    target_centroid: np.ndarray
    rmsd: float
    n_atoms_matched: int

    def apply(self, xyz: np.ndarray) -> np.ndarray:
        xyz = np.atleast_2d(np.asarray(xyz, dtype=float))
        return (self.rotation @ (xyz - self.source_centroid).T).T + self.target_centroid


def kabsch(mobile: np.ndarray, target: np.ndarray) -> RigidTransform:
    """Optimal rigid superposition of two equal-length point sets.

    Kabsch, W. Acta Cryst. A32, 922-923 (1976). The reflection guard on the
    determinant is the Kabsch-Umeyama correction, without which a mirror image
    can be returned as the "best" fit.
    """
    mobile = np.asarray(mobile, dtype=float)
    target = np.asarray(target, dtype=float)
    if mobile.shape != target.shape:
        raise ValueError(f"point sets differ in shape: {mobile.shape} vs {target.shape}")
    if len(mobile) < 3:
        raise ValueError("need at least three points to define a rigid transform")

    mc, tc = mobile.mean(0), target.mean(0)
    cov = (mobile - mc).T @ (target - tc)
    u, _, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    moved = (rot @ (mobile - mc).T).T + tc
    rmsd = float(np.sqrt(((moved - target) ** 2).sum() / len(mobile)))
    return RigidTransform(rot, mc, tc, rmsd, len(mobile))


def match_ca_atoms(mobile_atoms: list[Atom], target_atoms: list[Atom],
                   require_same_resname: bool = True
                   ) -> tuple[np.ndarray, np.ndarray, list[int], list[tuple[int, str, str]]]:
    """Pair CA atoms of two structures by residue number.

    Returns the two coordinate arrays, the residue numbers used, and the list of
    residues that share a number but differ in residue name. Those differences
    are reported, never silently accepted: in this dataset they are the
    engineered mutations of the crystal construct.
    """
    def ca_map(atoms):
        return {a.resseq: a for a in atoms if a.record == "ATOM" and a.name == "CA"}

    m, t = ca_map(mobile_atoms), ca_map(target_atoms)
    shared = sorted(set(m) & set(t))
    differing = [(r, t[r].resname, m[r].resname) for r in shared
                 if t[r].resname != m[r].resname]
    used = [r for r in shared
            if not require_same_resname or t[r].resname == m[r].resname]
    return (np.array([m[r].xyz for r in used]),
            np.array([t[r].xyz for r in used]),
            used, differing)


# --------------------------------------------------------------------------
# Docking box
# --------------------------------------------------------------------------

@dataclass
class Box:
    center: np.ndarray
    size: np.ndarray

    @property
    def lower(self) -> np.ndarray:
        return self.center - self.size / 2

    @property
    def upper(self) -> np.ndarray:
        return self.center + self.size / 2

    @property
    def volume(self) -> float:
        return float(np.prod(self.size))

    def contains(self, xyz: np.ndarray) -> np.ndarray:
        xyz = np.atleast_2d(np.asarray(xyz, dtype=float))
        return np.all((xyz >= self.lower) & (xyz <= self.upper), axis=1)

    def clearance(self, xyz: np.ndarray) -> float:
        """Smallest distance from any point to the nearest box face.

        Negative means the point set sticks out of the box.
        """
        xyz = np.atleast_2d(np.asarray(xyz, dtype=float))
        return float(np.min(np.minimum(xyz - self.lower, self.upper - xyz)))

    def __repr__(self) -> str:
        c, s = np.round(self.center, 2), np.round(self.size, 1)
        return (f"Box(center=({c[0]}, {c[1]}, {c[2]}), "
                f"size=({s[0]} x {s[1]} x {s[2]}) A, volume={self.volume:.0f} A^3)")


def box_from_ligand(xyz: np.ndarray, margin: float = 5.0, cubic: bool = True) -> Box:
    """Build a search box around a reference ligand.

    ``margin`` is added on *each* side. A cubic box avoids an orientation bias
    in the search space: with an anisotropic box, whether a pose fits can depend
    on how the ligand happens to be turned.
    """
    xyz = np.asarray(xyz, dtype=float)
    lo, hi = xyz.min(0), xyz.max(0)
    center = (lo + hi) / 2
    size = (hi - lo) + 2 * margin
    if cubic:
        size = np.repeat(size.max(), 3)
    return Box(center, size)


def max_internal_distance(xyz: np.ndarray) -> float:
    """Longest distance between any two atoms: the span the box must allow."""
    xyz = np.asarray(xyz, dtype=float)
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    return float(d.max())


def pocket_residues(ligand_xyz: np.ndarray, protein_atoms: list[Atom],
                    cutoff: float = 4.5) -> list[tuple[int, str]]:
    """Residues with any atom within ``cutoff`` of the ligand."""
    lig = np.atleast_2d(np.asarray(ligand_xyz, dtype=float))
    prot = np.array([a.xyz for a in protein_atoms])
    close = (np.linalg.norm(prot[:, None, :] - lig[None, :, :], axis=-1).min(axis=1) <= cutoff)
    found = {(protein_atoms[i].resseq, protein_atoms[i].resname) for i in np.where(close)[0]}
    return sorted(found)


def box_protein_content(box: Box, protein_atoms: list[Atom]) -> tuple[int, int, float]:
    """How much protein the box encloses: atoms, residues, and percent of atoms.

    A focused box should hold the site and its immediate surroundings. A box
    that encloses much of the protein is a blind-docking box, and costs far more
    search effort for the same result.
    """
    prot = np.array([a.xyz for a in protein_atoms])
    inside = box.contains(prot)
    residues = {protein_atoms[i].key for i in np.where(inside)[0]}
    return int(inside.sum()), len(residues), 100.0 * inside.sum() / len(protein_atoms)


# --------------------------------------------------------------------------
# Pose RMSD
# --------------------------------------------------------------------------

def crystal_ligand_to_rdkit(pdb_path: str | Path, resname: str, template_mol,
                            resseq: int | None = None):
    """Build an RDKit molecule for a ligand extracted from a PDB entry.

    A PDB file carries no bond orders, so they are transferred from an SDF
    template of the same compound. The original ATOM/HETATM lines are passed
    through verbatim: rebuilding them by hand loses the element column, and
    without elements RDKit cannot perceive the connectivity.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    lines = [
        a.line for a in parse_pdb(pdb_path)
        if a.resname == resname and (resseq is None or a.resseq == resseq)
    ]
    if not lines:
        raise ValueError(f"no atoms with residue name {resname!r} in {pdb_path}")
    block = "\n".join(lines) + "\nEND\n"

    mol = Chem.MolFromPDBBlock(block, removeHs=False, sanitize=False)
    if mol is None:
        raise ValueError(f"RDKit could not read the extracted {resname} block")

    from rdkit.Chem import rdmolops
    template = Chem.RemoveHs(template_mol)
    try:
        mol = AllChem.AssignBondOrdersFromTemplate(template, mol)
    except ValueError as exc:
        raise ValueError(
            f"could not map the {resname} crystal ligand onto the template "
            f"(template formula differs, or the crystal copy is incomplete): {exc}"
        ) from exc
    Chem.SanitizeMol(mol, rdmolops.SanitizeFlags.SANITIZE_ALL)
    return mol


def pose_rmsd(probe, reference) -> float:
    """Symmetry-corrected heavy-atom RMSD, computed in place.

    Two properties matter for docking validation and both are easy to get wrong:

    *Symmetry correction.* Chemically equivalent atoms - the two chlorines of
    the 2,6-dichlorophenyl ring, the two ends of a flipped phenyl - may be
    numbered differently in the two files. The RMSD must be minimised over
    those equivalent atom mappings, otherwise a correct pose can score several
    angstrom simply because a ring is labelled the other way round.

    *No superposition.* RDKit's ``GetBestRMS`` superimposes the probe onto the
    reference before measuring, which answers "is the internal geometry the
    same?" - a question about conformation. Validation asks a different
    question: "is the ligand in the right place in the receptor?". That
    requires measuring where the atoms actually are, in the receptor's own
    coordinate frame. ``CalcRMS`` does exactly this: it optimises over atom
    mappings but leaves the coordinates alone.

    Both molecules must already be in the same frame, with hydrogens removed.
    """
    from rdkit import Chem
    from rdkit.Chem import rdMolAlign

    probe = Chem.RemoveHs(probe)
    reference = Chem.RemoveHs(reference)
    if probe.GetNumAtoms() != reference.GetNumAtoms():
        raise ValueError(
            f"heavy-atom counts differ ({probe.GetNumAtoms()} vs "
            f"{reference.GetNumAtoms()}): these are not the same compound"
        )
    return float(rdMolAlign.CalcRMS(probe, reference))


def rmsd_no_symmetry(probe, reference) -> float:
    """Naive RMSD over the input atom order, for teaching contrast only.

    Shown next to :func:`pose_rmsd` so students can see what the symmetry
    correction is worth on a real molecule.
    """
    from rdkit import Chem

    p = Chem.RemoveHs(probe).GetConformer().GetPositions()
    r = Chem.RemoveHs(reference).GetConformer().GetPositions()
    if p.shape != r.shape:
        raise ValueError("atom counts differ")
    return float(np.sqrt(((p - r) ** 2).sum() / len(p)))


def dg_from_dissociation_constant(kd_molar: float, temperature: float = 298.15) -> float:
    """Standard binding free energy from a dissociation constant, kcal/mol.

        dG0 = R T ln(Kd / c0),   c0 = 1 mol/L

    The reference concentration c0 is what makes the logarithm's argument
    dimensionless; dropping it is a common slip that makes the equation look
    like it takes a unit-bearing quantity.
    """
    R = 1.987204259e-3  # kcal/(mol K)
    if kd_molar <= 0:
        raise ValueError("Kd must be positive")
    return R * temperature * math.log(kd_molar / 1.0)
