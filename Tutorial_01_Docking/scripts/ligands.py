"""Ligand handling for the TYK2 docking tutorial.

The chemistry must survive the pipeline unchanged. Docking cannot tell you that
you silently lost a stereocentre, protonated an amide, or docked the wrong
tautomer: the run completes and returns a confident-looking score either way.
So every transformation here is paired with a check that the compound coming
out is still the compound that went in.

RDKit only. PDBQT conversion lives in ``docking.py`` with the Meeko dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

# RDKit is chatty on stderr; the notebook surfaces problems through the report
# objects below instead.
RDLogger.DisableLog("rdApp.info")


# --------------------------------------------------------------------------
# Identity
# --------------------------------------------------------------------------

def chemical_identity(mol: Chem.Mol) -> dict[str, str]:
    """A fingerprint of *what the molecule is*, independent of coordinates.

    The standard InChI is the identity key: it is canonical, it encodes
    stereochemistry, and it is insensitive to atom ordering.

    One subtlety decides whether this function is trustworthy. When a molecule
    carries a 3D conformer, RDKit writes that conformer into the molblock it
    hands to the InChI library, and the library then perceives stereochemistry
    from the *coordinates*, ignoring the stereo flags on the atoms. Identity
    would then silently depend on geometry.

    So the conformers are removed first, and the InChI reports the molecule's
    *declared* chemistry: constitution plus stereo flags. Whether the 3D
    geometry actually realises that declaration is a separate question, asked by
    :func:`stereo_matches_geometry`. Keeping the two apart is what lets us state
    which of the two went wrong when something does.
    """
    flat = Chem.RemoveHs(Chem.Mol(mol))
    flat.RemoveAllConformers()
    return {
        "inchi": Chem.MolToInchi(flat),
        "inchikey": Chem.MolToInchiKey(flat),
        "smiles": Chem.MolToSmiles(flat),
        "formula": rdMolDescriptors.CalcMolFormula(flat),
    }


def assert_identity_preserved(before: Chem.Mol, after: Chem.Mol, step: str) -> None:
    """Raise if a pipeline step altered the declared chemical identity.

    Compares the full InChI, so a lost or flipped stereocentre, a changed
    protonation state, or a tautomer shift all trip this.
    """
    b, a = chemical_identity(before), chemical_identity(after)
    if b["inchi"] != a["inchi"]:
        raise ValueError(
            f"step {step!r} changed the compound.\n"
            f"  before: {b['smiles']}  ({b['formula']})\n"
            f"  after : {a['smiles']}  ({a['formula']})\n"
            f"  InChI before: {b['inchi']}\n"
            f"  InChI after : {a['inchi']}"
        )


def stereo_matches_geometry(mol: Chem.Mol) -> tuple[bool, dict, dict]:
    """Check that the 3D coordinates realise the declared stereochemistry.

    Returns ``(agree, declared, from_geometry)``, each mapping atom index to the
    CIP label ``R``/``S``/``?``.

    This is the check that catches the failure mode a docking study cannot
    survive: a conformer generated for the wrong enantiomer or diastereomer. The
    run completes, the poses look reasonable, and the scores describe a compound
    nobody measured. Comparing the declared flags against the labels perceived
    from the coordinates is the only way to see it.
    """
    flat = Chem.RemoveHs(Chem.Mol(mol))
    if flat.GetNumConformers() == 0:
        raise ValueError("no 3D conformer: nothing to compare the declaration against")
    declared = dict(Chem.FindMolChiralCenters(flat, includeUnassigned=True,
                                              useLegacyImplementation=False))
    probe = Chem.Mol(flat)
    Chem.AssignStereochemistryFrom3D(probe)
    from_geometry = dict(Chem.FindMolChiralCenters(probe, includeUnassigned=True,
                                                   useLegacyImplementation=False))
    return declared == from_geometry, declared, from_geometry


def assert_stereo_matches_geometry(mol: Chem.Mol, step: str) -> None:
    """Raise if the 3D structure does not realise the declared stereochemistry."""
    agree, declared, from_geometry = stereo_matches_geometry(mol)
    if not agree:
        name = mol.GetProp("_Name") if mol.HasProp("_Name") else "ligand"
        disagreeing = sorted(
            set(declared) | set(from_geometry),
            key=lambda i: i,
        )
        detail = ", ".join(
            f"atom {i}: declared {declared.get(i, '-')} but geometry says "
            f"{from_geometry.get(i, '-')}"
            for i in disagreeing
            if declared.get(i) != from_geometry.get(i)
        )
        raise ValueError(
            f"step {step!r} produced 3D coordinates for {name} that do not match "
            f"its declared stereochemistry ({detail}). The generated structure is "
            f"a different stereoisomer from the one in the input file."
        )


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

@dataclass
class LigandRecord:
    name: str
    mol: Chem.Mol
    affinity: float | None = None
    formula: str = ""
    heavy_atoms: int = 0
    rotatable_bonds: int = 0
    mol_weight: float = 0.0
    logp: float = 0.0
    hbd: int = 0
    hba: int = 0
    formal_charge: int = 0
    stereocentres: list[tuple[int, str]] = field(default_factory=list)
    unassigned_stereocentres: list[int] = field(default_factory=list)
    inchikey: str = ""
    smiles: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.warnings


def load_series(sdf_path: str | Path, affinity_field: str | None = None,
                sanitize: bool = True) -> list[LigandRecord]:
    """Read an SDF series and characterise every compound.

    Molecules that fail to parse are reported rather than skipped silently: a
    missing ligand that nobody notices is worse than a loud failure.
    """
    sdf_path = Path(sdf_path)
    if not sdf_path.exists():
        raise FileNotFoundError(
            f"ligand file not found: {sdf_path}\n"
            f"Expected the TYK2 series SDF. Run scripts/fetch_data.py first."
        )

    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=sanitize)
    records: list[LigandRecord] = []
    for index, mol in enumerate(supplier):
        if mol is None:
            records.append(
                LigandRecord(name=f"<unparsed #{index + 1}>", mol=None,
                             warnings=["RDKit could not parse this record"])
            )
            continue
        records.append(_characterise(mol, affinity_field))
    if not records:
        raise ValueError(f"{sdf_path} contained no records")
    return records


def _characterise(mol: Chem.Mol, affinity_field: str | None) -> LigandRecord:
    name = mol.GetProp("_Name") if mol.HasProp("_Name") else "<unnamed>"
    flat = Chem.RemoveHs(Chem.Mol(mol))

    affinity = None
    warnings: list[str] = []
    if affinity_field:
        if mol.HasProp(affinity_field):
            raw = mol.GetProp(affinity_field).strip()
            try:
                affinity = float(raw)
            except ValueError:
                warnings.append(f"field {affinity_field!r} is not a number: {raw!r}")
        else:
            warnings.append(f"no {affinity_field!r} field")

    centres = Chem.FindMolChiralCenters(flat, includeUnassigned=True,
                                        useLegacyImplementation=False)
    unassigned = [i for i, tag in centres if tag == "?"]
    if unassigned:
        warnings.append(
            f"{len(unassigned)} unassigned stereocentre(s) at atom(s) {unassigned}: "
            f"the 3D structure would be an arbitrary choice among stereoisomers"
        )

    charge = Chem.GetFormalCharge(flat)
    if abs(charge) > 2:
        warnings.append(f"unusual formal charge {charge:+d}; check the protonation state")

    record = LigandRecord(
        name=name,
        mol=mol,
        affinity=affinity,
        formula=rdMolDescriptors.CalcMolFormula(flat),
        heavy_atoms=flat.GetNumHeavyAtoms(),
        rotatable_bonds=rdMolDescriptors.CalcNumRotatableBonds(flat),
        mol_weight=Descriptors.MolWt(flat),
        logp=Descriptors.MolLogP(flat),
        hbd=rdMolDescriptors.CalcNumHBD(flat),
        hba=rdMolDescriptors.CalcNumHBA(flat),
        formal_charge=charge,
        stereocentres=[(i, t) for i, t in centres],
        unassigned_stereocentres=unassigned,
        inchikey=Chem.MolToInchiKey(flat),
        smiles=Chem.MolToSmiles(flat),
        warnings=warnings,
    )
    return record


def series_table(records: list[LigandRecord]):
    """Characterisation table for the whole series, as a pandas DataFrame."""
    import pandas as pd

    return pd.DataFrame(
        [
            {
                "ligand": r.name,
                "formula": r.formula,
                "MW": round(r.mol_weight, 1),
                "heavy_atoms": r.heavy_atoms,
                "rot_bonds": r.rotatable_bonds,
                "cLogP": round(r.logp, 2),
                "HBD": r.hbd,
                "HBA": r.hba,
                "charge": r.formal_charge,
                "stereocentres": len(r.stereocentres),
                "dG_exp_kcal_mol": r.affinity,
                "InChIKey": r.inchikey,
                "warnings": "; ".join(r.warnings),
            }
            for r in records
        ]
    )


# --------------------------------------------------------------------------
# 3D structure
# --------------------------------------------------------------------------

def prepare_3d(mol: Chem.Mol, *, seed: int = 20261209, n_conformers: int = 1,
               forcefield: str = "MMFF94s", max_steps: int = 500,
               keep_input_coordinates: bool = False) -> Chem.Mol:
    """Produce a clean 3D structure with explicit hydrogens.

    Why minimise at all, when Vina will search the torsions anyway? Because
    Vina does *not* relax bond lengths or angles: it treats them as fixed. A
    strained starting geometry is therefore carried, unrelaxed, through the
    whole docking run and biases every pose. Torsions are the part Vina
    explores; bonds and angles are the part we must hand it in good shape.

    Set ``keep_input_coordinates=True`` to keep an experimental pose and only
    add hydrogens - the right choice for a crystallographic reference ligand,
    where regenerating coordinates would throw away the measurement.
    """
    identity_before = Chem.Mol(mol)

    if keep_input_coordinates:
        if mol.GetNumConformers() == 0:
            raise ValueError("keep_input_coordinates=True but the molecule has no conformer")
        out = Chem.AddHs(mol, addCoords=True)
    else:
        out = Chem.AddHs(Chem.Mol(mol))
        params = AllChem.ETKDGv3()
        params.randomSeed = seed          # reproducibility: embedding is stochastic
        params.useSmallRingTorsions = True  # matters for the cyclopropyl compounds
        cids = AllChem.EmbedMultipleConfs(out, numConfs=max(1, n_conformers), params=params)
        if len(cids) == 0:
            raise RuntimeError(
                f"conformer generation failed for {mol.GetProp('_Name') if mol.HasProp('_Name') else 'ligand'}"
            )
        _minimise(out, forcefield, max_steps)
        if n_conformers > 1:
            out = _keep_lowest_energy_conformer(out, forcefield)

    if mol.HasProp("_Name"):
        out.SetProp("_Name", mol.GetProp("_Name"))
    for prop in mol.GetPropNames():
        out.SetProp(prop, mol.GetProp(prop))

    # Two independent checks, because they fail for different reasons:
    #  - the declared chemistry must be untouched;
    #  - the coordinates we just produced must realise that declaration.
    assert_identity_preserved(identity_before, out, step="prepare_3d")
    assert_stereo_matches_geometry(out, step="prepare_3d")
    return out


def _minimise(mol: Chem.Mol, forcefield: str, max_steps: int) -> None:
    """Relax every conformer in place, falling back if a force field is unavailable."""
    if forcefield.upper().startswith("MMFF"):
        variant = "MMFF94s" if forcefield.upper().endswith("S") else "MMFF94"
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=max_steps, mmffVariant=variant)
            return
        # MMFF has no parameters for some element/valence combinations; UFF is
        # broader but cruder. Say so rather than failing or pretending.
        print(f"  note: MMFF parameters unavailable, falling back to UFF")
    AllChem.UFFOptimizeMoleculeConfs(mol, maxIters=max_steps)


def _keep_lowest_energy_conformer(mol: Chem.Mol, forcefield: str) -> Chem.Mol:
    energies = []
    if forcefield.upper().startswith("MMFF") and AllChem.MMFFHasAllMoleculeParams(mol):
        props = AllChem.MMFFGetMoleculeProperties(mol)
        for cid in range(mol.GetNumConformers()):
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
            energies.append((ff.CalcEnergy(), cid))
    else:
        for cid in range(mol.GetNumConformers()):
            ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
            energies.append((ff.CalcEnergy(), cid))
    best = min(energies)[1]
    out = Chem.Mol(mol)
    out.RemoveAllConformers()
    out.AddConformer(mol.GetConformer(best), assignId=True)
    return out


def internal_strain(mol: Chem.Mol, forcefield: str = "MMFF94s") -> float:
    """Force-field energy of the current geometry, kcal/mol.

    Useful as a relative number only: compare the same molecule before and
    after minimisation. Absolute values are not comparable between compounds.
    """
    mol = Chem.AddHs(mol, addCoords=True) if not _has_hydrogens(mol) else mol
    if forcefield.upper().startswith("MMFF") and AllChem.MMFFHasAllMoleculeParams(mol):
        props = AllChem.MMFFGetMoleculeProperties(mol)
        ff = AllChem.MMFFGetMoleculeForceField(mol, props)
    else:
        ff = AllChem.UFFGetMoleculeForceField(mol)
    return float(ff.CalcEnergy())


def _has_hydrogens(mol: Chem.Mol) -> bool:
    return any(a.GetAtomicNum() == 1 for a in mol.GetAtoms())


# Two published definitions of "rotatable bond", both in common use.
#
# NON_STRICT is the original Veber/Lipinski-style rule: any single, non-ring
# bond between two non-terminal heavy atoms.
#
# STRICT is RDKit's default for CalcNumRotatableBonds. It additionally excludes
# bonds whose rotation is either hindered or inconsequential: amide and
# thioamide C-N bonds (partial double-bond character), and bonds to groups with
# three identical substituents such as -CF3 and tert-butyl, where rotation
# produces an indistinguishable structure.
#
# The distinction is not pedantry. For ejm_44 of this series the two
# definitions give 6 and 3. Quoting "the" number of rotatable bonds without
# saying which definition was used therefore means very little - and neither
# number is necessarily the count of torsions AutoDock Vina will actually
# search, which is decided by the PDBQT writer (see docking.py).
_NON_STRICT_SMARTS = "[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]"
_STRICT_SMARTS = (
    "[!$(*#*)&!D1&!$(C(F)(F)F)&!$(C(Cl)(Cl)Cl)&!$(C(Br)(Br)Br)"
    "&!$(C([CH3])([CH3])[CH3])&!$([CD3](=[N,O,S])-!@[#7,O,S!D1])"
    "&!$([#7,O,S!D1]-!@[CD3]=[N,O,S])&!$([CD3](=[N+])-!@[#7!D1])"
    "&!$([#7!D1]-!@[CD3]=[N+])]"
    "-!@[!$(*#*)&!D1&!$(C(F)(F)F)&!$(C(Cl)(Cl)Cl)&!$(C(Br)(Br)Br)"
    "&!$(C([CH3])([CH3])[CH3])]"
)


def rotatable_bond_detail(mol: Chem.Mol, strict: bool = True) -> list[tuple[int, int, str]]:
    """List the rotatable bonds of a molecule, with the atoms involved.

    With ``strict=True`` (the default) the count agrees with RDKit's
    ``CalcNumRotatableBonds``; with ``strict=False`` it follows the broader
    Veber/Lipinski rule. See the module-level comment on the two definitions.

    Why the count matters: each rotatable bond adds a dimension to the
    conformational space the Monte Carlo search has to cover, so search
    difficulty grows steeply with it.
    """
    pattern = Chem.MolFromSmarts(_STRICT_SMARTS if strict else _NON_STRICT_SMARTS)
    out = []
    for i, j in mol.GetSubstructMatches(pattern):
        a, b = mol.GetAtomWithIdx(i), mol.GetAtomWithIdx(j)
        out.append((i, j, f"{a.GetSymbol()}{i}-{b.GetSymbol()}{j}"))
    return out


def write_sdf(records_or_mols, path: str | Path) -> Path:
    """Write molecules to an SDF, keeping names and data fields."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(path))
    try:
        for item in records_or_mols:
            mol = item.mol if isinstance(item, LigandRecord) else item
            if mol is not None:
                writer.write(mol)
    finally:
        writer.close()
    return path
