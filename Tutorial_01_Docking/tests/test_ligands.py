"""Tests for ligand preparation.

The point of these tests is chemical bookkeeping: the pipeline must not quietly
change what the molecules are.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TUTORIAL = HERE.parent
sys.path.insert(0, str(TUTORIAL / "scripts"))

import ligands as lg  # noqa: E402

from rdkit import Chem  # noqa: E402

LIGANDS = TUTORIAL / "data" / "tyk2_ligands.sdf"


@pytest.fixture(scope="module")
def series():
    return lg.load_series(LIGANDS, affinity_field="r_exp_dg")


# ------------------------------------------------------------------ loading

def test_series_loads_completely(series):
    assert len(series) == 16, "the TYK2 benchmark series has 16 compounds"
    assert all(r.mol is not None for r in series), "a record failed to parse"
    names = {r.name for r in series}
    assert "ejm_46" in names
    assert "jmc_23" in names


def test_every_compound_has_experimental_affinity(series):
    missing = [r.name for r in series if r.affinity is None]
    assert not missing, f"missing dG for {missing}"
    values = [r.affinity for r in series]
    # Range reported for this benchmark set, in kcal/mol.
    assert min(values) == pytest.approx(-11.70, abs=0.01)
    assert max(values) == pytest.approx(-7.42, abs=0.01)


def test_series_is_congeneric_and_neutral(series):
    """All 16 share the dichlorobenzamide-aminopyridine core and carry no charge.

    Both facts matter downstream: a congeneric series is the hard case for
    docking-based ranking, and neutral ligands keep the system charge simple
    when the complex goes to molecular dynamics.
    """
    core = Chem.MolFromSmarts("c1(Cl)cccc(Cl)c1C(=O)Nc1ccncc1")
    for r in series:
        flat = Chem.RemoveHs(r.mol)
        assert flat.HasSubstructMatch(core), f"{r.name} lacks the common core"
        assert r.formal_charge == 0, f"{r.name} has charge {r.formal_charge}"


def test_stereochemistry_is_fully_assigned(series):
    """No compound may carry an unassigned stereocentre.

    An unassigned centre means the 3D structure is an arbitrary pick among
    stereoisomers, which would make the docking result arbitrary too.
    """
    for r in series:
        assert not r.unassigned_stereocentres, (
            f"{r.name} has unassigned stereocentres at {r.unassigned_stereocentres}"
        )
    chiral = {r.name: len(r.stereocentres) for r in series if r.stereocentres}
    # The four cyclopropane-substituted compounds each have two centres.
    assert chiral == {"jmc_23": 2, "jmc_28": 2, "jmc_27": 2, "jmc_30": 2}, chiral


def test_missing_file_gives_an_actionable_error():
    with pytest.raises(FileNotFoundError, match="fetch_data"):
        lg.load_series(TUTORIAL / "data" / "does_not_exist.sdf")


def test_unparsable_record_is_reported_not_skipped(tmp_path):
    bad = tmp_path / "broken.sdf"
    bad.write_text("not an sdf at all\n$$$$\n")
    records = lg.load_series(bad, sanitize=False)
    assert len(records) == 1
    assert records[0].mol is None
    assert records[0].warnings


# ------------------------------------------------------------------ identity

def test_chemical_identity_ignores_atom_order_and_conformation(series):
    r = series[0]
    flat = Chem.RemoveHs(r.mol)
    renumbered = Chem.RenumberAtoms(flat, list(range(flat.GetNumAtoms()))[::-1])
    assert lg.chemical_identity(flat)["inchi"] == lg.chemical_identity(renumbered)["inchi"]


def test_identity_check_catches_a_changed_compound(series):
    a = Chem.RemoveHs(next(r.mol for r in series if r.name == "ejm_46"))
    b = Chem.RemoveHs(next(r.mol for r in series if r.name == "ejm_47"))
    lg.assert_identity_preserved(a, a, step="no-op")  # must not raise
    with pytest.raises(ValueError, match="changed the compound"):
        lg.assert_identity_preserved(a, b, step="deliberate mismatch")


def _flip_first_stereocentre(mol: Chem.Mol) -> Chem.Mol:
    """Invert one declared stereocentre, returning a different diastereomer.

    The conformer is dropped on purpose: with 3D coordinates present the InChI
    layer is perceived from the geometry, so a flag flip alone would not show up
    there. That behaviour is itself pinned down by
    ``test_identity_ignores_tag_flip_while_a_conformer_is_attached``.
    """
    out = Chem.Mol(mol)
    out.RemoveAllConformers()
    centres = Chem.FindMolChiralCenters(out, useLegacyImplementation=False)
    if not centres:
        raise ValueError("molecule has no assigned stereocentre")
    atom = out.GetAtomWithIdx(centres[0][0])
    atom.SetChiralTag(
        Chem.ChiralType.CHI_TETRAHEDRAL_CCW
        if atom.GetChiralTag() == Chem.ChiralType.CHI_TETRAHEDRAL_CW
        else Chem.ChiralType.CHI_TETRAHEDRAL_CW
    )
    Chem.AssignStereochemistry(out, cleanIt=True, force=True)
    return out


def test_identity_check_catches_a_flipped_stereocentre(series):
    """The check must be sensitive to stereochemistry, not just constitution."""
    mol = Chem.RemoveHs(next(r.mol for r in series if r.name == "jmc_28"))
    flipped = _flip_first_stereocentre(mol)
    # Sanity: the flip really did produce a different diastereomer.
    assert (Chem.FindMolChiralCenters(flipped, useLegacyImplementation=False)
            != Chem.FindMolChiralCenters(Chem.RemoveHs(mol), useLegacyImplementation=False))
    with pytest.raises(ValueError, match="changed the compound"):
        lg.assert_identity_preserved(mol, flipped, step="flip")


def test_identity_ignores_tag_flip_while_a_conformer_is_attached(series):
    """Documents why chemical_identity drops conformers before hashing.

    RDKit routes InChI generation through a molblock. With 3D coordinates
    present, the InChI library perceives stereochemistry from those coordinates
    and ignores the atoms' stereo flags - so inverting a flag without moving any
    atom leaves the InChI unchanged. Stripping the conformer is what makes the
    identity reflect the *declared* chemistry, and it is why geometry gets its
    own separate check.
    """
    mol = Chem.RemoveHs(next(r.mol for r in series if r.name == "jmc_28"))
    assert mol.GetNumConformers() == 1
    with_conformer = Chem.Mol(mol)
    atom = with_conformer.GetAtomWithIdx(
        Chem.FindMolChiralCenters(mol, useLegacyImplementation=False)[0][0]
    )
    atom.SetChiralTag(
        Chem.ChiralType.CHI_TETRAHEDRAL_CCW
        if atom.GetChiralTag() == Chem.ChiralType.CHI_TETRAHEDRAL_CW
        else Chem.ChiralType.CHI_TETRAHEDRAL_CW
    )
    # Coordinates untouched, so the geometry-derived InChI is unchanged.
    assert Chem.MolToInchi(mol) == Chem.MolToInchi(with_conformer)
    # Our identity function removes the conformer first, so it *does* notice.
    assert (lg.chemical_identity(mol)["inchi"]
            != lg.chemical_identity(with_conformer)["inchi"])


# ------------------------------------------------- stereochemistry vs geometry

def test_input_series_geometry_matches_declared_stereochemistry(series):
    """Every deposited conformer must realise its own stereo assignment."""
    for r in series:
        agree, declared, from_geometry = lg.stereo_matches_geometry(r.mol)
        assert agree, f"{r.name}: declared {declared} but geometry gives {from_geometry}"


def test_geometry_check_catches_a_wrong_stereoisomer(series):
    """Build coordinates for the mirror image and confirm the check fires.

    Reflecting every atom through a plane inverts all stereocentres in the
    geometry while leaving the declared flags alone - exactly the situation of a
    3D structure generated for the wrong stereoisomer.
    """
    import numpy as np

    mol = Chem.AddHs(next(r.mol for r in series if r.name == "jmc_28"), addCoords=True)
    mirrored = Chem.Mol(mol)
    conf = mirrored.GetConformer()
    for i, p in enumerate(conf.GetPositions()):
        conf.SetAtomPosition(i, np.array([-p[0], p[1], p[2]]).tolist())

    agree, _, _ = lg.stereo_matches_geometry(mirrored)
    assert not agree, "mirror image should disagree with the declared stereochemistry"
    with pytest.raises(ValueError, match="different stereoisomer"):
        lg.assert_stereo_matches_geometry(mirrored, step="mirror")


def test_achiral_compound_passes_the_geometry_check(series):
    r = next(x for x in series if not x.stereocentres)
    agree, declared, _ = lg.stereo_matches_geometry(r.mol)
    assert agree and declared == {}


# ----------------------------------------------------------------- 3D setup

def test_prepare_3d_keeps_the_compound_and_adds_hydrogens(series):
    r = next(x for x in series if x.name == "ejm_46")
    out = lg.prepare_3d(r.mol, seed=42)
    assert out.GetNumConformers() == 1
    assert any(a.GetAtomicNum() == 1 for a in out.GetAtoms()), "hydrogens missing"
    # Identity preserved (prepare_3d asserts internally, this is belt and braces)
    assert (lg.chemical_identity(out)["inchikey"]
            == lg.chemical_identity(r.mol)["inchikey"])
    assert out.GetProp("_Name") == "ejm_46"
    # Data fields must survive, or the affinity is lost at the first step.
    assert out.HasProp("r_exp_dg")


def test_prepare_3d_preserves_stereochemistry_of_every_chiral_compound(series):
    """The cyclopropane compounds are the ones at risk from re-embedding."""
    for r in series:
        if not r.stereocentres:
            continue
        out = lg.prepare_3d(r.mol, seed=7)
        before = Chem.FindMolChiralCenters(Chem.RemoveHs(r.mol), useLegacyImplementation=False)
        after = Chem.FindMolChiralCenters(Chem.RemoveHs(out), useLegacyImplementation=False)
        assert before == after, f"{r.name}: {before} -> {after}"


def test_prepare_3d_is_reproducible_with_a_fixed_seed(series):
    import numpy as np

    r = next(x for x in series if x.name == "jmc_23")
    a = lg.prepare_3d(r.mol, seed=123).GetConformer().GetPositions()
    b = lg.prepare_3d(r.mol, seed=123).GetConformer().GetPositions()
    assert np.allclose(a, b, atol=1e-6), "same seed must give the same geometry"


def test_keep_input_coordinates_does_not_move_heavy_atoms(series):
    """For a crystallographic pose we add hydrogens and change nothing else."""
    import numpy as np

    r = next(x for x in series if x.name == "ejm_46")
    before = Chem.RemoveHs(r.mol).GetConformer().GetPositions()
    out = lg.prepare_3d(r.mol, keep_input_coordinates=True)
    after = Chem.RemoveHs(out).GetConformer().GetPositions()
    assert np.allclose(before, after, atol=1e-6)


def test_minimisation_lowers_the_internal_energy(series):
    r = next(x for x in series if x.name == "ejm_49")
    raw = Chem.AddHs(r.mol, addCoords=True)
    relaxed = lg.prepare_3d(r.mol, seed=5)
    assert lg.internal_strain(relaxed) < lg.internal_strain(raw) + 1e-6


def test_rotatable_bond_detail_agrees_with_the_descriptor(series):
    """The strict listing must match RDKit's own strict count, compound by compound."""
    from rdkit.Chem import rdMolDescriptors

    for r in series:
        flat = Chem.RemoveHs(r.mol)
        assert (len(lg.rotatable_bond_detail(flat, strict=True))
                == rdMolDescriptors.CalcNumRotatableBonds(flat)), r.name


def test_the_two_rotatable_bond_definitions_really_differ(series):
    """Guards the teaching point rather than just the code.

    If this ever stops being true, the discussion of definition-dependence in
    the notebook would be making a claim the data no longer supports.
    """
    from rdkit.Chem import rdMolDescriptors

    flat = Chem.RemoveHs(next(r.mol for r in series if r.name == "ejm_44"))
    strict = len(lg.rotatable_bond_detail(flat, strict=True))
    loose = len(lg.rotatable_bond_detail(flat, strict=False))
    assert strict == 3 and loose == 6, (strict, loose)
    assert loose == rdMolDescriptors.CalcNumRotatableBonds(
        flat, rdMolDescriptors.NumRotatableBondsOptions.NonStrict
    )


# -------------------------------------------------------------------- table

def test_series_table_is_complete(series):
    df = lg.series_table(series)
    assert len(df) == 16
    assert df["dG_exp_kcal_mol"].notna().all()
    assert df["InChIKey"].nunique() == 16, "duplicate compounds in the series"
    assert (df["heavy_atoms"].between(21, 26)).all()


def test_round_trip_through_sdf_preserves_identity(series, tmp_path):
    out = tmp_path / "prepared.sdf"
    prepared = [lg.prepare_3d(r.mol, seed=11) for r in series[:4]]
    lg.write_sdf(prepared, out)
    reread = lg.load_series(out, affinity_field="r_exp_dg")
    assert len(reread) == 4
    for original, back in zip(prepared, reread):
        assert (lg.chemical_identity(original)["inchikey"]
                == lg.chemical_identity(back.mol)["inchikey"])
        assert back.affinity is not None
