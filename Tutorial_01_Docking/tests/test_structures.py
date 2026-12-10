"""Tests for the structure-handling layer of Tutorial 01.

Run from the tutorial directory:

    python -m pytest tests/ -v

The tests use the real 4GIH entry and the real benchmark files, because the
things most likely to break - column offsets, coordinate frames, symmetry in
RMSD - only break on real data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
TUTORIAL = HERE.parent
sys.path.insert(0, str(TUTORIAL / "scripts"))

import structures as st  # noqa: E402

DATA = TUTORIAL / "data"
CRYSTAL = DATA / "4GIH.pdb"
PREPARED = DATA / "tyk2_4gih_reference_prepared.pdb"
LIGANDS = DATA / "tyk2_ligands.sdf"

needs_crystal = pytest.mark.skipif(
    not CRYSTAL.exists(),
    reason="4GIH.pdb not downloaded yet; run scripts/fetch_data.py",
)


# ----------------------------------------------------------------- parsing

@needs_crystal
def test_parse_pdb_reads_expected_content():
    atoms = st.parse_pdb(CRYSTAL)
    assert len(atoms) > 2000
    protein = st.select(atoms, record="ATOM", chain="A")
    assert len(protein) == 2341, "atom count of 4GIH chain A changed"
    # coordinates must be finite and in a plausible range for a 2 A structure
    xyz = np.array([a.xyz for a in protein])
    assert np.isfinite(xyz).all()
    assert np.abs(xyz).max() < 500


@needs_crystal
def test_element_column_is_read_not_guessed():
    """The element column drives RDKit's bond perception; it must be correct."""
    lig = st.select(st.parse_pdb(CRYSTAL), resname="0X5")
    elements = sorted({a.element for a in lig})
    assert elements == ["C", "CL", "N", "O"], elements
    assert len(lig) == 23


@needs_crystal
def test_inspect_structure_surfaces_the_real_issues():
    rep = st.inspect_structure(CRYSTAL)
    assert rep.pdb_id == "4GIH"
    assert "TYK2" in rep.title.upper()
    assert rep.resolution == pytest.approx(2.00, abs=0.01)
    assert "X-RAY" in rep.method.upper()
    assert list(rep.chains) == ["A"], "4GIH should contain a single protein chain"
    assert rep.waters == 119
    assert "0X5" in rep.heteroatoms and rep.heteroatoms["0X5"] == 23
    # The deposited construct is engineered; the report must say so rather than
    # let a student assume they are looking at the wild-type sequence.
    assert rep.header_mutation_flag is True
    assert rep.missing_residues, "REMARK 465 block was not parsed"


# ------------------------------------------------------- frame reconciliation

@needs_crystal
def test_prepared_structure_is_the_same_protein_in_another_frame():
    cry = st.parse_pdb(CRYSTAL)
    pre = st.parse_pdb(PREPARED)
    mobile, target, used, differing = st.match_ca_atoms(
        pre, st.select(cry, record="ATOM", chain="A")
    )
    assert len(used) > 270
    tf = st.kabsch(mobile, target)
    # Same protein, so the fit must be tight: this is the check that catches a
    # wrong chain, a wrong entry, or an off-by-one in residue numbering.
    assert tf.rmsd < 0.5, f"CA superposition RMSD {tf.rmsd:.3f} A is too large"
    # And the frames really are different, which is the whole point.
    assert np.linalg.norm(tf.source_centroid - tf.target_centroid) > 5.0
    # Seven engineered positions differ; they must be reported, not dropped.
    assert len(differing) == 7, differing


@needs_crystal
def test_ligands_sdf_lives_in_the_prepared_frame_not_the_crystal_frame():
    """The trap this dataset sets, pinned down as a test.

    In the crystal frame the benchmark ligands land on the protein surface. Only
    after the rigid transform do they occupy the ATP site.
    """
    from rdkit import Chem

    cry = st.parse_pdb(CRYSTAL)
    pre = st.parse_pdb(PREPARED)
    prot = st.select(cry, record="ATOM", chain="A")
    mobile, target, _, _ = st.match_ca_atoms(pre, prot)
    tf = st.kabsch(mobile, target)

    mol = Chem.RemoveHs(next(m for m in Chem.SDMolSupplier(str(LIGANDS)) if m is not None))
    raw = mol.GetConformer().GetPositions()

    untransformed = st.pocket_residues(raw, prot, cutoff=4.5)
    transformed = st.pocket_residues(tf.apply(raw), prot, cutoff=4.5)

    assert len(transformed) > 15, "transformed pose should be buried in the pocket"
    assert len(untransformed) < len(transformed)
    # The transformed pose must contact the catalytic machinery of the ATP site.
    nums = {r for r, _ in transformed}
    assert {904, 905, 906} & nums, "glycine-rich loop contact missing"
    assert 1041 in nums, "DFG aspartate contact missing"


@needs_crystal
def test_reference_pose_of_ejm_46_reproduces_the_crystal_ligand():
    """ejm_46 of the series is the 4GIH co-crystal ligand 0X5.

    After reconciling the frames, the benchmark pose must land on the
    crystallographic pose. This simultaneously validates the transform, the
    bond-order transfer, and the in-place symmetry-corrected RMSD.
    """
    from rdkit import Chem

    cry = st.parse_pdb(CRYSTAL)
    pre = st.parse_pdb(PREPARED)
    prot = st.select(cry, record="ATOM", chain="A")
    mobile, target, _, _ = st.match_ca_atoms(pre, prot)
    tf = st.kabsch(mobile, target)

    mols = {m.GetProp("_Name"): m for m in Chem.SDMolSupplier(str(LIGANDS)) if m is not None}
    ejm46 = Chem.RemoveHs(mols["ejm_46"])
    conf = ejm46.GetConformer()
    for i, p in enumerate(tf.apply(conf.GetPositions())):
        conf.SetAtomPosition(i, p.tolist())

    x05 = st.crystal_ligand_to_rdkit(CRYSTAL, "0X5", ejm46, resseq=1201)
    rmsd = st.pose_rmsd(ejm46, x05)
    assert rmsd < 0.6, f"ejm_46 should match the 0X5 crystal pose, got {rmsd:.2f} A"


# -------------------------------------------------------------------- RMSD

def test_pose_rmsd_is_zero_for_a_molecule_against_itself():
    from rdkit import Chem

    mol = Chem.RemoveHs(next(m for m in Chem.SDMolSupplier(str(LIGANDS)) if m is not None))
    assert st.pose_rmsd(mol, mol) == pytest.approx(0.0, abs=1e-6)


def test_pose_rmsd_does_not_superimpose():
    """A rigidly displaced copy must report the displacement, not zero.

    If RMSD were computed after superposition, translating a pose by 5 A would
    still give 0 - and every docking run would look like a success.
    """
    from rdkit import Chem

    mol = Chem.RemoveHs(next(m for m in Chem.SDMolSupplier(str(LIGANDS)) if m is not None))
    moved = Chem.Mol(mol)
    conf = moved.GetConformer()
    shift = np.array([5.0, 0.0, 0.0])
    for i, p in enumerate(conf.GetPositions()):
        conf.SetAtomPosition(i, (p + shift).tolist())
    assert st.pose_rmsd(mol, moved) == pytest.approx(5.0, abs=1e-6)


def test_pose_rmsd_handles_symmetry_equivalent_atoms():
    """Relabelling symmetry-equivalent atoms must not change the RMSD.

    The 2,6-dichlorophenyl ring of this series is the real case: the two
    chlorines are chemically equivalent, so a pose that is correct but has the
    ring numbered the other way round must still score ~0.
    """
    from rdkit import Chem

    mols = {m.GetProp("_Name"): m for m in Chem.SDMolSupplier(str(LIGANDS)) if m is not None}
    mol = Chem.RemoveHs(mols["ejm_46"])
    # Renumber the atoms: a different file, same molecule, same coordinates.
    order = list(range(mol.GetNumAtoms()))[::-1]
    renumbered = Chem.RenumberAtoms(mol, order)
    assert st.pose_rmsd(renumbered, mol) == pytest.approx(0.0, abs=1e-6)


def test_pose_rmsd_rejects_different_compounds():
    from rdkit import Chem

    mols = {m.GetProp("_Name"): m for m in Chem.SDMolSupplier(str(LIGANDS)) if m is not None}
    with pytest.raises(ValueError, match="not the same compound"):
        st.pose_rmsd(Chem.RemoveHs(mols["ejm_31"]), Chem.RemoveHs(mols["ejm_49"]))


# --------------------------------------------------------------------- box

def test_box_geometry_and_containment():
    box = st.Box(np.array([0.0, 0.0, 0.0]), np.array([10.0, 10.0, 10.0]))
    assert box.volume == pytest.approx(1000.0)
    assert box.contains(np.array([[0.0, 0.0, 0.0]]))[0]
    assert not box.contains(np.array([[6.0, 0.0, 0.0]]))[0]
    assert box.clearance(np.array([[0.0, 0.0, 0.0]])) == pytest.approx(5.0)
    assert box.clearance(np.array([[6.0, 0.0, 0.0]])) < 0


def test_box_from_ligand_is_cubic_and_adds_margin_on_both_sides():
    xyz = np.array([[0.0, 0.0, 0.0], [4.0, 2.0, 1.0]])
    box = st.box_from_ligand(xyz, margin=5.0, cubic=True)
    assert box.size.tolist() == [14.0, 14.0, 14.0]  # 4 A span + 2 x 5 A
    assert box.center.tolist() == [2.0, 1.0, 0.5]


@needs_crystal
def test_configured_box_holds_every_reference_pose_and_stays_focused():
    """The box in config/docking_config.yaml must be justified by the data."""
    import yaml
    from rdkit import Chem

    cfg = yaml.safe_load((TUTORIAL / "config" / "docking_config.yaml").read_text())
    box = st.Box(np.array(cfg["docking_box"]["center"], dtype=float),
                 np.array(cfg["docking_box"]["size"], dtype=float))

    cry = st.parse_pdb(CRYSTAL)
    pre = st.parse_pdb(PREPARED)
    prot = st.select(cry, record="ATOM", chain="A")
    mobile, target, _, _ = st.match_ca_atoms(pre, prot)
    tf = st.kabsch(mobile, target)

    worst = np.inf
    spans = []
    for m in Chem.SDMolSupplier(str(LIGANDS)):
        if m is None:
            continue
        xyz = tf.apply(Chem.RemoveHs(m).GetConformer().GetPositions())
        assert box.contains(xyz).all(), f"{m.GetProp('_Name')} falls outside the box"
        worst = min(worst, box.clearance(xyz))
        spans.append(st.max_internal_distance(xyz))

    assert worst > 2.0, f"tightest clearance only {worst:.2f} A"
    # The box must exceed the largest ligand span so Vina can rotate the ligand.
    assert box.size.min() > max(spans), "box too small for the largest ligand to rotate"

    n_atoms, n_res, pct = st.box_protein_content(box, prot)
    assert pct < 25.0, f"box encloses {pct:.1f}% of the protein: not a focused box"


# ------------------------------------------------------------- thermodynamics

def test_dg_from_kd_matches_the_crystal_ligand_affinity():
    """0X5 has a reported Ki of 4.8 nM; the series lists dG = -11.31 kcal/mol.

    Treating that Ki as a dissociation constant must reproduce the tabulated
    value, which is the evidence that the SDF field really is dG from Ki.
    """
    dg = st.dg_from_dissociation_constant(4.8e-9, temperature=298.15)
    assert dg == pytest.approx(-11.31, abs=0.1)


def test_dg_from_kd_rejects_nonsense():
    with pytest.raises(ValueError):
        st.dg_from_dissociation_constant(0.0)
