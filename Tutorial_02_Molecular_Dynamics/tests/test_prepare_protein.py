"""Tests for reverting the crystallisation construct and checking the result.

4GIH is not wild-type TYK2. Seven residues were substituted to make the
protein crystallise, and the simulation is meant to model the real enzyme, so
they are reverted before anything else happens. Transplanting a side chain is
the kind of edit that goes wrong quietly: the residue ends up named correctly
and short of atoms, and `pdb2gmx` then fails with a message about an atom not
found, several steps later and far from the cause.

The check that catches it is counting, not comparing. A sequence comparison
reads CA atoms, so a residue stripped of its entire side chain still reads as
the right residue.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TUTORIAL = HERE.parent
sys.path.insert(0, str(TUTORIAL / "scripts"))
sys.path.insert(0, str(TUTORIAL.parent / "Tutorial_01_Docking" / "scripts"))

import prepare_protein as pp  # noqa: E402


def pdb_line(serial: int, name: str, resname: str, chain: str, resseq: int,
             x: float, y: float, z: float, element: str = "",
             record: str = "ATOM  ") -> str:
    element = element or name.lstrip("0123456789")[:1]
    return (f"{record}{serial:>5} {name:<4}{'':1}{resname:>3} {chain}"
            f"{resseq:>4}{'':4}{x:8.3f}{y:8.3f}{z:8.3f}"
            f"{1.00:6.2f}{0.00:6.2f}{'':10}{element:>2}")


def residue(resseq: int, resname: str, atoms, chain: str = "A",
            start_serial: int = 1, origin=(0.0, 0.0, 0.0)):
    """One residue's worth of ATOM records, spaced 1.5 A apart along x."""
    lines = []
    for index, name in enumerate(atoms):
        lines.append(pdb_line(start_serial + index, name, resname, chain,
                              resseq, origin[0] + 1.5 * index,
                              origin[1], origin[2]))
    return lines


# Full heavy-atom sets, so a complete residue can be built in a fixture.
CYS_ATOMS = ["N", "CA", "C", "O", "CB", "SG"]
GLN_ATOMS = ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"]
GLU_ATOMS = ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"]
LYS_ATOMS = ["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"]
ASP_ATOMS = ["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"]


def complete_structure(tmp_path, *, break_residue=None, rename=None) -> Path:
    """All seven reverted residues, complete, unless asked to damage one."""
    wild_atoms = {"CYS": CYS_ATOMS, "GLN": GLN_ATOMS, "GLU": GLU_ATOMS,
                  "LYS": LYS_ATOMS, "ASP": ASP_ATOMS}
    lines, serial = [], 1
    for offset, (resseq, (_, wild)) in enumerate(
            sorted(pp.ENGINEERED_SUBSTITUTIONS.items())):
        atoms = list(wild_atoms[wild])
        name = wild
        if resseq == break_residue:
            atoms = atoms[:4]          # backbone only: the side chain is gone
        if rename and resseq == rename[0]:
            name = rename[1]
        lines += residue(resseq, name, atoms, start_serial=serial,
                         origin=(10.0 * offset, 0.0, 0.0))
        serial += len(atoms)
    path = tmp_path / "reverted.pdb"
    path.write_text("\n".join(lines) + "\nEND\n")
    return path


# ===================================================== the substitution table

def test_all_seven_construct_substitutions_are_listed():
    """4GIH's construct differs from wild-type TYK2 at exactly these sites."""
    assert len(pp.ENGINEERED_SUBSTITUTIONS) == 7
    assert pp.ENGINEERED_SUBSTITUTIONS[936] == ("ALA", "CYS")
    assert pp.ENGINEERED_SUBSTITUTIONS[1023] == ("ASN", "ASP")
    assert pp.ENGINEERED_SUBSTITUTIONS[1177] == ("ARG", "GLN")


def test_every_wild_type_target_has_a_heavy_atom_count():
    """Without a count, a residue is restored and never verified."""
    for resseq, (_, wild) in pp.ENGINEERED_SUBSTITUTIONS.items():
        assert wild in pp.HEAVY_ATOM_COUNTS, f"{wild}{resseq} cannot be checked"


def test_the_substitution_always_changes_the_residue():
    for resseq, (crystal, wild) in pp.ENGINEERED_SUBSTITUTIONS.items():
        assert crystal != wild, f"{resseq} lists the same residue twice"


@pytest.mark.parametrize("resname,count", [("GLY", 4), ("ALA", 5), ("VAL", 7),
                                           ("ASP", 8), ("TRP", 14), ("TYR", 12)])
def test_heavy_atom_counts_are_right(resname, count):
    """A wrong count here would reject a good structure or pass a broken one."""
    assert pp.HEAVY_ATOM_COUNTS[resname] == count


def test_all_twenty_amino_acids_are_covered():
    assert len(pp.HEAVY_ATOM_COUNTS) == 20


# ================================================ the completeness check

def test_a_complete_structure_passes(tmp_path):
    pp._assert_residues_complete(complete_structure(tmp_path), chain="A")


def test_a_side_chain_silently_missing_is_caught(tmp_path):
    """The bug this check exists for.

    The residue is named correctly and has its backbone, so a sequence
    comparison sees nothing wrong. Only counting atoms finds it.
    """
    pdb = complete_structure(tmp_path, break_residue=936)
    with pytest.raises(ValueError) as raised:
        pp._assert_residues_complete(pdb, chain="A")

    message = str(raised.value)
    assert "936" in message, "the failure must name the residue"
    assert "4 heavy atoms, expected 6" in message, (
        "the failure must say what was counted and what was expected")


def test_the_error_explains_what_would_have_happened_later(tmp_path):
    """A message that only says 'incomplete' sends the reader to the wrong place."""
    pdb = complete_structure(tmp_path, break_residue=971)
    with pytest.raises(ValueError, match="pdb2gmx"):
        pp._assert_residues_complete(pdb, chain="A")


def test_a_residue_left_as_the_crystal_variant_is_caught(tmp_path):
    """Reversion skipped entirely: still ALA where CYS was expected."""
    pdb = complete_structure(tmp_path, rename=(936, "ALA"))
    with pytest.raises(ValueError, match="named ALA, expected CYS"):
        pp._assert_residues_complete(pdb, chain="A")


def test_a_missing_residue_is_caught(tmp_path):
    """Not merely incomplete - absent."""
    pdb = complete_structure(tmp_path)
    kept = [line for line in pdb.read_text().splitlines()
            if not (line.startswith("ATOM") and int(line[22:26]) == 1142)]
    pdb.write_text("\n".join(kept) + "\n")
    with pytest.raises(ValueError, match="1142"):
        pp._assert_residues_complete(pdb, chain="A")


def test_hydrogens_are_not_counted(tmp_path):
    """The counts are heavy-atom counts; a file with hydrogens must still pass."""
    pdb = complete_structure(tmp_path)
    lines = pdb.read_text().splitlines()
    extra = [pdb_line(900 + i, f"H{i}", "CYS", "A", 936, 50.0, 50.0, 50.0,
                      element="H") for i in range(1, 6)]
    pdb.write_text("\n".join(lines[:-1] + extra) + "\nEND\n")
    pp._assert_residues_complete(pdb, chain="A")


def test_crystallographic_waters_are_not_counted(tmp_path):
    """HOH records near a restored residue must not inflate its atom count."""
    pdb = complete_structure(tmp_path)
    lines = pdb.read_text().splitlines()
    water = pdb_line(999, "O", "HOH", "A", 936, 1.0, 1.0, 1.0,
                     element="O", record="HETATM")
    pdb.write_text("\n".join(lines[:-1] + [water]) + "\nEND\n")
    pp._assert_residues_complete(pdb, chain="A")


# ================================================= waters a side chain displaces

def test_a_water_on_top_of_a_restored_side_chain_is_found(tmp_path):
    """Restoring a side chain can put an atom where a water already sits.

    Left in place, the two overlap and minimisation has to push them apart,
    which is at best noise and at worst a distorted starting structure.
    """
    crystal = tmp_path / "crystal.pdb"
    crystal.write_text("\n".join([
        pdb_line(1, "O", "HOH", "A", 1301, 0.5, 0.0, 0.0,
                 element="O", record="HETATM"),
        pdb_line(2, "O", "HOH", "A", 1302, 40.0, 0.0, 0.0,
                 element="O", record="HETATM"),
    ]) + "\nEND\n")

    reverted = {936: [pdb_line(1, "SG", "CYS", "A", 936, 0.0, 0.0, 0.0,
                               element="S")]}
    displaced = pp._waters_displaced_by(
        crystal, reverted, chain="A", cutoff=pp.WATER_DISPLACEMENT_CUTOFF)

    assert 1301 in displaced, "a water 0.5 A from a restored atom was missed"
    assert 1302 not in displaced, "a water 40 A away was wrongly flagged"
    assert displaced[1301]["against"] == "CYS936:SG"
    assert displaced[1301]["distance"] == 0.5


def test_nothing_reverted_means_nothing_displaced(tmp_path):
    crystal = tmp_path / "crystal.pdb"
    crystal.write_text(pdb_line(1, "O", "HOH", "A", 1301, 0.0, 0.0, 0.0,
                                element="O", record="HETATM") + "\nEND\n")
    assert pp._waters_displaced_by(crystal, {}, chain="A", cutoff=2.4) == {}


def test_a_water_is_reported_against_its_closest_atom(tmp_path):
    """Two restored atoms in range: the nearer one is the useful explanation."""
    crystal = tmp_path / "crystal.pdb"
    crystal.write_text(pdb_line(1, "O", "HOH", "A", 1301, 0.0, 0.0, 0.0,
                                element="O", record="HETATM") + "\nEND\n")
    reverted = {
        936: [pdb_line(1, "SG", "CYS", "A", 936, 2.0, 0.0, 0.0, element="S")],
        1142: [pdb_line(2, "SG", "CYS", "A", 1142, 0.4, 0.0, 0.0, element="S")],
    }
    displaced = pp._waters_displaced_by(crystal, reverted, chain="A", cutoff=2.4)
    assert displaced[1301]["against"] == "CYS1142:SG"


def test_the_cutoff_matches_the_one_tutorial_01_used():
    """Both tutorials must call the same overlap a clash, or they disagree."""
    assert pp.WATER_DISPLACEMENT_CUTOFF == 2.4
