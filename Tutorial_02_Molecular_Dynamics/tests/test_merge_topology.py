"""Tests for combining the ff14SB protein and the GAFF2 ligand.

This is where the residue-numbering defect was born. An early `merge_gro`
renumbered residues from 1, so the system ran 1-288 instead of the
crystallographic 890-1177, and every residue-based selection downstream -
the DFG aspartate, the binding-site list inherited from Tutorial 01, every
figure axis - matched nothing and returned `nan` without raising. It was
caught months later, by an analysis producing an empty contact table.

Nothing here needs GROMACS, acpype or a real system: the inputs are a few
lines of text, which is all these functions read.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TUTORIAL = HERE.parent
sys.path.insert(0, str(TUTORIAL / "scripts"))

import merge_topology as mt  # noqa: E402


# A .gro line is fixed-width: 5 residue number, 5 residue name, 5 atom name,
# 5 atom number, then the coordinates. Written out here rather than generated,
# because the whole point of these tests is the column layout.
def gro_line(resnum: int, resname: str, atom: str, serial: int,
             x: float = 1.0, y: float = 2.0, z: float = 3.0) -> str:
    return (f"{resnum:>5}{resname:<5}{atom:>5}{serial:>5}"
            f"{x:8.3f}{y:8.3f}{z:8.3f}")


@pytest.fixture
def protein_gro(tmp_path):
    """Protein at crystallographic numbering, followed by two waters.

    This is the order pdb2gmx writes, and the reason merge_gro exists: the
    ligand has to be spliced between them.
    """
    atoms = [
        gro_line(890, "THR", "N", 1),
        gro_line(890, "THR", "CA", 2),
        gro_line(1041, "ASP", "N", 3),
        gro_line(1041, "ASP", "OD1", 4),
        gro_line(1177, "GLN", "C", 5),
        gro_line(1301, "SOL", "OW", 6),
        gro_line(1301, "SOL", "HW1", 7),
        gro_line(1302, "SOL", "OW", 8),
        gro_line(1302, "SOL", "HW1", 9),
    ]
    path = tmp_path / "protein.gro"
    path.write_text("protein\n" + f"{len(atoms):>5}\n" + "\n".join(atoms)
                    + "\n   8.88480   8.88480   8.88480\n")
    return path


@pytest.fixture
def ligand_gro(tmp_path):
    atoms = [gro_line(1, "LIG", "C1", 1), gro_line(1, "LIG", "N1", 2),
             gro_line(1, "LIG", "O1", 3)]
    path = tmp_path / "ligand.gro"
    path.write_text("ligand\n" + f"{len(atoms):>5}\n" + "\n".join(atoms)
                    + "\n   3.00000   3.00000   3.00000\n")
    return path


def residue_numbers(gro: Path) -> list[int]:
    lines = gro.read_text().splitlines()
    n = int(lines[1])
    return [int(line[:5]) for line in lines[2:2 + n]]


def residue_names(gro: Path) -> list[str]:
    lines = gro.read_text().splitlines()
    n = int(lines[1])
    return [line[5:10].strip() for line in lines[2:2 + n]]


# =========================================================== the regression

def test_crystallographic_residue_numbers_survive_the_merge(
        protein_gro, ligand_gro, tmp_path):
    """The defect, pinned.

    Renumbering from 1 breaks every residue-based selection in the project
    and raises nothing. GROMACS reads the coordinate file positionally and
    does not care about these numbers, so there is nothing to gain by
    changing them.
    """
    out = tmp_path / "complex.gro"
    mt.merge_gro(protein_gro, ligand_gro, out, resname="LIG")

    numbers = residue_numbers(out)
    assert 890 in numbers, "the first residue lost its crystallographic number"
    assert 1041 in numbers, (
        "resid 1041 is the DFG aspartate; without it every binding-site "
        "selection inherited from Tutorial 01 silently matches nothing")
    assert 1177 in numbers
    assert numbers[0] != 1, "residues were renumbered from 1 again"


def test_residue_numbers_are_not_made_contiguous(protein_gro, ligand_gro,
                                                 tmp_path):
    """A gentler form of the same bug: tidying the numbering is still wrong.

    Compare DISTINCT residue numbers, in order. Comparing the per-atom list
    would let the bug through, because several atoms share a residue and the
    repeats alone stop it looking like 1, 2, 3...
    """
    out = tmp_path / "complex.gro"
    mt.merge_gro(protein_gro, ligand_gro, out, resname="LIG")

    distinct = list(dict.fromkeys(residue_numbers(out)))
    assert distinct != list(range(1, len(distinct) + 1)), (
        "residues were renumbered 1, 2, 3... - the crystallographic "
        "numbering is gone")
    assert distinct[:3] == [890, 1041, 1177]


# ============================================================ the ordering

def test_order_is_protein_then_ligand_then_water(protein_gro, ligand_gro,
                                                 tmp_path):
    """`[ molecules ]` lists them in this order, and GROMACS reads positionally.

    Get this wrong and grompp either fails or - worse - silently assigns the
    wrong topology to the wrong coordinates.
    """
    out = tmp_path / "complex.gro"
    mt.merge_gro(protein_gro, ligand_gro, out, resname="LIG")

    names = residue_names(out)
    first_water = names.index("SOL")
    ligand_at = names.index("LIG")
    last_protein = max(i for i, n in enumerate(names)
                       if n not in ("SOL", "LIG"))

    assert last_protein < ligand_at < first_water


def test_counts_are_reported_and_add_up(protein_gro, ligand_gro, tmp_path):
    out = tmp_path / "complex.gro"
    result = mt.merge_gro(protein_gro, ligand_gro, out, resname="LIG")

    assert result["n_protein"] == 5
    assert result["n_ligand"] == 3
    assert result["n_water"] == 4
    assert result["n_total"] == 12
    assert int(out.read_text().splitlines()[1]) == 12


def test_no_atom_is_dropped_or_duplicated(protein_gro, ligand_gro, tmp_path):
    out = tmp_path / "complex.gro"
    mt.merge_gro(protein_gro, ligand_gro, out, resname="LIG")
    lines = out.read_text().splitlines()
    n = int(lines[1])
    assert len(lines[2:2 + n]) == n


def test_atom_serials_are_renumbered_sequentially(protein_gro, ligand_gro,
                                                  tmp_path):
    """Residue numbers are kept; ATOM indices must still be self-consistent."""
    out = tmp_path / "complex.gro"
    mt.merge_gro(protein_gro, ligand_gro, out, resname="LIG")
    lines = out.read_text().splitlines()
    n = int(lines[1])
    serials = [int(line[15:20]) for line in lines[2:2 + n]]
    assert serials == list(range(1, n + 1))


def test_the_protein_box_is_kept_not_the_ligand_box(protein_gro, ligand_gro,
                                                    tmp_path):
    """The ligand .gro carries a meaningless box of its own."""
    out = tmp_path / "complex.gro"
    mt.merge_gro(protein_gro, ligand_gro, out, resname="LIG")
    assert "8.88480" in out.read_text().splitlines()[-1]


def test_coordinates_are_copied_verbatim(protein_gro, ligand_gro, tmp_path):
    """Only columns 15-20 may change. A shifted field corrupts every position."""
    out = tmp_path / "complex.gro"
    mt.merge_gro(protein_gro, ligand_gro, out, resname="LIG")
    lines = out.read_text().splitlines()
    n = int(lines[1])
    for line in lines[2:2 + n]:
        assert line[20:44] == f"{1.0:8.3f}{2.0:8.3f}{3.0:8.3f}"


# ======================================================= force field mixing

def test_opls_combination_rule_is_refused(tmp_path):
    """comb-rule 3 is geometric-mean mixing, and ff14SB is Lorentz-Berthelot.

    Merged silently, every protein-ligand van der Waals energy in the system
    would be wrong, and the simulation would run perfectly well while being
    wrong.
    """
    itp = tmp_path / "opls.itp"
    itp.write_text("[ defaults ]\n; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ\n"
                   "1 3 yes 0.5 0.5\n")
    result = mt.check_compatibility(itp)
    assert result["problems"], "an OPLS combination rule passed as Amber"
    assert any("comb-rule" in p for p in result["problems"])


def test_amber_defaults_are_accepted(tmp_path):
    itp = tmp_path / "amber.itp"
    itp.write_text("[ defaults ]\n; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ\n"
                   "1 2 yes 0.5 0.8333\n")
    assert mt.check_compatibility(itp)["problems"] == []


def test_a_missing_defaults_block_is_not_an_error(tmp_path):
    """acpype usually omits it, leaving the force field include to supply it."""
    itp = tmp_path / "no_defaults.itp"
    itp.write_text("[ atomtypes ]\n ca ca 0.0 0.0 A 0.3 0.4\n")
    result = mt.check_compatibility(itp)
    assert result["problems"] == [] and result["declared"] is None


def test_defaults_parsing_skips_comment_lines(tmp_path):
    itp = tmp_path / "commented.itp"
    itp.write_text("[ defaults ]\n;\n; a comment with 9 9 9 9 9 in it\n"
                   "1 2 yes 0.5 0.8333\n")
    declared = mt.check_compatibility(itp)["declared"]
    assert declared["comb-rule"] == "2"
    assert declared["fudgeQQ"] == "0.8333"


# ====================================================== splitting the ligand

LIGAND_ITP = """[ atomtypes ]
; name bond_type mass charge ptype sigma epsilon
 ca  ca  0.0000  0.0000  A  3.39967e-01  3.59824e-01
 nb  nb  0.0000  0.0000  A  3.25000e-01  7.11280e-01

[ moleculetype ]
 LIG  3

[ atoms ]
  1  ca  1  LIG  C1  1  -0.1  12.01

[ bonds ]
  1  2  1

[ system ]
 should not be copied

[ molecules ]
 LIG 1
"""


def test_atomtypes_are_lifted_into_their_own_file(tmp_path):
    """GROMACS needs every [ atomtypes ] entry before the first moleculetype."""
    itp = tmp_path / "LIG.itp"
    itp.write_text(LIGAND_ITP)
    result = mt.split_ligand_itp(itp, tmp_path, "LIG")

    assert result["atomtypes"].is_file() and result["molecule"].is_file()
    assert "[ atomtypes ]" in result["atomtypes"].read_text()
    assert result["n_atomtypes"] == 2


def test_the_molecule_file_drops_the_sections_that_must_not_repeat(tmp_path):
    """[ system ] and [ molecules ] belong to the top-level .top alone."""
    itp = tmp_path / "LIG.itp"
    itp.write_text(LIGAND_ITP)
    result = mt.split_ligand_itp(itp, tmp_path, "LIG")

    # Match directives, not substrings. The file's own comment header
    # mentions "[ atomtypes ]" in prose, and GROMACS reads a directive only
    # where it opens a line.
    directives = {line.strip().strip("[] ")
                  for line in result["molecule"].read_text().splitlines()
                  if line.strip().startswith("[")}

    assert {"moleculetype", "atoms", "bonds"} <= directives
    assert directives.isdisjoint({"atomtypes", "system", "molecules"}), (
        f"sections that must not repeat were copied: "
        f"{directives & {'atomtypes', 'system', 'molecules'}}")


def test_a_topology_without_atomtypes_is_refused(tmp_path):
    """Without them grompp dies on 'Atomtype ... not found'; say so earlier."""
    itp = tmp_path / "broken.itp"
    itp.write_text("[ moleculetype ]\n LIG 3\n")
    with pytest.raises(ValueError, match="atomtypes"):
        mt.split_ligand_itp(itp, tmp_path, "LIG")


def test_sections_are_read_in_file_order(tmp_path):
    itp = tmp_path / "LIG.itp"
    itp.write_text(LIGAND_ITP)
    sections = mt.read_itp(itp)
    assert sections.order == ["atomtypes", "moleculetype", "atoms", "bonds",
                              "system", "molecules"]
