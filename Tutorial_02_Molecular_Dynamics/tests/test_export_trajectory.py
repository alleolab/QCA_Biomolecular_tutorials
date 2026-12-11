"""Tests for the PyMOL viewing bundle.

The bundle is handed to students as a zip and opened on machines this code
will never see, so the failures that matter are the ones that only appear
there: a script that cannot find its own directory, a selection that silently
matches nothing, a residue list that went out in the wrong format.

Most of these need no trajectory and no MDAnalysis: they check the generated
script as text, which is exactly what a student's PyMOL will be handed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TUTORIAL = HERE.parent
sys.path.insert(0, str(TUTORIAL / "scripts"))

import export_trajectory as ex  # noqa: E402


@pytest.fixture
def script_text():
    """The PyMOL script exactly as a student receives it."""
    return ex.PYMOL_SCRIPT.format(
        site_selection="+".join(str(r) for r in ex.SITE_RESIDUES),
        frame_spacing_ps=50.0)


# ------------------------------------------------------- finding itself

def test_script_trusts_script_before_file(script_text):
    """The bug that broke Tutorial 01's script on a real machine.

    `run view_trajectory.py` at the PyMOL prompt sets BOTH `__script__` (the
    script) and `__file__` (PyMOL's own `pymol/__init__.py`). Preferring
    `__file__` resolves every data path into site-packages, and the script
    dies on a FileNotFoundError nobody can interpret.
    """
    assert 'for name in ("__script__", "__file__")' in script_text


def test_script_validates_the_directory_it_picks(script_text):
    """Having guessed a directory, it must confirm the bundle is in it."""
    assert 'os.path.isfile(os.path.join(candidate, "complex.pdb"))' in script_text


def test_script_explains_itself_when_lost(script_text):
    """A student who double-clicks from the wrong place needs a way out."""
    assert "could not find the bundle next to this script" in script_text
    assert "cd path/to/md_trajectory" in script_text


def test_script_survives_a_missing_bundle(script_text):
    """_bundle_directory returns None, and nothing may assume otherwise."""
    assert 'os.path.join(HERE or ""' in script_text
    assert "if HERE is None:" in script_text


# ------------------------------------------------- the representations

def test_every_site_residue_reaches_the_script(script_text):
    """A dropped residue would leave part of the pocket drawn as cartoon."""
    for resid in ex.SITE_RESIDUES:
        assert f"{resid}" in script_text
    assert "901+903+904" in script_text, "residues must be PyMOL '+' separated"


def test_the_three_representations_the_tutorial_asks_for(script_text):
    assert 'cmd.show("cartoon", "polymer")' in script_text
    assert 'cmd.show("sticks", "site and sidechain' in script_text
    assert 'cmd.show("spheres", "resn LIG and not hydro")' in script_text


def test_ligand_spheres_exclude_hydrogens(script_text):
    """Space-filling with hydrogens is a cloud of white balls.

    The shape is the only thing spheres convey, so drawing the hydrogens
    defeats the representation. They stay in the file either way.
    """
    assert 'cmd.show("spheres", "resn LIG and not hydro")' in script_text
    assert 'cmd.show("spheres", "resn LIG")\n' not in script_text


def test_site_sticks_keep_polar_hydrogens(script_text):
    """C-H hydrogens are hidden; N-H and O-H are not.

    The hinge hydrogen bonds are the point of this system, and a donor drawn
    without its hydrogen invites the reader to guess the geometry.
    """
    assert "not (hydro and neighbor elem C)" in script_text


def test_the_view_frames_the_pocket_not_the_ligand(script_text):
    """Zoomed to the ligand alone, the fold falls outside the view."""
    assert 'cmd.zoom("site or resn LIG"' in script_text


# ------------------------------------------------------------ commands

@pytest.mark.parametrize("command", ["site_view", "sticks_ligand",
                                     "spheres_ligand", "hinge", "at_ns",
                                     "movie", "figure_view", "md_help"])
def test_command_is_defined_and_registered(script_text, command):
    assert f"def {command}(" in script_text
    assert f'cmd.extend("{command}", {command})' in script_text
    assert f"  {command}" in script_text, f"{command} missing from md_help"


def test_at_ns_converts_time_to_a_state(script_text):
    """Students think in nanoseconds; PyMOL counts states from 1."""
    assert "FRAME_SPACING_PS" in script_text
    assert "+ 1" in script_text


def test_frame_spacing_is_substituted_not_left_as_a_placeholder(script_text):
    assert "FRAME_SPACING_PS = 50.0" in script_text
    assert "{frame_spacing_ps}" not in script_text
    assert "{site_selection}" not in script_text


def test_no_stray_format_placeholders_survive(script_text):
    """Braces meant for PyMOL f-strings must have been doubled in the source.

    A single stray brace makes `.format` raise, or worse, silently eat text.
    """
    assert "{{" not in script_text and "}}" not in script_text


# -------------------------------------------------------------- README

def test_readme_states_what_was_done_to_the_trajectory():
    text = ex.README.format(n_frames=201, frame_spacing_ps=50.0,
                            n_solvent=45195, n_total=49891, stride=5)
    for claim in ("Solvent removed", "Superimposed", "has NOT equilibrated"):
        assert claim in text


def test_readme_warns_that_one_replica_measures_no_populations():
    text = ex.README.format(n_frames=201, frame_spacing_ps=50.0,
                            n_solvent=45195, n_total=49891, stride=5)
    assert "does not measure populations" in text


def test_readme_explains_the_water_spheres_are_positions():
    """The orange spheres do not move, and that must not read as a bug."""
    text = ex.README.format(n_frames=201, frame_spacing_ps=50.0,
                            n_solvent=45195, n_total=49891, stride=5)
    assert "positions, not molecules" in text


# ------------------------------------------------------- the water sites

def test_water_sites_pdb_is_parsable_and_positioned(tmp_path):
    path = tmp_path / "water_sites.pdb"
    ex._write_water_sites(path, {1340: (70.76, 61.90, 30.43),
                                 1325: (70.57, 60.98, 27.41)})
    lines = path.read_text().splitlines()
    atoms = [line for line in lines if line.startswith("HETATM")]
    assert len(atoms) == 2
    for line in atoms:
        assert line[17:20] == "HOH"
        x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        assert 0 < x < 200 and 0 < y < 200 and 0 < z < 200
    assert lines[-1] == "END"


def test_water_sites_pdb_records_both_crystallographic_ids(tmp_path):
    path = tmp_path / "water_sites.pdb"
    ex._write_water_sites(path, {1340: (1.0, 2.0, 3.0), 1325: (4.0, 5.0, 6.0)})
    text = path.read_text()
    assert "1340" in text and "1325" in text


def test_water_sites_pdb_says_they_are_positions(tmp_path):
    """Someone reading the file without the README still needs the caveat."""
    path = tmp_path / "water_sites.pdb"
    ex._write_water_sites(path, {1340: (1.0, 2.0, 3.0)})
    assert "not" in path.read_text() and "molecules" in path.read_text()
