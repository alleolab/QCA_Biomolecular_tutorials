"""Tests for how polar atoms are selected for hydrogen-bond analysis.

These exist because of a bug that produced a confident wrong answer rather
than an error. MDAnalysis's `guess_hydrogens` keeps hydrogens whose partial
charge exceeds 0.3 e. The ff14SB backbone amide hydrogen carries 0.272 e, so
every protein N-H was dropped from the donor list, and the analysis reported
hydrogen bonds per frame with the protein unable to donate any. For a kinase
hinge binder that removes the interaction the whole complex is built on, and
nothing in the output says so.

The system built here is synthetic and tiny, so the charges are stated
explicitly and the test says what it is about: a polar hydrogen is one bonded
to N or O, whatever its partial charge.

MDAnalysis is not needed to run the rest of the suite, so these skip when it
is absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

mda = pytest.importorskip("MDAnalysis",
                          reason="MDAnalysis is only installed in the "
                                 "simulation environment")

HERE = Path(__file__).resolve().parent
TUTORIAL = HERE.parent
sys.path.insert(0, str(TUTORIAL / "scripts"))

import analysis_md as amd  # noqa: E402

# Charges taken from ff14SB and GAFF2/AM1-BCC, to the digit that matters:
# the backbone amide H sits below MDAnalysis's 0.3 e default and the ligand's
# amide H sits above it, which is exactly why the bug hid.
BACKBONE_H_CHARGE = 0.2719
LIGAND_H_CHARGE = 0.3305


@pytest.fixture
def toy_system():
    """A peptide-like fragment and a ligand fragment, with explicit bonds.

        protein : N-H (amide), C=O, CA-HA (non-polar)
        ligand  : N2-H7 (amide), N1 (aromatic, acceptor only), C-H (non-polar)
    """
    names = ["N", "H", "CA", "HA", "C", "O",      # protein
             "N2", "H7", "N1", "C1", "H1"]        # ligand
    types = ["N", "H", "CT", "H1", "C", "O",
             "ns", "hn", "nb", "ca", "ha"]
    masses = [14.01, 1.008, 12.01, 1.008, 12.01, 16.00,
              14.01, 1.008, 14.01, 12.01, 1.008]
    charges = [-0.4157, BACKBONE_H_CHARGE, 0.0337, 0.0823, 0.5973, -0.5679,
               -0.5000, LIGAND_H_CHARGE, -0.6000, 0.1000, 0.1500]
    resnames = ["VAL"] * 6 + ["LIG"] * 5
    resids = [981] * 6 + [1178] * 5

    universe = mda.Universe.empty(
        n_atoms=len(names), n_residues=2,
        atom_resindex=[0] * 6 + [1] * 5,
        residue_segindex=[0, 0], trajectory=True)
    universe.add_TopologyAttr("names", names)
    universe.add_TopologyAttr("types", types)
    universe.add_TopologyAttr("masses", masses)
    universe.add_TopologyAttr("charges", charges)
    universe.add_TopologyAttr("resnames", ["VAL", "LIG"])
    universe.add_TopologyAttr("resids", [981, 1178])
    universe.add_TopologyAttr("segids", ["A"])
    universe.add_bonds([(0, 1), (0, 2), (2, 3), (2, 4), (4, 5),
                        (6, 7), (6, 9), (9, 8), (9, 10)])
    universe.atoms.positions = np.arange(len(names) * 3).reshape(-1, 3) * 1.0
    return universe


def selections(universe):
    return amd.polar_selections(universe, "(protein or resname LIG)")


# ------------------------------------------------------------ the regression

def test_backbone_amide_hydrogen_is_a_polar_hydrogen(toy_system):
    """The bug, pinned: charge 0.272 must not disqualify a backbone N-H."""
    chosen = toy_system.select_atoms(selections(toy_system)["hydrogens"])
    assert "H" in chosen.names, (
        "the backbone amide hydrogen is missing, so the protein cannot donate "
        "a hydrogen bond and every hinge interaction disappears silently")


def test_the_charge_in_the_fixture_is_the_one_that_caused_the_bug(toy_system):
    """Guard the premise: if ff14SB charges change, this test should be read again."""
    backbone_h = toy_system.select_atoms("resname VAL and name H")
    assert float(backbone_h.charges[0]) < 0.3
    ligand_h = toy_system.select_atoms("resname LIG and name H7")
    assert float(ligand_h.charges[0]) > 0.3


def test_mdanalysis_default_would_still_miss_it(toy_system):
    """Documents why the guesser is not used, and fails if that ever changes."""
    from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis

    analysis = HydrogenBondAnalysis(toy_system, between=["resname LIG", "protein"])
    guessed = toy_system.select_atoms(
        analysis.guess_hydrogens("protein or resname LIG"))
    assert "H" not in guessed.names, (
        "guess_hydrogens now finds the backbone amide hydrogen; the "
        "charge-threshold workaround in polar_selections may no longer be "
        "needed, but check before removing it")


# ------------------------------------------------------------- the selections

def test_nonpolar_hydrogens_are_excluded(toy_system):
    chosen = toy_system.select_atoms(selections(toy_system)["hydrogens"]).names
    assert "HA" not in chosen, "a C-H is not a hydrogen-bond donor"
    assert "H1" not in chosen, "an aromatic C-H is not a hydrogen-bond donor"


def test_ligand_amide_hydrogen_is_included(toy_system):
    chosen = toy_system.select_atoms(selections(toy_system)["hydrogens"]).names
    assert "H7" in chosen


def test_donors_are_heavy_atoms_carrying_a_hydrogen(toy_system):
    donors = toy_system.select_atoms(selections(toy_system)["donors"]).names
    assert set(donors) == {"N", "N2"}, (
        f"donors should be the N-H nitrogens only, got {sorted(donors)}")


def test_carbonyl_oxygen_is_an_acceptor_but_not_a_donor(toy_system):
    chosen = selections(toy_system)
    assert "O" in toy_system.select_atoms(chosen["acceptors"]).names
    assert "O" not in toy_system.select_atoms(chosen["donors"]).names


def test_aromatic_nitrogen_is_an_acceptor(toy_system):
    """The pyridine N of the ligand accepts the hinge hydrogen bond."""
    acceptors = toy_system.select_atoms(selections(toy_system)["acceptors"]).names
    assert "N1" in acceptors


def test_carbon_is_never_a_donor_or_acceptor(toy_system):
    chosen = selections(toy_system)
    for key in ("donors", "acceptors"):
        names = toy_system.select_atoms(chosen[key]).names
        assert "CA" not in names and "C1" not in names
        assert "C" not in names


def test_selection_works_across_both_naming_conventions(toy_system):
    """ff14SB types (N, O, H) and GAFF2 types (ns, nb, hn) in one system.

    Mass-based selection is used precisely so that neither convention has to
    be enumerated; this test fails if someone replaces it with a name or type
    list that happens to cover only one of them.
    """
    donors = toy_system.select_atoms(selections(toy_system)["donors"])
    assert set(donors.types) == {"N", "ns"}
