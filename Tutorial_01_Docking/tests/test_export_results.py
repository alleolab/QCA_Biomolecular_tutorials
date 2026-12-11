"""Tests for the downloadable results bundle.

What matters here is that a student who opens the exported folder weeks later,
without the notebook, can still tell what every file is: the poses must be in
score order, and each one must carry its own score and RMSD.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
import yaml

HERE = Path(__file__).resolve().parent
TUTORIAL = HERE.parent
sys.path.insert(0, str(TUTORIAL / "scripts"))

import export_results as ex  # noqa: E402
import ligands as lg  # noqa: E402

from rdkit import Chem  # noqa: E402

CONFIG = yaml.safe_load((TUTORIAL / "config" / "docking_config.yaml").read_text())
N_POSES = 9


@dataclass
class StubResult:
    """Stands in for a DockingResult: the export must not need Vina to run."""

    ligand: str
    scores: np.ndarray
    poses: list
    seconds: float = 12.3
    exhaustiveness: int = 16
    seed: int = 20261209
    scoring_function: str = "vina"
    n_active_torsions: int = 4
    pose_file: Path | None = None
    rmsd_to_reference: np.ndarray | None = None

    @property
    def best_score(self) -> float:
        return float(self.scores[0])


@pytest.fixture(scope="module")
def series():
    return lg.load_series(TUTORIAL / "data" / "tyk2_ligands.sdf",
                          affinity_field="r_exp_dg")


@pytest.fixture(scope="module")
def results(series):
    """Two ligands, nine poses each, with scores worsening down the ranks."""
    out = []
    for record in series[:2]:
        mol = Chem.AddHs(record.mol, addCoords=True)
        poses = []
        for step in range(N_POSES):
            pose = Chem.Mol(mol)
            conformer = pose.GetConformer()
            for i, xyz in enumerate(conformer.GetPositions() + step * 0.3):
                conformer.SetAtomPosition(i, xyz.tolist())
            poses.append(pose)
        out.append(StubResult(
            ligand=record.name,
            scores=np.linspace(-10.4, -7.2, N_POSES),
            poses=poses,
            # deliberately not monotonic: the best pose is not the top-scoring
            # one, which is the case the tutorial is about
            rmsd_to_reference=np.array([3.1, 0.4, 1.2, 2.0, 2.4,
                                        3.0, 3.6, 4.1, 5.0]),
        ))
    return out


@pytest.fixture(scope="module")
def bundle(results, series, tmp_path_factory):
    return ex.export_bundle(
        results,
        out_dir=tmp_path_factory.mktemp("export") / "docking_results",
        receptor_pdb=TUTORIAL / "data" / "tyk2_4gih_reference_prepared.pdb",
        crystal_ligand=series[0].mol,
        config=CONFIG,
        reference_csv=TUTORIAL / "reference_results" / "series_hydrated.csv",
    )


# ------------------------------------------------------------------ structure

def test_bundle_has_every_advertised_part(bundle):
    for relative in ("README.txt", "view_results.py",
                     "tables/scores_by_ligand.csv",
                     "tables/poses_all_ranks.csv",
                     "tables/series_full_reference.csv",
                     "receptor/receptor_hydrated.pdb",
                     "receptor/crystal_ligand.sdf"):
        assert (bundle / relative).is_file(), f"missing {relative}"


def test_one_directory_per_ligand_with_one_file_per_pose(bundle, results):
    directories = sorted(p.name for p in (bundle / "poses").iterdir())
    assert directories == sorted(r.ligand for r in results)

    for result in results:
        folder = bundle / "poses" / result.ligand
        ranks = sorted(folder.glob(f"{result.ligand}_rank*.sdf"))
        assert len(ranks) == N_POSES
        assert (folder / f"{result.ligand}_all_poses.sdf").is_file()


def test_pose_filenames_are_zero_padded_so_they_sort_by_rank(bundle, results):
    folder = bundle / "poses" / results[0].ligand
    names = sorted(p.name for p in folder.glob("*_rank*.sdf"))
    assert names[0].endswith("rank01.sdf")
    assert names[-1].endswith(f"rank{N_POSES:02d}.sdf")


# ------------------------------------------------------------------- contents

def test_rank01_is_the_best_scoring_pose(bundle, results):
    result = results[0]
    mol = next(Chem.SDMolSupplier(
        str(bundle / "poses" / result.ligand / f"{result.ligand}_rank01.sdf"),
        removeHs=False))
    assert float(mol.GetProp("vina_score_kcal_mol")) == pytest.approx(
        result.best_score, abs=0.005)


def test_each_pose_carries_its_own_score_and_rmsd(bundle, results):
    result = results[0]
    for rank in range(1, N_POSES + 1):
        path = (bundle / "poses" / result.ligand /
                f"{result.ligand}_rank{rank:02d}.sdf")
        mol = next(Chem.SDMolSupplier(str(path), removeHs=False))
        assert mol.GetProp("rank") == str(rank)
        assert float(mol.GetProp("vina_score_kcal_mol")) == pytest.approx(
            float(result.scores[rank - 1]), abs=0.005)
        assert float(mol.GetProp("rmsd_to_crystal_A")) == pytest.approx(
            float(result.rmsd_to_reference[rank - 1]), abs=0.005)


def test_multi_pose_file_keeps_rank_order(bundle, results):
    result = results[0]
    supplier = Chem.SDMolSupplier(
        str(bundle / "poses" / result.ligand / f"{result.ligand}_all_poses.sdf"),
        removeHs=False)
    scores = [float(m.GetProp("vina_score_kcal_mol")) for m in supplier]
    assert len(scores) == N_POSES
    assert scores == sorted(scores), "poses must be written best score first"


def test_summary_table_reports_the_best_pose_not_just_the_top_one(bundle, results):
    import pandas as pd

    table = pd.read_csv(bundle / "tables" / "scores_by_ligand.csv")
    row = table[table["ligand"] == results[0].ligand].iloc[0]
    # the stub's best RMSD is at rank 2, which is the whole point of the column
    assert row["top_pose_rmsd_A"] == pytest.approx(3.1)
    assert row["best_pose_rmsd_A"] == pytest.approx(0.4)
    assert row["best_pose_rank"] == 2


def test_pose_table_has_one_row_per_pose(bundle, results):
    import pandas as pd

    table = pd.read_csv(bundle / "tables" / "poses_all_ranks.csv")
    assert len(table) == N_POSES * len(results)
    assert set(table["rank"]) == set(range(1, N_POSES + 1))


# ---------------------------------------------------------------- pymol script

def test_pymol_script_is_valid_python(bundle):
    import ast

    ast.parse((bundle / "view_results.py").read_text(encoding="utf-8"))


def test_pymol_script_trusts_script_before_file(bundle):
    """`run view_results.py` sets __file__ to PyMOL's own package.

    PyMOL defines both globals when a script is run from its prompt, and
    __file__ then points at pymol/__init__.py, not at this script. Taking
    __file__ first sends every load into the PyMOL installation directory,
    which is what happened the first time this script met a real session.
    """
    text = (bundle / "view_results.py").read_text(encoding="utf-8")
    order = [name for name in ("__script__", "__file__")
             if name in text]
    assert order[:2] == ["__script__", "__file__"], \
        "__script__ must be consulted before __file__"
    assert 'for name in ("__script__", "__file__")' in text


def test_pymol_script_checks_the_directory_holds_the_results(bundle):
    """A wrong guess must be rejected, not loaded from."""
    text = (bundle / "view_results.py").read_text(encoding="utf-8")
    assert 'os.path.isfile(os.path.join(candidate, "receptor",' in text
    assert "could not find the results next to this script" in text


def test_pymol_script_has_no_unformatted_placeholders(bundle):
    text = (bundle / "view_results.py").read_text(encoding="utf-8")
    assert "{site_selection}" not in text
    site_line = next(line for line in text.splitlines()
                     if line.startswith("SITE_RESIDUES"))
    for residue in CONFIG["analysis"]["binding_site_residues"]:
        assert str(residue) in site_line


# ------------------------------------------------------------------- packaging

def test_zip_contains_the_whole_bundle(bundle):
    import zipfile

    archive = ex.make_zip(bundle)
    assert archive.is_file()
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
    assert any(n.endswith("view_results.py") for n in names)
    assert any("_rank01.sdf" in n for n in names)
    # paths inside the archive keep the top directory, so unzipping is tidy
    assert all(n.startswith(f"{bundle.name}/") for n in names)


def test_export_replaces_a_stale_bundle(results, series, tmp_path):
    out = tmp_path / "docking_results"
    out.mkdir()
    stale = out / "poses" / "ghost_ligand"
    stale.mkdir(parents=True)
    (stale / "ghost_rank01.sdf").write_text("left over from an earlier run")

    ex.export_bundle(results, out_dir=out,
                     receptor_pdb=TUTORIAL / "data" / "tyk2_4gih_reference_prepared.pdb",
                     crystal_ligand=series[0].mol, config=CONFIG)

    assert not stale.exists(), "a stale pose directory must not survive a re-export"
