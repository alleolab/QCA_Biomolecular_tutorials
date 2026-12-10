"""AutoDock Vina docking pipeline.

Verified against AutoDock Vina 1.2.7 and Meeko 0.8.0.

Two notes on the dependencies, both learned the hard way:

* ``pip install meeko`` is not sufficient for Meeko 0.8.0: it imports ``gemmi``
  without declaring it, so the install must be ``pip install meeko gemmi``.
* ``PDBQTWriterLegacy.write_string`` returns a 3-tuple
  ``(pdbqt_string, success_flag, error_message)``. Ignoring the flag means
  silently docking an empty string.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------
# Ligand -> PDBQT
# --------------------------------------------------------------------------

@dataclass
class LigandInput:
    name: str
    pdbqt: str
    n_active_torsions: int
    n_heavy_atoms: int


def ligand_to_pdbqt(mol, *, name: str | None = None) -> LigandInput:
    """Convert a 3D RDKit molecule with hydrogens into a Vina-ready PDBQT.

    Meeko decides which bonds become *active torsions* - the degrees of freedom
    Vina will actually search. That number is not the same as either published
    count of "rotatable bonds" (see ``ligands.rotatable_bond_detail``), and it
    is the one that governs the cost and difficulty of the search, so it is
    reported here rather than left implicit.
    """
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from rdkit import Chem

    if mol.GetNumConformers() == 0:
        raise ValueError("ligand has no 3D conformer; run ligands.prepare_3d first")
    if not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
        raise ValueError(
            "ligand has no explicit hydrogens. Meeko needs them to assign "
            "hydrogen-bond donors and AutoDock atom types."
        )

    name = name or (mol.GetProp("_Name") if mol.HasProp("_Name") else "ligand")
    setups = MoleculePreparation().prepare(mol)
    if not setups:
        raise RuntimeError(f"Meeko returned no molecule setup for {name}")

    pdbqt, ok, err = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        raise RuntimeError(f"Meeko could not write PDBQT for {name}: {err}")

    torsions = sum(1 for line in pdbqt.splitlines() if line.startswith("BRANCH"))
    return LigandInput(name=name, pdbqt=pdbqt, n_active_torsions=torsions,
                       n_heavy_atoms=Chem.RemoveHs(mol).GetNumAtoms())


# --------------------------------------------------------------------------
# Docking
# --------------------------------------------------------------------------

@dataclass
class DockingResult:
    ligand: str
    scores: np.ndarray                 # kcal/mol, best first
    poses: list                        # one single-conformer RDKit mol per pose
    seconds: float
    exhaustiveness: int
    seed: int
    scoring_function: str
    n_active_torsions: int = 0
    pose_file: Path | None = None
    rmsd_to_reference: np.ndarray | None = None

    @property
    def best_score(self) -> float:
        return float(self.scores[0])

    def summary(self) -> str:
        out = (f"{self.ligand}: best {self.best_score:+.2f} kcal/mol, "
               f"{len(self.scores)} poses, {self.seconds:.1f} s "
               f"({self.n_active_torsions} active torsions)")
        if self.rmsd_to_reference is not None:
            r = self.rmsd_to_reference
            out += (f"\n   top-pose RMSD {r[0]:.2f} A | best {r.min():.2f} A "
                    f"at rank {int(np.argmin(r)) + 1}")
        return out


class VinaDocker:
    """A configured docking run: one receptor, one box, many ligands.

    The receptor maps are the expensive part of the setup, so the box is
    configured once and reused. Every ligand is docked with the same seed, so a
    rerun reproduces the run exactly.
    """

    def __init__(self, receptor_pdbqt: str | Path, center, size, *,
                 scoring: str = "vina", exhaustiveness: int = 16,
                 n_poses: int = 9, cpu: int = 4, seed: int = 20261209,
                 energy_range: float = 3.0, verbosity: int = 0):
        self.receptor_pdbqt = Path(receptor_pdbqt)
        if not self.receptor_pdbqt.exists():
            raise FileNotFoundError(f"receptor PDBQT not found: {self.receptor_pdbqt}")
        self.center = [float(c) for c in center]
        self.size = [float(s) for s in size]
        self.scoring = scoring
        self.exhaustiveness = exhaustiveness
        self.n_poses = n_poses
        self.cpu = cpu
        self.seed = seed
        self.energy_range = energy_range
        self.verbosity = verbosity

    def _engine(self):
        from vina import Vina

        v = Vina(sf_name=self.scoring, cpu=self.cpu, seed=self.seed,
                 verbosity=self.verbosity)
        v.set_receptor(str(self.receptor_pdbqt))
        return v

    def dock(self, ligand: LigandInput, *, out_dir: str | Path | None = None,
             n_poses: int | None = None) -> DockingResult:
        n_poses = n_poses or self.n_poses
        v = self._engine()
        v.set_ligand_from_string(ligand.pdbqt)
        v.compute_vina_maps(center=self.center, box_size=self.size)

        t0 = time.time()
        v.dock(exhaustiveness=self.exhaustiveness, n_poses=n_poses)
        seconds = time.time() - t0

        scores = np.asarray(v.energies(n_poses=n_poses))[:, 0]

        pose_file = None
        if out_dir is not None:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            pose_file = out_dir / f"{ligand.name}_poses.pdbqt"
            v.write_poses(str(pose_file), n_poses=n_poses, overwrite=True)
            poses = read_poses(pose_file)
        else:
            poses = read_poses_from_string(v.poses(n_poses=n_poses))

        return DockingResult(
            ligand=ligand.name, scores=scores, poses=poses, seconds=seconds,
            exhaustiveness=self.exhaustiveness, seed=self.seed,
            scoring_function=self.scoring,
            n_active_torsions=ligand.n_active_torsions, pose_file=pose_file,
        )


class VinaCliDocker(VinaDocker):
    """Same interface, driving the stand-alone ``vina`` executable.

    Why this exists: the ``vina`` Python package ships binary wheels only for
    CPython 3.8-3.12. On a newer interpreter ``pip install vina`` falls back to
    building from source, needs Boost, and fails. The official statically
    linked Linux executable has no such constraint, so it is the dependable
    path on a platform whose Python version we do not control - Google Colab
    being exactly that.

    Scores and poses are identical; only the plumbing differs.
    """

    STATIC_URL = ("https://github.com/ccsb-scripps/AutoDock-Vina/releases/"
                  "download/v{version}/vina_{version}_linux_x86_64")

    def __init__(self, *args, executable: str | Path = "vina", **kwargs):
        super().__init__(*args, **kwargs)
        self.executable = str(executable)

    @classmethod
    def download_executable(cls, dest_dir: str | Path, version: str = "1.2.7") -> Path:
        """Fetch the official static Linux build and return its path."""
        import stat
        import urllib.request

        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        target = dest_dir / "vina"
        if target.exists():
            return target
        url = cls.STATIC_URL.format(version=version)
        urllib.request.urlretrieve(url, target)
        if target.stat().st_size < 1_000_000:
            target.unlink(missing_ok=True)
            raise RuntimeError(
                f"the download from {url} is too small to be the Vina executable; "
                f"nothing was kept."
            )
        target.chmod(target.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
        return target

    def dock(self, ligand: LigandInput, *, out_dir: str | Path | None = None,
             n_poses: int | None = None) -> DockingResult:
        import subprocess
        import tempfile

        n_poses = n_poses or self.n_poses
        workdir = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp())
        workdir.mkdir(parents=True, exist_ok=True)

        lig_file = workdir / f"{ligand.name}_input.pdbqt"
        lig_file.write_text(ligand.pdbqt)
        pose_file = workdir / f"{ligand.name}_poses.pdbqt"

        cmd = [
            self.executable,
            "--receptor", str(self.receptor_pdbqt),
            "--ligand", str(lig_file),
            "--out", str(pose_file),
            "--center_x", str(self.center[0]),
            "--center_y", str(self.center[1]),
            "--center_z", str(self.center[2]),
            "--size_x", str(self.size[0]),
            "--size_y", str(self.size[1]),
            "--size_z", str(self.size[2]),
            "--exhaustiveness", str(self.exhaustiveness),
            "--num_modes", str(n_poses),
            "--energy_range", str(self.energy_range),
            "--cpu", str(self.cpu),
            "--seed", str(self.seed),
            "--scoring", self.scoring,
        ]

        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        seconds = time.time() - t0

        if proc.returncode != 0 or not pose_file.exists():
            raise RuntimeError(
                f"vina failed for {ligand.name} (return code {proc.returncode}).\n"
                f"command: {' '.join(cmd)}\n"
                f"--- stdout ---\n{proc.stdout[-2000:]}\n"
                f"--- stderr ---\n{proc.stderr[-2000:]}"
            )

        scores = _parse_scores_from_pdbqt(pose_file)
        return DockingResult(
            ligand=ligand.name, scores=scores, poses=read_poses(pose_file),
            seconds=seconds, exhaustiveness=self.exhaustiveness, seed=self.seed,
            scoring_function=self.scoring,
            n_active_torsions=ligand.n_active_torsions, pose_file=pose_file,
        )


def _parse_scores_from_pdbqt(path: str | Path) -> np.ndarray:
    """Read the per-pose scores Vina writes into the output PDBQT REMARK lines."""
    scores = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("REMARK VINA RESULT"):
            scores.append(float(line.split()[3]))
    if not scores:
        raise RuntimeError(f"no 'REMARK VINA RESULT' lines found in {path}")
    return np.array(scores)


def make_docker(receptor_pdbqt, center, size, *, prefer: str = "auto",
                executable_dir: str | Path = ".", **kwargs) -> VinaDocker:
    """Return a working docker, choosing the backend that is actually available.

    ``prefer``: ``"python"``, ``"cli"``, or ``"auto"`` (try the Python bindings,
    fall back to downloading the static executable).
    """
    import shutil

    def _python_ok() -> bool:
        try:
            from vina import Vina  # noqa: F401
            return True
        except Exception:
            return False

    if prefer == "python" or (prefer == "auto" and _python_ok()):
        if not _python_ok():
            raise RuntimeError(
                "the vina Python bindings are not importable. On CPython 3.13 or "
                "newer there is no binary wheel; use prefer='cli'."
            )
        print("  docking backend: vina Python bindings")
        return VinaDocker(receptor_pdbqt, center, size, **kwargs)

    exe = shutil.which("vina") or Path(executable_dir) / "vina"
    if not Path(exe).exists():
        print("  vina executable not found, downloading the official static build")
        exe = VinaCliDocker.download_executable(executable_dir)
    print(f"  docking backend: vina executable at {exe}")
    return VinaCliDocker(receptor_pdbqt, center, size, executable=exe, **kwargs)


# --------------------------------------------------------------------------
# Reading poses back
# --------------------------------------------------------------------------

def _split_conformers(mol) -> list:
    from rdkit import Chem

    flat = Chem.RemoveHs(mol)
    out = []
    for cid in range(flat.GetNumConformers()):
        one = Chem.Mol(flat)
        one.RemoveAllConformers()
        one.AddConformer(flat.GetConformer(cid), assignId=True)
        out.append(one)
    return out


def read_poses(pdbqt_path: str | Path) -> list:
    """Load docked poses as a list of single-conformer RDKit molecules."""
    from meeko import PDBQTMolecule, RDKitMolCreate

    pdbqt = PDBQTMolecule.from_file(str(pdbqt_path), skip_typing=True)
    mols = RDKitMolCreate.from_pdbqt_mol(pdbqt)
    if not mols or mols[0] is None:
        raise RuntimeError(f"could not rebuild any molecule from {pdbqt_path}")
    return _split_conformers(mols[0])


def read_poses_from_string(pdbqt_string: str) -> list:
    from meeko import PDBQTMolecule, RDKitMolCreate

    pdbqt = PDBQTMolecule(pdbqt_string, skip_typing=True)
    mols = RDKitMolCreate.from_pdbqt_mol(pdbqt)
    if not mols or mols[0] is None:
        raise RuntimeError("could not rebuild any molecule from the Vina output")
    return _split_conformers(mols[0])


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def score_poses_against_reference(result: DockingResult, reference_mol) -> DockingResult:
    """Attach in-place, symmetry-corrected RMSD values to a docking result.

    See ``structures.pose_rmsd`` for why the RMSD must not superimpose the
    poses onto the reference.
    """
    from structures import pose_rmsd

    result.rmsd_to_reference = np.array(
        [pose_rmsd(pose, reference_mol) for pose in result.poses]
    )
    return result


@dataclass
class RedockingVerdict:
    ligand: str
    top_pose_rmsd: float
    best_pose_rmsd: float
    best_pose_rank: int
    score_penalty_of_best_pose: float
    n_poses_within_threshold: int
    threshold: float
    passed: bool
    diagnosis: str = ""

    def report(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        lines = [
            f"Redocking of {self.ligand}: {verdict} "
            f"(criterion: top-pose RMSD <= {self.threshold:.1f} A)",
            f"  top-scoring pose      : {self.top_pose_rmsd:.2f} A",
            f"  closest pose found    : {self.best_pose_rmsd:.2f} A "
            f"at rank {self.best_pose_rank}",
            f"  score cost of that pose: {self.score_penalty_of_best_pose:+.2f} kcal/mol "
            f"relative to the top pose",
            f"  poses within {self.threshold:.1f} A      : {self.n_poses_within_threshold}",
        ]
        if self.diagnosis:
            lines.append(f"  interpretation        : {self.diagnosis}")
        return "\n".join(lines)


def assess_redocking(result: DockingResult, threshold: float = 2.0) -> RedockingVerdict:
    """Judge a redocking run, separating a sampling failure from a scoring failure.

    The distinction decides what to do next, so it is worth stating plainly:

    *Sampling failure* - no pose anywhere in the output resembles the
    experimental one. The search never visited the right region. More
    exhaustiveness, a better box or added flexibility might help.

    *Scoring failure* - a near-native pose is present but ranked below a decoy.
    The search worked; the scoring function preferred the wrong answer. More
    exhaustiveness will not fix this, and in this tutorial's system it is the
    missing structural waters that cause it.
    """
    if result.rmsd_to_reference is None:
        raise ValueError("call score_poses_against_reference first")

    r = result.rmsd_to_reference
    best_rank = int(np.argmin(r))
    within = int((r <= threshold).sum())
    penalty = float(result.scores[best_rank] - result.scores[0])
    passed = bool(r[0] <= threshold)

    if passed:
        diagnosis = ("the top-scoring pose reproduces the experimental binding mode; "
                     "sampling and ranking both worked for this ligand")
    elif within > 0:
        diagnosis = (
            f"SCORING failure, not sampling: a pose within {threshold:.1f} A was found "
            f"at rank {best_rank + 1}, but it scores {penalty:+.2f} kcal/mol relative to "
            f"the top pose, so the scoring function ranked a decoy first. Raising "
            f"exhaustiveness will not help; the receptor model is the thing to examine."
        )
    else:
        diagnosis = (
            f"SAMPLING failure: no pose within {threshold:.1f} A was generated at all "
            f"(closest {r.min():.2f} A). The search never reached the experimental "
            f"binding mode - check the box, the protonation and the exhaustiveness."
        )

    return RedockingVerdict(
        ligand=result.ligand, top_pose_rmsd=float(r[0]), best_pose_rmsd=float(r.min()),
        best_pose_rank=best_rank + 1, score_penalty_of_best_pose=penalty,
        n_poses_within_threshold=within, threshold=threshold, passed=passed,
        diagnosis=diagnosis,
    )
