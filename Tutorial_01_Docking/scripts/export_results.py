"""Package the docking results for download and for local inspection.

The notebook runs in Colab, where everything is lost when the runtime ends.
This module writes one self-contained directory the student can download and
open on their own machine:

    docking_results/
        README.txt                  what every file is, and how it was made
        tables/
            scores_by_ligand.csv    one row per ligand: best score, RMSD, cost
            poses_all_ranks.csv     one row per pose: rank, score, RMSD
            series_full_reference.csv   all 16, precomputed (for comparison)
        receptor/
            receptor_hydrated.pdb   the prepared receptor that was docked into
            crystal_ligand.sdf      the experimental pose, for reference
        poses/
            <ligand>/
                <ligand>_rank01.sdf ... one file per pose, best score first
                <ligand>_all_poses.sdf  the same poses in one file
                <ligand>_poses.pdbqt    the raw Vina output, unmodified
        view_results.py             PyMOL session: run it, get the figure set up

Pose files are named by rank, so the ordering on disk is the ordering Vina
produced. The score is written into each file as an SD property rather than
into the filename, which keeps the names sortable and shell-safe.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import numpy as np
from rdkit import Chem

PYMOL_SCRIPT = '''"""Open the docking results in PyMOL.

    pymol view_results.py          (or: File > Run Script inside PyMOL)

Loads the prepared receptor, the experimental pose of the crystal ligand, and
the best-scoring pose of every docked ligand. Type `docking_help` in the PyMOL
prompt for the commands this script adds.

Written by Tutorial 01 of the Advanced Computational Chemistry course.
Works with open-source PyMOL; nothing here needs the incentive build.
"""

import os
import glob

from pymol import cmd

def _results_directory():
    """Find the directory this script lives in, whichever way it was started.

    Three ways in, and they disagree:

    * `pymol view_results.py` from the shell sets `__file__` to this script.
    * `run view_results.py` at the PyMOL prompt sets `__script__` to this
      script - and sets `__file__` to PyMOL's own `pymol/__init__.py`, which
      is why `__file__` cannot be trusted on its own.
    * File > Run Script may give neither, leaving only the working directory.

    So: collect the candidates, and accept the first that actually holds the
    results. Returns None, after saying what to do, if none of them does.
    """
    candidates = []
    for name in ("__script__", "__file__"):
        value = globals().get(name)
        if value:
            candidates.append(os.path.dirname(os.path.abspath(value)))
    candidates.append(os.getcwd())

    for candidate in candidates:
        if os.path.isfile(os.path.join(candidate, "receptor",
                                       "receptor_hydrated.pdb")):
            return candidate

    print("=" * 68)
    print("view_results.py: could not find the results next to this script.")
    print("Looked in:")
    for candidate in candidates:
        print(f"    {{candidate}}")
    print("")
    print("This script expects to sit inside the unzipped docking_results")
    print("directory, beside receptor/ and poses/. If it does, start PyMOL")
    print("from that directory instead:")
    print("")
    print("    cd path/to/docking_results")
    print("    pymol view_results.py")
    print("=" * 68)
    return None


HERE = _results_directory()

SITE_RESIDUES = "{site_selection}"
RECEPTOR = os.path.join(HERE or "", "receptor", "receptor_hydrated.pdb")
CRYSTAL = os.path.join(HERE or "", "receptor", "crystal_ligand.sdf")
POSE_DIR = os.path.join(HERE or "", "poses")


def _load_receptor():
    cmd.load(RECEPTOR, "receptor")
    cmd.hide("everything", "receptor")
    cmd.show("cartoon", "receptor and polymer")
    cmd.color("grey80", "receptor and polymer")
    cmd.set("cartoon_transparency", 0.45, "receptor")

    # Side chains only, and no non-polar hydrogens: a binding-site figure
    # cluttered with backbone and C-H bonds hides the contacts it is meant
    # to show.
    cmd.select("site", f"receptor and polymer and resi {{SITE_RESIDUES}}")
    cmd.show("sticks", "site and sidechain and not hydro")
    cmd.show("sticks", "site and name CA")        # anchor each side chain
    cmd.color("palecyan", "site and elem C")

    # the structural waters that the tutorial kept on purpose
    cmd.select("kept_waters", "receptor and resn HOH")
    if cmd.count_atoms("kept_waters"):
        cmd.show("nb_spheres", "kept_waters")
        cmd.color("skyblue", "kept_waters")
    cmd.deselect()


def _load_crystal():
    if os.path.exists(CRYSTAL):
        cmd.load(CRYSTAL, "crystal_pose")
        cmd.show("sticks", "crystal_pose and not (hydro and neighbor elem C)")
        cmd.color("yellow", "crystal_pose and elem C")
        cmd.set("stick_radius", 0.17, "crystal_pose")


def _load_top_poses():
    loaded = []
    for folder in sorted(glob.glob(os.path.join(POSE_DIR, "*"))):
        if not os.path.isdir(folder):
            continue
        ligand = os.path.basename(folder)
        rank1 = os.path.join(folder, f"{{ligand}}_rank01.sdf")
        if os.path.exists(rank1):
            cmd.load(rank1, f"{{ligand}}_top")
            cmd.show("sticks", f"{{ligand}}_top and not (hydro and neighbor elem C)")
            cmd.color("salmon", f"{{ligand}}_top and elem C")
            loaded.append(ligand)
    return loaded


def poses_of(ligand):
    """Load every pose of one ligand, as a multi-state object you can scroll.

        poses_of ejm_46

    Use the frame slider at the bottom right to step from rank 1 downwards.
    """
    path = os.path.join(POSE_DIR, ligand, f"{{ligand}}_all_poses.sdf")
    if not os.path.exists(path):
        print(f"no poses found for {{ligand}} (looked in {{path}})")
        return
    name = f"{{ligand}}_ranks"
    cmd.delete(name)
    cmd.load(path, name)          # one state per rank, best first
    cmd.show("sticks", f"{{name}} and not (hydro and neighbor elem C)")
    cmd.color("salmon", f"{{name}} and elem C")
    cmd.set("all_states", 0, name)
    print(f"{{name}}: {{cmd.count_states(name)}} poses, state 1 is the best score")


def only(ligand):
    """Hide every docked pose except this ligand's.

        only ejm_46
    """
    cmd.disable("*_top")
    cmd.disable("*_ranks")
    cmd.enable(f"{{ligand}}_top")
    cmd.enable(f"{{ligand}}_ranks")
    cmd.enable("receptor")
    cmd.enable("crystal_pose")


def figure_view():
    """Publication settings: white background, ray tracing, outlines off.

    After this, `ray 1600, 1200` then `png my_figure.png, dpi=300`.
    """
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_trace_mode", 0)
    cmd.set("depth_cue", 0)
    cmd.set("specular", 0.2)
    cmd.set("stick_radius", 0.15)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_transparency", 0.55, "receptor")
    cmd.orient("site")
    cmd.zoom("site", 4.0)
    print("ray 1600, 1200   then   png figure.png, dpi=300")


def docking_help():
    """List the commands this script adds."""
    print(__doc__)
    print("Commands:")
    print("  poses_of <ligand>   load all nine poses of one ligand as states")
    print("  only <ligand>       show just that ligand's poses")
    print("  figure_view         white background + ray-tracing settings")
    print("  docking_help        this message")
    print("\\nObjects loaded: receptor, crystal_pose, <ligand>_top for each ligand.")
    print("Selections: site (binding-site residues), kept_waters.")


cmd.extend("poses_of", poses_of)
cmd.extend("only", only)
cmd.extend("figure_view", figure_view)
cmd.extend("docking_help", docking_help)

if HERE is not None:
    _load_receptor()
    _load_crystal()
    _ligands = _load_top_poses()

    figure_view()

    print("=" * 68)
    print("Tutorial 01 docking results")
    print(f"  loaded from  : {{HERE}}")
    print(f"  receptor     : receptor "
          f"({{SITE_RESIDUES.count('+') + 1}} site residues shown)")
    print(f"  crystal pose : crystal_pose (yellow carbons)")
    print(f"  docked poses : {{len(_ligands)}} top poses (salmon carbons): "
          f"{{', '.join(_ligands) if _ligands else 'none found'}}")
    print("")
    print("Type  docking_help  for the commands this script adds.")
    print("=" * 68)
'''

README = """Tutorial 01 - TYK2 molecular docking
Results exported from the notebook
====================================================================

WHAT THIS IS

Everything the docking run produced, in formats you can open without the
notebook. The numbers here are the ones your own run generated, not
precomputed values - except where a file says "reference" in its name.

HOW IT WAS MADE

  receptor        : {receptor_note}
  box centre      : {box_center}
  box size        : {box_size} A
  scoring function: {scoring}
  exhaustiveness  : {exhaustiveness}
  random seed     : {seed}
  poses per ligand: {n_poses}
  ligands docked  : {ligands}

Same seed and same box means a rerun reproduces these numbers exactly.

THE FILES

  tables/scores_by_ligand.csv
      One row per ligand. vina_score_kcal_mol is the best (rank 1) score.
      top_pose_rmsd_A is how far that pose is from the experimental one;
      best_pose_rmsd_A is the closest any pose came, and best_pose_rank
      says which one. When those two disagree, the search found the right
      answer and the scoring function failed to pick it.

  tables/poses_all_ranks.csv
      One row per pose: every rank, its score and its RMSD.

  tables/series_full_reference.csv
      All sixteen ligands, precomputed with this same pipeline. Use it to
      put your subset in context.

  receptor/receptor_hydrated.pdb
      The prepared receptor: hydrogens added, waters resolved as described
      in the notebook. This is what was docked into, so this is what your
      poses are in the frame of.

  receptor/crystal_ligand.sdf
      The experimentally observed pose. Every RMSD in the tables is
      measured against this.

  poses/<ligand>/<ligand>_rank01.sdf ... _rank09.sdf
      One pose per file, ordered by score, best first. Each carries its
      score and RMSD as SD properties, so they survive into any program
      that reads SDF.

  poses/<ligand>/<ligand>_all_poses.sdf
      The same poses in one multi-record file.

  poses/<ligand>/<ligand>_poses.pdbqt
      Raw Vina output, untouched. Keep it: it is the primary record.

  view_results.py
      A PyMOL script. From this directory:

          pymol view_results.py

      or inside PyMOL: File > Run Script. It loads the receptor, the
      crystal pose and every top pose, sets up the binding-site view, and
      adds the commands poses_of, only, figure_view and docking_help.

A WARNING WORTH REPEATING

A docking score is not a binding free energy. These files let you make
confident-looking figures from numbers that rank compounds poorly - which
is exactly what the notebook measured. Say "score", not "affinity", in
anything you make from this.
"""


def _pose_properties(result, rank: int):
    """SD properties to attach to pose number ``rank`` (1-based)."""
    properties = {
        "ligand": result.ligand,
        "rank": str(rank),
        "vina_score_kcal_mol": f"{float(result.scores[rank - 1]):.2f}",
        "scoring_function": result.scoring_function,
        "exhaustiveness": str(result.exhaustiveness),
        "seed": str(result.seed),
        "n_active_torsions": str(result.n_active_torsions),
    }
    if result.rmsd_to_reference is not None:
        properties["rmsd_to_crystal_A"] = f"{float(result.rmsd_to_reference[rank - 1]):.2f}"
    return properties


def _write_pose(mol, path: Path, properties: dict) -> None:
    mol = Chem.Mol(mol)
    for key, value in properties.items():
        mol.SetProp(key, value)
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()


def export_bundle(results, *, out_dir, receptor_pdb, crystal_ligand=None,
                  config=None, reference_csv=None, receptor_note=""):
    """Write the downloadable results directory. Returns its path.

    ``results`` is the list of DockingResult objects from the run;
    ``receptor_pdb`` the prepared receptor that was docked into.
    """
    import pandas as pd

    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)          # a stale pose file is worse than none
    (out_dir / "tables").mkdir(parents=True)
    (out_dir / "receptor").mkdir(parents=True)
    (out_dir / "poses").mkdir(parents=True)

    # ---- structures the poses are meaningless without ---------------------
    shutil.copyfile(receptor_pdb, out_dir / "receptor" / "receptor_hydrated.pdb")
    if crystal_ligand is not None:
        writer = Chem.SDWriter(str(out_dir / "receptor" / "crystal_ligand.sdf"))
        writer.write(crystal_ligand)
        writer.close()

    # ---- poses, one directory per ligand, named by rank -------------------
    per_pose_rows, per_ligand_rows = [], []
    for result in results:
        folder = out_dir / "poses" / result.ligand
        folder.mkdir(parents=True, exist_ok=True)

        everything = Chem.SDWriter(str(folder / f"{result.ligand}_all_poses.sdf"))
        for rank, mol in enumerate(result.poses, start=1):
            properties = _pose_properties(result, rank)
            _write_pose(mol, folder / f"{result.ligand}_rank{rank:02d}.sdf",
                        properties)

            tagged = Chem.Mol(mol)
            for key, value in properties.items():
                tagged.SetProp(key, value)
            everything.write(tagged)

            row = {"ligand": result.ligand, "rank": rank,
                   "vina_score_kcal_mol": round(float(result.scores[rank - 1]), 2)}
            if result.rmsd_to_reference is not None:
                row["rmsd_to_crystal_A"] = round(
                    float(result.rmsd_to_reference[rank - 1]), 2)
            per_pose_rows.append(row)
        everything.close()

        if result.pose_file is not None and Path(result.pose_file).exists():
            shutil.copyfile(result.pose_file,
                            folder / f"{result.ligand}_poses.pdbqt")

        summary = {
            "ligand": result.ligand,
            "vina_score_kcal_mol": round(result.best_score, 2),
            "n_poses": len(result.scores),
            "n_active_torsions": result.n_active_torsions,
            "seconds": round(result.seconds, 1),
        }
        if result.rmsd_to_reference is not None:
            rmsd = np.asarray(result.rmsd_to_reference, dtype=float)
            summary["top_pose_rmsd_A"] = round(float(rmsd[0]), 2)
            summary["best_pose_rmsd_A"] = round(float(rmsd.min()), 2)
            summary["best_pose_rank"] = int(rmsd.argmin()) + 1
        per_ligand_rows.append(summary)

    tables = out_dir / "tables"
    by_ligand = pd.DataFrame(per_ligand_rows).sort_values("vina_score_kcal_mol")
    by_ligand.to_csv(tables / "scores_by_ligand.csv", index=False)
    pd.DataFrame(per_pose_rows).to_csv(tables / "poses_all_ranks.csv", index=False)
    if reference_csv is not None and Path(reference_csv).exists():
        shutil.copyfile(reference_csv, tables / "series_full_reference.csv")

    # ---- the PyMOL session ------------------------------------------------
    site = (config or {}).get("analysis", {}).get("binding_site_residues", [])
    (out_dir / "view_results.py").write_text(
        PYMOL_SCRIPT.format(site_selection="+".join(str(r) for r in site)),
        encoding="utf-8")

    # ---- the explanation --------------------------------------------------
    vina = (config or {}).get("vina", {})
    box = (config or {}).get("docking_box", {})
    (out_dir / "README.txt").write_text(README.format(
        receptor_note=receptor_note or "prepared from the crystal structure",
        box_center=box.get("center", "?"),
        box_size=box.get("size", "?"),
        scoring=vina.get("scoring", "vina"),
        exhaustiveness=vina.get("exhaustiveness", "?"),
        seed=vina.get("seed", "?"),
        n_poses=vina.get("n_poses", "?"),
        ligands=", ".join(r.ligand for r in results) or "none",
    ), encoding="utf-8")

    return out_dir


def make_zip(bundle_dir) -> Path:
    """Zip the bundle next to itself. Returns the archive path."""
    bundle_dir = Path(bundle_dir)
    archive = bundle_dir.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(bundle_dir.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(bundle_dir.parent))
    return archive


def describe(bundle_dir) -> str:
    """A short inventory of what was written, for printing in the notebook."""
    bundle_dir = Path(bundle_dir)
    files = [p for p in bundle_dir.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    lines = [f"{bundle_dir.name}/  -  {len(files)} files, {total/1024:.0f} kB"]
    for path in sorted(files):
        if "poses" in path.relative_to(bundle_dir).parts[:1]:
            continue            # summarised below, rather than listed one by one
        lines.append(f"    {path.relative_to(bundle_dir).as_posix()}")
    pose_dirs = sorted(p for p in (bundle_dir / "poses").glob("*") if p.is_dir())
    for folder in pose_dirs:
        n = len(list(folder.glob("*")))
        lines.append(f"    poses/{folder.name}/  -  {n} files")
    return "\n".join(lines)
