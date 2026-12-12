"""Package the production trajectory for viewing in PyMOL.

A 182 MB trajectory of 49,891 atoms is not something to open in a molecular
viewer, and most of it is of no interest once the analysis is done: 45,195 of
those atoms are solvent. This module writes a viewing bundle instead - the
protein and the ligand, superimposed frame by frame so the complex does not
tumble, sampled every 50 ps - and the PyMOL script that opens it.

Three decisions are worth stating, because each of them is the difference
between a trajectory that can be looked at and one that cannot.

**Superposition.** A molecule in a periodic box translates and rotates
freely. Played back raw, the protein wanders out of view and spins, and every
local motion is hidden behind that global one. Each frame is therefore
superimposed on the first by its backbone - the same operation `ligand_rmsd`
performs before measuring anything.

**Stride.** 1001 frames of 4,700 atoms is a sluggish object to rotate
interactively. Every fifth frame gives 201 states at 50 ps, which animates
smoothly and still resolves everything moving on the timescales the analysis
found (tau_int is 615 ps for the backbone, 100 ps for the ligand).

**Format.** The topology goes out as PDB and the coordinates as DCD. PyMOL
reads both without a plugin, which `.xtc` cannot be relied on for.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np

# The binding-site residues, in crystallographic numbering, as inherited from
# Tutorial 01 and used throughout the analysis notebook.
SITE_RESIDUES = [901, 903, 904, 905, 906, 911, 928, 960, 979, 980, 981, 982,
                 983, 984, 1027, 1028, 1030, 1040, 1041]

# Crystallographic ids. They do not survive into the simulation - see
# analysis_md.map_crystallographic_waters - so they are mapped, never used
# as selections directly.
CRYSTAL_WATERS = [1340, 1325]


PYMOL_SCRIPT = '''"""Open the 10 ns TYK2 trajectory in PyMOL.

    cd path/to/md_trajectory
    pymol view_trajectory.py

or, from a running PyMOL:

    run view_trajectory.py

Type `md_help` once it has loaded for the commands this script adds.
"""

import os

from pymol import cmd


def _bundle_directory():
    """Find the directory this script lives in, whichever way it was started.

    Three ways in, and they disagree:

    * `pymol view_trajectory.py` from the shell sets `__file__` to this script.
    * `run view_trajectory.py` at the PyMOL prompt sets `__script__` to this
      script - and sets `__file__` to PyMOL's own `pymol/__init__.py`, which
      is why `__file__` cannot be trusted on its own.
    * File > Run Script may give neither, leaving only the working directory.

    So: collect the candidates, and accept the first that actually holds the
    bundle. Returns None, after saying what to do, if none of them does.
    """
    candidates = []
    for name in ("__script__", "__file__"):
        value = globals().get(name)
        if value:
            candidates.append(os.path.dirname(os.path.abspath(value)))
    candidates.append(os.getcwd())

    for candidate in candidates:
        if os.path.isfile(os.path.join(candidate, "complex.pdb")):
            return candidate

    print("=" * 68)
    print("view_trajectory.py: could not find the bundle next to this script.")
    print("Looked in:")
    for candidate in candidates:
        print(f"    {{candidate}}")
    print("")
    print("This script expects to sit inside the unzipped md_trajectory")
    print("directory, beside complex.pdb and trajectory.dcd. If it does,")
    print("start PyMOL from that directory instead:")
    print("")
    print("    cd path/to/md_trajectory")
    print("    pymol view_trajectory.py")
    print("=" * 68)
    return None


HERE = _bundle_directory()

SITE_RESIDUES = "{site_selection}"
COMPLEX = os.path.join(HERE or "", "complex.pdb")
TRAJECTORY = os.path.join(HERE or "", "trajectory.dcd")
WATER_SITES = os.path.join(HERE or "", "water_sites.pdb")
FRAME_SPACING_PS = {frame_spacing_ps}


def _load():
    """Load the complex, then lay the trajectory on top of it."""
    if HERE is None:
        return False

    cmd.delete("all")
    cmd.load(COMPLEX, "tyk2")
    cmd.load_traj(TRAJECTORY, "tyk2", state=1)
    print(f"loaded {{cmd.count_states('tyk2')}} frames, "
          f"{{FRAME_SPACING_PS:.0f}} ps apart")

    if os.path.isfile(WATER_SITES):
        cmd.load(WATER_SITES, "water_sites")
    return True


def site_view():
    """The default scene: cartoon protein, stick site, spheres ligand.

    Hydrogens on carbon are hidden rather than deleted. They are physically
    present and were simulated; showing them turns every side chain into a
    thicket, and deleting them would make the file disagree with the
    trajectory it came from.
    """
    cmd.hide("everything")

    cmd.show("cartoon", "polymer")
    cmd.color("grey70", "polymer")
    cmd.set("cartoon_transparency", 0.5)

    cmd.select("site", f"polymer and resi {{SITE_RESIDUES}}")
    cmd.show("sticks", "site and sidechain and not (hydro and neighbor elem C)")
    cmd.color("skyblue", "site and elem C")
    cmd.util.cnc("site and not elem C")
    cmd.set("stick_radius", 0.13)

    # Spheres on heavy atoms only. A space-filling ligand drawn with its
    # hydrogens is a cloud of white balls with the molecule somewhere inside
    # it: the shape stops being readable, which is the one thing spheres are
    # for. The hydrogens are still there, simply not drawn.
    cmd.show("spheres", "resn LIG and not hydro")
    cmd.color("salmon", "resn LIG and elem C")
    cmd.util.cnc("resn LIG and not elem C")
    cmd.set("sphere_scale", 0.8, "resn LIG")

    if "water_sites" in cmd.get_object_list():
        cmd.show("spheres", "water_sites")
        cmd.set("sphere_scale", 0.3, "water_sites")
        cmd.color("orange", "water_sites")

    # Framed on the pocket, not on the ligand alone: zoomed to the ligand the
    # surrounding fold falls outside the view, and the point of the cartoon
    # is to say where in the protein this is happening.
    cmd.orient("site or resn LIG")
    cmd.zoom("site or resn LIG", 3)
    cmd.deselect()
    print("site_view: cartoon protein, stick binding site, sphere ligand")


def sticks_ligand():
    """Swap the ligand to sticks - better for reading its geometry."""
    cmd.hide("spheres", "resn LIG")
    cmd.show("sticks", "resn LIG and not (hydro and neighbor elem C)")
    cmd.set("stick_radius", 0.18, "resn LIG")
    print("ligand now drawn as sticks; `spheres_ligand` puts it back")


def spheres_ligand():
    """Swap the ligand back to spheres, exactly as site_view drew them."""
    cmd.hide("sticks", "resn LIG")
    cmd.show("spheres", "resn LIG and not hydro")
    cmd.set("sphere_scale", 0.8, "resn LIG")
    print("ligand now drawn as spheres")


def at_ns(nanoseconds):
    """Jump to a time in nanoseconds, rather than counting frames."""
    nanoseconds = float(nanoseconds)
    state = int(round(nanoseconds * 1000.0 / FRAME_SPACING_PS)) + 1
    total = cmd.count_states("tyk2")
    state = max(1, min(state, total))
    cmd.frame(state)
    print(f"frame {{state}} of {{total}} = "
          f"{{(state - 1) * FRAME_SPACING_PS / 1000.0:.2f}} ns")


def hinge():
    """Focus on the hinge, where the two hydrogen bonds sit.

    VAL981 donates to the ligand's pyridine nitrogen and accepts from its
    amide. Both are present nearly all the time by distance and bent by
    angle, which is why the measured occupancy depends so much on the
    criterion - see the analysis notebook.
    """
    cmd.distance("hinge_hbonds", "resn LIG and elem N+O",
                 "resi 981 and name N+O", 3.5, mode=2)
    cmd.color("yellow", "hinge_hbonds")
    cmd.set("dash_width", 2.5)
    cmd.orient("resi 978-984 or resn LIG")
    cmd.zoom("resi 978-984 or resn LIG", 4)
    print("hinge: VAL981 and the ligand, with polar contacts under 3.5 A")


def figure_view():
    """Ray-trace the current scene at figure quality and save a PNG."""
    cmd.set("ray_opaque_background", 0)
    cmd.set("antialias", 2)
    cmd.set("ray_shadows", 0)
    cmd.bg_color("white")
    out = os.path.join(HERE or ".", "trajectory_figure.png")
    cmd.ray(1600, 1200)
    cmd.png(out, dpi=300)
    print(f"wrote {{out}}")


def movie():
    """Set the whole trajectory playing."""
    cmd.mset(f"1 -{{cmd.count_states('tyk2')}}")
    cmd.set("movie_fps", 20)
    cmd.mplay()
    print("playing; `mstop` halts it, `movie` restarts")


def md_help():
    print("")
    print("=" * 68)
    print("Commands this script adds")
    print("=" * 68)
    print("  site_view        cartoon protein, stick site, sphere ligand")
    print("  sticks_ligand    draw the ligand as sticks instead")
    print("  spheres_ligand   draw the ligand as spheres again")
    print("  hinge            focus the hinge and show polar contacts")
    print("  at_ns 4.5        jump to a time, in nanoseconds")
    print("  movie            play the trajectory; mstop halts it")
    print("  figure_view      ray-trace the current scene to a PNG")
    print("  md_help          this message")
    print("")
    print("What is in the bundle")
    print("-" * 68)
    print("  protein and ligand only; the {n_solvent:,} solvent atoms "
          "are not here")
    print("  every frame superimposed on the first by backbone, so what you")
    print("  see is internal motion, not tumbling in the box")
    print(f"  {{cmd.count_states('tyk2')}} frames, "
          f"{{FRAME_SPACING_PS:.0f}} ps apart")
    print("")
    print("  The orange spheres are the two crystallographic water SITES,")
    print("  fixed at their starting positions. They do not move, because")
    print("  they are positions and not molecules: the analysis found those")
    print("  sites occupied 91% and 71% of the time while the molecules that")
    print("  started in them left almost entirely.")
    print("=" * 68)
    print("")


cmd.extend("site_view", site_view)
cmd.extend("sticks_ligand", sticks_ligand)
cmd.extend("spheres_ligand", spheres_ligand)
cmd.extend("hinge", hinge)
cmd.extend("at_ns", at_ns)
cmd.extend("movie", movie)
cmd.extend("figure_view", figure_view)
cmd.extend("md_help", md_help)

if _load():
    site_view()
    md_help()
'''


README = """Tutorial 02 - TYK2 molecular dynamics, 10 ns reference trajectory

What is here
------------
complex.pdb         protein and ligand, first frame; the topology PyMOL needs
trajectory.dcd      {n_frames} frames, {frame_spacing_ps:.0f} ps apart, superimposed on the first
water_sites.pdb     the two crystallographic water sites, as fixed positions
view_trajectory.py  opens all of it in PyMOL, already styled

Opening it
----------
    cd md_trajectory
    pymol view_trajectory.py

Then type `md_help`. If PyMOL is already open, `run view_trajectory.py`
does the same thing.

What has been done to the trajectory
------------------------------------
Solvent removed. {n_solvent:,} of the {n_total:,} atoms were water and ions.
They mattered to the simulation and were present throughout; they are simply
not useful to look at.

Superimposed. Every frame is fitted to the first by the protein backbone. A
molecule in a periodic box translates and rotates freely, and played back raw
the complex drifts out of view while spinning, hiding every internal motion
behind that global one.

Sampled every {stride} frames, giving {frame_spacing_ps:.0f} ps between states. The analysis
found correlation times of 615 ps for the backbone and 100 ps for the ligand,
so nothing that moves slower than the sampling has been lost.

What the trajectory will and will not support
---------------------------------------------
The ligand holds its crystallographic pose: 100% of frames within 2.0 A, and
19 of the 20 persistent contacts match Tutorial 01's docked pose.

The backbone RMSD has NOT equilibrated over 10 ns and its block average
reaches no plateau. With tau_int = 615 ps there are about 16 independent
samples in the whole run. Watch the movie for what the complex does, not for
how often it does it: one replica of 10 ns does not measure populations.

The orange spheres are positions, not molecules. The two crystallographic
waters Tutorial 01 kept leave within the first nanosecond, while their sites
stay occupied 91% and 71% of the time by whichever water is passing. That
distinction is the point, and it is why the spheres do not move.
"""


def export_bundle(tpr, xtc, *, out_dir, stride: int = 5,
                  site_residues=None, protein_waters_pdb=None,
                  crystal_waters=None, ligand: str = "resname LIG") -> Path:
    """Write the viewing bundle. Returns the directory it wrote."""
    import MDAnalysis as mda
    from MDAnalysis.analysis import align

    import analysis_md as amd

    site_residues = list(site_residues or SITE_RESIDUES)
    crystal_waters = list(CRYSTAL_WATERS if crystal_waters is None
                          else crystal_waters)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    universe = amd.load_universe(tpr, xtc)
    n_total = universe.atoms.n_atoms

    subset = universe.select_atoms(f"protein or {ligand}")
    if subset.n_atoms == 0:
        raise ValueError("no protein or ligand atoms were selected")
    n_solvent = n_total - subset.n_atoms

    backbone = universe.select_atoms("backbone")
    universe.trajectory[0]
    reference_backbone = backbone.positions.copy()
    reference_centre = reference_backbone.mean(axis=0)

    def superimpose():
        """Fit this frame's backbone onto the first, return the transform."""
        centre = backbone.positions.mean(axis=0)
        rotation, _ = align.rotation_matrix(
            backbone.positions - centre, reference_backbone - reference_centre)
        return centre, rotation

    # The water sites, captured in the reference frame before anything moves.
    site_positions = {}
    if protein_waters_pdb and crystal_waters:
        mapping = amd.map_crystallographic_waters(protein_waters_pdb, universe)
        for crystal_id in crystal_waters:
            resid = mapping[crystal_id]
            oxygen = universe.select_atoms(
                f"resname SOL and resid {resid} and name OW")
            if oxygen.n_atoms == 1:
                site_positions[crystal_id] = oxygen.positions[0].copy()

    universe.trajectory[0]
    centre, rotation = superimpose()
    subset.positions = (subset.positions - centre) @ rotation.T + reference_centre
    complex_pdb = out_dir / "complex.pdb"
    subset.write(str(complex_pdb))

    trajectory = out_dir / "trajectory.dcd"
    n_frames = 0
    with mda.Writer(str(trajectory), n_atoms=subset.n_atoms) as writer:
        for _ in universe.trajectory[::stride]:
            centre, rotation = superimpose()
            subset.positions = ((subset.positions - centre) @ rotation.T
                                + reference_centre)
            writer.write(subset)
            n_frames += 1

    if site_positions:
        _write_water_sites(out_dir / "water_sites.pdb", site_positions)

    frame_spacing_ps = float(universe.trajectory.dt) * stride

    script = out_dir / "view_trajectory.py"
    script.write_text(
        PYMOL_SCRIPT.format(
            site_selection="+".join(str(r) for r in site_residues),
            frame_spacing_ps=frame_spacing_ps,
            n_solvent=n_solvent),
        encoding="utf-8", newline="\n")

    (out_dir / "README.txt").write_text(
        README.format(n_frames=n_frames, frame_spacing_ps=frame_spacing_ps,
                      n_solvent=n_solvent, n_total=n_total, stride=stride),
        encoding="utf-8", newline="\n")

    return out_dir


def _write_water_sites(path: Path, site_positions: dict) -> None:
    """One HETATM per site, as a fixed position rather than a molecule."""
    lines = [
        "REMARK  The two crystallographic water SITES Tutorial 01 relied on.",
        "REMARK  These are positions held at their t=0 coordinates, not",
        "REMARK  molecules: the waters that started here left within the",
        "REMARK  first nanosecond while the sites stayed occupied 91% and",
        "REMARK  71% of the time by whichever water was passing.",
    ]
    for index, (crystal_id, position) in enumerate(sorted(site_positions.items()), 1):
        x, y, z = position
        lines.append(
            f"HETATM{index:5d}  O   HOH W{crystal_id:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           O")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def make_zip(bundle_dir) -> Path:
    """Zip the bundle beside itself, for handing to students."""
    bundle_dir = Path(bundle_dir)
    archive = shutil.make_archive(str(bundle_dir), "zip",
                                  root_dir=str(bundle_dir.parent),
                                  base_dir=bundle_dir.name)
    return Path(archive)


def bundle_stats(bundle_dir) -> dict:
    """Reopen the written bundle as PyMOL will, and say what it holds.

    This exists because of a mistake worth keeping a guard against. The
    exporter's defaults point at `run/`, which on a machine that has also
    done a short smoke test is a 21-frame trajectory rather than the 10 ns
    production one. Exporting from it succeeds: the bundle is complete and
    well formed, every file is there, and the only difference is that
    trajectory.dcd is 283 kB instead of 11 MB. The console output was a list
    of file sizes, so nothing said how much simulated time had been exported,
    and a five-frame bundle looked like a normal one.

    So the frame count is now measured from the delivered file rather than
    from the loop that wrote it, and cross-checked against what README.txt
    tells the student. Those two disagreeing means the bundle is lying about
    itself, which matters more than any of it being small.
    """
    import MDAnalysis as mda

    bundle_dir = Path(bundle_dir)
    universe = mda.Universe(str(bundle_dir / "complex.pdb"),
                            str(bundle_dir / "trajectory.dcd"))
    n_frames = int(universe.trajectory.n_frames)
    n_atoms = int(universe.atoms.n_atoms)

    readme = (bundle_dir / "README.txt").read_text(encoding="utf-8")
    stated = re.search(r"(\d+) frames, (\d+(?:\.\d+)?) ps apart", readme)
    if stated is None:
        raise ValueError(
            "README.txt does not state the frame count and spacing, so the "
            "bundle cannot be checked against what it tells the student")
    claimed, spacing_ps = int(stated.group(1)), float(stated.group(2))
    if claimed != n_frames:
        raise ValueError(
            f"trajectory.dcd holds {n_frames} frames but README.txt claims "
            f"{claimed}")

    return {"n_frames": n_frames, "n_atoms": n_atoms,
            "spacing_ps": spacing_ps,
            "span_ns": n_frames * spacing_ps / 1000.0}


def describe(bundle_dir, stats: dict | None = None) -> str:
    """A short listing, for printing after an export."""
    bundle_dir = Path(bundle_dir)
    lines = [f"{bundle_dir.name}/"]
    for path in sorted(bundle_dir.iterdir()):
        size = path.stat().st_size
        unit = f"{size / 1e6:.1f} MB" if size >= 1e6 else f"{size / 1e3:.0f} kB"
        lines.append(f"   {path.name:<22} {unit:>10}")
    if stats is not None:
        lines.append(
            f"   {stats['n_frames']} frames, {stats['n_atoms']} atoms, "
            f"{stats['span_ns']:.1f} ns at {stats['spacing_ps']:.0f} ps "
            f"per frame")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    import os
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))

    parser = argparse.ArgumentParser(description=__doc__)
    tutorial = Path(__file__).resolve().parent.parent
    run = Path(os.environ.get("QCA_RUN", tutorial / "run"))
    parser.add_argument("--tpr", default=run / "md.tpr")
    parser.add_argument("--xtc", default=run / "md_whole.xtc")
    parser.add_argument("--out", default=tutorial / "results" / "md_trajectory")
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--waters",
                        default=tutorial / "topology" / "system" / "protein_waters.pdb")
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()

    waters = Path(args.waters) if Path(args.waters).is_file() else None
    bundle = export_bundle(args.tpr, args.xtc, out_dir=args.out,
                           stride=args.stride, protein_waters_pdb=waters)
    print(describe(bundle, bundle_stats(bundle)))
    if args.zip:
        print(f"zipped to {make_zip(bundle)}")
