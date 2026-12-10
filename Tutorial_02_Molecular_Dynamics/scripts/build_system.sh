#!/usr/bin/env bash
# build_system.sh - assemble the solvated TYK2 + ligand system for GROMACS.
#
# Every step prints the command it is about to run, so this script doubles as
# the record of how the system was built. Nothing here is interactive: the
# answers pdb2gmx would ask for are written to files by prepare_protein.py,
# which is the point - a protonation state chosen in an interactive prompt is
# a decision nobody can reproduce.
#
# Usage:
#   ./build_system.sh [workdir]
#
# Requires on PATH: gmx, python (with rdkit), obabel, acpype.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TUTORIAL="$(dirname "$HERE")"
WORK="${1:-$TUTORIAL/topology/system}"
LIGDIR="$TUTORIAL/topology"
RESNAME=LIG

# Physical choices, all justified in the notebook and the mdp files.
FORCEFIELD=amber14sb        # the official GROMACS port of ff14SB
WATERMODEL=tip3p            # the model ff14SB was parameterised with
BOXTYPE=dodecahedron        # ~71% of the volume of a cube with the same image
                            #   distance: same physics, a quarter less solvent
BOXDIST=1.2                 # nm from the solute to the box edge
SALT=0.15                   # mol/L NaCl, approximately physiological

GMX=${GMX:-gmx}
PYTHON=${PYTHON:-python}

step() { printf '\n\033[1m=== %s ===\033[0m\n' "$1"; }
run()  { printf '  $ %s\n' "$*"; "$@"; }

mkdir -p "$WORK"

# ---------------------------------------------------------------------------
step "1/8  Protein and crystallographic waters"
# ---------------------------------------------------------------------------
run "$PYTHON" "$HERE/prepare_protein.py" --outdir "$WORK"

# ---------------------------------------------------------------------------
step "2/8  Protein topology with $FORCEFIELD / $WATERMODEL"
# ---------------------------------------------------------------------------
# -ignh discards the PDB's hydrogens. There are none at 2.00 A resolution, but
# the flag also protects against mis-named hydrogens if the input is changed.
# -his and -ter read their answers from the files written in step 1.
cd "$WORK"
printf '  $ %s pdb2gmx -f protein_waters.pdb ... -his -ter\n' "$GMX"
cat his_answers.txt ter_answers.txt | "$GMX" pdb2gmx \
    -f protein_waters.pdb \
    -o protein_processed.gro \
    -p topol_protein.top \
    -i posre.itp \
    -ff "$FORCEFIELD" -water "$WATERMODEL" \
    -ignh -his -ter > pdb2gmx.log 2>&1
grep -E "Total charge in system|Now there are" pdb2gmx.log | sed 's/^/     /'

# ---------------------------------------------------------------------------
step "3/8  Ligand parameters (GAFF2 / AM1-BCC)"
# ---------------------------------------------------------------------------
if [ ! -f "$LIGDIR/$RESNAME.acpype/${RESNAME}_GMX.itp" ]; then
    run "$PYTHON" "$HERE/prepare_ligand.py" --outdir "$LIGDIR" --resname "$RESNAME"
else
    echo "     already present: $LIGDIR/$RESNAME.acpype/${RESNAME}_GMX.itp"
fi
LIG_ITP="$LIGDIR/$RESNAME.acpype/${RESNAME}_GMX.itp"
LIG_GRO="$LIGDIR/$RESNAME.acpype/${RESNAME}_GMX.gro"

# ---------------------------------------------------------------------------
step "4/8  Merging the topologies, with ligand restraints"
# ---------------------------------------------------------------------------
run "$PYTHON" "$HERE/merge_topology.py" \
    --workdir "$WORK" --resname "$RESNAME" \
    --ligand-itp "$LIG_ITP" --ligand-gro "$LIG_GRO"

# ---------------------------------------------------------------------------
step "5/8  Periodic box"
# ---------------------------------------------------------------------------
# -c centres the solute; -d sets the minimum distance to the box edge. That
# distance must exceed the non-bonded cutoff, or a molecule would interact
# with its own periodic image. With rvdw = rcoulomb = 1.0 nm, 1.2 nm leaves
# margin for the box contracting during NPT.
run "$GMX" editconf -f complex.gro -o boxed.gro \
    -bt "$BOXTYPE" -d "$BOXDIST" -c
grep -E "new box volume|system size" editconf.log 2>/dev/null | sed 's/^/     /' || true

# ---------------------------------------------------------------------------
step "6/8  Solvation"
# ---------------------------------------------------------------------------
# gmx solvate adds TIP3P water around what is already there. The
# crystallographic waters from step 1 are already in the topology, so it fills
# the rest without disturbing them.
run "$GMX" solvate -cp boxed.gro -cs spc216.gro -o solvated.gro -p topol.top

# ---------------------------------------------------------------------------
step "7/8  Neutralising counter-ions and 0.15 mol/L NaCl"
# ---------------------------------------------------------------------------
# A periodic system with a net charge is unphysical: Particle Mesh Ewald
# applies a uniform neutralising background, which is a numerical fix rather
# than a physical one. The protein here carries a net charge, so ions are not
# optional.
cat > ions.mdp <<'MDP'
; minimal parameters: grompp only needs to build a tpr for genion
integrator      = steep
nsteps          = 1
cutoff-scheme   = Verlet
coulombtype     = PME
rcoulomb        = 1.0
rvdw            = 1.0
pbc             = xyz
MDP
run "$GMX" grompp -f ions.mdp -c solvated.gro -p topol.top -o ions.tpr -maxwarn 1
printf '  $ %s genion ... -neutral -conc %s\n' "$GMX" "$SALT"
echo SOL | "$GMX" genion -s ions.tpr -o solvated_ions.gro -p topol.top \
    -pname NA -nname CL -neutral -conc "$SALT" > genion.log 2>&1
grep -iE "will try to add|number of (sol|ion)" genion.log | sed 's/^/     /' || true

# ---------------------------------------------------------------------------
step "8/8  Index groups for temperature coupling"
# ---------------------------------------------------------------------------
# The mdp files couple two groups to the thermostat: solute and solvent.
# GROMACS already provides "Water_and_ions", so only "Protein + ligand" has to
# be built. Its number is read from make_ndx's own listing rather than
# hard-coded, because the numbering shifts whenever the composition changes.
#
# Note the "|| true": make_ndx exits non-zero when it is only asked to list
# groups and quit, so its status says nothing about whether the listing is
# good. We check for the group we need instead.
printf 'q\n' | "$GMX" make_ndx -f solvated_ions.gro -o groups_probe.ndx \
    > groups_probe.log 2>&1 || true
DEFAULT_GROUPS=$(grep -E '^ *[0-9]+ [A-Za-z]' groups_probe.log || true)
if [ -z "$DEFAULT_GROUPS" ]; then
    echo "     ERROR: make_ndx produced no group listing; see groups_probe.log" >&2
    exit 1
fi
NGROUPS=$(echo "$DEFAULT_GROUPS" | wc -l)
echo "     make_ndx reports $NGROUPS default groups"
for required in "$RESNAME" Water_and_ions Protein; do
    if ! echo "$DEFAULT_GROUPS" | grep -qw "$required"; then
        echo "     ERROR: no '$required' group. If the ligand group is named" >&2
        echo "     something else, the acpype residue rename did not apply." >&2
        exit 1
    fi
done
printf '"Protein" | "%s"\nname %d Protein_LIG\nq\n' "$RESNAME" "$NGROUPS" \
  | "$GMX" make_ndx -f solvated_ions.gro -o index.ndx > make_ndx.log 2>&1 || true
if ! grep -q Protein_LIG index.ndx; then
    echo "     ERROR: Protein_LIG was not created; see make_ndx.log" >&2
    exit 1
fi
rm -f groups_probe.ndx
grep -E "Protein_LIG|Water_and_ions" make_ndx.log | tail -4 | sed 's/^/     /'

# ---------------------------------------------------------------------------
step "System built"
# ---------------------------------------------------------------------------
TOTAL=$(sed -n '2p' solvated_ions.gro | tr -d ' ')
echo "     total atoms        : $TOTAL"
echo "     coordinates        : $WORK/solvated_ions.gro"
echo "     topology           : $WORK/topol.top"
echo "     index groups       : $WORK/index.ndx"
echo
echo "     [ molecules ]:"
sed -n '/\[ molecules \]/,$p' topol.top | grep -vE '^\s*(\[|;|$)' | sed 's/^/       /'
echo
echo "Next: scripts/run_md.sh   (minimisation, NVT, NPT, production)"
