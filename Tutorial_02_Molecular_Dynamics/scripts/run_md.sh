#!/usr/bin/env bash
# run_md.sh - minimisation, equilibration and production MD.
#
# This runs on a shared machine with no job scheduler, so it is deliberately
# polite: it refuses to start if the machine is already loaded, and it pins
# itself to a fixed number of threads instead of grabbing every core.
#
# Usage:
#   ./run_md.sh [stage]   stage: all | em | nvt | npt | benchmark | md | post
#
# Environment:
#   NT        threads to use (default 16)
#   NS        production length in nanoseconds (default from the benchmark)
#   WORK      system directory (default ../topology/system)

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TUTORIAL="$(dirname "$HERE")"
WORK="${WORK:-$TUTORIAL/topology/system}"
MDP="$TUTORIAL/mdp"
RUN="${RUN:-$TUTORIAL/run}"
GMX=${GMX:-gmx}
NT=${NT:-16}
STAGE="${1:-all}"

step() { printf '\n\033[1m=== %s ===\033[0m\n' "$1"; }

# ---------------------------------------------------------------------------
# Be a good neighbour on a shared machine
# ---------------------------------------------------------------------------
check_load() {
    local cores load used_pct
    cores=$(getconf _NPROCESSORS_ONLN)
    load=$(awk '{print $1}' /proc/loadavg)
    used_pct=$(awk -v l="$load" -v c="$cores" 'BEGIN{printf "%.0f", 100*l/c}')
    local mem_pct
    mem_pct=$(free | awk '/^Mem:/{printf "%.0f", 100*$3/$2}')
    echo "     machine: $cores cores, load $load (${used_pct}%), memory ${mem_pct}% used"
    if [ "$used_pct" -ge 90 ] || [ "$mem_pct" -ge 90 ]; then
        echo "     REFUSING TO START: the machine is already above 90%." >&2
        echo "     Other people are using it. Wait, or ask them." >&2
        exit 1
    fi
    if [ "$used_pct" -ge 70 ]; then
        echo "     NOTE: the machine is busy; this run will be slower than the benchmark."
    fi
}

# GROMACS refuses to start if OMP_NUM_THREADS disagrees with -ntomp, and this
# cluster sets OMP_NUM_THREADS globally in the shared profile. Align it with
# our own thread count rather than silently inheriting someone else's.
export OMP_NUM_THREADS="$NT"

mdrun() {
    # -ntmpi 1 -ntomp $NT : pure OpenMP. Fine for a system this size and it
    # avoids the domain-decomposition problems a small box can hit with many
    # MPI ranks. -pin on keeps threads on their cores, which matters a lot on
    # a two-socket machine.
    "$GMX" mdrun -ntmpi 1 -ntomp "$NT" -pin on -nb cpu "$@"
}

mkdir -p "$RUN"
cd "$RUN"

# ---------------------------------------------------------------------------
run_em() {
    step "Energy minimisation"
    "$GMX" grompp -f "$MDP/em.mdp" -c "$WORK/solvated_ions.gro" \
        -r "$WORK/solvated_ions.gro" -p "$WORK/topol.top" \
        -n "$WORK/index.ndx" -o em.tpr -maxwarn 1 > grompp_em.log 2>&1
    mdrun -deffnm em > /dev/null 2>&1
    # The maximum force matters more than the potential energy: a single
    # remaining clash can be invisible in a total energy of -10^6 kJ/mol.
    printf '     '; grep -E "^Potential Energy|Maximum force" em.log | tr '\n' ' ' | tr -s ' '
    echo
}

run_nvt() {
    step "NVT equilibration (100 ps, restrained)"
    "$GMX" grompp -f "$MDP/nvt.mdp" -c em.gro -r em.gro \
        -p "$WORK/topol.top" -n "$WORK/index.ndx" -o nvt.tpr \
        > grompp_nvt.log 2>&1
    mdrun -deffnm nvt > /dev/null 2>&1
    echo "     mean temperature:"
    printf 'Temperature\n' | "$GMX" energy -f nvt.edr -o nvt_temperature.xvg \
        2>/dev/null | grep -i "^Temperature" | sed 's/^/       /'
}

run_npt() {
    step "NPT equilibration (100 ps, restrained)"
    "$GMX" grompp -f "$MDP/npt.mdp" -c nvt.gro -r nvt.gro -t nvt.cpt \
        -p "$WORK/topol.top" -n "$WORK/index.ndx" -o npt.tpr \
        > grompp_npt.log 2>&1
    mdrun -deffnm npt > /dev/null 2>&1
    echo "     mean density and pressure:"
    printf 'Density\nPressure\n' | "$GMX" energy -f npt.edr -o npt_density.xvg \
        2>/dev/null | grep -iE "^(Density|Pressure)" | sed 's/^/       /'
}

# ---------------------------------------------------------------------------
run_benchmark() {
    step "Performance benchmark"
    # Measure, then decide. A 1-minute run at the production settings gives
    # ns/day directly, and that number - not a convention - sets how long the
    # teaching trajectory can be.
    "$GMX" grompp -f "$MDP/md.mdp" -c npt.gro -r npt.gro -t npt.cpt \
        -p "$WORK/topol.top" -n "$WORK/index.ndx" -o bench.tpr \
        > grompp_bench.log 2>&1
    echo "     threads  ns/day   speedup"
    local baseline=""
    for nt in 4 8 16 32; do
        [ "$nt" -gt "$(getconf _NPROCESSORS_ONLN)" ] && continue
        OMP_NUM_THREADS="$nt" \
        "$GMX" mdrun -ntmpi 1 -ntomp "$nt" -pin on -nb cpu -s bench.tpr \
            -deffnm "bench_nt$nt" -maxh 0.0167 -resethway \
            > /dev/null 2>&1 || true
        local nsday
        nsday=$(awk '/Performance:/{print $2}' "bench_nt$nt.log" | tail -1)
        [ -z "$nsday" ] && nsday=0
        [ -z "$baseline" ] && baseline="$nsday"
        awk -v n="$nt" -v p="$nsday" -v b="$baseline" \
            'BEGIN{printf "     %7d  %6.2f   %5.2fx\n", n, p, (b>0?p/b:0)}'
    done
    echo
    echo "     Use the best ns/day to choose the production length:"
    echo "       available minutes x (ns/day / 1440) = ns you can afford"
}

run_production() {
    local nsday nsteps
    step "Production MD"
    if [ -z "${NS:-}" ]; then
        # Use the benchmark for the thread count we are ACTUALLY going to
        # use, not the best one measured. Sizing a run from a 32-thread
        # benchmark and then running it on 16 threads makes it take twice as
        # long as planned - which defeats the purpose of benchmarking.
        nsday=$(awk '/Performance:/{print $2}' "bench_nt$NT.log" 2>/dev/null | tail -1)
        if [ -z "$nsday" ]; then
            echo "     no benchmark for $NT threads; run './run_md.sh benchmark'" >&2
            echo "     with the same NT, or set NS=<nanoseconds> explicitly." >&2
            exit 1
        fi
        # Default teaching run: what fits in 20 minutes of wall time.
        NS=$(awk -v p="$nsday" 'BEGIN{printf "%.1f", p*20/1440}')
        echo "     benchmark at $NT threads: $nsday ns/day -> $NS ns fits in 20 minutes"
    fi
    nsteps=$(awk -v ns="$NS" 'BEGIN{printf "%d", ns*1000/0.002}')
    echo "     running $NS ns ($nsteps steps of 2 fs) on $NT threads"
    "$GMX" grompp -f "$MDP/md.mdp" -c npt.gro -r npt.gro -t npt.cpt \
        -p "$WORK/topol.top" -n "$WORK/index.ndx" -o md.tpr \
        > grompp_md.log 2>&1
    mdrun -deffnm md -nsteps "$nsteps" > /dev/null 2>&1
    printf '     '; awk '/Performance:/{print "achieved: "$2" ns/day"}' md.log
    echo "     trajectory: $RUN/md.xtc"
    postprocess
}

postprocess() {
    step "Periodic-image correction"
    # THIS STEP IS NOT OPTIONAL BEFORE ANALYSIS.
    #
    # During the simulation GROMACS wraps every molecule into the box, so a
    # protein straddling a face comes back in two pieces on opposite sides.
    # The physics is untouched - periodic images are the same molecule - but
    # the coordinates in the file are not those of a connected protein.
    #
    # The symptom is spectacular and easy to misread: superimposing a split
    # protein on a whole one gives a backbone RMSD of several angstrom, which
    # looks exactly like an unstable simulation. The giveaway is a protein
    # whose extent exceeds the box edge, which is geometrically impossible for
    # an intact molecule.
    #
    #   -pbc mol      put each molecule back together, by its centre of mass
    #   -center       centre the solute, so it does not sit on a boundary
    #   -ur compact   represent the dodecahedron compactly
    printf '  $ %s trjconv -pbc mol -center -ur compact\n' "$GMX"
    printf 'Protein_LIG\nSystem\n' | "$GMX" trjconv \
        -s md.tpr -f md.xtc -n "$WORK/index.ndx" \
        -o md_whole.xtc -pbc mol -center -ur compact \
        > trjconv.log 2>&1
    # A single reference frame in the same representation, for analysis tools
    # that want a topology with coordinates.
    printf 'Protein_LIG\nSystem\n' | "$GMX" trjconv \
        -s md.tpr -f md.xtc -n "$WORK/index.ndx" \
        -o md_whole.gro -pbc mol -center -ur compact -dump 0 \
        >> trjconv.log 2>&1

    echo "     wrote md_whole.xtc (use THIS for analysis, not md.xtc)"
    echo "     analysis_md.load_universe() checks the result and refuses a"
    echo "     trajectory whose protein is still split."
}

# ---------------------------------------------------------------------------
check_load
echo "     using $NT threads"

case "$STAGE" in
    em)        run_em ;;
    nvt)       run_nvt ;;
    npt)       run_npt ;;
    benchmark) run_benchmark ;;
    md)        run_production ;;
    post)      postprocess ;;
    all)       run_em; run_nvt; run_npt; run_benchmark; run_production ;;
    *)         echo "unknown stage: $STAGE" >&2; exit 1 ;;
esac

step "Done"
echo "     results in $RUN"
