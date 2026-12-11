#!/usr/bin/env bash
# overnight.sh - rebuild the wild-type system and run both trajectories
# unattended.
#
# Launch it detached, so it survives logout:
#
#     setsid nohup bash scripts/overnight.sh > overnight.log 2>&1 < /dev/null &
#
# What it does, in order:
#   1. waits for any simulation already running to finish
#   2. discards the construct-sequence system and its trajectories
#   3. rebuilds with the engineering substitutions reverted to wild type
#   4. minimises, equilibrates, benchmarks, and runs the short teaching
#      trajectory
#   5. waits for a quiet machine, then runs the long reference trajectory
#
# It will not start the long run while the machine is above 85% load. On a
# shared workstation with no scheduler that courtesy is not optional, and an
# overnight job can afford to wait.

set -uo pipefail

# Where things are. The tutorial directory is wherever this script lives, so
# the script works from any checkout and no path has to be edited.
#
# The software environment is not discoverable the same way: set QCA_ENV to a
# prefix holding gmx2026/bin/gmx and gmx/bin/python, or set GMX and PYTHON
# directly. With neither, whatever `gmx` and `python3` are on PATH are used.
# See the README for the layout this expects and the paths used on the
# machine these runs were measured on.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$(dirname "$HERE")"

if [ -n "${QCA_ENV:-}" ]; then
    export PATH=$QCA_ENV/gmx/bin:$PATH
    export GMX=${GMX:-$QCA_ENV/gmx2026/bin/gmx}
    export PYTHON=${PYTHON:-$QCA_ENV/gmx/bin/python}
else
    export GMX=${GMX:-gmx}
    export PYTHON=${PYTHON:-python3}
fi

command -v "$GMX" > /dev/null 2>&1 || {
    echo "FATAL: GROMACS not found as '$GMX'." >&2
    echo "Set QCA_ENV to your environment prefix, or GMX to the gmx binary." >&2
    exit 1
}

NS=${NS:-10}             # nanoseconds for the reference trajectory
NT=${NT:-16}             # threads; polite on a machine others are using
MAX_WAIT_H=${MAX_WAIT_H:-6}
LOAD_LIMIT=85            # percent

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
fail() { log "FATAL: $*"; exit 1; }

cd "$T" || fail "cannot enter $T"

log "overnight run started"
log "  reference trajectory : ${NS} ns on ${NT} threads"
log "  force field          : ff14SB + GAFF2/AM1-BCC, TIP3P"
log "  sequence             : wild type (construct substitutions reverted)"

# ---------------------------------------------------------------------------
log "step 1/5  waiting for any simulation already in flight"
while ps -eo args | grep -q "[r]un_md.sh"; do sleep 60; done
log "          nothing running"

# ---------------------------------------------------------------------------
log "step 2/5  discarding the construct-sequence system"
# These were built from 4GIH as deposited, with the seven crystallisation
# substitutions still in place. They are not what we want to teach from.
rm -rf topology run run_reference
log "          removed topology/, run/, run_reference/"

# ---------------------------------------------------------------------------
log "step 3/5  rebuilding the system with the wild-type sequence"
if bash scripts/build_system.sh > build.log 2>&1; then
    grep -E "reverted|transplanted|removed HOH|free cysteines|closest approach" \
        build.log | sed 's/^/          /'
    grep -E "total atoms|Total charge in system|Will try to add" build.log \
        | sed 's/^/          /'
    log "          build succeeded"
else
    tail -25 build.log | sed 's/^/          /'
    fail "build_system.sh failed; see $T/build.log"
fi

# ---------------------------------------------------------------------------
log "step 4/5  minimisation, equilibration, benchmark, teaching trajectory"
if NT="$NT" bash scripts/run_md.sh all > md_run.log 2>&1; then
    grep -E "Potential Energy|Temperature |Density |ns/day|achieved|md_whole" \
        md_run.log | sed 's/^/          /'
    log "          teaching trajectory complete"
else
    tail -25 md_run.log | sed 's/^/          /'
    fail "run_md.sh failed; see $T/md_run.log"
fi

[ -f run/md_whole.xtc ] || log "WARNING: run/md_whole.xtc missing"

# ---------------------------------------------------------------------------
log "step 5/5  long reference trajectory"

# Keep the short run: together the two show what trajectory length buys.
REF=$T/run_reference
mkdir -p "$REF"
for f in npt.gro npt.cpt npt.tpr; do
    [ -f "run/$f" ] || fail "run/$f missing; cannot seed the reference run"
    cp "run/$f" "$REF/"
done
cp run/bench_nt*.log "$REF/" 2>/dev/null || true
log "          seeded $REF from the equilibrated state"

CORES=$(getconf _NPROCESSORS_ONLN)
DEADLINE=$(( $(date +%s) + MAX_WAIT_H * 3600 ))
while :; do
    LOAD=$(awk '{print $1}' /proc/loadavg)
    PCT=$(awk -v l="$LOAD" -v c="$CORES" 'BEGIN{printf "%.0f", 100*l/c}')
    if [ "$PCT" -lt "$LOAD_LIMIT" ]; then
        log "          load ${PCT}% - starting"
        break
    fi
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
        log "          load still ${PCT}% after ${MAX_WAIT_H}h; starting anyway"
        log "          with ${NT} of ${CORES} threads (~$((100 * NT / CORES))% of the machine)"
        break
    fi
    log "          load ${PCT}% (limit ${LOAD_LIMIT}%) - waiting 10 min"
    sleep 600
done

NSDAY=$(awk '/Performance:/{print $2}' "run/bench_nt$NT.log" 2>/dev/null | tail -1)
[ -n "$NSDAY" ] && log "          benchmark ${NSDAY} ns/day -> expect about $(awk -v n="$NS" -v p="$NSDAY" 'BEGIN{printf "%.1f", n*24/p}') hours"

RUN="$REF" NS="$NS" NT="$NT" bash scripts/run_md.sh md \
    > reference_run.log 2>&1
RC=$?
log "          run_md.sh md returned $RC"

if [ -f "$REF/md_whole.xtc" ]; then
    log "SUCCESS: $REF/md_whole.xtc"
    awk '/Performance:/{print "          achieved: "$2" ns/day"}' "$REF/md.log" | tail -1
    ls -l "$REF/md_whole.xtc" | awk '{print "          size: "$5" bytes"}'
else
    log "FAILED: no md_whole.xtc in $REF; see $T/reference_run.log"
    tail -15 "$T/reference_run.log" | sed 's/^/          /'
fi

log "overnight run finished"
