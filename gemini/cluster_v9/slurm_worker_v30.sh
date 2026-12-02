#!/bin/bash
#SBATCH --job-name=qmem_v30
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --array=0-80
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --output=logs_v30/slurm_%A_%a.out
#SBATCH --error=logs_v30/slurm_%A_%a.err

# Submit from the work directory:  cd $WORK && sbatch src/slurm_worker_v30.sh
# An array index runs every manifest line that starts with it. Indices 0-63 are one batch of 16
# trajectories each of the L = 55 codes `H3c` and `H2c`; 64-79 hold the four batches of one
# temperature and sector of `H4c` and of the plain code; 80 holds the six repeated V27 tasks at
# L = 17.
#
# A line of mode `ladder` is run as one engine call per trajectory (one thread each, all at once).
# Its last field is a ladder of flip budgets: a trajectory tries them from the left and keeps the
# first call that ends. A call is given up when it is killed for memory (rc 137) or runs past its
# time limit (rc 124; 30 minutes plus the time the flips take): past its failure a code of this
# size has a syndrome the decoders cannot finish. Any other failure (a preempted job, say) leaves
# the trajectory undone, to be re-run from the top rung. The rung used is recorded on a `#cap`
# line after the result line. Capped trajectories count as failures in the parsers, so a lower
# rung can only lower the lifetime.
#
# One result file per manifest line, written atomically; one part file per trajectory under
# `parts/`, so a requeued or duplicated element resumes where it stopped.
# `cluster_v30_results.txt` is the result files concatenated in manifest order:
#   cut -d'|' -f2 manifest_v30.txt | while read t; do cat results_v30/$t.txt; done

set -u
WORK="${QMEM_WORK_DIR:-$HOME/orcd/scratch/qmem_v30}"
MANIFEST="${QMEM_MANIFEST:-$WORK/manifest_v30.txt}"
OUTDIR="${QMEM_OUTDIR:-$WORK/results_v30}"
PARTS="$OUTDIR/parts"
cd "$WORK"
mkdir -p "$PARTS"
SHARD="${SLURM_ARRAY_TASK_ID}"
NT="${SLURM_CPUS_PER_TASK:-16}"
ENGINE="$WORK/kmc_engine_v27"

one_trajectory() {      # <task id> <code> <beta> <offset> <lg0> <lg1> <n_grid> <ladder>
    local tid="$1" cpath="$2" beta="$3" off="$4" lg0="$5" lg1="$6" ng="$7" caps="$8"
    local part="$PARTS/${tid}.txt" n=0 cap res rc line t0
    [ -s "$part" ] && return 0
    for cap in ${caps//,/ }; do
        n=$((n + 1)); t0=$(date +%s)
        res=$(timeout $(( 1800 + cap / 400000 )) "$ENGINE" paired_readout "$cpath" "$beta" 1 "$off" "$lg0" "$lg1" "$ng" "$cap" 1 2>/dev/null)
        rc=$?
        line=$(printf "%s\n" "$res" | tail -n 1)
        if [ $rc -eq 0 ] && [[ "$line" == PAIRED_READOUT* ]]; then
            printf "%s | %s\n#cap %s max_flips=%s attempt=%s\n" "$tid" "$line" "$tid" "$cap" "$n" > "$part.tmp.$$"
            mv "$part.tmp.$$" "$part"
            echo "ok    $tid cap=$cap attempt=$n wall=$(( $(date +%s) - t0 ))s"
            return 0
        fi
        echo "retry $tid cap=$cap rc=$rc wall=$(( $(date +%s) - t0 ))s"
        if [ $rc -ne 137 ] && [ $rc -ne 124 ]; then return 1; fi
    done
    printf "%s | ERROR rc=%d msg=no rung of the ladder %s ended\n" "$tid" "$rc" "$caps" > "$part.tmp.$$"
    mv "$part.tmp.$$" "$part"
}

grep -E "^${SHARD}\|" "$MANIFEST" | while IFS='|' read -r sh tid mode cpath a1 a2 a3 a4 a5 a6 a7; do
    out="$OUTDIR/${tid}.txt"
    [ -s "$out" ] && continue
    t0=$(date +%s)
    if [ "$mode" = "ladder" ]; then
        stem="${tid%__o*}"
        for k in $(seq 0 $(( a2 - 1 ))); do
            one_trajectory "${stem}__o$(( a3 + k ))" "$cpath" "$a1" "$(( a3 + k ))" "$a4" "$a5" "$a6" "$a7" < /dev/null &
        done
        wait
        [ -s "$out" ] && continue
        ok=1
        for k in $(seq 0 $(( a2 - 1 ))); do [ -s "$PARTS/${stem}__o$(( a3 + k )).txt" ] || ok=0; done
        if [ $ok -eq 1 ]; then
            for k in $(seq 0 $(( a2 - 1 ))); do cat "$PARTS/${stem}__o$(( a3 + k )).txt"; done > "$out.tmp.$$"
            mv "$out.tmp.$$" "$out"
        fi
        echo "done $tid complete=$ok wall=$(( $(date +%s) - t0 ))s host=$(hostname)"
        continue
    fi
    res=$("$ENGINE" "$mode" "$cpath" "$a1" "$a2" "$a3" "$a4" "$a5" "$a6" "$a7" "$NT" 2>&1)
    rc=$?
    [ -s "$out" ] && continue        # a duplicate of this element finished first
    if [ $rc -eq 0 ]; then
        printf "%s | %s\n" "$tid" "$(printf "%s\n" "$res" | tail -n 1)" > "$out.tmp.$$"
    else
        printf "%s | ERROR rc=%d msg=%s\n" "$tid" "$rc" "$(printf "%s" "$res" | tr '\n' ' ')" > "$out.tmp.$$"
    fi
    mv "$out.tmp.$$" "$out"
    echo "done $tid rc=$rc wall=$(( $(date +%s) - t0 ))s host=$(hostname)"
done
echo "ALL_DONE shard=${SHARD}"
