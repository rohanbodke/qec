#!/bin/bash
#SBATCH --job-name=qmem_v28
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --array=0-350
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs_v28/slurm_%A_%a.out
#SBATCH --error=logs_v28/slurm_%A_%a.err

# Submit from the work directory:  cd $WORK && sbatch src/slurm_worker_v28.sh
# mit_preemptable accepts 256 submitted jobs per user, so the array goes in as chunks
# (`--array=0-249`, then the rest as the queue drains).
# An array index runs every manifest line that starts with it: one line for a loop-code task,
# all tasks of one welding for the unmodified codes (seconds each). One result file per task,
# written atomically, so a preempted element can simply be resubmitted: finished tasks are skipped.
# A task that dies without a log leaves no result file: list the missing ones and resubmit them
# with `--exclude=<node>`.
# `cluster_v28_results.txt` is those files concatenated in manifest order:
#   cut -d'|' -f2 manifest_v28.txt | while read t; do cat results_v28/$t.txt; done

set -u
WORK="${QMEM_WORK_DIR:-$HOME/orcd/scratch/qmem_v28}"
MANIFEST="${QMEM_MANIFEST:-$WORK/manifest_v28.txt}"
OUTDIR="${QMEM_OUTDIR:-$WORK/results_v28}"
cd "$WORK"
mkdir -p "$OUTDIR"
SHARD="${SLURM_ARRAY_TASK_ID}"
NT="${SLURM_CPUS_PER_TASK:-16}"

grep -E "^${SHARD}\|" "$MANIFEST" | while IFS='|' read -r sh tid mode cpath a1 a2 a3 a4 a5 a6 a7; do
    out="$OUTDIR/${tid}.txt"
    [ -s "$out" ] && continue
    t0=$(date +%s)
    res=$("$WORK/kmc_engine_v27" "$mode" "$cpath" "$a1" "$a2" "$a3" "$a4" "$a5" "$a6" "$a7" "$NT" 2>&1)
    rc=$?
    if [ $rc -eq 0 ]; then
        printf "%s | %s\n" "$tid" "$(printf "%s\n" "$res" | tail -n 1)" > "$out.tmp"
    else
        printf "%s | ERROR rc=%d msg=%s\n" "$tid" "$rc" "$(printf "%s" "$res" | tr '\n' ' ')" > "$out.tmp"
    fi
    mv "$out.tmp" "$out"
    echo "done $tid rc=$rc wall=$(( $(date +%s) - t0 ))s host=$(hostname)"
done
echo "ALL_DONE shard=${SHARD}"
