#!/bin/bash
#SBATCH --job-name=qmem_v25
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --array=0-127
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs_v25/slurm_%A_%a.out
#SBATCH --error=logs_v25/slurm_%A_%a.err

# Submit from the work directory:  cd $WORK && sbatch src/slurm_worker_v25.sh
# One result file per task (written atomically), so a preempted or timed-out shard can simply
# be resubmitted: finished tasks are skipped. `cluster_v25_results.txt` is those files
# concatenated in manifest order:
#   cut -d'|' -f2 manifest_v25.txt | while read t; do cat results_v25/$t.txt; done
# The XXXX arms need more memory per thread: --cpus-per-task=4 --mem=100G.

set -u
WORK="${QMEM_WORK_DIR:-$HOME/orcd/scratch/qmem_v25}"
MANIFEST="${QMEM_MANIFEST:-$WORK/manifest_v25.txt}"
OUTDIR="${QMEM_OUTDIR:-$WORK/results_v25}"
cd "$WORK"
mkdir -p "$OUTDIR"
SHARD="${SLURM_ARRAY_TASK_ID}"
NT="${SLURM_CPUS_PER_TASK:-8}"

grep -E "^${SHARD}\|" "$MANIFEST" | while IFS='|' read -r sh tid mode cpath a1 a2 a3 a4 a5 a6 a7; do
    out="$OUTDIR/${tid}.txt"
    [ -s "$out" ] && continue
    t0=$(date +%s)
    if [ "$mode" = "paired_readout" ]; then
        res=$("$WORK/kmc_engine_v19" paired_readout "$cpath" "$a1" "$a2" "$a3" "$a4" "$a5" "$a6" "$a7" "$NT" 2>&1)
        rc=$?
    elif [ "$mode" = "iid_readout" ]; then
        res=$("$WORK/kmc_engine_v19" iid_readout "$cpath" "$a1" "$a2" "$a3" "$a4" "$a5" "$NT" 2>&1)
        rc=$?
    else
        res="UNKNOWN_MODE"
        rc=1
    fi
    if [ $rc -eq 0 ]; then
        last=$(printf "%s\n" "$res" | tail -n 1)
        printf "%s | %s\n" "$tid" "$last" > "$out.tmp"
    else
        printf "%s | ERROR rc=%d msg=%s\n" "$tid" "$rc" "$(printf "%s" "$res" | tr '\n' ' ')" > "$out.tmp"
    fi
    mv "$out.tmp" "$out"
    echo "done $tid rc=$rc wall=$(( $(date +%s) - t0 ))s host=$(hostname)"
done
echo "ALL_DONE shard=${SHARD}"
