#!/bin/bash
#SBATCH --job-name=qmem_v32t
#SBATCH --account=sparserecon
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/v32_tests_%j.out

# Tests of kmc_engine_v32 on one 104-core Kestrel node.
#
#   sbatch cluster_v9/slurm_v32_engine_tests.sh <sampler>      sampler: lockstep | fast | fast_nopair
#   sbatch cluster_v9/slurm_v32_engine_tests.sh e2e
#   bash   cluster_v9/slurm_v32_engine_tests.sh collect        writes cluster_v32_results.txt
#
# Sampler tests. Every arm below is run with the named sampler in calls of 104 trajectories (seed
# offsets 0, 104, 208, ...), one result file per call. `lockstep` is the V19 sampler, whose
# trajectories are those of `paired_readout`; the two fast samplers draw different trajectories of
# the same process, so `src/parse_v32_engine_tests.py` compares them with `lockstep` statistically.
# Arms whose name ends in `_stop` run with the stopping rule (0.5, 2), the others without it.
#
# Arm line: name | code file | beta | log10 t0 | log10 t1 | grid points | flip budget | calls
#
# `e2e` runs whole arms of 64 + 64 trajectories of the three-step loop code X3r2_X3r2_Z3r2 with the
# V31 grids and flip budgets and the engine's default stopping rule (0.5, 1), and appends the wall
# time and thread count of each call to its lines:
#   fast_joint      one joint call with the fast sampler (how a campaign would run an arm)
#   fast_single     one call per error type with the fast sampler (both error types to their own stop)
#   lockstep_joint  one joint call with the V19 sampler: the committed V31 trajectories up to the stop
#   paired          the old `paired_readout`, 64 trajectories per call, at beta = 2.5 and 2.75 only
#                   (the committed V31 lines in full, and the old cost on this node)

set -u
SAMPLER="${1:?sampler}"
WORK="${QMEM_WORK_DIR:-/scratch/$USER/qmem_fast}"
cd "$WORK"
OUT="$WORK/results_v32_tests"
mkdir -p "$OUT"
# A frozen copy of the binary, so that a rebuild during the tests cannot mix two versions.
ENGINE="${QMEM_ENGINE:-$WORK/kmc_engine_v32}"
[ -x "$ENGINE" ] || g++ -O3 -std=c++20 -pthread -march=native -ffp-contract=off src/kmc_engine_v32_fast.cpp -o "$ENGINE" || exit 1
echo "engine $ENGINE md5 $(md5sum < "$ENGINE" | cut -c1-32)"
NT=104

ARMS="
1s_S2_X_b2.50|v31_1s_X3r2_S2_X_err.code|2.5|1.0|9.0|33|300000000|10
1s_S2_Z_b2.50|v31_1s_X3r2_S2_Z_err.code|2.5|1.0|9.0|33|300000000|10
1s_S2_X_b3.25|v31_1s_X3r2_S2_X_err.code|3.25|2.5|12.0|39|300000000|8
2s_base_X_b2.50|v31_2s_X3r2_Z3r2_base_X_err.code|2.5|-1.0|3.5|19|100000000|8
2s_base_Z_b2.50|v31_2s_X3r2_Z3r2_base_Z_err.code|2.5|-1.0|3.5|19|100000000|8
2s_S2_X_b2.50|v31_2s_X3r2_Z3r2_S2_X_err.code|2.5|1.0|9.0|33|100000000|8
2s_S2_Z_b2.50|v31_2s_X3r2_Z3r2_S2_Z_err.code|2.5|1.0|9.0|33|100000000|8
3s_base_X_b3.25|v31_3s_X3r2_X3r2_Z3r2_base_X_err.code|3.25|-1.0|4.5|23|300000000|2
3s_S2_X_b2.50_stop|v31_3s_X3r2_X3r2_Z3r2_S2_X_err.code|2.5|1.0|9.0|33|170000000|2
3s_S2_Z_b2.50_stop|v31_3s_X3r2_X3r2_Z3r2_S2_Z_err.code|2.5|1.0|9.0|33|170000000|2
3s_S2_X_b3.25_stop|v31_3s_X3r2_X3r2_Z3r2_S2_X_err.code|3.25|2.5|12.0|39|2700000000|1
"

if [ "$SAMPLER" = collect ]; then
    # one line per engine output line: task id | line
    {
        for f in "$OUT"/*__o*.txt; do echo "v32_$(basename "$f" .txt) | $(cat "$f")"; done
        for f in "$OUT"/e2e_*.txt; do
            b=$(basename "$f" .txt); tag=${b#e2e_}; tag=${tag%%__b*}; rest=${b#*__b}
            case "$b" in
                *joint) sed -n 1p "$f" | sed "s/^/v32_e2e_${tag}_X_err__b${rest} | /"
                        sed -n 2p "$f" | sed "s/^/v32_e2e_${tag}_Z_err__b${rest} | /" ;;
                *)      sed "s/^/v32_${b%%__b*}__b${rest} | /" "$f" ;;
            esac
        done
    } > "$WORK/cluster_v32_results.txt"
    echo "wrote $WORK/cluster_v32_results.txt: $(wc -l < "$WORK/cluster_v32_results.txt") lines"
    exit 0
fi

if [ "$SAMPLER" = e2e ]; then
    TAG=v31_3s_X3r2_X3r2_Z3r2_S2
    X="data/${TAG}_X_err.code"; Z="data/${TAG}_Z_err.code"
    # beta | log10 t0 | log10 t1 | grid points | flip budget   (V31)
    E2E="2.50|1.0|9.0|33|170000000
2.75|1.5|10.0|35|400000000
3.00|2.0|11.0|37|1000000000
3.25|2.5|12.0|39|2700000000"
    timed() {   # output file, threads, command...: runs it and appends wall time and threads to each line
        local f="$1" th="$2"; shift 2
        [ -s "$f" ] && return
        local t0; t0=$(date +%s.%N)
        "$@" > "$f.tmp" 2> "$f.err"; local rc=$?
        local w; w=$(echo "$(date +%s.%N) - $t0" | bc)
        if [ $rc -eq 0 ] && [ -s "$f.tmp" ]; then sed "s/\$/ wall_s=$w threads=$th/" "$f.tmp" > "$f"; rm -f "$f.tmp"; else echo "FAILED rc=$rc $f"; fi
        echo "$(basename "$f" .txt) rc=$rc wall=${w}s | $(tail -n 1 "$f.err" | cut -d'|' -f2-)"
    }
    echo "$E2E" | while IFS='|' read -r beta lg0 lg1 ng cap; do
        G="$beta 64 0 $lg0 $lg1 $ng $cap"
        timed "$OUT/e2e_${TAG}__b${beta}__fast_joint.txt" $NT "$ENGINE" fast_joint_readout "$X" "$Z" $G $NT
        timed "$OUT/e2e_${TAG}__b${beta}__lockstep_joint.txt" $NT "$ENGINE" lockstep_joint_readout "$X" "$Z" $G $NT
        timed "$OUT/e2e_${TAG}_X_err__b${beta}__fast_single.txt" 64 "$ENGINE" fast_readout "$X" $G 64
        timed "$OUT/e2e_${TAG}_Z_err__b${beta}__fast_single.txt" 64 "$ENGINE" fast_readout "$Z" $G 64
        case "$beta" in 2.50|2.75)
            timed "$OUT/e2e_${TAG}_X_err__b${beta}__paired.txt" 64 "${QMEM_OLD_ENGINE:-$WORK/kmc_engine_v27}" paired_readout "$X" $G 64
            timed "$OUT/e2e_${TAG}_Z_err__b${beta}__paired.txt" 64 "${QMEM_OLD_ENGINE:-$WORK/kmc_engine_v27}" paired_readout "$Z" $G 64 ;;
        esac
    done
    echo "V32_TESTS_DONE e2e"
    exit 0
fi

echo "$ARMS" | while IFS='|' read -r name code beta lg0 lg1 ng cap calls; do
    [ -z "$name" ] && continue
    case "$name" in *_stop) rule="0.5 2" ;; *) rule="0.5 0" ;; esac
    for ((k = 0; k < calls; k++)); do
        off=$((k * NT))
        f="$OUT/${name}__${SAMPLER}__o${off}.txt"
        [ -s "$f" ] && continue
        t0=$(date +%s)
        "$ENGINE" "${SAMPLER}_readout" "data/$code" "$beta" "$NT" "$off" "$lg0" "$lg1" "$ng" "$cap" "$NT" $rule > "$f.tmp" 2> "$f.err"
        rc=$?
        if [ $rc -eq 0 ] && [ -s "$f.tmp" ]; then mv "$f.tmp" "$f"; else echo "FAILED rc=$rc $f"; fi
        echo "$name $SAMPLER o$off rc=$rc wall=$(( $(date +%s) - t0 ))s | $(tail -n 1 "$f.err" | cut -d'|' -f2-)"
    done
done
echo "V32_TESTS_DONE $SAMPLER"
