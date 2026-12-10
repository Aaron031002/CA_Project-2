#!/bin/bash
# run_mlp_configs.sh
# Standalone dense-MLP pipeline -- 5 MNIST-MLP configs x B={1,2,4,8,16,32}
# = 30 runs by default.
#
# A quick runner for debugging. run_scripts/score_mlp.py is the grading
# script (it also checks the case files and compares every output); use it
# for the final answer.
#
# Python environment: conda env `ca_fp_2026` (python=3.12, torch, numpy,
# pyyaml) -- active automatically in the Docker image; natively,
# `conda activate ca_fp_2026` first (numpy is used to reset each output
# file below).
#
# Prerequisite -- the provided weight/input tensors under new_code/DRAM_sim/
# DRAM_data/, and your own case folders inst_gen/MLP_<config>/B<batch>/
# (core_<i>_insts.txt, dram_map.yaml, acc_config.yaml) written by your
# generator script (USER_GUIDE.md §10-§13).
#
# Prerequisite -- the per-config binaries this script actually launches:
# ONE Acc mesh testbench per MLP
# config (not per batch -- see run_scripts/gen_acc_from_case.sh's own
# header comment for why one binary already covers every batch size of a
# config), named bin/<config>_Acc, e.g. bin/tiny_mlp_Acc. Not the old
# bin/test_acc_8x8_mlp (that fixed-name target is disabled in new_code/
# test/CMakeLists.txt -- superseded by this generated-per-config
# approach). Build once per config -- gen_acc_from_case.sh takes a 0-4
# index (0=tiny_mlp, 1=small_mlp, 2=medium_mlp, 3=large_mlp,
# 4=extra_large_mlp; see that script's own --help), not a path; the
# binary reads each case's own acc_config.yaml (mesh size) at run time:
#   for i in 0 1 2 3 4; do run_scripts/gen_acc_from_case.sh "$i"; done
#   cd new_code/build && cmake .. && make tiny_mlp_Acc small_mlp_Acc \
#       medium_mlp_Acc large_mlp_Acc extra_large_mlp_Acc
#
# CSVs/logs -> $REPO_ROOT/sim_logs/mlp_*, out_result/ not used here
# (output is the classifier softmax .bin under DRAM_data/out_tensor/mlp/,
# verified via run_scripts/compare_output_mlp.py, not a util_*.csv).
#
# Each output file is filled with NaN before its run, so values the run
# doesn't write can't pass the testbench's finite-value check as stale
# results from an earlier run.
#
# Usage:
#   run_mlp_configs.sh                                   # all 5 configs x 6 batches (default)
#   run_mlp_configs.sh --config tiny_mlp                 # one config, all its batches
#   run_mlp_configs.sh --config tiny_mlp,small_mlp        # comma-separated, multiple configs
#   run_mlp_configs.sh --batch 1,4,16                     # all configs, subset of batches
#   run_mlp_configs.sh --config tiny_mlp --batch 4         # single case

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# File paths in the instructions and dram_map.yaml are relative to the
# repository root, so the simulator must run from there.
cd "$REPO_ROOT"

BUILD="$REPO_ROOT/new_code/build/bin"
INST="$REPO_ROOT/inst_gen"
LOG_DIR="$REPO_ROOT/sim_logs"
OUT_DIR="$REPO_ROOT/new_code/DRAM_sim/DRAM_data/out_tensor/mlp"

declare -A NUM_CLASSES=(
    [tiny_mlp]=10 [small_mlp]=10 [medium_mlp]=10 [large_mlp]=10 [extra_large_mlp]=10
)
ALL_CONFIGS=(tiny_mlp small_mlp medium_mlp large_mlp extra_large_mlp)
ALL_BATCHES=(1 2 4 8 16 32)

CONFIGS=()
BATCHES=()

usage() {
    cat <<EOF
Usage: $(basename "${BASH_SOURCE[0]}") [--config NAME[,NAME...]] [--batch N[,N...]]

  --config   One or more of: ${ALL_CONFIGS[*]} (comma-separated). Default: all.
  --batch    One or more of: ${ALL_BATCHES[*]} (comma-separated). Default: all.

With no flags, runs the full ${#ALL_CONFIGS[@]}x${#ALL_BATCHES[@]} matrix.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)
            IFS=',' read -ra CONFIGS <<< "$2"
            shift 2
            ;;
        --batch)
            IFS=',' read -ra BATCHES <<< "$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [ ${#CONFIGS[@]} -eq 0 ]; then
    CONFIGS=("${ALL_CONFIGS[@]}")
fi
if [ ${#BATCHES[@]} -eq 0 ]; then
    BATCHES=("${ALL_BATCHES[@]}")
fi

for CFG in "${CONFIGS[@]}"; do
    if [ -z "${NUM_CLASSES[$CFG]+x}" ]; then
        echo "Unknown --config '$CFG'; must be one of: ${ALL_CONFIGS[*]}" >&2
        exit 1
    fi
done
for B in "${BATCHES[@]}"; do
    if [[ ! " ${ALL_BATCHES[*]} " =~ " $B " ]]; then
        echo "Unknown --batch '$B'; must be one of: ${ALL_BATCHES[*]}" >&2
        exit 1
    fi
done

mkdir -p "$LOG_DIR" "$OUT_DIR"
LOGFILE="$LOG_DIR/mlp_all_$(date +%Y%m%d_%H%M%S).log"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGFILE"; }

log "=== Starting ${#CONFIGS[@]}x${#BATCHES[@]} MLP runs ==="

pids=()
tags=()

for CFG in "${CONFIGS[@]}"; do
    BIN="$BUILD/${CFG}_Acc"
    if [ ! -x "$BIN" ]; then
        # gen_acc_from_case.sh takes ALL_CONFIGS's own index (0-4), not a
        # path -- look it up here so the SKIP message names the right one.
        for _i in "${!ALL_CONFIGS[@]}"; do
            [ "${ALL_CONFIGS[$_i]}" = "$CFG" ] && CFG_IDX="$_i" && break
        done
        log "SKIP all $CFG batches (bin/${CFG}_Acc missing -- run" \
            "'gen_acc_from_case.sh $CFG_IDX' then" \
            "'cmake .. && make ${CFG}_Acc' from new_code/build/ first)"
        continue
    fi

    for B in "${BATCHES[@]}"; do
        IDIR="$INST/MLP_${CFG}/B${B}"
        TAG="${CFG}_B${B}"
        OUTFILE="$OUT_DIR/${CFG}_out_B${B}.bin"
        NC="${NUM_CLASSES[$CFG]}"

        if [ ! -f "$IDIR/acc_config.yaml" ]; then
            log "SKIP $TAG ($IDIR has no acc_config.yaml -- run your generator" \
                "script for this case first, see USER_GUIDE.md §10-§13)"
            continue
        fi
        python3 -c "import numpy as np; np.full(($B, $NC), np.nan, dtype=np.float32).tofile('$OUTFILE')"

        "$BIN" "$IDIR" "$OUTFILE" "$B" "$NC" \
            > "$LOG_DIR/mlp_${TAG}.stdout" \
            2> "$LOG_DIR/mlp_${TAG}.stderr" &
        pids+=($!)
        tags+=("$TAG")
        log "Launched $TAG  PID=${pids[-1]}"
    done
done

log "Waiting for ${#pids[@]} runs..."
fail=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        RESULT=$(grep "checks," "$LOG_DIR/mlp_${tags[$i]}.stderr" 2>/dev/null | tail -1 || echo "(not found)")
        log "  DONE ${tags[$i]}: $RESULT"
    else
        log "  FAILED ${tags[$i]} (see $LOG_DIR/mlp_${tags[$i]}.stderr)"
        fail=1
    fi
done

log "=== All MLP runs complete ==="
exit $fail
