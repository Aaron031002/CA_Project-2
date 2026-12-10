#!/usr/bin/env bash
# build.sh — configure and build the MLP testbenches (<config>_Acc).
#
# Generate each testbench's source first with
# run_scripts/gen_acc_from_case.sh <0-4>, which writes
# new_code/test/<config>_Acc.cpp. This script then re-runs `cmake ..` (so
# newly generated *_Acc.cpp files are picked up -- test/CMakeLists.txt
# discovers them with file(GLOB)) and builds the requested targets in
# new_code/build/.
#
# Lives at new_code/build.sh (NOT new_code/build/build.sh) because
# new_code/build/ is the CMake out-of-source build directory itself
# (gitignored), so a hand-written script belongs one level up.
#
# Usage (from any directory):
#   new_code/build.sh                        # every generated <config>_Acc
#   new_code/build.sh tiny_mlp large_mlp     # only these configs
#   new_code/build.sh -j8 [<config> ...]     # pass a parallelism flag through
#
# See USER_GUIDE.md §14 and new_code/README.md §2.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

ALL_CONFIGS=(tiny_mlp small_mlp medium_mlp large_mlp extra_large_mlp)

usage() {
    echo "Usage: $0 [-jN] [<config> ...]"
    echo "  <config>: one of ${ALL_CONFIGS[*]}"
    echo "  No config: build every new_code/test/*_Acc.cpp that has been generated."
    exit 1
}

targets=()
jobs=""

for arg in "$@"; do
    case "$arg" in
        -j*)
            jobs="$arg"
            ;;
        -h|--help)
            usage
            ;;
        *)
            if [[ ! " ${ALL_CONFIGS[*]} " =~ " $arg " ]]; then
                echo "ERROR: unknown config '$arg' (valid: ${ALL_CONFIGS[*]})" >&2
                usage
            fi
            if [[ ! -f "test/${arg}_Acc.cpp" ]]; then
                for i in "${!ALL_CONFIGS[@]}"; do
                    [[ "${ALL_CONFIGS[$i]}" == "$arg" ]] && idx="$i"
                done
                echo "ERROR: new_code/test/${arg}_Acc.cpp does not exist yet." \
                     "Run 'run_scripts/gen_acc_from_case.sh ${idx}' from the repo root first." >&2
                exit 1
            fi
            targets+=("${arg}_Acc")
            ;;
    esac
done

if [[ ${#targets[@]} -eq 0 ]]; then
    shopt -s nullglob
    for src in test/*_Acc.cpp; do
        targets+=("$(basename "$src" .cpp)")
    done
    shopt -u nullglob
    if [[ ${#targets[@]} -eq 0 ]]; then
        echo "ERROR: no new_code/test/*_Acc.cpp found." \
             "Generate them with 'run_scripts/gen_acc_from_case.sh <0-4>' from the repo root first." >&2
        exit 1
    fi
fi

mkdir -p build
cd build
cmake ..
echo "[build.sh] Building: ${targets[*]}"
exec cmake --build . --target "${targets[@]}" ${jobs:+"$jobs"}
