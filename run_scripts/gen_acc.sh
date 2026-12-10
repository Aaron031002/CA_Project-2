#!/bin/bash
# gen_acc.sh
#
# Generates new_code/test/<prefix>_Acc.cpp, a SystemC testbench for ONE
# accelerator whose hardware you fix here: the mesh size (core count and
# shape) and the three hardware knobs. Use it to try a mesh/knob choice on
# your instructions before you commit to it in acc_config.yaml.
#
# This is the fixed-hardware sibling of run_scripts/gen_acc_from_case.sh. The
# <config>_Acc testbenches that script generates read the mesh and the knobs
# from each case's acc_config.yaml, and they are the ones run_mlp_configs.sh
# and score_mlp.py use. The testbench generated here ignores acc_config.yaml
# (it only warns when that file disagrees), and no other script uses it.
#
# Usage:
#   run_scripts/gen_acc.sh [--prefix NAME] [--width N] [--height N]
#                          [--mac-array N] [--hbm-bytes-per-cycle N]
#                          [--noc-bytes-per-cycle N]
#
#   --prefix NAME   output file/target name: NAME_Acc (default: xxx).
#                   Letters, digits and _ only; must not be one of the five
#                   config names, so it never overwrites a <config>_Acc.cpp.
#   --width/--height   mesh size; default: new_code/config/hardware.yaml's
#                   noc.width/noc.height (8x8). Cores are numbered row by row.
#   --mac-array / --hbm-bytes-per-cycle / --noc-bytes-per-cycle
#                   default: 16 / 256 / 32 (the simulator's default hardware);
#                   allowed values as in acc_config.yaml (USER_GUIDE.md §11).
#
# Output: new_code/test/<prefix>_Acc.cpp
# Build (from new_code/build/): cmake .. && make <prefix>_Acc
#   (re-run cmake after generating a new prefix: the build picks up every
#    new_code/test/*_Acc.cpp file only when cmake runs)
# Run (from the REPOSITORY ROOT -- file paths in the instructions and
# dram_map.yaml are relative to it):
#   new_code/build/bin/<prefix>_Acc <inst_dir> [<output_file> <expected_rows> <expected_cols>]
#   (<inst_dir> needs core_0_insts.txt ... core_<W*H-1>_insts.txt and
#    dram_map.yaml written for this mesh)
#
# Changing the mesh or a knob means re-running this script and rebuilding.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HW_YAML="$REPO_ROOT/new_code/config/hardware.yaml"

# The five configs' testbenches come from gen_acc_from_case.sh; never overwrite them.
RESERVED=(tiny_mlp small_mlp medium_mlp large_mlp extra_large_mlp)

PREFIX="xxx"
WIDTH=""
HEIGHT=""
MAC_ARRAY=16
HBM_BPC=256
NOC_BPC=32

usage() {
    echo "Usage: $(basename "${BASH_SOURCE[0]}") [--prefix NAME] [--width N] [--height N] [--mac-array N] [--hbm-bytes-per-cycle N] [--noc-bytes-per-cycle N]"
    echo "  Output: new_code/test/<prefix>_Acc.cpp (default prefix: xxx)"
    echo "  Defaults: mesh from new_code/config/hardware.yaml (8x8); knobs 16 / 256 / 32"
    exit "${1:-1}"
}

# An option that takes a value must have one.
need_value() {
    if [ $# -lt 2 ] || [[ "$2" == --* ]]; then
        echo "ERROR: $1 needs a value" >&2
        usage
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix) need_value "$@"; PREFIX="$2"; shift 2 ;;
        --width) need_value "$@"; WIDTH="$2"; shift 2 ;;
        --height) need_value "$@"; HEIGHT="$2"; shift 2 ;;
        --mac-array) need_value "$@"; MAC_ARRAY="$2"; shift 2 ;;
        --hbm-bytes-per-cycle) need_value "$@"; HBM_BPC="$2"; shift 2 ;;
        --noc-bytes-per-cycle) need_value "$@"; NOC_BPC="$2"; shift 2 ;;
        -h|--help) usage 0 ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage
            ;;
    esac
done

if ! [[ "$PREFIX" =~ ^[A-Za-z0-9_]+$ ]]; then
    echo "ERROR: --prefix may only contain letters, digits and _ (got '$PREFIX')" >&2
    exit 1
fi
for r in "${RESERVED[@]}"; do
    if [ "$PREFIX" = "$r" ]; then
        echo "ERROR: --prefix $PREFIX is reserved: new_code/test/${r}_Acc.cpp is the" \
             "testbench score_mlp.py uses (from gen_acc_from_case.sh). Pick another name." >&2
        exit 1
    fi
done

if [ -z "$WIDTH" ] || [ -z "$HEIGHT" ]; then
    if [ ! -f "$HW_YAML" ]; then
        echo "ERROR: $HW_YAML not found and no --width/--height given" >&2
        exit 1
    fi
    [ -z "$WIDTH" ]  && WIDTH=$(grep -m1 -E '^\s*width:'  "$HW_YAML" | sed -E 's/^\s*width:\s*([0-9]+).*/\1/')
    [ -z "$HEIGHT" ] && HEIGHT=$(grep -m1 -E '^\s*height:' "$HW_YAML" | sed -E 's/^\s*height:\s*([0-9]+).*/\1/')
fi
if [ -z "$WIDTH" ] || [ -z "$HEIGHT" ]; then
    echo "ERROR: could not resolve width/height" >&2
    exit 1
fi

# The same rules as acc_config.yaml (USER_GUIDE.md §12.3).
check_value() {   # check_value <key> <value> [allowed values...]
    local key="$1" val="$2"; shift 2
    if ! [[ "$val" =~ ^[0-9]{1,9}$ ]] || [ "$((10#$val))" -le 0 ]; then
        echo "ERROR: $key must be a positive integer (got '$val')" >&2
        exit 1
    fi
    if [ $# -gt 0 ] && [[ ! " $* " =~ " $((10#$val)) " ]]; then
        echo "ERROR: $key must be one of: $* (got $val)" >&2
        exit 1
    fi
}
check_value width "$WIDTH"
check_value height "$HEIGHT"
check_value mac_array "$MAC_ARRAY" 4 8 16 32 64
check_value hbm_bytes_per_cycle "$HBM_BPC" 32 64 128 256
check_value noc_bytes_per_cycle "$NOC_BPC" 8 16 32 64
# At most 1024 cores (width x height), as score_mlp.py checks.
if [ $(( 10#$WIDTH * 10#$HEIGHT )) -gt 1024 ]; then
    echo "ERROR: width x height = $(( 10#$WIDTH * 10#$HEIGHT )) cores; at most 1024 are allowed" >&2
    exit 1
fi
WIDTH=$((10#$WIDTH)); HEIGHT=$((10#$HEIGHT)); MAC_ARRAY=$((10#$MAC_ARRAY))
HBM_BPC=$((10#$HBM_BPC)); NOC_BPC=$((10#$NOC_BPC))
NUM_CORES=$((WIDTH * HEIGHT))

OUT_FILE="$REPO_ROOT/new_code/test/${PREFIX}_Acc.cpp"

echo "Generating $OUT_FILE: ${WIDTH}x${HEIGHT} mesh (${NUM_CORES} cores), mac_array=${MAC_ARRAY}, hbm_bytes_per_cycle=${HBM_BPC}, noc_bytes_per_cycle=${NOC_BPC}..."

cat > "$OUT_FILE" <<EOF
// ${PREFIX}_Acc.cpp ── SystemC testbench for ONE fixed accelerator: a
// ${WIDTH}x${HEIGHT} mesh (${NUM_CORES} cores) with mac_array=${MAC_ARRAY},
// hbm_bytes_per_cycle=${HBM_BPC}, noc_bytes_per_cycle=${NOC_BPC}, fixed when
// run_scripts/gen_acc.sh generated this file. Unlike the <config>_Acc
// testbenches (run_scripts/gen_acc_from_case.sh), it does NOT take the mesh
// or the knobs from <inst_dir>/acc_config.yaml; it only warns if that file
// says something else. Do not edit by hand -- re-run gen_acc.sh instead.
//
// Auto-discovered by new_code/test/CMakeLists.txt's file(GLOB "*_Acc.cpp")
// -- re-run \`cmake ..\` after (re)generating this file for the build
// target to appear.
//
// Build (from new_code/build/):
//   cmake .. && make ${PREFIX}_Acc
// Run (from the repository root -- file paths in the instructions and
// dram_map.yaml are relative to it):
//   new_code/build/bin/${PREFIX}_Acc <inst_dir> [<output_file> <expected_rows> <expected_cols>]

#ifndef SC_INCLUDE_DYNAMIC_PROCESSES   // CMake already defines it
#define SC_INCLUDE_DYNAMIC_PROCESSES
#endif
#include <systemc.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "Acc/acc_8x8.h"
#include "utils/busyState.h"
#include <yaml-cpp/yaml.h>

using namespace LLM_SIM_BUSY;

namespace fs = std::filesystem;

static int g_checks = 0, g_failures = 0;
static bool g_watchdog_fired = false;
static void chk(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::cerr << "[FAIL] " << msg << "\\n";
    } else {
        std::cerr << "[ OK ] " << msg << "\\n";
    }
}

// A case's acc_config.yaml: the mesh size and the hardware knobs.
struct CaseConfig {
    int width = 0, height = 0;
    int mac_array = 0;             // edge of the square MAC array
    int hbm_bytes_per_cycle = 0;   // HBM bandwidth per core
    int noc_bytes_per_cycle = 0;   // bandwidth of each NoC link
};

// Allowed values of the hardware knobs. Keep in sync with
// run_scripts/score_mlp.py (HW_KNOBS) and run_scripts/gen_acc_config.sh, which check the same lists.
static const std::vector<std::pair<std::string, std::vector<int>>> HW_KNOB_VALUES = {
    {"mac_array",           {4, 8, 16, 32, 64}},
    {"hbm_bytes_per_cycle", {32, 64, 128, 256}},
    {"noc_bytes_per_cycle", {8, 16, 32, 64}},
};

// Reads a case's acc_config.yaml with yaml-cpp, so the file may be written
// in block YAML ("width: 4") or as JSON ({"width": 4, ...}) -- JSON is valid
// YAML. Exactly these top-level keys, all required: width, height,
// mac_array, hbm_bytes_per_cycle, noc_bytes_per_cycle. Every value must be a
// plain (unquoted) positive decimal integer; the three knobs must be one of
// their allowed values. Any other key, or a key given twice, is an error (a
// misspelled key must not silently fall back to a default). The same rules as run_scripts/
// score_mlp.py. On failure returns false and sets err.
static bool read_case_config(const std::string& path, CaseConfig& c, std::string& err) {
    if (!fs::exists(path)) { err = "file not found"; return false; }
    YAML::Node cfg;
    try {
        cfg = YAML::LoadFile(path);
    } catch (const YAML::Exception& e) {
        err = std::string("not valid YAML/JSON: ") + e.what();
        return false;
    }
    if (!cfg.IsMap()) {
        err = "must be a mapping with the top-level keys width, height, mac_array, "
              "hbm_bytes_per_cycle and noc_bytes_per_cycle";
        return false;
    }
    const std::vector<std::string> keys = {"width", "height", "mac_array",
                                           "hbm_bytes_per_cycle", "noc_bytes_per_cycle"};
    std::vector<std::string> seen;
    for (const auto& kv : cfg) {
        const std::string k = kv.first.IsScalar() ? kv.first.Scalar() : "";
        if (std::find(keys.begin(), keys.end(), k) == keys.end()) {
            err = "unknown key '" + k + "' (allowed: width, height, mac_array, "
                  "hbm_bytes_per_cycle, noc_bytes_per_cycle)";
            return false;
        }
        // A key given twice would mean different values to different YAML readers.
        if (std::find(seen.begin(), seen.end(), k) != seen.end()) {
            err = "key '" + k + "' appears more than once";
            return false;
        }
        seen.push_back(k);
    }
    auto get = [&](const std::string& key, int& out) -> bool {
        const YAML::Node n = cfg[key];
        if (!n) { err = "missing top-level '" + key + "'"; return false; }
        // Tag "?" = plain scalar; a quoted "4" is a string, not a number.
        const std::string v = n.IsScalar() ? n.Scalar() : "";
        const bool digits = !v.empty() && v.size() <= 9 &&
            v.find_first_not_of("0123456789") == std::string::npos;
        if (!n.IsScalar() || n.Tag() != "?" || !digits || std::stoi(v) <= 0) {
            err = "'" + key + "' must be a positive integer (unquoted)";
            return false;
        }
        out = std::stoi(v);
        return true;
    };
    if (!get("width", c.width) || !get("height", c.height) ||
        !get("mac_array", c.mac_array) ||
        !get("hbm_bytes_per_cycle", c.hbm_bytes_per_cycle) ||
        !get("noc_bytes_per_cycle", c.noc_bytes_per_cycle))
        return false;
    const int vals[3] = {c.mac_array, c.hbm_bytes_per_cycle, c.noc_bytes_per_cycle};
    for (int i = 0; i < 3; ++i) {
        const auto& allowed = HW_KNOB_VALUES[i].second;
        if (std::find(allowed.begin(), allowed.end(), vals[i]) == allowed.end()) {
            std::string list;
            for (int a : allowed) list += (list.empty() ? "" : ", ") + std::to_string(a);
            err = "'" + HW_KNOB_VALUES[i].first + "' must be one of " + list +
                  " (got " + std::to_string(vals[i]) + ")";
            return false;
        }
    }
    return true;
}

// The simulator's internal units: HBM in fp32 elements (4 bytes) per cycle.
static LLM_SIM_HW::HwKnobs to_hw_knobs(const CaseConfig& c) {
    LLM_SIM_HW::HwKnobs hw;
    hw.mac_array = c.mac_array;
    hw.hbm_elems = static_cast<uint64_t>(c.hbm_bytes_per_cycle) / 4;
    hw.noc_lanes = c.noc_bytes_per_cycle;
    return hw;
}

// The hardware this testbench always builds (fixed by gen_acc.sh).
static const CaseConfig FIXED_HW = {${WIDTH}, ${HEIGHT}, ${MAC_ARRAY}, ${HBM_BPC}, ${NOC_BPC}};

SC_MODULE(AccTB) {
    sc_clock      clk;
    Acc8x8<float> dut;
    sc_buffer<bool> start_buf;

    const sc_time watchdog_time;

    SC_HAS_PROCESS(AccTB);

    AccTB(sc_module_name nm, const std::string& inst_dir,
          int mesh_width, int mesh_height, const LLM_SIM_HW::HwKnobs& hw,
          sc_time wd = sc_time(10'000'000, SC_NS))
        : sc_module(nm),
          clk("clk", 1.0, SC_NS),
          dut("dut", inst_dir, "XY", true,
              inst_dir + "/dram_map.yaml", "", "",
              0, "",
              mesh_width, mesh_height, AccNocSwitches(), hw),
          start_buf("start_buf"),
          watchdog_time(wd)
    {
        dut.clk(clk);
        dut.start(start_buf);

        SC_THREAD(drive_start);
        SC_THREAD(monitor_done);
        SC_THREAD(watchdog);
    }

    void drive_start() {
        start_buf.write(false);
        wait(2, SC_NS);
        std::cerr << "[TB] Asserting start at " << sc_time_stamp() << "\\n" << std::flush;
        start_buf.write(true);
    }

    // mc_done_buf alone only means MainCtrl's instruction loop has DISPATCHED
    // every instruction -- dispatching a DMA NoC recv/Array/Vector
    // instruction enqueues it into that unit's own FIFO and returns
    // immediately; it does not block until the unit actually finishes. The
    // correct condition additionally requires every unit's own busy channel
    // to report idle (same check MainCtrl::allUnitsIdle() itself performs
    // for LOCAL_SYNC, here checked from the testbench across all
    // dut.num_cores() cores).
    static bool unit_idle(Core<float>* c) {
        auto a = c->array_busy_ch.read();
        auto v = c->vec_busy_ch.read();
        auto d = c->dma_busy_ch.read();
        auto t = c->tmu_busy_ch.read();
        if (a && a->isBusy()) return false;
        if (v && v->isBusy()) return false;
        if (d && d->isBusy()) return false;
        if (t && t->isBusy()) return false;
        return true;
    }

    void monitor_done() {
        // Require the "all done + all idle" condition to hold for several
        // consecutive cycles (not just one instant) -- a core can dispatch
        // its last instruction (mc_done_buf -> true) and briefly look idle
        // one cycle before a just-arrived NoC packet's landing/consumption
        // ticks a unit busy again the next cycle.
        static constexpr int STABLE_CYCLES = 20;
        int stable = 0;
        while (stable < STABLE_CYCLES) {
            wait(clk.posedge_event());
            bool all = true;
            for (int i = 0; i < dut.num_cores(); ++i) {
                if (!dut.cores[i]->mc_done_buf.read() || !unit_idle(dut.cores[i])) {
                    all = false;
                    break;
                }
            }
            stable = all ? stable + 1 : 0;
        }
        const uint64_t total_cycles =
            static_cast<uint64_t>(sc_time_stamp() / sc_time(1, SC_NS));
        std::cerr << "[TB] All " << dut.num_cores() << " cores ("
                  << dut.mesh_width() << "x" << dut.mesh_height()
                  << " mesh) done at " << sc_time_stamp()
                  << " (" << total_cycles << " cycles)\\n" << std::flush;
        sc_stop();
    }

    void watchdog() {
        wait(watchdog_time);
        g_watchdog_fired = true;
        std::cerr << "[TB] WATCHDOG EXPIRED -- simulation did not finish in time!\\n" << std::flush;
        sc_stop();
    }
};

int sc_main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                   << " <inst_dir> [<output_file> <expected_rows> <expected_cols>]\\n";
        return 1;
    }
    std::string inst_dir = argv[1];
    if (!fs::exists(inst_dir)) {
        std::cerr << "[ERROR] Instruction directory not found: " << inst_dir << "\\n";
        return 1;
    }

    // DRAM file paths (instructions, dram_map.yaml) are opened relative to
    // the current directory, which must therefore be the repository root.
    if (!fs::is_directory("new_code/DRAM_sim/DRAM_data")) {
        std::cerr << "[ERROR] Run this from the repository root (the folder that contains "
                  << "new_code/ and run_scripts/): file paths in your instructions and "
                  << "dram_map.yaml are relative to it. Current directory: "
                  << fs::current_path().string() << "\\n";
        return 1;
    }

    const CaseConfig case_cfg = FIXED_HW;
    const int mesh_width = case_cfg.width, mesh_height = case_cfg.height;
    const LLM_SIM_HW::HwKnobs hw = to_hw_knobs(case_cfg);

    std::cerr << "[TB] Acc mesh test (${PREFIX}: fixed hardware from gen_acc.sh)\\n";
    std::cerr << "[TB] hw: mesh=" << mesh_width << "x" << mesh_height
              << " mac_array=" << case_cfg.mac_array
              << " hbm_bytes_per_cycle=" << case_cfg.hbm_bytes_per_cycle
              << " noc_bytes_per_cycle=" << case_cfg.noc_bytes_per_cycle << "\\n";

    // This testbench ignores acc_config.yaml, but score_mlp.py uses it (through
    // the <config>_Acc testbenches): say so when the two disagree.
    {
        const std::string acc_yaml = inst_dir + "/acc_config.yaml";
        CaseConfig file_cfg;
        std::string cfg_err;
        if (!fs::exists(acc_yaml)) {
            std::cerr << "[WARN] " << acc_yaml << " not found. score_mlp.py needs it; "
                      << "this testbench does not read it.\\n";
        } else if (!read_case_config(acc_yaml, file_cfg, cfg_err)) {
            std::cerr << "[WARN] " << acc_yaml << " is invalid (" << cfg_err
                      << "). score_mlp.py would reject this case; this testbench does not read it.\\n";
        } else if (file_cfg.width != case_cfg.width || file_cfg.height != case_cfg.height ||
                   file_cfg.mac_array != case_cfg.mac_array ||
                   file_cfg.hbm_bytes_per_cycle != case_cfg.hbm_bytes_per_cycle ||
                   file_cfg.noc_bytes_per_cycle != case_cfg.noc_bytes_per_cycle) {
            std::cerr << "[WARN] " << acc_yaml << " says mesh=" << file_cfg.width << "x"
                      << file_cfg.height << " mac_array=" << file_cfg.mac_array
                      << " hbm_bytes_per_cycle=" << file_cfg.hbm_bytes_per_cycle
                      << " noc_bytes_per_cycle=" << file_cfg.noc_bytes_per_cycle
                      << ". This run uses the fixed hardware above; score_mlp.py would "
                      << "use the file's values.\\n";
        }
    }
    std::cerr << "[TB] inst_dir: " << inst_dir << "\\n" << std::flush;

    // Check the case files before building the accelerator: its constructor
    // already reads dram_map.yaml, so a missing file would otherwise surface as
    // an uncaught SystemC exception instead of a clear message.
    if (!fs::exists(inst_dir + "/dram_map.yaml")) {
        std::cerr << "[ERROR] Missing DRAM map: " << inst_dir << "/dram_map.yaml\\n";
        return 1;
    }
    for (int id = 0; id < mesh_width * mesh_height; ++id) {
        std::string f = inst_dir + "/core_" + std::to_string(id) + "_insts.txt";
        if (!fs::exists(f)) {
            std::cerr << "[ERROR] Missing instruction file: " << f << "\\n";
            return 1;
        }
        // A UTF-8 byte-order mark (e.g. "UTF-8 with BOM" from a Windows
        // editor, or Python's encoding="utf-8-sig") would make the first
        // line an unknown opcode.
        char bom[3] = {0, 0, 0};
        std::ifstream(f, std::ios::binary).read(bom, 3);
        if (bom[0] == '\\xEF' && bom[1] == '\\xBB' && bom[2] == '\\xBF') {
            std::cerr << "[ERROR] " << f << " starts with a UTF-8 byte-order mark (BOM). "
                      << "Save it as plain UTF-8 without BOM (in Python: encoding=\\"utf-8\\").\\n";
            return 1;
        }
    }

    std::unique_ptr<AccTB> tb;
    try {
        tb.reset(new AccTB("tb", inst_dir, mesh_width, mesh_height, hw));
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Could not read the case files in " << inst_dir
                  << " (check dram_map.yaml): " << e.what() << "\\n";
        return 1;
    }

    sc_start();

    // A watchdog stop must fail the run even if an older output file from a
    // previous run is still on disk and would pass the checks below.
    chk(!g_watchdog_fired, "Simulation finished before the watchdog");

    if (argc >= 5) {
        std::string output_file = argv[2];
        int rows = std::atoi(argv[3]);
        int cols = std::atoi(argv[4]);
        std::ifstream f(output_file, std::ios::binary);
        chk(f.is_open(), "Output file exists: " + output_file);
        if (f.is_open()) {
            std::vector<float> data(static_cast<size_t>(rows) * cols);
            f.read(reinterpret_cast<char*>(data.data()),
                   static_cast<std::streamsize>(data.size() * sizeof(float)));
            chk(static_cast<size_t>(f.gcount()) == data.size() * sizeof(float),
                "Output file size matches expected " + std::to_string(rows) + "x" + std::to_string(cols));
            bool all_finite = true;
            for (float v : data) if (!std::isfinite(v)) { all_finite = false; break; }
            chk(all_finite, "Output values are all finite");
        }
    }

    std::cerr << "\\n[TB] " << g_checks << " checks, " << g_failures << " failures\\n";
    return g_failures == 0 ? 0 : 1;
}
EOF

echo "Wrote $OUT_FILE"
echo "Next: cd new_code/build && cmake .. && cmake --build . --target ${PREFIX}_Acc -j4"
