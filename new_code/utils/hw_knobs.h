#ifndef LLM_SIM_HW_KNOBS_H
#define LLM_SIM_HW_KNOBS_H

// Runtime hardware knobs: the per-case hardware a student picks in a case's
// acc_config.yaml (mac_array / hbm_bytes_per_cycle / noc_bytes_per_cycle),
// read by the generated testbench (run_scripts/gen_acc_from_case.sh) and
// passed Acc8x8 -> Core -> ArrayUnit / DRAMSim, and Acc8x8 -> NoCSim -> NoCLat.
//
// Every default is the compile-time constant the simulator used before the
// knobs existed (hardware.yaml), so a caller that passes no HwKnobs gets
// exactly the previous timing.
//
// Units here are the simulator's own internal ones; the testbench converts
// from the bytes/cycle a student writes:
//   mac_array : edge of the square MAC array (rows = cols), MACs = mac_array^2
//   hbm_elems : HBM bandwidth per core, in fp32 elements (4 bytes) per cycle
//   noc_lanes : NoC link bandwidth, in bytes per cycle

#include <cstdint>

#include "Core/ArrayUnit/array_params.h"
#include "NoC_sim/noc_utils.h"
#include "utils/precision_utils.h"

namespace LLM_SIM_HW {

static_assert(LLM_SIM_ARRAY::ARRAY_ROWS == LLM_SIM_ARRAY::ARRAY_COLS,
              "HwKnobs::mac_array models a square array; the default must be square");

// Default HBM bandwidth (fp32 elements/cycle) = LLM_SIM_DRAM::DRAM_BUS_BANDWIDTH
// (hardware.yaml dram.bus_bandwidth; static_assert in DRAMSim.cpp). Not taken
// from DRAM_sim/dram_params.h directly so this header does not pull that one
// into every unit that includes ArrayUnit.h.
constexpr uint64_t DEFAULT_HBM_ELEMS = 64;

struct HwKnobs {
    int      mac_array = LLM_SIM_ARRAY::ARRAY_ROWS;
    uint64_t hbm_elems = DEFAULT_HBM_ELEMS;
    int      noc_lanes = LLM_SIM_NOC::LANES;
};

// Local HBM access time for `elements` elements of `elem_bits` bits each: a
// fixed overhead plus the transfer at `hbm_elems` fp32 elements (32-bit
// words) per cycle. The one formula DRAMSim (DMA DRAM read/write) and
// ArrayUnit (Array reading its weights straight from DRAM) both use.
constexpr uint64_t HBM_ACCESS_OVERHEAD = 5;

inline uint64_t hbm_access_cycles(uint64_t elements, int elem_bits, uint64_t hbm_elems) {
    return HBM_ACCESS_OVERHEAD +
           LLM_SIM_PRECISION::transfer_cycles(elements, elem_bits, hbm_elems);
}

// Cache access time: ceil(bits / port width), minimum 1 cycle. The one formula
// Cache (every port) and ArrayUnit (weights read from the cache) both use.
inline uint64_t cache_access_cycles(uint64_t bits, uint64_t port_bits) {
    const uint64_t cycles = (bits + port_bits - 1) / port_bits;
    return cycles > 0 ? cycles : 1;
}

// Width of the Array's cache ports (Core: port 0 = input read / output write,
// port 7 = weights read from the cache): one fp32 per array row per cycle, so
// it grows with the MAC array. The other ports use the fixed
// LLM_SIM_CACHE::CACHE_BUS_WIDTH_BITS (hardware.yaml cache.bus_width_bits).
inline uint64_t array_cache_port_bits(const HwKnobs& hw) {
    return 32ULL * static_cast<uint64_t>(hw.mac_array);
}

} // namespace LLM_SIM_HW

#endif // LLM_SIM_HW_KNOBS_H
