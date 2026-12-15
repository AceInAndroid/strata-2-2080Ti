#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {
struct Likeliest;
}

namespace strata::kernels {

struct LmHeadPruneSm75GraphEntry {
    int T = 0;
    const float* h_ptr = nullptr;
    void* picks_ptr = nullptr;
    void* graph_exec = nullptr;   // cudaGraphExec_t (strictly greedy picks==true graphs only!)
};

struct LmHeadPruneSm75State {
    bool ready = false;
    bool is_soa = false;             // true when q6k_orig was repacked in-place to Q6KSoATile32 (Arch 5A)
    int n_out = 0;
    int n_in = 0;
    int n_sb = 0;
    int n_tiles = 0;
    const void* q6k_orig = nullptr;  // read-only pointer to untouched original Q6_K output_.p
    void* planeA = nullptr;          // dedicated 219.77 MiB CTA-Tile-Major Split-3/3 coarse index
    void* d_xq = nullptr;            // Q81Block[8 * n_sb * 8]
    void* d_pact = nullptr;          // PackedActSB[n_sb]
    void* d_ws = nullptr;            // PruneWorkspace
    void* d_ub = nullptr;            // half[n_tiles * 8 * 16] (~3.80 MiB)
    void* d_surv = nullptr;          // int32_t[8 * 65536] (2.00 MiB)
    LmHeadPruneSm75GraphEntry graphs[16] = {};
    int n_graphs = 0;
};

// Returns true if STRATA_LMHEAD_PRUNE_SM75 is enabled (default 1 on sm_75; =0 strictly disables).
bool lmhead_prune_sm75_enabled();

// Builds read-only PlaneA coarse index from untouched Q6_K output.weight and allocates ~5.85 MiB workspace.
// Original output_.p is NEVER modified so temperature > 0 unconditionally falls back to standard lin(output_, ...).
bool lmhead_prune_sm75_init(LmHeadPruneSm75State* st, const void* output_q6k, int n_out, int n_in, void* stream);
void lmhead_prune_sm75_set_soa(LmHeadPruneSm75State* st, bool on);

void lmhead_prune_sm75_destroy(LmHeadPruneSm75State* st);

// 100% mathematically exact (0-ULP matched to dense_i8_tc_decode_sm75<Q6_K>), 100% CUDA Graph compatible
// 2-stage pruned greedy argmax. STRICTLY for greedy temperature == 0 (picks == true, 1 <= T <= 8).
void lmhead_prune_sm75_picks(LmHeadPruneSm75State* st, const float* h,
                             strata::poly::Likeliest* d_picks, int T, void* stream);

}   // namespace strata::kernels
