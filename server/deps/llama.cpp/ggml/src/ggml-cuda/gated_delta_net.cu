#include "gated_delta_net.cuh"
#include "gdn-decode-launch.h"
#include "ggml-cuda-gdn-chain.h"
#ifndef GGML_USE_HIP
#include <cuda_fp16.h>
#endif
#include <atomic>
#include <cstdlib>

static thread_local size_t g_gdn_scalar_launch_count = 0;
static thread_local size_t g_gdn_grouped_cols_launch_count = 0;
static thread_local size_t g_gdn_tiled_launch_count = 0;
static thread_local size_t g_gdn_rowsplit_launch_count = 0;

extern "C" size_t ggml_backend_cuda_get_gdn_scalar_launch_count(void) {
    return g_gdn_scalar_launch_count;
}

extern "C" size_t ggml_backend_cuda_get_gdn_grouped_cols_launch_count(void) {
    return g_gdn_grouped_cols_launch_count;
}

extern "C" size_t ggml_backend_cuda_get_gdn_tiled_launch_count(void) {
    return g_gdn_tiled_launch_count;
}

extern "C" size_t ggml_backend_cuda_get_gdn_rowsplit_launch_count(void) {
    return g_gdn_rowsplit_launch_count;
}

static bool gdn_grouped_cols_supported(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (device < 0 || device >= info.device_count) {
        return false;
    }
    const int cc = info.devices[device].cc;
    const int warp_size = info.devices[device].warp_size;
    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE) ||
            GGML_CUDA_CC_IS_AMD(cc)) &&
        (warp_size == 32 || warp_size == 64);
}

extern "C" bool ggml_backend_cuda_supports_gdn_grouped_cols(int device) {
    return gdn_grouped_cols_supported(device);
}

// Tests only (ggml_backend_cuda_set_gdn_route_override): -1 lets the device
// pick the scalar or grouped-cols kernel, 0 pins scalar, 1 pins grouped-cols.
static std::atomic<int> g_gdn_route_override{-1};

extern "C" int ggml_backend_cuda_set_gdn_route_override(int route) {
    return g_gdn_route_override.exchange(route < 0 ? -1 : (route > 0 ? 1 : 0));
}

// The scalar/grouped-cols choice for a device of compute capability cc, where
// the grouped-cols kernel applies: grouped-cols everywhere except Ampere,
// where the scalar kernel is faster.
static bool gdn_prefers_grouped_cols(int cc) {
    const int pinned = g_gdn_route_override.load(std::memory_order_relaxed);
    if (pinned >= 0) {
        return pinned == 1;
    }
    const bool ampere_nvidia = GGML_CUDA_CC_IS_NVIDIA(cc)
                            && cc >= GGML_CUDA_CC_AMPERE
                            && cc <  GGML_CUDA_CC_ADA_LOVELACE;
    return !ampere_nvidia;
}

// SINGLE_REPLAY (ggml-cuda-gdn-chain.h): the route
// launch_gated_delta_net takes for a non-KDA, non-tree op with a replay log
// (which rules out its RDNA3.5 prefill branch): take_grouped_cols there.
// Keep the two in step.
extern "C" bool ggml_backend_cuda_gdn_chain_uses_grouped_cols(int device, int64_t S_v) {
    if (S_v != 128 || !gdn_grouped_cols_supported(device)) {
        return false;
    }
    return gdn_prefers_grouped_cols(ggml_cuda_info().devices[device].cc);
}

// Tree-mode parent index sentinel: a node whose parent is the pre-block state
// (i.e. a "root" node in the DFS-flattened tree) uses this value in
// parent_ids[]. Any value < 0 triggers a reload from curr_state.
#define GGML_GDN_TREE_ROOT_PARENT (-1)

// Intermediate-state load/store helpers. Allow the persistent intermediate
// buffer (for dflash27b_ggml tree rollback) to live in fp16 instead of fp32,
// halving its memory footprint and letting us fit larger DDTree budgets in
// the hybrid (GatedDeltaNet) target's state cache.
static __device__ __forceinline__ float load_inter_state(const float * p, int idx) {
    return p[idx];
}
static __device__ __forceinline__ float load_inter_state(const __half * p, int idx) {
    return __half2float(p[idx]);
}
static __device__ __forceinline__ void store_inter_state(float * p, int idx, float v) {
    p[idx] = v;
}
static __device__ __forceinline__ void store_inter_state(__half * p, int idx, float v) {
    p[idx] = __float2half(v);
}

__device__ __forceinline__ float gdn_subgroup_sum_lane0(float value, int width) {
    const int lane = threadIdx.x % width;
    for (int offset = width / 2; offset > 0; offset >>= 1) {
        const int src_lane = lane < offset ? lane + offset : lane;
        const float other = __shfl_sync(0xffffffffU, value, src_lane, width);
        if (lane < offset) {
            value += other;
        }
    }
    return value;
}

__device__ __forceinline__ float gdn_subgroup_broadcast_lane0(float value, int width) {
    return __shfl_sync(0xffffffffU, value, 0, width);
}

// The grouped-cols kernel on RDNA4 and RDNA3.5, the targets it is checked bit
// for bit on, loads each token's operands one token ahead in calls of more than
// one token (LOAD_AHEAD, see the kernel) and keeps its cross-lane steps in the VALU instead of a ds_bpermute shuffle: a
// 16-lane subgroup is one DPP row, so row_shl:N hands lane i the value of lane
// i + N (the pairs and the order of gdn_subgroup_sum_lane0's adds, so the same
// sums), row_share:0 hands every lane its row's lane 0, and readlane takes a
// wave32 warp's lane 0 into a scalar register. Other targets shuffle and load
// each token's operands at that token.
#if defined(GGML_USE_HIP) && (defined(RDNA4) || defined(RDNA3_5))
#define GDN_GROUPED_RDNA 1

// One level of the tree: lane i adds lane i + N of its row. The DPP control
// word must be a compile-time constant, so N is a template argument.
template <int N>
__device__ __forceinline__ float gdn_row_shl_add(float value, int lane) {
    const float other = __int_as_float(__builtin_amdgcn_update_dpp(
        0, __float_as_int(value), 0x100 | N, 0xf, 0xf, false));
    return lane < N ? value + other : value;
}
#endif // defined(GGML_USE_HIP) && (defined(RDNA4) || defined(RDNA3_5))

template <int WIDTH>
__device__ __forceinline__ float gdn_grouped_sum_lane0(float value) {
#if defined(GDN_GROUPED_RDNA)
    static_assert(WIDTH == 16, "a DPP row is 16 lanes");
    const int lane = threadIdx.x % WIDTH;
    value = gdn_row_shl_add<8>(value, lane);
    value = gdn_row_shl_add<4>(value, lane);
    value = gdn_row_shl_add<2>(value, lane);
    value = gdn_row_shl_add<1>(value, lane);
    return value;
#else
    return gdn_subgroup_sum_lane0(value, WIDTH);
#endif // defined(GDN_GROUPED_RDNA)
}

template <int WIDTH>
__device__ __forceinline__ float gdn_grouped_broadcast_lane0(float value) {
#if defined(GDN_GROUPED_RDNA)
    static_assert(WIDTH == 16, "a DPP row is 16 lanes");
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x150, 0xf, 0xf, false));
#else
    return gdn_subgroup_broadcast_lane0(value, WIDTH);
#endif // defined(GDN_GROUPED_RDNA)
}

template <int WARP_THREADS>
__device__ __forceinline__ float gdn_grouped_warp_lane0(float value) {
#if defined(GDN_GROUPED_RDNA)
    if constexpr (WARP_THREADS == 32) {
        return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(value), 0));
    } else {
        return __shfl_sync(0xffffffffU, value, 0);
    }
#else
    return __shfl_sync(0xffffffffU, value, 0);
#endif // defined(GDN_GROUPED_RDNA)
}

template <int S_v>
static __device__ __forceinline__ float * gdn_select_state(
        const int * active_slot_ids, float * dst, float * state_out,
        int sequence, int h_idx, int64_t H, int64_t n_tokens,
        int64_t n_seqs, int64_t n_state_slots, int & physical_sequence,
        int64_t & physical_state_offset) {
    const int mapped_sequence = active_slot_ids
        ? active_slot_ids[sequence]
        : sequence;
    physical_sequence = mapped_sequence >= 0 &&
            mapped_sequence < n_state_slots
        ? mapped_sequence
        : -1;
    const int64_t compact_state_offset =
        ((int64_t)sequence * H + h_idx) * S_v * S_v;
    physical_state_offset = physical_sequence >= 0
        ? ((int64_t)physical_sequence * H + h_idx) * S_v * S_v
        : 0;
    // Mapped verify: the base state is read through the slot map and no
    // final state is written anywhere.
    if (!state_out) return nullptr;
    if (!active_slot_ids) return state_out + compact_state_offset;
    if (physical_sequence >= 0) {
        return state_out + physical_state_offset;
    }
    const int64_t attn_score_elems = S_v * H * n_tokens * n_seqs;
    return dst + attn_score_elems + compact_state_offset;
}

template <int S_v, bool KDA, bool TREE_MODE, bool WRITE_INTER, typename InterT = float>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     const int *   active_slot_ids,
                                     float *       dst,
                                     float *       state_out,
                                     const int *   parent_ids,    // TREE_MODE only; else ignored
                                     InterT *      persist_inter, // optional external buffer for per-token intermediates
                                     float *       replay_log,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                  int64_t       n_state_slots,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     const float * gate_bias,   // raw-gate mode: dt_bias[H], else nullptr
                                     const float * gate_A) {    // raw-gate mode: A[H]
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    // each warp owns one column, using warp-level primitives to reduce across rows
    const int      lane     = threadIdx.x;
    const int      col      = blockIdx.z * blockDim.y + threadIdx.y;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t attn_score_elems = S_v * H * n_tokens * n_seqs;
    const int64_t final_state_elems = S_v * S_v * H * n_seqs;
    float *       attn_data        = dst;
    int physical_sequence = 0;
    int64_t physical_state_offset = 0;
    float * state = gdn_select_state<S_v>(
        active_slot_ids, dst, state_out, sequence, h_idx, H, n_tokens,
        n_seqs, n_state_slots, physical_sequence, physical_state_offset);
    InterT * inter_states = nullptr;
    InterT * inter_base   = nullptr;
    if constexpr (WRITE_INTER || TREE_MODE) {
        // One S_v*S_v*H*n_seqs state per token for rollback/tree paths.
        // Pure AR instantiates WRITE_INTER=false, so this address arithmetic
        // and the store loop below compile out completely.
        inter_states = persist_inter
            ? persist_inter
            : (InterT *)(dst + attn_score_elems + final_state_elems);
        inter_base = inter_states + (sequence * n_tokens * H + h_idx) * S_v * S_v;
    }

    const float * curr_state_seq = physical_sequence >= 0
        ? curr_state + physical_state_offset + col * S_v
        : nullptr;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * warp_size + lane;
        s_shard[r]  = curr_state_seq ? curr_state_seq[i] : 0.0f;
    }

    // TREE_MODE: pointer base for parent lookups. Each sequence has its own
    // parent_ids[n_tokens] slice. At branch points (parent_t != t - 1), we
    // reload s_shard from the intermediate-state region instead of continuing
    // the recurrence sequentially. Ports sglang's
    // fused_sigmoid_gating_recurrent.py HAS_EAGLE_TREE_CUSTOM_ATTN_MASK logic
    // to CUDA.
    const int * parent_ids_seq = nullptr;
    if constexpr (TREE_MODE) {
        parent_ids_seq = parent_ids + sequence * n_tokens;
    }

    for (int t = 0; t < n_tokens; t++) {
        // Tree branch-point reload: if this token's parent in the DFS-flattened
        // tree isn't the previous token in processing order, pull its state
        // back from the intermediate-state region. Same-thread read-after-write
        // on global memory — no __syncthreads() needed because each lane writes
        // and reads its own (col, row) slots.
        if constexpr (TREE_MODE) {
            if (t > 0) {
                const int parent_t = parent_ids_seq[t];
                if (parent_t == GGML_GDN_TREE_ROOT_PARENT) {
                    // Root-level sibling: reset to the pre-block state.
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        const int i = r * warp_size + lane;
                        s_shard[r] = curr_state_seq ? curr_state_seq[i] : 0.0f;
                    }
                } else if (parent_t != t - 1) {
                    // Branch: this token's parent is somewhere earlier in the
                    // DFS traversal. Pull that state from the intermediate
                    // region. inter_states base is per-sequence, per-head;
                    // parent_t picks the slot, col/i picks the element. The
                    // load helper converts from InterT (f32 or f16) → float.
                    const InterT * parent_base = inter_states
                        + ((sequence * n_tokens + parent_t) * H + h_idx) * S_v * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        const int i = r * warp_size + lane;
                        s_shard[r] = load_inter_state(parent_base, col * S_v + i);
                    }
                }
                // parent_t == t - 1: sequential, keep s_shard in registers.
            }
        }

        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        constexpr int replay_log_gate_values = KDA ? S_v : 1;
        constexpr int replay_log_width = replay_log_gate_values + 2*S_v;
        float * replay_log_t = replay_log
            ? replay_log +
                ((sequence * n_tokens + t) * H + h_idx) * replay_log_width
            : nullptr;

        // raw-gate mode: beta = sigmoid(beta_raw); g = softplus(alpha_raw + bias) * A
        const bool  raw_gates = gate_bias != nullptr;
        const float beta_val  = raw_gates ? 1.0f / (1.0f + expf(-(*beta_t))) : *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if (replay_log_t && blockIdx.z == 0 && threadIdx.y == 0) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const int i = r * warp_size + lane;
                replay_log_t[replay_log_gate_values + i] = k_reg[r];
                if constexpr (KDA) {
                    replay_log_t[i] = expf(g_t[i]);
                }
            }
        }

        if constexpr (!KDA) {
            float g_log = *g_t;
            if (raw_gates) {
                const float a = g_log + gate_bias[h_idx];
                g_log = ((a > 20.0f) ? a : logf(1.0f + expf(a))) * gate_A[h_idx];
            }
            const float g_val = expf(g_log);
            if (replay_log_t && lane == 0 && col == 0) {
                replay_log_t[0] = g_val;
            }

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;
            if (replay_log_t && lane == 0) {
                replay_log_t[replay_log_gate_values + S_v + col] = delta_col;
            }

            // fused: S[i][col] = fmaf(k[i], delta[col], g * S[i][col]), the replay-log commit form
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = fmaf(k_reg[r], delta_col, g_val * s_shard[r]);
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;
            if (replay_log_t && lane == 0) {
                replay_log_t[replay_log_gate_values + S_v + col] = delta_col;
            }

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                s_shard[r]  = fmaf(k_reg[r], delta_col, expf(g_t[i]) * s_shard[r]);
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        // Write the intermediate state for token t (same transposed layout as the
        // final-state write below). Used by dflash27b_ggml spec-decode rollback.
        // Plain chain prefill does not consume it, so qwen35 can opt out to
        // avoid large transient global writes.
        if constexpr (WRITE_INTER) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                store_inter_state(inter_base, col * S_v + i, s_shard[r]);
            }
            inter_base += S_v * S_v * H;
        }

        attn_data += S_v * H;
    }

    // Write state back to global memory (transposed layout); mapped verify
    // keeps the base state read-only and selects no destination.
    if (state != nullptr) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * warp_size + lane;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

// One token's operands for a grouped-cols subgroup: its lanes' q and k rows, the v
// entries of its columns (read by lane 0, which forms delta) and the raw gates
// (read by thread 0, which forms g and beta for the warp).
template <int COLS, int ROWS>
struct gdn_grouped_token {
    float q[ROWS];
    float k[ROWS];
    float v[COLS];
    float g;
    float beta;
};

template <int COLS, int ROWS, int WIDTH>
static __device__ __forceinline__ void gdn_grouped_load_token(
        const float * q_seq, const float * k_seq, const float * v_seq,
        const float * g_seq, const float * beta_seq, int t,
        int64_t sq2, int64_t sv2, int64_t sb2, int col_base, int lane,
        gdn_grouped_token<COLS, ROWS> & out) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        out.q[r] = q_seq[t * sq2 + r * WIDTH + lane];
        out.k[r] = k_seq[t * sq2 + r * WIDTH + lane];
    }
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            out.v[c] = v_seq[t * sv2 + col_base + c];
        }
    }
    if (threadIdx.x == 0) {
        out.g    = g_seq[t * sb2];
        out.beta = beta_seq[t * sb2];
    }
}

template <int S_v, int COLS, int WIDTH, int WARP_THREADS, bool TREE_MODE, bool WRITE_INTER, typename InterT = float,
          bool LOAD_AHEAD = false>
__global__ void __launch_bounds__(WARP_THREADS * 8, 2)
gated_delta_net_cuda_grouped_cols(const float * q,
                                  const float * k,
                                  const float * v,
                                  const float * g,
                                  const float * beta,
                                  const float * curr_state,
                                  const int *   active_slot_ids,
                                  float *       dst,
                                  float *       state_out,
                                  const int *   parent_ids,    // TREE_MODE only; else ignored
                                  InterT *      persist_inter,
                                  float *       replay_log,
                                  int64_t       H,
                                  int64_t       n_tokens,
                                  int64_t       n_seqs,
                                  int64_t       n_state_slots,
                                  int64_t       sq1,
                                  int64_t       sq2,
                                  int64_t       sq3,
                                  int64_t       sv1,
                                  int64_t       sv2,
                                  int64_t       sv3,
                                  int64_t       sb1,
                                  int64_t       sb2,
                                  int64_t       sb3,
                                  const uint3   neqk1_magic,
                                  const uint3   rq3_magic,
                                  float         scale,
                                  const float * gate_bias,   // raw-gate mode: dt_bias[H], else nullptr
                                  const float * gate_A) {    // raw-gate mode: A[H]
    static_assert(S_v == 128, "grouped GDN kernel is specialized for S_v=128");
    static_assert(WIDTH == 16, "grouped GDN kernel expects 16-lane subgroups");
    static_assert(COLS == 4, "grouped GDN kernel expects 4 columns per subgroup");
    static_assert(WARP_THREADS == 32 || WARP_THREADS == 64, "grouped GDN kernel expects 32- or 64-lane warps");

    constexpr int subgroups_per_warp = WARP_THREADS / WIDTH;
    constexpr int rows_per_lane      = (S_v + WIDTH - 1) / WIDTH;

    const int h_idx    = blockIdx.x;
    const int sequence = blockIdx.y;
    const int subgroup = threadIdx.x / WIDTH;
    const int lane     = threadIdx.x % WIDTH;

    const int group_base = (blockIdx.z * blockDim.y + threadIdx.y) * subgroups_per_warp + subgroup;
    const int col_base   = group_base * COLS;

    if (col_base >= S_v) {
        return;
    }

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t attn_score_elems = S_v * H * n_tokens * n_seqs;
    const int64_t final_state_elems = S_v * S_v * H * n_seqs;
    float *       attn_data        = dst;
    int physical_sequence = 0;
    int64_t physical_state_offset = 0;
    float * state = gdn_select_state<S_v>(
        active_slot_ids, dst, state_out, sequence, h_idx, H, n_tokens,
        n_seqs, n_state_slots, physical_sequence, physical_state_offset);
    InterT * inter_states = nullptr;
    InterT * inter_base   = nullptr;
    if constexpr (WRITE_INTER || TREE_MODE) {
        inter_states = persist_inter
            ? persist_inter
            : (InterT *)(dst + attn_score_elems + final_state_elems);
        inter_base = inter_states + (sequence * n_tokens * H + h_idx) * S_v * S_v;
    }
    const int * parent_ids_seq = nullptr;
    if constexpr (TREE_MODE) {
        parent_ids_seq = parent_ids + sequence * n_tokens;
    }

    const float * curr_state_seq = physical_sequence >= 0
        ? curr_state + physical_state_offset
        : nullptr;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;
    float state_shard[COLS][rows_per_lane];

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const int col = col_base + c;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const int row = r * WIDTH + lane;
            state_shard[c][r] = curr_state_seq
                ? curr_state_seq[col * S_v + row]
                : 0.0f;
        }
    }

    const float * q_seq = q + iq3 * sq3 + iq1 * sq1;
    const float * k_seq = k + iq3 * sq3 + iq1 * sq1;
    const float * v_seq = v + sequence * sv3 + h_idx * sv1;
    const int64_t gb_seq = sequence * sb3 + h_idx * sb1;
    using token_operands = gdn_grouped_token<COLS, rows_per_lane>;
#if defined(GDN_GROUPED_RDNA)
    // LOAD_AHEAD: token t + 1's operands load while token t computes, so a step
    // waits on the recurrence and not on memory. The kernel never writes q, k, v, g
    // or beta, so only the time of each load moves: the values and every operation
    // on them are the same, and so are the outputs.
    constexpr bool load_ahead = LOAD_AHEAD;
#else
    constexpr bool load_ahead = false;
#endif // defined(GDN_GROUPED_RDNA)
    [[maybe_unused]] token_operands next = {};
    if constexpr (load_ahead) {
        if (n_tokens > 0) {
            gdn_grouped_load_token<COLS, rows_per_lane, WIDTH>(q_seq, k_seq, v_seq, g + gb_seq, beta + gb_seq,
                0, sq2, sv2, sb2, col_base, lane, next);
        }
    }

    for (int t = 0; t < n_tokens; ++t) {
        token_operands cur;
        if constexpr (load_ahead) {
            cur = next;
            if (t + 1 < n_tokens) {
                gdn_grouped_load_token<COLS, rows_per_lane, WIDTH>(q_seq, k_seq, v_seq, g + gb_seq, beta + gb_seq,
                    t + 1, sq2, sv2, sb2, col_base, lane, next);
            }
        } else {
            gdn_grouped_load_token<COLS, rows_per_lane, WIDTH>(q_seq, k_seq, v_seq, g + gb_seq, beta + gb_seq,
                t, sq2, sv2, sb2, col_base, lane, cur);
        }

        if constexpr (TREE_MODE) {
            // DFS branch transition: this token continues from a state other
            // than the previous token's. Reload the register shard from the
            // parent's stored intermediate state (same-thread read-after-write
            // on global memory, no barrier needed) or reset to the pre-block
            // state for root-level siblings.
            if (t > 0) {
                const int parent_t = parent_ids_seq[t];
                if (parent_t == GGML_GDN_TREE_ROOT_PARENT) {
#pragma unroll
                    for (int c = 0; c < COLS; ++c) {
                        const int col = col_base + c;
#pragma unroll
                        for (int r = 0; r < rows_per_lane; ++r) {
                            const int row = r * WIDTH + lane;
                            state_shard[c][r] = curr_state_seq
                                ? curr_state_seq[col * S_v + row]
                                : 0.0f;
                        }
                    }
                } else if (parent_t != t - 1) {
                    const InterT * parent_base = inter_states
                        + ((sequence * n_tokens + parent_t) * H + h_idx) * S_v * S_v;
#pragma unroll
                    for (int c = 0; c < COLS; ++c) {
                        const int col = col_base + c;
#pragma unroll
                        for (int r = 0; r < rows_per_lane; ++r) {
                            const int row = r * WIDTH + lane;
                            state_shard[c][r] = load_inter_state(parent_base, col * S_v + row);
                        }
                    }
                }
            }
        }
        float g_val = 0.0f;
        float beta_val = 0.0f;
        if (threadIdx.x == 0) {
            if (gate_bias != nullptr) {
                // raw-gate mode: g = exp(softplus(alpha_raw + bias) * A), beta = sigmoid(beta_raw)
                const float a  = cur.g + gate_bias[h_idx];
                const float sp = (a > 20.0f) ? a : logf(1.0f + expf(a));
                g_val    = expf(sp * gate_A[h_idx]);
                beta_val = 1.0f / (1.0f + expf(-cur.beta));
            } else {
                g_val = expf(cur.g);
                beta_val = cur.beta;
            }
        }
        g_val = gdn_grouped_warp_lane0<WARP_THREADS>(g_val);
        beta_val = gdn_grouped_warp_lane0<WARP_THREADS>(beta_val);

        constexpr int replay_log_width = 2*S_v + 1;
        float * replay_log_t = replay_log
            ? replay_log +
                ((sequence * n_tokens + t) * H + h_idx) * replay_log_width
            : nullptr;

        float kv_partial[COLS];

#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            kv_partial[c] = 0.0f;
        }

#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const int row = r * WIDTH + lane;
            const float k_val = cur.k[r];
            if (replay_log_t && blockIdx.z == 0 && threadIdx.y == 0 &&
                subgroup == 0) {
                replay_log_t[1 + row] = k_val;
            }

#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                kv_partial[c] += state_shard[c][r] * k_val;
            }
        }
        if (replay_log_t && blockIdx.z == 0 && threadIdx.y == 0 &&
            subgroup == 0 && lane == 0) {
            replay_log_t[0] = g_val;
        }

        float delta[COLS];
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const float kv_col = gdn_grouped_sum_lane0<WIDTH>(kv_partial[c]);
            float delta_val = 0.0f;
            if (lane == 0) {
                delta_val = (cur.v[c] - g_val * kv_col) * beta_val;
                if (replay_log_t) {
                    replay_log_t[1 + S_v + col_base + c] = delta_val;
                }
            }
            delta[c] = gdn_grouped_broadcast_lane0<WIDTH>(delta_val);
        }

        float attn_partial[COLS];
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            attn_partial[c] = 0.0f;
        }

#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                const float new_state = fmaf(cur.k[r], delta[c], g_val * state_shard[c][r]);
                state_shard[c][r] = new_state;
                attn_partial[c] += new_state * cur.q[r];
            }
        }

#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            attn_partial[c] = gdn_grouped_sum_lane0<WIDTH>(attn_partial[c]);
        }

        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                attn_data[col_base + c] = attn_partial[c] * scale;
            }
        }

        if constexpr (WRITE_INTER || TREE_MODE) {
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                const int col = col_base + c;
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    const int row = r * WIDTH + lane;
                    store_inter_state(inter_base, col * S_v + row, state_shard[c][r]);
                }
            }
            inter_base += S_v * S_v * H;
        }

        attn_data += S_v * H;
    }

    if (state != nullptr) {
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const int col = col_base + c;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const int row = r * WIDTH + lane;
                state[col * S_v + row] = state_shard[c][r];
            }
        }
    }
}

// Tiled gated delta-net for large prefill batches (S_v = 128, GDA).
// Ported from pwilkin/llama.cpp strix-halo 964c6f2f0 (measured 2.37x prefill on
// gfx1151 at a 24576-token ubatch). Tiles the recurrence over tokens so the
// state stays in registers across a tile instead of round-tripping to memory
// per token. Chain path only: the tree, mapped-verify, intermediate-capture and
// raw-gate paths keep the scalar/grouped kernels.
#if defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4))
template <int mask>
static __device__ __forceinline__ float gdn_dpp_row_xmask(const float x) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x160 | mask, 0xf, 0xf, true));
}
static __device__ __forceinline__ float gdn_permlanex16_swap(const float x) {
    return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(x), __float_as_int(x), 0x76543210, 0xFEDCBA98, true, false));
}
static __device__ __forceinline__ float gdn_warp_reduce_sum32(float x) {
    x += gdn_permlanex16_swap(x);
    x += gdn_dpp_row_xmask<8>(x);
    x += gdn_dpp_row_xmask<4>(x);
    x += gdn_dpp_row_xmask<2>(x);
    x += gdn_dpp_row_xmask<1>(x);
    return x;
}
#define GDN_DPP_REDUCE 1
#endif

template <int width>
static __device__ __forceinline__ float gdn_warp_reduce_sum(const float x) {
#if defined(GDN_DPP_REDUCE)
    if constexpr (width == 32) {
        return gdn_warp_reduce_sum32(x);
    }
#endif
    return warp_reduce_sum<width>(x);
}

template <int S_v, int NUM_WARPS, int COLS, int TOKEN_TILE>
__global__ void __launch_bounds__(32 * NUM_WARPS, 1)
gated_delta_net_tiled_cuda(const float * q,
                           const float * k,
                           const float * v,
                           const float * g,
                           const float * beta,
                           const float * curr_state,
                           float *       dst,
                           float *       state,
                           int64_t       H,
                           int64_t       n_tokens,
                           int64_t       sq1,
                           int64_t       sq2,
                           int64_t       sq3,
                           int64_t       sv1,
                           int64_t       sv2,
                           int64_t       sv3,
                           int64_t       sb1,
                           int64_t       sb2,
                           int64_t       sb3,
                           const uint3   neqk1_magic,
                           const uint3   rq3_magic,
                           float         scale) {
    constexpr int warp_size     = 32;
    constexpr int rows_per_lane = S_v / warp_size;
    constexpr int block_cols    = NUM_WARPS * COLS;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of the warp size");
    static_assert(S_v % block_cols == 0, "block columns must divide S_v");

    __shared__ float q_shared[TOKEN_TILE][S_v];
    __shared__ float k_shared[TOKEN_TILE][S_v];
    __shared__ float v_shared[TOKEN_TILE][block_cols];
    __shared__ float g_shared[TOKEN_TILE];
    __shared__ float beta_shared[TOKEN_TILE];

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      col0     = blockIdx.z * block_cols;          // first column of the block
    const int      colw     = threadIdx.y * COLS;               // first column of this warp inside the block
    const int      thread   = threadIdx.y * warp_size + lane;
    constexpr int  nthreads = NUM_WARPS * warp_size;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_in_offset  = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + (col0 + colw) * S_v;
    float * attn_data = dst + (sequence * n_tokens * H + h_idx) * S_v + col0 + colw;

    float s_shard[COLS][rows_per_lane];

#pragma unroll
    for (int c = 0; c < COLS; c++) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[c][r] = curr_state[c * S_v + r * warp_size + lane];
        }
    }

    for (int t0 = 0; t0 < n_tokens; t0 += TOKEN_TILE) {
        const int tile_size = min((int) TOKEN_TILE, (int) (n_tokens - t0));

        for (int idx = thread; idx < tile_size * S_v; idx += nthreads) {
            const int tt = idx / S_v;
            const int i  = idx % S_v;
            const int t  = t0 + tt;
            q_shared[tt][i] = q[iq3 * sq3 + t * sq2 + iq1 * sq1 + i];
            k_shared[tt][i] = k[iq3 * sq3 + t * sq2 + iq1 * sq1 + i];
        }
        for (int idx = thread; idx < tile_size * block_cols; idx += nthreads) {
            const int tt = idx / block_cols;
            const int c  = idx % block_cols;
            const int t  = t0 + tt;
            v_shared[tt][c] = v[sequence * sv3 + t * sv2 + h_idx * sv1 + col0 + c];
        }
        if (thread < tile_size) {
            const int64_t gb_offset = sequence * sb3 + (t0 + thread) * sb2 + h_idx * sb1;
            // All columns use the same decay: evaluate exp once per token/block,
            // preserving the recurrence and its reduction/FMA order.
            g_shared[thread]    = expf(g[gb_offset]);
            beta_shared[thread] = beta[gb_offset];
        }
        __syncthreads();

        for (int tt = 0; tt < tile_size; ++tt) {
            const int t = t0 + tt;

            float k_reg[rows_per_lane];
            float q_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                k_reg[r] = k_shared[tt][i];
                q_reg[r] = q_shared[tt][i];
            }

            const float g_val    = g_shared[tt];
            const float beta_val = beta_shared[tt];

            float attn_col[COLS];
#pragma unroll
            for (int c = 0; c < COLS; c++) {
                // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
                float kv_shard = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    kv_shard = fmaf(s_shard[c][r], k_reg[r], kv_shard);
                }
                const float kv_col = gdn_warp_reduce_sum<warp_size>(kv_shard);

                // delta[col] = (v[col] - g * kv[col]) * beta
                const float delta_col = fmaf(-g_val, kv_col, v_shared[tt][colw + c]) * beta_val;

                // fused: S[i][col] = fmaf(k[i], delta[col], g * S[i][col]), the replay-log commit form
                // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
                float attn_partial = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[c][r] = fmaf(g_val, s_shard[c][r], k_reg[r] * delta_col);
                    attn_partial  = fmaf(s_shard[c][r], q_reg[r], attn_partial);
                }
                attn_col[c] = gdn_warp_reduce_sum<warp_size>(attn_partial);
            }

            if (lane < COLS) {
                float a = attn_col[0];
#pragma unroll
                for (int c = 1; c < COLS; c++) {
                    a = lane == c ? attn_col[c] : a;
                }
                attn_data[(int64_t) t * S_v * H + lane] = a * scale;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < COLS; c++) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            state[(col0 + colw + c) * S_v + r * warp_size + lane] = s_shard[c][r];
        }
    }
}


// Row-split recurrence for S_v = 128 prefill. Layout adapted from gufo's
// GdnRowSplitKernelT (MIT, github.com/gufo-org/gufo b93bd5c); its license:
//
// MIT License
//
// Copyright (c) 2026 gufo contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Four lanes own one 128-key state
// row as contiguous 32-float segments (8 float4), so a row dot product needs
// only two cross-lane steps; each lane carries ROWS rows and the q/k slices
// read from LDS are reused across them. Windows of WIN tokens are staged
// through double-buffered LDS with two windows of global loads in flight.
// Chain path only, one sequence, no intermediates (same gate as the tiled
// kernel it replaces; LUCE_GDN_LEGACY=1 restores the tiled kernel).
#if defined(GGML_USE_HIP)
// HIP's float4 is a union wrapper that keeps the prefetch ring in scratch;
// the native vector type stays in VGPRs.
typedef float gdn_f4 __attribute__((ext_vector_type(4)));
static __device__ __forceinline__ float gdn_rcp(float x) { return __builtin_amdgcn_rcpf(x); }
#else
typedef float4 gdn_f4;
static __device__ __forceinline__ float gdn_rcp(float x) { return __frcp_rn(x); }
#endif

// Sum over the 4 lanes of a row group (lanes 4i..4i+3).
static __device__ __forceinline__ float gdn_row4_reduce_sum(float x) {
#if defined(GDN_DPP_REDUCE)
    x += gdn_dpp_row_xmask<1>(x);
    x += gdn_dpp_row_xmask<2>(x);
#else
    x += __shfl_xor_sync(0xffffffff, x, 1);
    x += __shfl_xor_sync(0xffffffff, x, 2);
#endif
    return x;
}

template <int ROWS, int WAVES, int WIN, bool SPARSE_READOUT = false>
__global__ void __launch_bounds__(WAVES * 32)
gated_delta_net_rowsplit_cuda(const float * q, const float * k, const float * v, const float * g, const float * beta,
                              const float * curr_state, float * dst, float * state,
                              int H, int n_tokens, int neqk1,
                              int64_t sq1, int64_t sq2, int64_t sv1, int64_t sv2, int64_t sb1, int64_t sb2,
                              float scale,
                              const int * active_slot_ids = nullptr, int64_t n_state_slots = 0,
                              const float * gate_bias = nullptr, const float * gate_A = nullptr,
                              int readout_stride = 1, uint3 readout_stride_fd = {1, 0, 1}) {
    constexpr int D   = 128;
    constexpr int VEC = 8;             // gdn_f4 per lane segment (32 keys)
    constexpr int NT  = WAVES * 32;
    constexpr int RPW = 8 * ROWS;      // rows per wave (8 row groups of 4 lanes)
    constexpr int RPB = RPW * WAVES;   // rows per block
    constexpr int AHEAD = 2;           // windows of global loads in flight
    constexpr int QK_CHUNKS = WIN * 32 * 2;
    constexpr int QK_PT = QK_CHUNKS / NT;
    constexpr int V_PT  = (WIN * RPB) / NT;
    static_assert(D % RPB == 0, "rows per block must divide D");
    static_assert(QK_CHUNKS % NT == 0 && (WIN * RPB) % NT == 0, "window chunks must split evenly");
    static_assert(2 * WIN <= NT, "g/beta per window");

    const int h    = blockIdx.y;
    const int tid  = threadIdx.x;
    const float gb_h = gate_bias ? gate_bias[h] : 0.0f;
    const float ga_h = gate_A    ? gate_A[h]    : 0.0f;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int seg  = lane & 3;
    const int rg   = lane >> 2;
    const int kh   = h % neqk1;
    const int row0 = blockIdx.x * RPB;
    const auto row_local = [&](int rr) { return wave * RPW + rr * 8 + rg; };

    __shared__ gdn_f4 s_qk[2][2][WIN][32];
    __shared__ float  s_v[2][WIN][RPB];
    __shared__ float  s_m[2][WIN][2];

    const int mapped_slot = active_slot_ids ? active_slot_ids[0] : 0;
    const bool mapped_valid = !active_slot_ids || (mapped_slot >= 0 && mapped_slot < n_state_slots);
    const int64_t slot_off = (active_slot_ids && mapped_valid) ? ((int64_t) mapped_slot * H * D * D) : 0;
    const float * curr_state_slot = curr_state + slot_off;
    float * state_slot = mapped_valid ? (state + slot_off) : (dst + (int64_t) D * H * n_tokens);

    gdn_f4 s[ROWS][VEC];
#pragma unroll
    for (int rr = 0; rr < ROWS; ++rr) {
        if (mapped_valid) {
            const gdn_f4 * st = (const gdn_f4 *) (curr_state_slot + ((int64_t) h * D + row0 + row_local(rr)) * D) + seg * VEC;
#pragma unroll
            for (int i = 0; i < VEC; ++i) s[rr][i] = st[i];
        } else {
#pragma unroll
            for (int i = 0; i < VEC; ++i) s[rr][i] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    // Window chunk ownership. q/k: chunk c -> (which, token, gdn_f4 index);
    // a token's 32 gdn_f4 are stored [i][seg] so a row's 4 lanes read adjacent 16B.
    const float * qk_src[QK_PT]; int qk_tok[QK_PT], qk_which[QK_PT], qk_slot[QK_PT];
#pragma unroll
    for (int j = 0; j < QK_PT; ++j) {
        const int c = tid + j * NT;
        qk_which[j] = c / (WIN * 32);
        const int rem = c % (WIN * 32);
        qk_tok[j] = rem / 32;
        const int vec = rem % 32;
        qk_src[j]  = (qk_which[j] ? k : q) + (int64_t) kh * sq1 + vec * 4;
        qk_slot[j] = (vec % VEC) * 4 + vec / VEC;
    }
    const float * v_src[V_PT]; int v_tok[V_PT], v_row[V_PT];
#pragma unroll
    for (int j = 0; j < V_PT; ++j) {
        const int e = tid + j * NT;
        v_tok[j] = e / RPB;
        v_row[j] = e % RPB;
        v_src[j] = v + (int64_t) h * sv1 + row0 + v_row[j];
    }
    const int m_tok = tid >> 1, m_idx = tid & 1;
    const float * m_src = (m_idx ? beta : g) + (int64_t) h * sb1;

    struct Window { gdn_f4 qk[QK_PT]; float vv[V_PT]; float m; };
    Window r0, r1;
    const auto load_window = [&](int w, Window & r) {
        const int last = n_tokens - 1;
#pragma unroll
        for (int j = 0; j < QK_PT; ++j) {
            const int t_raw = w * WIN + qk_tok[j];
            if constexpr (SPARSE_READOUT) {
                if (qk_which[j] == 0 && fastmodulo(t_raw + 1, readout_stride_fd) != 0) {
                    continue;
                }
            }
            const int t = min(t_raw, last);
            r.qk[j] = *(const gdn_f4 *) (qk_src[j] + (int64_t) t * sq2);
        }
#pragma unroll
        for (int j = 0; j < V_PT; ++j) {
            const int t = min(w * WIN + v_tok[j], last);
            r.vv[j] = v_src[j][(int64_t) t * sv2];
        }
        if (tid < 2 * WIN) {
            const int t = min(w * WIN + m_tok, last);
            r.m = m_src[(int64_t) t * sb2];
        }
    };
    const auto commit_window = [&](const Window & r, int lds, int w) {
#pragma unroll
        for (int j = 0; j < QK_PT; ++j) {
            if constexpr (SPARSE_READOUT) {
                const int t_raw = w * WIN + qk_tok[j];
                if (qk_which[j] == 0 && fastmodulo(t_raw + 1, readout_stride_fd) != 0) {
                    continue;
                }
            }
            s_qk[lds][qk_which[j]][qk_tok[j]][qk_slot[j]] = r.qk[j];
        }
#pragma unroll
        for (int j = 0; j < V_PT; ++j) s_v[lds][v_tok[j]][v_row[j]] = r.vv[j];
        if (tid < 2 * WIN) {
            float mv = r.m;
            if (gate_bias != nullptr) {
                if (m_idx) {
                    mv = 1.0f / (1.0f + expf(-mv));
                } else {
                    const float a = mv + gb_h;
                    mv = ((a > 20.0f) ? a : logf(1.0f + expf(a))) * ga_h;
                }
            }
            s_m[lds][m_tok][m_idx] = m_idx ? mv : expf(mv);
        }
    };

    const int n_windows = (n_tokens + WIN - 1) / WIN;
    load_window(0, r0);
    if (n_windows > 1) load_window(1, r1);
    commit_window(r0, 0, 0);
    __syncthreads();

    const auto window = [&](int w, Window & cur, const Window & next) {
        if (w >= n_windows) return;
        const int lds = w & 1;
        if (w + AHEAD < n_windows) load_window(w + AHEAD, cur);
        const int t_end = min(WIN, n_tokens - w * WIN);
        // Token t's k slice and scalars are already in registers when its
        // state chain starts; token t+1's are fetched under t's attn dot.
        gdn_f4 kc[VEC];
#pragma unroll
        for (int i = 0; i < VEC; ++i) kc[i] = s_qk[lds][1][0][i * 4 + seg];
        float gv = s_m[lds][0][0], bt = s_m[lds][0][1], vr[ROWS];
#pragma unroll
        for (int rr = 0; rr < ROWS; ++rr) vr[rr] = s_v[lds][0][row_local(rr)];
        // Scaled state: S = c * St. Then
        //   kv    = c * (St.k)
        //   c    <- g*c ; delta = (v - g*kv)*beta
        //   St   += k * (delta / c)          (one in-place FMA per element)
        //   attn  = c * (St.q)
        // St is folded back (St *= c, c = 1) at the end of each window, or
        // earlier when c gets small, so the decay costs 64 multiplies per
        // window instead of per token.
        float c = 1.0f;
        const auto fold = [&]() {
#pragma unroll
            for (int rr = 0; rr < ROWS; ++rr)
#pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    s[rr][i].x *= c; s[rr][i].y *= c; s[rr][i].z *= c; s[rr][i].w *= c;
                }
            c = 1.0f;
        };
        const auto token = [&](int tl, bool do_readout) {
            float u[ROWS][4];
#pragma unroll
            for (int rr = 0; rr < ROWS; ++rr) {
                u[rr][0] = s[rr][0].x * kc[0].x; u[rr][1] = s[rr][0].y * kc[0].y;
                u[rr][2] = s[rr][0].z * kc[0].z; u[rr][3] = s[rr][0].w * kc[0].w;
#pragma unroll
                for (int i = 1; i < VEC; ++i) {
                    u[rr][0] = fmaf(s[rr][i].x, kc[i].x, u[rr][0]);
                    u[rr][1] = fmaf(s[rr][i].y, kc[i].y, u[rr][1]);
                    u[rr][2] = fmaf(s[rr][i].z, kc[i].z, u[rr][2]);
                    u[rr][3] = fmaf(s[rr][i].w, kc[i].w, u[rr][3]);
                }
            }
            const int t = w * WIN + tl;
            gdn_f4 qc[VEC];
            if (do_readout) {
#pragma unroll
                for (int i = 0; i < VEC; ++i) qc[i] = s_qk[lds][0][tl][i * 4 + seg];
            }
            float U[ROWS];
#pragma unroll
            for (int rr = 0; rr < ROWS; ++rr) U[rr] = (u[rr][0] + u[rr][1]) + (u[rr][2] + u[rr][3]);
#pragma unroll
            for (int rr = 0; rr < ROWS; ++rr) U[rr] = gdn_row4_reduce_sum(U[rr]);
            // Scale of the decayed state. Real gates underflow expf(g) to 0;
            // c is floored at 1e-24 so 1/c stays finite. The floor misstates
            // the decayed state by at most 1e-24*|St| <= 1e-12 (St is folded
            // whenever c < 1e-12), far below float32 noise, and the true gc
            // is still used for the delta term.
            const float gc = gv * c;
            c = fmaxf(gc, 1e-24f);
            const float inv_c = gdn_rcp(c);
#pragma unroll
            for (int rr = 0; rr < ROWS; ++rr) {
                const float dsc = (fmaf(-gc, U[rr], vr[rr]) * bt) * inv_c;
#pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    s[rr][i].x = fmaf(kc[i].x, dsc, s[rr][i].x);
                    s[rr][i].y = fmaf(kc[i].y, dsc, s[rr][i].y);
                    s[rr][i].z = fmaf(kc[i].z, dsc, s[rr][i].z);
                    s[rr][i].w = fmaf(kc[i].w, dsc, s[rr][i].w);
                }
            }
            // Next token's k slice and scalars (clamped: the last read is unused).
            const int tn = min(tl + 1, WIN - 1);
#pragma unroll
            for (int i = 0; i < VEC; ++i) kc[i] = s_qk[lds][1][tn][i * 4 + seg];
            const float gvn = s_m[lds][tn][0], btn = s_m[lds][tn][1];
            float vrn[ROWS];
#pragma unroll
            for (int rr = 0; rr < ROWS; ++rr) vrn[rr] = s_v[lds][tn][row_local(rr)];
            if (do_readout) {
                float * out = dst + ((int64_t) t * H + h) * D + row0;
                const float cs = c * scale;
#pragma unroll
                for (int rr = 0; rr < ROWS; ++rr) {
                    float pa0 = s[rr][0].x * qc[0].x, pa1 = s[rr][0].y * qc[0].y;
                    float pa2 = s[rr][0].z * qc[0].z, pa3 = s[rr][0].w * qc[0].w;
#pragma unroll
                    for (int i = 1; i < VEC; ++i) {
                        pa0 = fmaf(s[rr][i].x, qc[i].x, pa0);
                        pa1 = fmaf(s[rr][i].y, qc[i].y, pa1);
                        pa2 = fmaf(s[rr][i].z, qc[i].z, pa2);
                        pa3 = fmaf(s[rr][i].w, qc[i].w, pa3);
                    }
                    float attn = (pa0 + pa1) + (pa2 + pa3);
                    attn = gdn_row4_reduce_sum(attn);
                    if (seg == 0) {
                        out[row_local(rr)] = attn * cs;
                    }
                }
            }
            gv = gvn; bt = btn;
#pragma unroll
            for (int rr = 0; rr < ROWS; ++rr) vr[rr] = vrn[rr];
        };
        int r_cnt = SPARSE_READOUT ? fastmodulo(w * WIN, readout_stride_fd) : 0;
        for (int tl = 0; tl < t_end; ++tl) {
            bool do_readout = true;
            if constexpr (SPARSE_READOUT) {
                if (++r_cnt == readout_stride) {
                    r_cnt = 0;
                } else {
                    do_readout = false;
                }
            }
            token(tl, do_readout);
            if (c < 1e-12f) fold();  // block-uniform: g is per head
        }
        fold();
        // The other LDS slot was last read before the previous barrier.
        if (w + 1 < n_windows) commit_window(next, lds ^ 1, w + 1);
        __syncthreads();
    };
    for (int w = 0; w < n_windows; w += 2) {
        window(w, r0, r1);
        window(w + 1, r1, r0);
    }
#pragma unroll
    for (int rr = 0; rr < ROWS; ++rr) {
        gdn_f4 * st = (gdn_f4 *) (state_slot + ((int64_t) h * D + row0 + row_local(rr)) * D) + seg * VEC;
#pragma unroll
        for (int i = 0; i < VEC; ++i) st[i] = s[rr][i];
    }
}
// Production configuration: 2 rows per lane, 4 waves per block (64 rows),
// 8-token windows -> grid (2, H) x 128 threads (saturates 64 CUs at H>=32
// without doubling Q/K loads; sparse active_v=64, readout_stride=3 uses
// <1, 2, 8, 3> below for 4*H blocks on H=24).
constexpr int GDN_ROWSPLIT_ROWS  = 2;
constexpr int GDN_ROWSPLIT_WAVES = 4;
constexpr int GDN_ROWSPLIT_WIN   = 8;

// Launches the S_v=128 chain-mode prefill recurrence: the row-split kernel,
// or the legacy tiled kernel when `legacy`. Shared by launch_gated_delta_net
// and test_gdn_rowsplit_parity.cpp, which drives both arms on synthetic data.
void ggml_cuda_gdn_prefill_kernel_launch(
        bool legacy,
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * state_in, float * dst, float * state_out,
        int H, int Hk, int n_tokens,
        int64_t sq1, int64_t sq2, int64_t sv1, int64_t sv2, int64_t sb1, int64_t sb2,
        float scale, cudaStream_t stream) {
    if (legacy) {
        const uint3 neqk1_magic = init_fastdiv_values(Hk);
        const uint3 rq3_magic   = init_fastdiv_values(1);
        gated_delta_net_tiled_cuda<128, 8, 8, 16><<<dim3(H, 1, 2), dim3(32, 8, 1), 0, stream>>>(
            q, k, v, g, beta, state_in, dst, state_out, H, n_tokens,
            sq1, sq2, 0, sv1, sv2, 0, sb1, sb2, 0, neqk1_magic, rq3_magic, scale);
        return;
    }
    constexpr int rows_per_block = 8 * GDN_ROWSPLIT_ROWS * GDN_ROWSPLIT_WAVES;
    gated_delta_net_rowsplit_cuda<GDN_ROWSPLIT_ROWS, GDN_ROWSPLIT_WAVES, GDN_ROWSPLIT_WIN>
        <<<dim3(128 / rows_per_block, H), dim3(GDN_ROWSPLIT_WAVES * 32), 0, stream>>>(
            q, k, v, g, beta, state_in, dst, state_out, H, n_tokens, Hk,
            sq1, sq2, sv1, sv2, sb1, sb2, scale);
}

template <bool KDA, bool TREE_MODE, bool WRITE_INTER, typename InterT = float>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        const int * active_slot_ids_d,
        float * dst_d,
        float * state_out_d,
        const int * parent_ids_d,
        InterT * persist_inter_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t n_state_slots,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, cudaStream_t stream,
        const float * gate_bias = nullptr, const float * gate_A = nullptr,
        float * replay_log_d = nullptr,
        int active_v = 0, int readout_stride = 0, bool inplace_state = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int num_warps = 4;
    dim3      grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    // Prefill recurrence (row-split, or tiled with LUCE_GDN_LEGACY=1): chain
    // path only, S_v=128 GDA at T>1 on RDNA3.5/RDNA4. Excludes tree, mapped verify,
    // intermediate capture and multi-sequence batches, which the
    // scalar/grouped kernels still own; T=1 decode keeps the grouped kernel.
    const bool qwen4exp_rowsplit = ggml_cuda_qwen4exp_enabled() && active_slot_ids_d == nullptr &&
        (H == 32 || H == 48) && (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) && n_tokens >= 2;
    const bool rdna_wide_rowsplit = (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) && H > 0 && n_tokens >= 64;
    if (!KDA && !TREE_MODE && !WRITE_INTER &&
        persist_inter_d == nullptr &&
        replay_log_d == nullptr && ((gate_bias == nullptr) == (gate_A == nullptr)) &&
        state_out_d != nullptr && n_seqs == 1 && S_v == 128 && n_tokens <= 32768 &&
        (qwen4exp_rowsplit || rdna_wide_rowsplit) &&
        // A pinned route wins: the qualification test pins scalar or
        // grouped_cols, so the tiled path must not shadow them.
        g_gdn_route_override.load(std::memory_order_relaxed) < 0) {
        static const bool legacy = getenv("LUCE_GDN_LEGACY") != nullptr;
        if (legacy && active_slot_ids_d == nullptr && gate_bias == nullptr) {
            ++g_gdn_tiled_launch_count;
            ggml_cuda_gdn_prefill_kernel_launch(true, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_out_d,
                                                H, neqk1, n_tokens, sq1, sq2, sv1, sv2, sb1, sb2, scale, stream);
        } else {
            ++g_gdn_rowsplit_launch_count;
            // Only skip omitted state rows when updating state in-place so an
            // out-of-place state_out buffer is never left partially unwritten.
            constexpr int dense_rpb = 8 * GDN_ROWSPLIT_ROWS * GDN_ROWSPLIT_WAVES;
            constexpr int fine_rpb  = 8 * 1 * 2;
            const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
            int eff_v = (inplace_state && active_v > 0 && active_v < (int) S_v) ? active_v : (int) S_v;
            if (eff_v % fine_rpb != 0) eff_v = (int) S_v;
            // Pick fine 16-row blocks whenever coarse 64-row blocks under-saturate
            // the device's CUs or do not divide eff_v.
            const bool use_fine = (eff_v % dense_rpb != 0) || ((int64_t) (eff_v / dense_rpb) * H < nsm);
            const int stride = readout_stride > 1 ? readout_stride : 1;
            const uint3 stride_fd = init_fastdiv_values((uint32_t) stride);
            auto launch_rowsplit = [&](auto rows_tag, auto waves_tag, auto sparse_tag) {
                constexpr int R = decltype(rows_tag)::value;
                constexpr int W = decltype(waves_tag)::value;
                constexpr bool SP = decltype(sparse_tag)::value;
                constexpr int rpb = 8 * R * W;
                gated_delta_net_rowsplit_cuda<R, W, GDN_ROWSPLIT_WIN, SP>
                    <<<dim3(eff_v / rpb, (unsigned) H), dim3(W * 32), 0, stream>>>(
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_out_d, (int) H, (int) n_tokens, (int) neqk1,
                        sq1, sq2, sv1, sv2, sb1, sb2, scale, active_slot_ids_d, n_state_slots, gate_bias, gate_A,
                        stride, stride_fd);
            };
            if (use_fine) {
                if (stride > 1) launch_rowsplit(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{}, std::true_type{});
                else            launch_rowsplit(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{}, std::false_type{});
            } else {
                if (stride > 1) launch_rowsplit(std::integral_constant<int, GDN_ROWSPLIT_ROWS>{}, std::integral_constant<int, GDN_ROWSPLIT_WAVES>{}, std::true_type{});
                else            launch_rowsplit(std::integral_constant<int, GDN_ROWSPLIT_ROWS>{}, std::integral_constant<int, GDN_ROWSPLIT_WAVES>{}, std::false_type{});
            }
        }
        return;
    }

    // ggml_backend_cuda_gdn_chain_uses_grouped_cols mirrors this choice.
    const bool take_grouped_cols = S_v == 128 && !KDA && gdn_prefers_grouped_cols(cc) &&
        gdn_grouped_cols_supported(ggml_cuda_get_device());
    if (take_grouped_cols) {
        ++g_gdn_grouped_cols_launch_count;
    } else {
        ++g_gdn_scalar_launch_count;
    }

    switch (S_v) {
        case 16:
            gated_delta_net_cuda<16, KDA, TREE_MODE, WRITE_INTER, InterT><<<grid_dims, block_dims, 0, stream>>>(
                q_d, k_d, v_d, g_d, b_d, s_d, active_slot_ids_d, dst_d, state_out_d, parent_ids_d, persist_inter_d, replay_log_d, H,
                n_tokens, n_seqs, n_state_slots, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, gate_bias, gate_A);
            break;
        case 32:
            gated_delta_net_cuda<32, KDA, TREE_MODE, WRITE_INTER, InterT><<<grid_dims, block_dims, 0, stream>>>(
                q_d, k_d, v_d, g_d, b_d, s_d, active_slot_ids_d, dst_d, state_out_d, parent_ids_d, persist_inter_d, replay_log_d, H,
                n_tokens, n_seqs, n_state_slots, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, gate_bias, gate_A);
            break;
        case 64: {
            gated_delta_net_cuda<64, KDA, TREE_MODE, WRITE_INTER, InterT><<<grid_dims, block_dims, 0, stream>>>(
                q_d, k_d, v_d, g_d, b_d, s_d, active_slot_ids_d, dst_d, state_out_d, parent_ids_d, persist_inter_d, replay_log_d, H,
                n_tokens, n_seqs, n_state_slots, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, gate_bias, gate_A);
            break;
        }
        case 128: {
            if constexpr (!KDA) {
                if (take_grouped_cols) {
                    constexpr int cols = 4;
                    constexpr int width = 16;
                    constexpr int column_groups_per_block = 8;
                    const int groups = 128 / cols;
                    if (warp_size == 32) {
                        constexpr int groups_per_warp = 32 / width;
                        int decode_waves = column_groups_per_block;
#ifdef GGML_USE_HIP
                        ggml_cuda_gdn_decode::Facts facts;
                        facts.hip = true;
                        facts.target_rdna = GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
                        facts.grouped = true;
                        facts.wave_size = warp_size;
                        facts.state_width = S_v;
                        facts.heads = H;
                        facts.tokens = n_tokens;
                        facts.sequences = n_seqs;
                        facts.kda = KDA;
                        facts.tree = TREE_MODE;
                        facts.write_intermediate = WRITE_INTER;
                        facts.persistent_checkpoint = persist_inter_d != nullptr;
                        facts.replay_log = replay_log_d != nullptr;
                        facts.state_destination = state_out_d != nullptr;
                        facts.consistent_gate_pair = (gate_bias != nullptr) == (gate_A != nullptr);
                        decode_waves = ggml_cuda_gdn_decode::waves_per_block(facts);
#endif
                        dim3 grouped_grid_dims(H, n_seqs, (groups + decode_waves * groups_per_warp - 1) / (decode_waves * groups_per_warp));
                        dim3 grouped_block_dims(32, decode_waves, 1);
                        // Loading a token ahead pays only when there is a next token. With
                        // one it would only hold registers, and so cost occupancy: on the
                        // Strix Halo iGPU eight one-token sequences ran 10% slower with it.
                        if (n_tokens > 1) {
                            gated_delta_net_cuda_grouped_cols<128, cols, width, 32, TREE_MODE, WRITE_INTER, InterT, true><<<grouped_grid_dims, grouped_block_dims, 0, stream>>>(
                                q_d, k_d, v_d, g_d, b_d, s_d, active_slot_ids_d, dst_d, state_out_d, parent_ids_d, persist_inter_d, replay_log_d, H,
                                n_tokens, n_seqs, n_state_slots, sq1, sq2, sq3, sv1, sv2, sv3,
                                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, gate_bias, gate_A);
                        } else {
                            gated_delta_net_cuda_grouped_cols<128, cols, width, 32, TREE_MODE, WRITE_INTER, InterT, false><<<grouped_grid_dims, grouped_block_dims, 0, stream>>>(
                                q_d, k_d, v_d, g_d, b_d, s_d, active_slot_ids_d, dst_d, state_out_d, parent_ids_d, persist_inter_d, replay_log_d, H,
                                n_tokens, n_seqs, n_state_slots, sq1, sq2, sq3, sv1, sv2, sv3,
                                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, gate_bias, gate_A);
                        }
                    } else if (warp_size == 64) {
                        constexpr int groups_per_warp = 64 / width;
                        dim3 grouped_grid_dims(H, n_seqs, (groups + column_groups_per_block * groups_per_warp - 1) / (column_groups_per_block * groups_per_warp));
                        dim3 grouped_block_dims(64, column_groups_per_block, 1);
                        gated_delta_net_cuda_grouped_cols<128, cols, width, 64, TREE_MODE, WRITE_INTER, InterT><<<grouped_grid_dims, grouped_block_dims, 0, stream>>>(
                            q_d, k_d, v_d, g_d, b_d, s_d, active_slot_ids_d, dst_d, state_out_d, parent_ids_d, persist_inter_d, replay_log_d, H,
                            n_tokens, n_seqs, n_state_slots, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, gate_bias, gate_A);
                    }
                } else {
                    gated_delta_net_cuda<128, KDA, TREE_MODE, WRITE_INTER, InterT><<<grid_dims, block_dims, 0, stream>>>(
                        q_d, k_d, v_d, g_d, b_d, s_d, active_slot_ids_d, dst_d, state_out_d, parent_ids_d, persist_inter_d, replay_log_d, H,
                        n_tokens, n_seqs, n_state_slots, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, gate_bias, gate_A);
                }
            } else {
                gated_delta_net_cuda<128, KDA, TREE_MODE, WRITE_INTER, InterT><<<grid_dims, block_dims, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, s_d, active_slot_ids_d, dst_d, state_out_d, parent_ids_d, persist_inter_d, replay_log_d, H,
                    n_tokens, n_seqs, n_state_slots, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, gate_bias, gate_A);
            }
            break;
        }
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

template <int S_v>
__global__ void gated_delta_net_specla_hld_cuda(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        float * __restrict__ durable_state,
        const int * __restrict__ meta,
        const int64_t * __restrict__ factor_ptrs,
        float * __restrict__ packed,
        int64_t H,
        int64_t n_tokens,
        int n_layers,
        int layer,
        int pending_bank,
        int64_t sq1,
        int64_t sq2,
        int64_t sv1,
        int64_t sv2,
        int64_t sb1,
        int64_t sb2,
        int n_chains,
        int wave,
        float scale) {
    const int h_idx = blockIdx.x;
    const int wave_chain = blockIdx.y;
    constexpr int warp_size =
        ggml_cuda_get_physical_warp_size() < S_v ?
        ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    const int lane = threadIdx.x;
    const int col = blockIdx.z * blockDim.y + threadIdx.y;
    if (col >= S_v) return;

    const int order_off    = meta[6];
    const int offsets_off  = meta[7];
    const int parent_off   = meta[8];
    const int boundary_off = meta[9];
    const int wave_off     = meta[10];
    int chain = 0;
    while (chain < n_chains && meta[wave_off + chain] < wave) ++chain;
    chain += wave_chain;
    if (chain >= n_chains || meta[wave_off + chain] != wave) return;

    const int64_t plane_offset = (int64_t)h_idx*S_v*S_v;
    float * state_plane = durable_state + plane_offset;
    const int pbase = pending_bank*4;
    const int cbase = (1 - pending_bank)*4;
    const float * pending_k = (const float *)(uintptr_t)factor_ptrs[pbase + 0];
    const float * pending_v = (const float *)(uintptr_t)factor_ptrs[pbase + 1];
    const float * pending_g = (const float *)(uintptr_t)factor_ptrs[pbase + 2];
    float * current_k = (float *)(uintptr_t)factor_ptrs[cbase + 0];
    float * current_v = (float *)(uintptr_t)factor_ptrs[cbase + 1];
    float * current_g = (float *)(uintptr_t)factor_ptrs[cbase + 2];
    float state_shard[rows_per_lane];
    const int parent_boundary = meta[parent_off + chain];
    const int64_t attn_elems = (int64_t)S_v*H*n_tokens;
    const int64_t boundary_base = attn_elems;

    if (parent_boundary < 0) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const int row = r*warp_size + lane;
            state_shard[r] = state_plane[(int64_t)col*S_v + row];
        }

        // Delayed commit of the preceding accepted path. Factors have already
        // been compacted into path order, so this is the exact serial
        // recurrence and does not touch any rejected branch.
        const int pending_count = meta[5];
        for (int t = 0; t < pending_count; ++t) {
            const int64_t th = ((int64_t)t*n_layers + layer)*H + h_idx;
            const float g_val = expf(pending_g[th]);
            const float delta = pending_v[th*S_v + col];
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const int row = r*warp_size + lane;
                const float k_val = pending_k[th*S_v + row];
                state_shard[r] = fmaf(k_val, delta, g_val*state_shard[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const int row = r*warp_size + lane;
            state_plane[(int64_t)col*S_v + row] = state_shard[r];
        }
    } else {
        const float * boundary = packed + boundary_base +
            ((int64_t)parent_boundary*H + h_idx)*S_v*S_v +
            (int64_t)col*S_v;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const int row = r*warp_size + lane;
            state_shard[r] = boundary[row];
        }
    }

    const int begin = meta[offsets_off + chain];
    const int end   = meta[offsets_off + chain + 1];
    for (int p = begin; p < end; ++p) {
        const int node = meta[order_off + p];
        const float * q_t = q + (int64_t)node*sq2 + (int64_t)h_idx*sq1;
        const float * k_t = k + (int64_t)node*sq2 + (int64_t)h_idx*sq1;
        const float * v_t = v + (int64_t)node*sv2 + (int64_t)h_idx*sv1;
        const int64_t gb = (int64_t)node*sb2 + (int64_t)h_idx*sb1;
        const float g_log = g[gb];
        const float g_val = expf(g_log);
        const float beta_val = beta[gb];

        float kv_partial = 0.0f;
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const int row = r*warp_size + lane;
            k_reg[r] = k_t[row];
            q_reg[r] = q_t[row];
            kv_partial += state_shard[r]*k_reg[r];
        }
        const float kv_col = warp_reduce_sum<warp_size>(kv_partial);
        const float delta = (v_t[col] - g_val*kv_col)*beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            state_shard[r] = fmaf(k_reg[r], delta, g_val*state_shard[r]);
            attn_partial += state_shard[r]*q_reg[r];
        }
        const float attn_col = warp_reduce_sum<warp_size>(attn_partial);
        if (lane == 0) {
            packed[((int64_t)node*H + h_idx)*S_v + col] =
                attn_col*scale;
            const int64_t nh = ((int64_t)node*n_layers + layer)*H + h_idx;
            current_v[nh*S_v + col] = delta;
            if (col == 0) current_g[nh] = g_log;
        }
        if (col == 0) {
            const int64_t nh = ((int64_t)node*n_layers + layer)*H + h_idx;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const int row = r*warp_size + lane;
                current_k[nh*S_v + row] = k_reg[r];
            }
        }

        const int boundary_slot = meta[boundary_off + node];
        if (boundary_slot >= 0) {
            float * boundary = packed + boundary_base +
                ((int64_t)boundary_slot*H + h_idx)*S_v*S_v +
                (int64_t)col*S_v;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const int row = r*warp_size + lane;
                boundary[row] = state_shard[r];
            }
        }
    }
}

static void launch_gated_delta_net_specla(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {
    ggml_tensor * q = dst->src[0];
    ggml_tensor * k = dst->src[1];
    ggml_tensor * v = dst->src[2];
    ggml_tensor * g = dst->src[3];
    ggml_tensor * beta = dst->src[4];
    ggml_tensor * state = dst->src[5];
    ggml_tensor * hld = dst->src[6];
    ggml_tensor * factor_ptrs = dst->src[7];
    const int S_v = (int)v->ne[0];
    const int H = (int)v->ne[1];
    const int n_tokens = (int)v->ne[2];
    const int n_chains = ggml_get_op_params_i32(dst, 4);
    const int n_waves = ggml_get_op_params_i32(dst, 5);
    const int n_layers = ggml_get_op_params_i32(dst, 6);
    const int layer = ggml_get_op_params_i32(dst, 7);
    const int pending_bank = ggml_get_op_params_i32(dst, 8);
    const int max_parallel_chains = ggml_get_op_params_i32(dst, 9);
    GGML_ASSERT(v->ne[3] == 1 && g->ne[0] == 1);
    GGML_ASSERT(hld->type == GGML_TYPE_I32 && n_chains > 0 && n_waves > 0);
    GGML_ASSERT(ggml_is_contiguous(state));

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    constexpr int num_warps = 4;
    const dim3 block(warp_size <= S_v ? warp_size : S_v, num_warps, 1);
    const dim3 grid((unsigned)H, (unsigned)max_parallel_chains,
                    (unsigned)((S_v + num_warps - 1)/num_warps));
    const float scale = 1.0f/sqrtf((float)S_v);
    auto launch = [&](auto SV, int wave) {
        constexpr int kSV = decltype(SV)::value;
        gated_delta_net_specla_hld_cuda<kSV><<<grid, block, 0, ctx.stream()>>>(
            (const float *)q->data, (const float *)k->data,
            (const float *)v->data, (const float *)g->data,
            (const float *)beta->data, (float *)state->data,
            (const int *)hld->data,
            (const int64_t *)factor_ptrs->data,
            (float *)dst->data, H, n_tokens, n_layers, layer, pending_bank,
            q->nb[1]/sizeof(float), q->nb[2]/sizeof(float),
            v->nb[1]/sizeof(float), v->nb[2]/sizeof(float),
            beta->nb[1]/sizeof(float), beta->nb[2]/sizeof(float),
            n_chains, wave, scale);
    };
    for (int wave = 0; wave < n_waves; ++wave) {
        switch (S_v) {
            case 16:  launch(std::integral_constant<int, 16>{}, wave); break;
            case 32:  launch(std::integral_constant<int, 32>{}, wave); break;
            case 64:  launch(std::integral_constant<int, 64>{}, wave); break;
            case 128: launch(std::integral_constant<int, 128>{}, wave); break;
            default: GGML_ABORT("Unsupported SpecLA GDN state size");
        }
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_get_op_params_i32(dst, 2) == 1) {
        launch_gated_delta_net_specla(ctx, dst);
        return;
    }
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];
    // Optional 7th source = parent_ids[n_seqs, n_tokens] int32, enabling
    // tree-mode recurrence (dflash27b_ggml extension). nullptr means chain mode.
    ggml_tensor * src_parent = dst->src[6];
    // Optional 8th source = persistent external intermediate-state buffer
    // (dflash27b_ggml extension). When non-null, the kernel writes per-token
    // intermediate states directly to persist_inter->data instead of the
    // embedded region inside dst, saving a downstream ggml_cpy.
    ggml_tensor * src_persist_inter = dst->src[7];
    // Optional 9th source maps compact sequence rows to physical recurrent
    // state slabs. Negative ids are graph-bucket padding rows.
    ggml_tensor * src_active_slots = dst->src[8];
    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;
    const int64_t n_state_slots = src_state->ne[3];

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;
    const int64_t attn_score_elems = S_v * H * n_tokens * n_seqs;
    const bool    inplace_state = ggml_get_op_params_i32(dst, 1) != 0;
    // dflash mapped verify (ggml_gated_delta_net_mapped_verify): src[8] maps
    // the compact sequences to the base slabs they read; no final state and
    // no intermediates are written, and g/beta may share one strided layout.
    const bool    verify_readonly = ggml_get_op_params_i32(dst, 11) != 0;
    float *       state_out_d = verify_readonly ? nullptr
                              : inplace_state ? (float *) src_state->data : dst_d + attn_score_elems;
    const int *   parent_ids_d = src_parent
        ? (const int *) src_parent->data
        : nullptr;
    const int *   active_slot_ids_d = src_active_slots
        ? (const int *) src_active_slots->data
        : nullptr;
    void *        persist_inter_d = src_persist_inter
        ? src_persist_inter->data
        : nullptr;
    const int replay_log_row_offset = ggml_get_op_params_i32(dst, 3);
    float * replay_log_d = replay_log_row_offset > 0
        ? dst_d + (int64_t) replay_log_row_offset*dst->ne[0]
        : nullptr;
    const bool    persist_is_f16 =
        src_persist_inter && src_persist_inter->type == GGML_TYPE_F16;
    if (src_persist_inter) {
        GGML_ASSERT(src_persist_inter->type == GGML_TYPE_F32 ||
                    src_persist_inter->type == GGML_TYPE_F16);
        GGML_ASSERT(ggml_is_contiguous(src_persist_inter));
    }

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    // ggml_gated_delta_net_shared_gates (op_params[12]): scalar g and beta may
    // be strided views with one layout, as in the mapped verify. Every kernel
    // below reads both at sequence*sb3 + t*sb2 + h*sb1 (beta's strides).
    const bool    shared_gates = ggml_get_op_params_i32(dst, 12) != 0;
    GGML_ASSERT(!shared_gates || !kda);
    GGML_ASSERT(ggml_is_contiguous(src_g) ||
                ((verify_readonly || shared_gates) && ggml_is_contiguous_rows(src_g) &&
                 ggml_are_same_stride(src_g, src_beta)));
    GGML_ASSERT(ggml_is_contiguous(src_beta) ||
                ((verify_readonly || shared_gates) && ggml_is_contiguous_rows(src_beta)));
    GGML_ASSERT(ggml_is_contiguous(src_state));
    if (src_parent) {
        GGML_ASSERT(src_parent->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_is_contiguous(src_parent));
        GGML_ASSERT(ggml_nelements(src_parent) == n_tokens * n_seqs);
    }
    if (verify_readonly) {
        GGML_ASSERT(src_active_slots && !inplace_state && !src_parent && !src_persist_inter && !kda);
    }
    if (src_active_slots) {
        GGML_ASSERT(inplace_state || verify_readonly);
        GGML_ASSERT(!src_parent);
        GGML_ASSERT(src_active_slots->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_is_contiguous(src_active_slots));
        GGML_ASSERT(ggml_nelements(src_active_slots) == n_seqs);
    }
    if (replay_log_d) {
        const int64_t replay_log_width = kda ? 3*S_v : 2*S_v + 1;
        const int64_t replay_log_elements =
            replay_log_width*H*n_tokens*n_seqs;
        GGML_ASSERT(
            (int64_t) replay_log_row_offset*dst->ne[0] +
                replay_log_elements <= ggml_nelements(dst));
    }

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    const bool tree_mode = (parent_ids_d != nullptr);
    const bool skip_intermediate = ggml_get_op_params_i32(dst, 0) != 0;
    // dflash raw-gate mode: src[9] = [dt_bias | A] (f32 [2H]); the kernel
    // applies sigmoid / softplus+bias / A itself (see ggml_gated_delta_net_set_raw_gates).
    const bool raw_gates = ggml_get_op_params_i32(dst, 10) != 0;
    const float * gate_bias_d = nullptr;
    const float * gate_A_d    = nullptr;
    if (raw_gates) {
        GGML_ASSERT(dst->src[9] && dst->src[9]->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_nelements(dst->src[9]) == 2*H);
        GGML_ASSERT(!kda && !tree_mode);   // every kernel below applies them, with or without slot ids
        gate_bias_d = (const float *) dst->src[9]->data;
        gate_A_d    = gate_bias_d + H;
    }
    const bool write_intermediate = tree_mode || (!skip_intermediate && !verify_readonly) ||
                                    persist_inter_d != nullptr;
    const int active_v       = ggml_get_op_params_i32(dst, 13);
    const int readout_stride = ggml_get_op_params_i32(dst, 14);

    // Macro to expand KDA × TREE_MODE × WRITE_INTER for a given InterT.
    // The persist_is_f16 branch picks between __half and float instantiations.
    #define GDN_LAUNCH(INTER_T)                                                                 \
        do {                                                                                    \
            INTER_T * persist_typed = (INTER_T *)persist_inter_d;                               \
            if (kda) {                                                                          \
                if (tree_mode) {                                                                \
                    launch_gated_delta_net<true, true, true, INTER_T>(                          \
                        q_d, k_d, v_d, g_d, b_d, s_d, active_slot_ids_d, dst_d, state_out_d, parent_ids_d, persist_typed, \
                        S_v, H, n_tokens, n_seqs, n_state_slots, sq1, sq2, sq3, sv1, sv2, sv3,  \
                        sb1, sb2, sb3, neqk1, rq3, scale, stream, gate_bias_d, gate_A_d, replay_log_d, active_v, readout_stride, inplace_state); \
                } else if (write_intermediate) {                                                \
                    launch_gated_delta_net<true, false, true, INTER_T>(                         \
                        q_d, k_d, v_d, g_d, b_d, s_d, active_slot_ids_d, dst_d, state_out_d, nullptr, persist_typed, \
                        S_v, H, n_tokens, n_seqs, n_state_slots, sq1, sq2, sq3, sv1, sv2, sv3,  \
                        sb1, sb2, sb3, neqk1, rq3, scale, stream, gate_bias_d, gate_A_d, replay_log_d, active_v, readout_stride, inplace_state); \
                } else {                                                                        \
                    launch_gated_delta_net<true, false, false, INTER_T>(                        \
                        q_d, k_d, v_d, g_d, b_d, s_d, active_slot_ids_d, dst_d, state_out_d, nullptr, persist_typed, \
                        S_v, H, n_tokens, n_seqs, n_state_slots, sq1, sq2, sq3, sv1, sv2, sv3,  \
                        sb1, sb2, sb3, neqk1, rq3, scale, stream, gate_bias_d, gate_A_d, replay_log_d, active_v, readout_stride, inplace_state); \
                }                                                                               \
            } else {                                                                            \
                if (tree_mode) {                                                                \
                    launch_gated_delta_net<false, true, true, INTER_T>(                         \
                        q_d, k_d, v_d, g_d, b_d, s_d, active_slot_ids_d, dst_d, state_out_d, parent_ids_d, persist_typed, \
                        S_v, H, n_tokens, n_seqs, n_state_slots, sq1, sq2, sq3, sv1, sv2, sv3,  \
                        sb1, sb2, sb3, neqk1, rq3, scale, stream, gate_bias_d, gate_A_d, replay_log_d, active_v, readout_stride, inplace_state); \
                } else if (write_intermediate) {                                                \
                    launch_gated_delta_net<false, false, true, INTER_T>(                        \
                        q_d, k_d, v_d, g_d, b_d, s_d, active_slot_ids_d, dst_d, state_out_d, nullptr, persist_typed, \
                        S_v, H, n_tokens, n_seqs, n_state_slots, sq1, sq2, sq3, sv1, sv2, sv3,  \
                        sb1, sb2, sb3, neqk1, rq3, scale, stream, gate_bias_d, gate_A_d, replay_log_d, active_v, readout_stride, inplace_state); \
                } else {                                                                        \
                    launch_gated_delta_net<false, false, false, INTER_T>(                       \
                        q_d, k_d, v_d, g_d, b_d, s_d, active_slot_ids_d, dst_d, state_out_d, nullptr, persist_typed, \
                        S_v, H, n_tokens, n_seqs, n_state_slots, sq1, sq2, sq3, sv1, sv2, sv3,  \
                        sb1, sb2, sb3, neqk1, rq3, scale, stream, gate_bias_d, gate_A_d, replay_log_d, active_v, readout_stride, inplace_state); \
                }                                                                               \
            }                                                                                   \
        } while (0)

    if (persist_is_f16) {
        GDN_LAUNCH(__half);
    } else {
        GDN_LAUNCH(float);
    }
    #undef GDN_LAUNCH
}
