#include "mmvq-internal.cuh"

// [TAG_MMID_GROUPED] prep: rank-sort the (token, slot) pairs of a MUL_MAT_ID
// batch by routed expert. meta holds, per sorted pair p: ge[p] = expert,
// pt[p] = token, ps[p] = slot. Warps processing consecutive sorted pairs then
// share an expert, which is what makes the grouped kernel dedup weight reads.
// Single block, O(np^2) rank sort: np <= 256, ~microseconds, capture-safe.
static __global__ void mmid_group_prep(
        int32_t * __restrict__ ids, int32_t * __restrict__ meta,
        const int n_slots, const int n_tok, const int ids_stride,
        float * __restrict__ gate_w, const int gate_w_stride, const float gate_tau) {
    __shared__ int sh_expert[MMID_GROUPED_MAX_PAIRS];
    __shared__ int sh_sorted_e[MMID_GROUPED_MAX_PAIRS];
    const int np = n_slots*n_tok;
    const int i  = threadIdx.x;
    // [TAG_MMID_ADAPTIVE_K] one thread per token: keep slots until cumulative
    // combine weight >= tau, sentinel the rest, renormalize kept in place.
    // A row is "already gated" (second/third mmid of the layer) when a slot
    // weight is exactly 0.0f: `ids` is now a per-op scratch copy, so the
    // shared zeroed weights are the only marker that survives across ops.
    if (gate_w != nullptr && i < n_tok) {
        int32_t * idrow = ids + i*ids_stride;
        float   * wrow  = gate_w + i*gate_w_stride;
        bool gated = false;
        for (int j = 0; j < n_slots; ++j) {
            gated = gated || (idrow[j] < 0) || (wrow[j] == 0.0f);
        }
        if (!gated) {
            float cum = 0.0f;
            int   cut = n_slots;
            float total = 0.0f;
            for (int j = 0; j < n_slots; ++j) {
                total += wrow[j];
            }
            for (int j = 0; j < n_slots; ++j) {
                cum += wrow[j];
                if (cum >= gate_tau*total) { cut = j + 1; break; }
            }
            if (cut < n_slots) {
                const float inv = total/cum;
                for (int j = 0; j < n_slots; ++j) {
                    if (j < cut) {
                        wrow[j] *= inv;
                    } else {
                        idrow[j] = -1;
                        wrow[j]  = 0.0f;
                    }
                }
            }
        }
    }
    __syncthreads();
    int e = 0;
    if (i < np) {
        e = ids[(i % n_slots) + (i / n_slots)*ids_stride];
        sh_expert[i] = e < 0 ? 0x7FFFFFFF : e;  // sentinels sort last
        e = sh_expert[i];
    }
    __syncthreads();
    if (i < np) {
        int r = 0;
        for (int j = 0; j < np; ++j) {
            const int ej = sh_expert[j];
            r += (ej < e || (ej == e && j < i)) ? 1 : 0;
        }
        const int sorted_e = (e == 0x7FFFFFFF) ? -1 : e;
        sh_sorted_e[r] = sorted_e;
        meta[MMID_META_GE + r] = sorted_e;
        meta[MMID_META_PT + r] = i / n_slots;
        meta[MMID_META_PS + r] = i % n_slots;
    }
    __syncthreads();
    if (i == 0) {
        int ng = 0;
        int prev = -2;
        for (int k = 0; k < np; ++k) {
            const int ek = sh_sorted_e[k];
            if (ek != prev) {
                meta[MMID_META_GS + ng] = k;
                ++ng;
                prev = ek;
            }
        }
        meta[MMID_META_GS + ng] = np;
        meta[MMID_META_NG] = ng;
    }
}

template <bool has_fusion>
__launch_bounds__(2*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_fp2_exp_batched(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ meta,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst) {

    constexpr int qk  = ggml_cuda_type_traits<GGML_TYPE_Q2_0_ROCMFP2>::qk;
    constexpr int qi  = ggml_cuda_type_traits<GGML_TYPE_Q2_0_ROCMFP2>::qi;
    constexpr int vdr = VDR_ROCMFP2_Q8_1_MMVQ;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const int g = (int) blockIdx.y;
    const int ng = meta[MMID_META_NG];
    if (g >= ng) {
        return;
    }

    const int row0 = (int) (blockIdx.x * 8 + threadIdx.y * 4);
    if ((uint32_t) row0 >= nrows_x) {
        return;
    }

    const int s0 = meta[MMID_META_GS + g];
    const int s1 = meta[MMID_META_GS + g + 1];
    const int channel_x = meta[MMID_META_GE + s0];
    const int m_total = s1 - s0;

    if (channel_x < 0) {
        if (threadIdx.x < 4 && (uint32_t) (row0 + threadIdx.x) < nrows_x) {
            for (int p = s0; p < s1; ++p) {
                const int tok  = meta[MMID_META_PT + p];
                const int slot = meta[MMID_META_PS + p];
                dst[slot*stride_channel_dst + tok*stride_col_dst + row0 + threadIdx.x] = 0.0f;
            }
        }
        return;
    }

    const int blocks_per_row_x = ncols_x / qk;
    const int kbx_offset = channel_x*stride_channel_x + row0*stride_row_x;
    GGML_UNUSED(kbx_offset);
    const int iqs = threadIdx.x % (qi/vdr);

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    ggml_glu_op active_glu = GGML_GLU_OP_SWIGLU;
    float glu_param0 = 0.0f;
    float glu_param1 = 0.0f;
    float gate_value_scale = 1.0f;
    float x_value_scale = 1.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_param0    = fusion.glu_param0;
        glu_param1    = fusion.glu_param1;
        gate_value_scale = fusion.gate_value_scale;
        x_value_scale = fusion.x_value_scale;
    }

    auto apply_fusion_val = [&](float result, float gate_val, int r_idx) -> float {
        if constexpr (has_fusion) {
            if (use_bias) {
                result += x_bias[channel_x*stride_channel_dst + r_idx];
            }
            if (use_gate) {
                float gv = gate_val;
                if (use_gate_bias) {
                    gv += gate_bias[channel_x*stride_channel_dst + r_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gv);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gv);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gv, result, glu_param0, glu_param1);
                        break;
                    case GGML_GLU_OP_SWIGLU_DS4:
                        if (gate_value_scale != 1.0f) gv *= gate_value_scale;
                        if (x_value_scale != 1.0f) result *= x_value_scale;
                        result = ggml_cuda_op_swiglu_ds4_single(gv, result, glu_param0);
                        break;
                    default:
                        result = result * gv;
                        break;
                }
            }
        }
        return result;
    };

    if (m_total == 1) {
        const int tok  = meta[MMID_META_PT + s0];
        const int slot = meta[MMID_META_PS + s0];
        const uint32_t channel_y = fastmodulo((uint32_t) slot, nchannels_y);
        const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + tok*stride_col_y;

        if constexpr (!has_fusion) {
            float tmp[4] = {0.0f};
            float tmp_gate[4] = {0.0f};
            mul_mat_vec_q_moe_fp2_prefetch<4, false>(
                vx, vgate, false, y, kbx_offset, stride_row_x, blocks_per_row_x, tmp, tmp_gate);
            float reduced[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                reduced[r] = warp_reduce_sum<warp_size>(tmp[r]);
            }
            if (threadIdx.x < 4 && (uint32_t) (row0 + threadIdx.x) < nrows_x) {
                dst[slot*stride_channel_dst + tok*stride_col_dst + row0 + threadIdx.x] = reduced[threadIdx.x];
            }
        } else {
#pragma unroll
            for (int rb = 0; rb < 4; rb += 2) {
                if ((uint32_t) (row0 + rb) >= nrows_x) break;
                float tmp[2] = {0.0f};
                float tmp_gate[2] = {0.0f};
                mul_mat_vec_q_moe_fp2_prefetch<2, true>(
                    vx, vgate, use_gate, y, kbx_offset + rb*stride_row_x,
                    stride_row_x, blocks_per_row_x, tmp, tmp_gate);
                float red[2], red_g[2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    red[r]   = warp_reduce_sum<warp_size>(tmp[r]);
                    red_g[r] = use_gate ? warp_reduce_sum<warp_size>(tmp_gate[r]) : 0.0f;
                }
                if (threadIdx.x < 2 && (uint32_t) (row0 + rb + threadIdx.x) < nrows_x) {
                    const int r_idx = row0 + rb + (int) threadIdx.x;
                    dst[slot*stride_channel_dst + tok*stride_col_dst + r_idx] =
                        apply_fusion_val(red[threadIdx.x], red_g[threadIdx.x], r_idx);
                }
            }
        }
        return;
    }

    constexpr int M_CHUNK = 4;
    constexpr int N_ITER  = has_fusion ? 2 : 4;
    const bool load_gate  = has_fusion && use_gate;

    for (int p0 = s0; p0 < s1; p0 += M_CHUNK) {
        const int m_this = (s1 - p0 < M_CHUNK) ? (s1 - p0) : M_CHUNK;
        const block_q8_1 * y_ptrs[M_CHUNK];
        int toks[M_CHUNK];
        int slots[M_CHUNK];
#pragma unroll
        for (int u = 0; u < M_CHUNK; ++u) {
            if (u < m_this) {
                const int tok  = meta[MMID_META_PT + p0 + u];
                const int slot = meta[MMID_META_PS + p0 + u];
                const uint32_t channel_y = fastmodulo((uint32_t) slot, nchannels_y);
                y_ptrs[u] = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + tok*stride_col_y;
                toks[u]   = tok;
                slots[u]  = slot;
            } else {
                y_ptrs[u] = nullptr;
                toks[u]   = 0;
                slots[u]  = 0;
            }
        }

#pragma unroll
        for (int rb = 0; rb < 4; rb += 2) {
            if ((uint32_t) (row0 + rb) >= nrows_x) break;
            const block_rocmfp2 * x_base = (const block_rocmfp2 *) vx + kbx_offset + rb*stride_row_x;
            const block_rocmfp2 * g_base = load_gate
                ? (const block_rocmfp2 *) vgate + kbx_offset + rb*stride_row_x : x_base;

            float tmp[M_CHUNK][2] = {{0.0f}};
            float tmp_gate[M_CHUNK][2] = {{0.0f}};

            for (int kbx0 = threadIdx.x / (qi/vdr); kbx0 < blocks_per_row_x;
                 kbx0 += N_ITER*blocks_per_iter) {
                uint32_t qx[N_ITER][2];
                uint8_t  ex[N_ITER][2];
                uint32_t qg[N_ITER][2];
                uint8_t  eg[N_ITER][2];

#pragma unroll
                for (int it = 0; it < N_ITER; ++it) {
                    const int kbx = kbx0 + it*blocks_per_iter;
                    if (kbx < blocks_per_row_x) {
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const block_rocmfp2 * bx = x_base + r*stride_row_x + kbx;
                            memcpy(&qx[it][r], bx->qs + 4*iqs, sizeof(uint32_t));
                            ex[it][r] = bx->e[iqs];
                            if (load_gate) {
                                const block_rocmfp2 * bg = g_base + r*stride_row_x + kbx;
                                memcpy(&qg[it][r], bg->qs + 4*iqs, sizeof(uint32_t));
                                eg[it][r] = bg->e[iqs];
                            }
                        }
                    }
                }

#pragma unroll
                for (int it = 0; it < N_ITER; ++it) {
                    const int kbx = kbx0 + it*blocks_per_iter;
                    if (kbx < blocks_per_row_x) {
                        for (int u = 0; u < m_this; ++u) {
                            const block_q8_1 * by = y_ptrs[u] + kbx*(qk/QK8_1);
                            int yq[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                yq[j] = get_int_b4(by->qs, 4*iqs + j);
                            }
                            const float yd = __low2float(by->ds);
#pragma unroll
                            for (int r = 0; r < 2; ++r) {
                                tmp[u][r] += vec_dot_rocmfpx_fp2_q8_1_regs(
                                    qx[it][r], ex[it][r], yq, yd);
                                if (load_gate) {
                                    tmp_gate[u][r] += vec_dot_rocmfpx_fp2_q8_1_regs(
                                        qg[it][r], eg[it][r], yq, yd);
                                }
                            }
                        }
                    }
                }
            }

            for (int u = 0; u < m_this; ++u) {
                float red0 = warp_reduce_sum<warp_size>(tmp[u][0]);
                float red1 = warp_reduce_sum<warp_size>(tmp[u][1]);
                float rg0  = load_gate ? warp_reduce_sum<warp_size>(tmp_gate[u][0]) : 0.0f;
                float rg1  = load_gate ? warp_reduce_sum<warp_size>(tmp_gate[u][1]) : 0.0f;
                if (threadIdx.x == 0) {
                    float * out = dst + slots[u]*stride_channel_dst + toks[u]*stride_col_dst + row0 + rb;
                    out[0] = apply_fusion_val(red0, rg0, row0 + rb);
                    if ((uint32_t) (row0 + rb + 1) < nrows_x) {
                        out[1] = apply_fusion_val(red1, rg1, row0 + rb + 1);
                    }
                }
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, vgate, x_bias,
                         gate_bias, active_glu, glu_param0, glu_param1,
                         gate_value_scale, x_value_scale);
    }
}

// Expert-batched grouped MMVQ kernel for IQ4_NL: 2 warps x 4 rows (processed 2
// rows at a time, 8 rows per block) loads each expert's weight blocks once into
// registers across N_ITER K-steps and dots against M_IQ4=4 tokens routed to the
// same expert in a single K-pass. Preserves the exact K-walk, vec_dot expression,
// and warp reduction of the single-token 1-warp path so batch-invariant
// arithmetic stays bit-exact while fusing gate|up SwiGLU.
template <ggml_type type, bool has_fusion>
__launch_bounds__(2*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_q_exp_batched(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ meta,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst) {

    static_assert(type == GGML_TYPE_IQ4_NL,
                  "mul_mat_vec_q_moe_q_exp_batched supports IQ4_NL");
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const int g  = (int) blockIdx.y;
    const int ng = meta[MMID_META_NG];
    if (g >= ng) {
        return;
    }

    const int row0 = (int) (blockIdx.x * 8 + threadIdx.y * 4);
    if ((uint32_t) row0 >= nrows_x) {
        return;
    }

    const int s0 = meta[MMID_META_GS + g];
    const int s1 = meta[MMID_META_GS + g + 1];
    const int channel_x = meta[MMID_META_GE + s0];
    const int m_total = s1 - s0;

    if (channel_x < 0) {
        if (threadIdx.x < 4 && (uint32_t) (row0 + threadIdx.x) < nrows_x) {
            for (int p = s0; p < s1; ++p) {
                const int tok  = meta[MMID_META_PT + p];
                const int slot = meta[MMID_META_PS + p];
                dst[slot*stride_channel_dst + tok*stride_col_dst + row0 + threadIdx.x] = 0.0f;
            }
        }
        return;
    }

    const int blocks_per_row_x = ncols_x / qk;
    const int kbx_offset = channel_x*stride_channel_x + row0*stride_row_x;
    const int iqs = vdr * (threadIdx.x % (qi/vdr));

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    ggml_glu_op active_glu = GGML_GLU_OP_SWIGLU;
    float glu_param0 = 0.0f;
    float glu_param1 = 0.0f;
    float gate_value_scale = 1.0f;
    float x_value_scale = 1.0f;

    if constexpr (has_fusion) {
        use_gate         = fusion.gate      != nullptr;
        use_bias         = fusion.x_bias    != nullptr;
        use_gate_bias    = fusion.gate_bias != nullptr && use_gate;
        vgate            = fusion.gate;
        x_bias           = (const float *) fusion.x_bias;
        gate_bias        = (const float *) fusion.gate_bias;
        active_glu       = fusion.glu_op;
        glu_param0       = fusion.glu_param0;
        glu_param1       = fusion.glu_param1;
        gate_value_scale = fusion.gate_value_scale;
        x_value_scale    = fusion.x_value_scale;
    }

    auto apply_fusion_val = [&](float result, float gate_val, int r_idx) -> float {
        if constexpr (has_fusion) {
            if (use_bias) {
                result += x_bias[channel_x*stride_channel_dst + r_idx];
            }
            if (use_gate) {
                float gv = gate_val;
                if (use_gate_bias) {
                    gv += gate_bias[channel_x*stride_channel_dst + r_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gv);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gv);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gv, result, glu_param0, glu_param1);
                        break;
                    case GGML_GLU_OP_SWIGLU_DS4:
                        if (gate_value_scale != 1.0f) gv *= gate_value_scale;
                        if (x_value_scale != 1.0f) result *= x_value_scale;
                        result = ggml_cuda_op_swiglu_ds4_single(gv, result, glu_param0);
                        break;
                    default:
                        result = result * gv;
                        break;
                }
            }
        }
        return result;
    };

    if (m_total == 1) {
        const int tok  = meta[MMID_META_PT + s0];
        const int slot = meta[MMID_META_PS + s0];
        const uint32_t channel_y = fastmodulo((uint32_t) slot, nchannels_y);
        const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + tok*stride_col_y;

#pragma unroll
        for (int rb = 0; rb < 4; rb += 2) {
            if ((uint32_t) (row0 + rb) >= nrows_x) break;
            const bool row1_ok = (uint32_t) (row0 + rb + 1) < nrows_x;
            float tmp[2] = {0.0f};
            float tmp_gate[2] = {0.0f};
            mul_mat_vec_q_moe_iq4nl_cached_prefetch<2, has_fusion>(
                vx, vgate, use_gate, y, kbx_offset + rb*stride_row_x,
                stride_row_x, blocks_per_row_x, tmp, tmp_gate, row1_ok ? 2 : 1);
            const float red0 = warp_reduce_sum<warp_size>(tmp[0]);
            const float red1 = row1_ok ? warp_reduce_sum<warp_size>(tmp[1]) : 0.0f;
            const float rg0  = (has_fusion && use_gate) ? warp_reduce_sum<warp_size>(tmp_gate[0]) : 0.0f;
            const float rg1  = (has_fusion && use_gate && row1_ok) ? warp_reduce_sum<warp_size>(tmp_gate[1]) : 0.0f;
            if (threadIdx.x == 0) {
                float * out = dst + slot*stride_channel_dst + tok*stride_col_dst + row0 + rb;
                out[0] = apply_fusion_val(red0, rg0, row0 + rb);
                if (row1_ok) {
                    out[1] = apply_fusion_val(red1, rg1, row0 + rb + 1);
                }
            }
        }
        return;
    }

    // 2-row K-prefetched IQ4_NL path for m_total >= 2: prefetches N_ITER K-steps
    // with cached v_perm_b32 decode and reuses weights across up to M_IQ4 tokens.
    const bool load_gate = has_fusion && use_gate;
    constexpr int M_IQ4 = 4;
    constexpr int N_ITER = has_fusion ? 2 : 3;
    for (int p0 = s0; p0 < s1; p0 += M_IQ4) {
        const int m_this = (s1 - p0 < M_IQ4) ? (s1 - p0) : M_IQ4;
        const block_q8_1 * y_ptrs[M_IQ4];
        int toks[M_IQ4];
        int slots[M_IQ4];
#pragma unroll
        for (int u = 0; u < M_IQ4; ++u) {
            if (u < m_this) {
                const int tok  = meta[MMID_META_PT + p0 + u];
                const int slot = meta[MMID_META_PS + p0 + u];
                const uint32_t channel_y = fastmodulo((uint32_t) slot, nchannels_y);
                y_ptrs[u] = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + tok*stride_col_y;
                toks[u]   = tok;
                slots[u]  = slot;
            } else {
                y_ptrs[u] = nullptr;
                toks[u]   = 0;
                slots[u]  = 0;
            }
        }

#pragma unroll
        for (int rb = 0; rb < 4; rb += 2) {
            if ((uint32_t) (row0 + rb) >= nrows_x) break;
            const bool row1_ok = (uint32_t) (row0 + rb + 1) < nrows_x;
            const block_iq4_nl * x_base = (const block_iq4_nl *) vx + kbx_offset + rb*stride_row_x;
            const block_iq4_nl * g_base = load_gate
                ? (const block_iq4_nl *) vgate + kbx_offset + rb*stride_row_x : x_base;

            float tmp[M_IQ4][2] = {{0.0f}};
            float tmp_gate[has_fusion ? M_IQ4 : 1][has_fusion ? 2 : 1] = {{0.0f}};
            if constexpr (!has_fusion) {
                GGML_UNUSED_VARS(g_base, tmp_gate);
            }

            for (int kbx0 = threadIdx.x / (qi/vdr); kbx0 < blocks_per_row_x;
                 kbx0 += N_ITER*blocks_per_iter) {
                int4  vx4[N_ITER][2];
                float dw[N_ITER][2];
                int4  vg4[has_fusion ? N_ITER : 1][has_fusion ? 2 : 1];
                float dg[has_fusion ? N_ITER : 1][has_fusion ? 2 : 1];
                if constexpr (!has_fusion) {
                    GGML_UNUSED_VARS(vg4, dg);
                }

#pragma unroll
                for (int it = 0; it < N_ITER; ++it) {
                    const int kbx = kbx0 + it*blocks_per_iter;
                    if (kbx < blocks_per_row_x) {
                        const block_iq4_nl * b0 = x_base + kbx;
                        const int2 d00 = ggml_cuda_iq4_nl_decode_16((uint32_t) get_int_b2(b0->qs, iqs + 0));
                        const int2 d01 = ggml_cuda_iq4_nl_decode_16((uint32_t) get_int_b2(b0->qs, iqs + 1));
                        vx4[it][0] = make_int4(d00.x, d00.y, d01.x, d01.y);
                        dw[it][0]  = __half2float(b0->d);
                        if (row1_ok) {
                            const block_iq4_nl * b1 = x_base + stride_row_x + kbx;
                            const int2 d10 = ggml_cuda_iq4_nl_decode_16((uint32_t) get_int_b2(b1->qs, iqs + 0));
                            const int2 d11 = ggml_cuda_iq4_nl_decode_16((uint32_t) get_int_b2(b1->qs, iqs + 1));
                            vx4[it][1] = make_int4(d10.x, d10.y, d11.x, d11.y);
                            dw[it][1]  = __half2float(b1->d);
                        }
                        if constexpr (has_fusion) {
                            if (load_gate) {
                                const block_iq4_nl * bg0 = g_base + kbx;
                                const int2 g00 = ggml_cuda_iq4_nl_decode_16((uint32_t) get_int_b2(bg0->qs, iqs + 0));
                                const int2 g01 = ggml_cuda_iq4_nl_decode_16((uint32_t) get_int_b2(bg0->qs, iqs + 1));
                                vg4[it][0] = make_int4(g00.x, g00.y, g01.x, g01.y);
                                dg[it][0]  = __half2float(bg0->d);
                                if (row1_ok) {
                                    const block_iq4_nl * bg1 = g_base + stride_row_x + kbx;
                                    const int2 g10 = ggml_cuda_iq4_nl_decode_16((uint32_t) get_int_b2(bg1->qs, iqs + 0));
                                    const int2 g11 = ggml_cuda_iq4_nl_decode_16((uint32_t) get_int_b2(bg1->qs, iqs + 1));
                                    vg4[it][1] = make_int4(g10.x, g10.y, g11.x, g11.y);
                                    dg[it][1]  = __half2float(bg1->d);
                                }
                            }
                        }
                    }
                }

#pragma unroll
                for (int it = 0; it < N_ITER; ++it) {
                    const int kbx = kbx0 + it*blocks_per_iter;
                    if (kbx < blocks_per_row_x) {
                        for (int u = 0; u < m_this; ++u) {
                            const block_q8_1 * by = y_ptrs[u] + kbx;
                            int2 u_lo, u_hi;
                            memcpy(&u_lo, by->qs + 4 * iqs,      sizeof(int2));
                            memcpy(&u_hi, by->qs + 4 * iqs + 16, sizeof(int2));
                            const float dy = __low2float(by->ds);
                            {
                                int sumi = ggml_cuda_dp4a(vx4[it][0].x, u_lo.x, 0);
                                sumi = ggml_cuda_dp4a(vx4[it][0].y, u_hi.x, sumi);
                                sumi = ggml_cuda_dp4a(vx4[it][0].z, u_lo.y, sumi);
                                sumi = ggml_cuda_dp4a(vx4[it][0].w, u_hi.y, sumi);
                                tmp[u][0] += (dw[it][0] * dy) * sumi;
                            }
                            if (row1_ok) {
                                int sumi = ggml_cuda_dp4a(vx4[it][1].x, u_lo.x, 0);
                                sumi = ggml_cuda_dp4a(vx4[it][1].y, u_hi.x, sumi);
                                sumi = ggml_cuda_dp4a(vx4[it][1].z, u_lo.y, sumi);
                                sumi = ggml_cuda_dp4a(vx4[it][1].w, u_hi.y, sumi);
                                tmp[u][1] += (dw[it][1] * dy) * sumi;
                            }
                            if constexpr (has_fusion) {
                                if (load_gate) {
                                    int sumg = ggml_cuda_dp4a(vg4[it][0].x, u_lo.x, 0);
                                    sumg = ggml_cuda_dp4a(vg4[it][0].y, u_hi.x, sumg);
                                    sumg = ggml_cuda_dp4a(vg4[it][0].z, u_lo.y, sumg);
                                    sumg = ggml_cuda_dp4a(vg4[it][0].w, u_hi.y, sumg);
                                    tmp_gate[u][0] += (dg[it][0] * dy) * sumg;
                                    if (row1_ok) {
                                        int sumg1 = ggml_cuda_dp4a(vg4[it][1].x, u_lo.x, 0);
                                        sumg1 = ggml_cuda_dp4a(vg4[it][1].y, u_hi.x, sumg1);
                                        sumg1 = ggml_cuda_dp4a(vg4[it][1].z, u_lo.y, sumg1);
                                        sumg1 = ggml_cuda_dp4a(vg4[it][1].w, u_hi.y, sumg1);
                                        tmp_gate[u][1] += (dg[it][1] * dy) * sumg1;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for (int u = 0; u < m_this; ++u) {
                const float red0 = warp_reduce_sum<warp_size>(tmp[u][0]);
                const float red1 = row1_ok ? warp_reduce_sum<warp_size>(tmp[u][1]) : 0.0f;
                float rg0 = 0.0f;
                float rg1 = 0.0f;
                if constexpr (has_fusion) {
                    if (load_gate) {
                        rg0 = warp_reduce_sum<warp_size>(tmp_gate[u][0]);
                        rg1 = row1_ok ? warp_reduce_sum<warp_size>(tmp_gate[u][1]) : 0.0f;
                    }
                }
                if (threadIdx.x == 0) {
                    float * out = dst + slots[u]*stride_channel_dst + toks[u]*stride_col_dst + row0 + rb;
                    out[0] = apply_fusion_val(red0, rg0, row0 + rb);
                    if (row1_ok) {
                        out[1] = apply_fusion_val(red1, rg1, row0 + rb + 1);
                    }
                }
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, vgate, x_bias,
                         gate_bias, active_glu, glu_param0, glu_param1,
                         gate_value_scale, x_value_scale);
    }
}

template <ggml_type type>
static void mul_mat_vec_q_moe_q_exp_batched_launch(
        const void * vx, const void * vy, const int32_t * meta, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const int max_groups, const int warp_size, cudaStream_t stream) {
    const dim3 block_nums((nrows_x + 7) / 8, max_groups);
    const dim3 block_dims(warp_size, 2);
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if (has_fusion) {
        mul_mat_vec_q_moe_q_exp_batched<type, true><<<block_nums, block_dims, 0, stream>>>(
            vx, vy, meta, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst);
    } else {
        mul_mat_vec_q_moe_q_exp_batched<type, false><<<block_nums, block_dims, 0, stream>>>(
            vx, vy, meta, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst);
    }
}

// [TAG_MMID_GROUPED] grouped MoE kernel. Identical launch shape and per-warp
// structure to mul_mat_vec_q_moe (block (warp_size, tokens_per_group),
// c_rows_per_block rows per warp, same vec_dot sequence and warp reduction),
// so results are bit-exact vs that kernel. The only difference: warp w
// handles the expert-SORTED pair blockIdx.y*tokens_per_group + w instead
// of (slot = blockIdx.y, token = w). Pairs routed to the same expert are
// adjacent after sorting, so the warps of a block mostly share one expert and
// their concurrent weight reads are served once from DRAM, then from L1/L2.
// Weight traffic approaches (union of routed experts) instead of
// (n_expert_used x n_tokens) expert-matrix reads.
template <ggml_type type, int c_rows_per_block, bool has_fusion,
          bool fp3_packed24 = false, bool fp2_packed32 = false,
          int tokens_per_group = MMID_GROUPED_DEFAULT_TPG,
          bool fp2_prefetch = false>
__launch_bounds__(tokens_per_group*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_grouped(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ meta,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        const uint32_t np, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    GGML_UNUSED(vec_dot_q_cuda);
    static_assert(!fp3_packed24 || type == GGML_TYPE_Q3_0_ROCMFPX,
                  "packed FP3 grouped dispatch requires ROCmFP3 weights");
    static_assert(!fp2_packed32 || type == GGML_TYPE_Q2_0_ROCMFP2,
                  "packed FP2 grouped dispatch requires ROCmFP2 weights");

    const uint32_t p = blockIdx.y*tokens_per_group + threadIdx.y;
    if (p >= np) {
        return;
    }

    const int channel_x = meta[MMID_META_GE + p];
    const int tok       = meta[MMID_META_PT + p];
    const int slot      = meta[MMID_META_PS + p];

    const int row0             = c_rows_per_block*blockIdx.x;
    if ((uint32_t) row0 >= nrows_x) {
        return;
    }

    // [TAG_MMID_ADAPTIVE_K] dropped slot: contribute exact zeros (combine
    // weight is zeroed too, but dst must not hold garbage).
    if (channel_x < 0) {
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[slot*stride_channel_dst + tok*stride_col_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const uint32_t channel_y = fastmodulo((uint32_t) slot, nchannels_y);
    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + tok*stride_col_y;
    const int kbx_offset = channel_x*stride_channel_x + row0*stride_row_x;
    GGML_UNUSED_VARS(blocks_per_iter, kbx_offset);

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    ggml_glu_op active_glu;
    float glu_param0 = 0.0f;
    float glu_param1 = 0.0f;
    float gate_value_scale = 1.0f;
    float x_value_scale = 1.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_param0    = fusion.glu_param0;
        glu_param1    = fusion.glu_param1;
        gate_value_scale = fusion.gate_value_scale;
        x_value_scale = fusion.x_value_scale;
    }

    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    // ROCmFP2 on gfx1151: the per-expert kernel's prefetching loop, the same
    // terms in the same kbx order as the loop below (bit-identical).
    if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2 && !fp2_packed32 && fp2_prefetch) {
        mul_mat_vec_q_moe_fp2_prefetch<c_rows_per_block, has_fusion>(
            vx, vgate, use_gate, y, kbx_offset, stride_row_x, blocks_per_row_x, tmp, tmp_gate);
    } else if constexpr (type == GGML_TYPE_IQ4_NL) {
        mul_mat_vec_q_moe_iq4nl_cached_prefetch<c_rows_per_block, has_fusion>(
            vx, vgate, use_gate, y, kbx_offset, stride_row_x, blocks_per_row_x, tmp, tmp_gate,
            min(c_rows_per_block, (int) nrows_x - row0));
    } else {
        int row_kbx[c_rows_per_block];
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            const uint32_t ri = (uint32_t) (row0 + i);
            row_kbx[i] = channel_x*stride_channel_x + (ri < nrows_x ? ri : nrows_x - 1)*stride_row_x;
        }
        for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                if constexpr (fp2_packed32) {
                    tmp[i] += vec_dot_rocmfpx_fp2_q8_1_packed32(
                        vx, &y[kby],
                        row_kbx[i] + kbx, kqs);
                } else if constexpr (fp3_packed24) {
                    tmp[i] += vec_dot_rocmfpx_fp3_q8_1_packed24(
                        vx, &y[kby],
                        row_kbx[i] + kbx, kqs);
                } else {
                    tmp[i] += vec_dot_q_mmvq<type, false>(
                        vx, &y[kby],
                        row_kbx[i] + kbx, kqs);
                }
                if constexpr (has_fusion) {
                    if (use_gate) {
                        if constexpr (fp2_packed32) {
                            tmp_gate[i] += vec_dot_rocmfpx_fp2_q8_1_packed32(
                                vgate, &y[kby],
                                row_kbx[i] + kbx, kqs);
                        } else if constexpr (fp3_packed24) {
                            tmp_gate[i] += vec_dot_rocmfpx_fp3_q8_1_packed24(
                                vgate, &y[kby],
                                row_kbx[i] + kbx, kqs);
                        } else {
                            tmp_gate[i] += vec_dot_q_mmvq<type, false>(
                                vgate, &y[kby],
                                row_kbx[i] + kbx, kqs);
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            if (use_bias) {
                result += x_bias[channel_x*stride_channel_dst + row0 + threadIdx.x];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if (use_gate_bias) {
                    gate_value += gate_bias[channel_x*stride_channel_dst + row0 + threadIdx.x];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(
                            gate_value, result, glu_param0, glu_param1);
                        break;
                    case GGML_GLU_OP_SWIGLU_DS4:
                        if (gate_value_scale != 1.0f) {
                            gate_value *= gate_value_scale;
                        }
                        if (x_value_scale != 1.0f) {
                            result *= x_value_scale;
                        }
                        result = ggml_cuda_op_swiglu_ds4_single(
                            gate_value, result, glu_param0);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[slot*stride_channel_dst + tok*stride_col_dst + row0 + threadIdx.x] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, vgate, x_bias,
                         gate_bias, active_glu, glu_param0, glu_param1,
                         gate_value_scale, x_value_scale, tmp_gate);
    }
}

void ggml_cuda_mmid_group_prep(
        int32_t * ids, int32_t * meta,
        int n_slots, int n_tok, int ids_stride,
        float * gate_w, int gate_w_stride, float gate_tau,
        int prep_threads, cudaStream_t stream) {
    mmid_group_prep<<<1, prep_threads, 0, stream>>>(
        ids, meta, n_slots, n_tok, ids_stride,
        gate_w, gate_w_stride, gate_tau);
    CUDA_CHECK(cudaGetLastError());
}

#if defined(GGML_USE_HIP)
template <ggml_type type, int c_rows_per_wave, int c_warp_groups, int c_m_chunk, bool has_fusion>
__launch_bounds__(c_warp_groups*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_k_exp_batched(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ meta,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst) {
    static_assert(type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K,
                  "exp_batched K-quant kernel only supports Q2_K, Q4_K, Q5_K, Q6_K");
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const int g = (int) blockIdx.y;
    const int ng = meta[MMID_META_NG];
    if (g >= ng) {
        return;
    }

    const int row0 = (int) (blockIdx.x * (c_rows_per_wave * c_warp_groups) + threadIdx.y * c_rows_per_wave);
    if ((uint32_t) row0 >= nrows_x) {
        return;
    }

    const int s0 = meta[MMID_META_GS + g];
    const int s1 = meta[MMID_META_GS + g + 1];
    const int channel_x = meta[MMID_META_GE + s0];

    if (channel_x < 0) {
        if (threadIdx.x < c_rows_per_wave && (uint32_t) (row0 + threadIdx.x) < nrows_x) {
            for (int p = s0; p < s1; ++p) {
                const int tok  = meta[MMID_META_PT + p];
                const int slot = meta[MMID_META_PS + p];
                dst[slot*stride_channel_dst + tok*stride_col_dst + row0 + threadIdx.x] = 0.0f;
            }
        }
        return;
    }

    const int blocks_per_row_x = ncols_x / qk;
    const int kbx_offset = channel_x*stride_channel_x + row0*stride_row_x;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    ggml_glu_op active_glu = GGML_GLU_OP_SWIGLU;
    float glu_param0 = 0.0f;
    float glu_param1 = 0.0f;
    float gate_value_scale = 1.0f;
    float x_value_scale = 1.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_param0    = fusion.glu_param0;
        glu_param1    = fusion.glu_param1;
        gate_value_scale = fusion.gate_value_scale;
        x_value_scale = fusion.x_value_scale;
    }

    auto apply_fusion_val = [&](float result, float gate_val, int r_idx) -> float {
        if constexpr (has_fusion) {
            if (use_bias) {
                result += x_bias[channel_x*stride_channel_dst + r_idx];
            }
            if (use_gate) {
                float gv = gate_val;
                if (use_gate_bias) {
                    gv += gate_bias[channel_x*stride_channel_dst + r_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gv);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gv);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gv, result, glu_param0, glu_param1);
                        break;
                    case GGML_GLU_OP_SWIGLU_DS4:
                        if (gate_value_scale != 1.0f) gv *= gate_value_scale;
                        if (x_value_scale != 1.0f) result *= x_value_scale;
                        result = ggml_cuda_op_swiglu_ds4_single(gv, result, glu_param0);
                        break;
                    default:
                        result = result * gv;
                        break;
                }
            }
        }
        return result;
    };

    const bool load_gate = has_fusion && use_gate;
    for (int p0 = s0; p0 < s1; p0 += c_m_chunk) {
        const int m_this = (s1 - p0 < c_m_chunk) ? (s1 - p0) : c_m_chunk;
        const block_q8_1 * y_ptrs[c_m_chunk];
        int toks[c_m_chunk];
        int slots[c_m_chunk];
#pragma unroll
        for (int u = 0; u < c_m_chunk; ++u) {
            if (u < m_this) {
                const int tok  = meta[MMID_META_PT + p0 + u];
                const int slot = meta[MMID_META_PS + p0 + u];
                const uint32_t channel_y = fastmodulo((uint32_t) slot, nchannels_y);
                y_ptrs[u] = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + tok*stride_col_y;
                toks[u]   = tok;
                slots[u]  = slot;
            } else {
                y_ptrs[u] = nullptr;
                toks[u]   = 0;
                slots[u]  = 0;
            }
        }

        float tmp[c_m_chunk][c_rows_per_wave] = {{0.0f}};
        float tmp_gate[has_fusion ? c_m_chunk : 1][has_fusion ? c_rows_per_wave : 1] = {{0.0f}};

        if constexpr (type == GGML_TYPE_Q2_K) {
            const int iqs = vdr * (threadIdx.x % (qi/vdr));
            const int bq8_offset = QR2_K * (iqs / QI8_1);
            const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1/2);
            const int q8_iqs = iqs % QI8_1;
            const block_q2_K * x_base = (const block_q2_K *) vx + kbx_offset;
            const block_q2_K * g_base = load_gate ? (const block_q2_K *) vgate + kbx_offset : x_base;

            for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                int     vx_q[c_rows_per_wave];
                uint8_t scx[c_rows_per_wave][QR2_K];
                half2   dmx[c_rows_per_wave];
                int     vg_q[has_fusion ? c_rows_per_wave : 1];
                uint8_t scg[has_fusion ? c_rows_per_wave : 1][QR2_K];
                half2   dmg[has_fusion ? c_rows_per_wave : 1];

#pragma unroll
                for (int r = 0; r < c_rows_per_wave; ++r) {
                    const block_q2_K * bx = x_base + r*stride_row_x + kbx;
                    vx_q[r] = get_int_b4(bx->qs, iqs);
                    const uint8_t * sptr = bx->scales + scale_offset;
#pragma unroll
                    for (int i = 0; i < QR2_K; ++i) {
                        scx[r][i] = sptr[2*i];
                    }
                    dmx[r] = bx->dm;
                    if constexpr (has_fusion) {
                        if (load_gate) {
                            const block_q2_K * bg = g_base + r*stride_row_x + kbx;
                            vg_q[r] = get_int_b4(bg->qs, iqs);
                            const uint8_t * gsptr = bg->scales + scale_offset;
#pragma unroll
                            for (int i = 0; i < QR2_K; ++i) {
                                scg[r][i] = gsptr[2*i];
                            }
                            dmg[r] = bg->dm;
                        }
                    }
                }

                for (int u = 0; u < m_this; ++u) {
                    const block_q8_1 * by = y_ptrs[u] + kbx*(qk/QK8_1) + bq8_offset;
                    int   uq[QR2_K];
                    float d8[QR2_K];
#pragma unroll
                    for (int i = 0; i < QR2_K; ++i) {
                        uq[i] = get_int_b4(by[i].qs, q8_iqs);
                        d8[i] = __low2float(by[i].ds);
                    }
#pragma unroll
                    for (int r = 0; r < c_rows_per_wave; ++r) {
                        float sumf_d = 0.0f;
                        float sumf_m = 0.0f;
#pragma unroll
                        for (int i = 0; i < QR2_K; ++i) {
                            const int sc = scx[r][i];
                            const int vi = (vx_q[r] >> (2*i)) & 0x03030303;
                            sumf_d += d8[i] * (ggml_cuda_dp4a(vi, uq[i], 0) * (sc & 0xF));
                            int m = sc >> 4;
                            m |= m << 8;
                            m |= m << 16;
                            sumf_m += d8[i] * ggml_cuda_dp4a(m, uq[i], 0);
                        }
                        const float2 dm2f = __half22float2(dmx[r]);
                        tmp[u][r] += dm2f.x*sumf_d - dm2f.y*sumf_m;
                        if constexpr (has_fusion) {
                            if (load_gate) {
                                float gsumf_d = 0.0f;
                                float gsumf_m = 0.0f;
#pragma unroll
                                for (int i = 0; i < QR2_K; ++i) {
                                    const int sc = scg[r][i];
                                    const int vi = (vg_q[r] >> (2*i)) & 0x03030303;
                                    gsumf_d += d8[i] * (ggml_cuda_dp4a(vi, uq[i], 0) * (sc & 0xF));
                                    int m = sc >> 4;
                                    m |= m << 8;
                                    m |= m << 16;
                                    gsumf_m += d8[i] * ggml_cuda_dp4a(m, uq[i], 0);
                                }
                                const float2 gdm2f = __half22float2(dmg[r]);
                                tmp_gate[u][r] += gdm2f.x*gsumf_d - gdm2f.y*gsumf_m;
                            }
                        }
                    }
                }
            }
        } else if constexpr (type == GGML_TYPE_Q4_K) {
            const int iqs = vdr * (threadIdx.x % (qi/vdr));
            const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
            const int q4_byte = 16*bq8_offset + 4*((iqs/2) % 4);
            const int q8_word = (iqs/2) % 4;
            const int j_sc = bq8_offset / 2;
            const block_q4_K * x_base = (const block_q4_K *) vx + kbx_offset;
            const block_q4_K * g_base = load_gate ? (const block_q4_K *) vgate + kbx_offset : x_base;

            for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                int      v0x[c_rows_per_wave][QR4_K];
                int      v1x[c_rows_per_wave][QR4_K];
                uint16_t aux_x[c_rows_per_wave][2];
                float2   dmx[c_rows_per_wave];
                int      v0g[has_fusion ? c_rows_per_wave : 1][QR4_K];
                int      v1g[has_fusion ? c_rows_per_wave : 1][QR4_K];
                uint16_t aux_g[has_fusion ? c_rows_per_wave : 1][2];
                float2   dmg[has_fusion ? c_rows_per_wave : 1];

#pragma unroll
                for (int r = 0; r < c_rows_per_wave; ++r) {
                    const block_q4_K * bx = x_base + r*stride_row_x + kbx;
                    const int * q4 = (const int *) (bx->qs + q4_byte);
                    const uint4 hdr = *reinterpret_cast<const uint4 *>(bx);
                    const int q0 = q4[0], q1 = q4[4];
                    dmx[r] = __half22float2(mmvq_u32_to_half2(hdr.x));
#pragma unroll
                    for (int i = 0; i < QR4_K; ++i) {
                        v0x[r][i] = (q0 >> (4*i)) & 0x0F0F0F0F;
                        v1x[r][i] = (q1 >> (4*i)) & 0x0F0F0F0F;
                    }
                    {
                        const int sh = (j_sc & 1) << 4;
                        const uint32_t w0 = (hdr.y >> sh) & 0xFFFFu;
                        const uint32_t w1 = (hdr.z >> sh) & 0xFFFFu;
                        const uint32_t w2 = (hdr.w >> sh) & 0xFFFFu;
                        const uint32_t mask_lo = -(uint32_t)(j_sc < 2);
                        aux_x[r][0] = (uint16_t) ((mask_lo & (w0 & 0x3f3fu)) | (~mask_lo & ((w2 & 0x0f0fu) | ((w0 & 0xc0c0u) >> 2))));
                        aux_x[r][1] = (uint16_t) ((mask_lo & (w1 & 0x3f3fu)) | (~mask_lo & (((w2 >> 4) & 0x0f0fu) | ((w1 & 0xc0c0u) >> 2))));
                    }
                    if constexpr (has_fusion) {
                        if (load_gate) {
                            const block_q4_K * bg = g_base + r*stride_row_x + kbx;
                            const int * g4 = (const int *) (bg->qs + q4_byte);
                            const uint4 ghdr = *reinterpret_cast<const uint4 *>(bg);
                            const int g0 = g4[0], g1 = g4[4];
                            dmg[r] = __half22float2(mmvq_u32_to_half2(ghdr.x));
#pragma unroll
                            for (int i = 0; i < QR4_K; ++i) {
                                v0g[r][i] = (g0 >> (4*i)) & 0x0F0F0F0F;
                                v1g[r][i] = (g1 >> (4*i)) & 0x0F0F0F0F;
                            }
                            {
                                const int sh = (j_sc & 1) << 4;
                                const uint32_t w0 = (ghdr.y >> sh) & 0xFFFFu;
                                const uint32_t w1 = (ghdr.z >> sh) & 0xFFFFu;
                                const uint32_t w2 = (ghdr.w >> sh) & 0xFFFFu;
                                const uint32_t mask_lo = -(uint32_t)(j_sc < 2);
                                aux_g[r][0] = (uint16_t) ((mask_lo & (w0 & 0x3f3fu)) | (~mask_lo & ((w2 & 0x0f0fu) | ((w0 & 0xc0c0u) >> 2))));
                                aux_g[r][1] = (uint16_t) ((mask_lo & (w1 & 0x3f3fu)) | (~mask_lo & (((w2 >> 4) & 0x0f0fu) | ((w1 & 0xc0c0u) >> 2))));
                            }
                        }
                    }
                }

                for (int u = 0; u < m_this; ++u) {
                    const block_q8_1 * by = y_ptrs[u] + kbx*(qk/QK8_1) + bq8_offset;
                    int   yq[2*QR4_K];
                    float d8[QR4_K];
                    int   dot2[QR4_K];
#pragma unroll
                    for (int i = 0; i < QR4_K; ++i) {
                        d8[i] = __low2float(by[i].ds);
                        const int * q8 = (const int *) by[i].qs + q8_word;
                        yq[2*i + 0] = q8[0];
                        yq[2*i + 1] = q8[4];
                        dot2[i] = ggml_cuda_dp4a(0x01010101, yq[2*i + 1], ggml_cuda_dp4a(0x01010101, yq[2*i + 0], 0));
                    }
                    {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#pragma unroll
                    for (int r = 0; r < c_rows_per_wave; ++r) {
                        const uint8_t * sc = (const uint8_t *) aux_x[r];
                        const uint8_t * m  = sc + 2;
                        float sd = 0.0f, sm = 0.0f;
#pragma unroll
                        for (int i = 0; i < QR4_K; ++i) {
                            const int dot1 = ggml_cuda_dp4a(v1x[r][i], yq[2*i + 1], ggml_cuda_dp4a(v0x[r][i], yq[2*i + 0], 0));
                            sd = mmvq_fma_rn(d8[i], (float)(dot1 * sc[i]), sd);
                            sm = mmvq_fma_rn(d8[i], (float)(dot2[i] * m[i]), sm);
                        }
                        tmp[u][r] += mmvq_fma_rn(dmx[r].x, sd, -(dmx[r].y * sm));
                        if constexpr (has_fusion) {
                            if (load_gate) {
                                const uint8_t * scg = (const uint8_t *) aux_g[r];
                                const uint8_t * mg  = scg + 2;
                                float sdg = 0.0f, smg = 0.0f;
#pragma unroll
                                for (int i = 0; i < QR4_K; ++i) {
                                    const int dot1g = ggml_cuda_dp4a(v1g[r][i], yq[2*i + 1], ggml_cuda_dp4a(v0g[r][i], yq[2*i + 0], 0));
                                    sdg = mmvq_fma_rn(d8[i], (float)(dot1g * scg[i]), sdg);
                                    smg = mmvq_fma_rn(d8[i], (float)(dot2[i] * mg[i]), smg);
                                }
                                tmp_gate[u][r] += mmvq_fma_rn(dmg[r].x, sdg, -(dmg[r].y * smg));
                            }
                        }
                    }
                    }
                }
            }
        } else if constexpr (type == GGML_TYPE_Q5_K) {
            const int iqs = vdr * (threadIdx.x % (qi/vdr));
            const int bq8_offset = QR5_K * ((iqs/2) / (QI8_1/2));
            const int q5_byte = 16*bq8_offset + 4*((iqs/2) % 4);
            const int q8_word = (iqs/2) % 4;
            const int j_sc = bq8_offset / 2;
            const block_q5_K * x_base = (const block_q5_K *) vx + kbx_offset;
            const block_q5_K * g_base = load_gate ? (const block_q5_K *) vgate + kbx_offset : x_base;

            for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                int      v0x[c_rows_per_wave][QR5_K];
                int      v1x[c_rows_per_wave][QR5_K];
                uint16_t aux_x[c_rows_per_wave][2];
                float2   dmx[c_rows_per_wave];
                int      v0g[has_fusion ? c_rows_per_wave : 1][QR5_K];
                int      v1g[has_fusion ? c_rows_per_wave : 1][QR5_K];
                uint16_t aux_g[has_fusion ? c_rows_per_wave : 1][2];
                float2   dmg[has_fusion ? c_rows_per_wave : 1];

#pragma unroll
                for (int r = 0; r < c_rows_per_wave; ++r) {
                    const block_q5_K * bx = x_base + r*stride_row_x + kbx;
                    const int * ql = (const int *) (bx->qs + q5_byte);
                    const int * qh = (const int *) (bx->qh + 4*q8_word);
                    const uint4 hdr = *reinterpret_cast<const uint4 *>(bx);
                    const int vl0 = ql[0], vl1 = ql[4];
                    const int vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;
                    dmx[r] = __half22float2(mmvq_u32_to_half2(hdr.x));
#pragma unroll
                    for (int i = 0; i < QR5_K; ++i) {
                        v0x[r][i] = ((vl0 >> (4*i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
                        v1x[r][i] = ((vl1 >> (4*i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
                    }
                    {
                        const int sh = (j_sc & 1) << 4;
                        const uint32_t w0 = (hdr.y >> sh) & 0xFFFFu;
                        const uint32_t w1 = (hdr.z >> sh) & 0xFFFFu;
                        const uint32_t w2 = (hdr.w >> sh) & 0xFFFFu;
                        const uint32_t mask_lo = -(uint32_t)(j_sc < 2);
                        aux_x[r][0] = (uint16_t) ((mask_lo & (w0 & 0x3f3fu)) | (~mask_lo & ((w2 & 0x0f0fu) | ((w0 & 0xc0c0u) >> 2))));
                        aux_x[r][1] = (uint16_t) ((mask_lo & (w1 & 0x3f3fu)) | (~mask_lo & (((w2 >> 4) & 0x0f0fu) | ((w1 & 0xc0c0u) >> 2))));
                    }
                    if constexpr (has_fusion) {
                        if (load_gate) {
                            const block_q5_K * bg = g_base + r*stride_row_x + kbx;
                            const int * gl = (const int *) (bg->qs + q5_byte);
                            const int * gh = (const int *) (bg->qh + 4*q8_word);
                            const uint4 ghdr = *reinterpret_cast<const uint4 *>(bg);
                            const int gl0 = gl[0], gl1 = gl[4];
                            const int gh0 = gh[0] >> bq8_offset, gh1 = gh[4] >> bq8_offset;
                            dmg[r] = __half22float2(mmvq_u32_to_half2(ghdr.x));
#pragma unroll
                            for (int i = 0; i < QR5_K; ++i) {
                                v0g[r][i] = ((gl0 >> (4*i)) & 0x0F0F0F0F) | (((gh0 >> i) << 4) & 0x10101010);
                                v1g[r][i] = ((gl1 >> (4*i)) & 0x0F0F0F0F) | (((gh1 >> i) << 4) & 0x10101010);
                            }
                            {
                                const int sh = (j_sc & 1) << 4;
                                const uint32_t w0 = (ghdr.y >> sh) & 0xFFFFu;
                                const uint32_t w1 = (ghdr.z >> sh) & 0xFFFFu;
                                const uint32_t w2 = (ghdr.w >> sh) & 0xFFFFu;
                                const uint32_t mask_lo = -(uint32_t)(j_sc < 2);
                                aux_g[r][0] = (uint16_t) ((mask_lo & (w0 & 0x3f3fu)) | (~mask_lo & ((w2 & 0x0f0fu) | ((w0 & 0xc0c0u) >> 2))));
                                aux_g[r][1] = (uint16_t) ((mask_lo & (w1 & 0x3f3fu)) | (~mask_lo & (((w2 >> 4) & 0x0f0fu) | ((w1 & 0xc0c0u) >> 2))));
                            }
                        }
                    }
                }

                for (int u = 0; u < m_this; ++u) {
                    const block_q8_1 * by = y_ptrs[u] + kbx*(qk/QK8_1) + bq8_offset;
                    int   yq[2*QR5_K];
                    float d8[QR5_K];
                    int   dot2[QR5_K];
#pragma unroll
                    for (int i = 0; i < QR5_K; ++i) {
                        d8[i] = __low2float(by[i].ds);
                        const int * q8 = (const int *) by[i].qs + q8_word;
                        yq[2*i + 0] = q8[0];
                        yq[2*i + 1] = q8[4];
                        dot2[i] = ggml_cuda_dp4a(0x01010101, yq[2*i + 0], ggml_cuda_dp4a(0x01010101, yq[2*i + 1], 0));
                    }
                    {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#pragma unroll
                    for (int r = 0; r < c_rows_per_wave; ++r) {
                        const uint8_t * sc = (const uint8_t *) aux_x[r];
                        const uint8_t * m  = sc + 2;
                        float sd = 0.0f, sm = 0.0f;
#pragma unroll
                        for (int i = 0; i < QR5_K; ++i) {
                            const int dot1 = ggml_cuda_dp4a(v0x[r][i], yq[2*i + 0], ggml_cuda_dp4a(v1x[r][i], yq[2*i + 1], 0));
                            sd = mmvq_fma_rn(d8[i], (float)(dot1 * sc[i]), sd);
                            sm = mmvq_fma_rn(d8[i], (float)(dot2[i] * m[i]), sm);
                        }
                        tmp[u][r] += mmvq_fma_rn(dmx[r].x, sd, -(dmx[r].y * sm));
                        if constexpr (has_fusion) {
                            if (load_gate) {
                                const uint8_t * scg = (const uint8_t *) aux_g[r];
                                const uint8_t * mg  = scg + 2;
                                float sdg = 0.0f, smg = 0.0f;
#pragma unroll
                                for (int i = 0; i < QR5_K; ++i) {
                                    const int dot1g = ggml_cuda_dp4a(v0g[r][i], yq[2*i + 0], ggml_cuda_dp4a(v1g[r][i], yq[2*i + 1], 0));
                                    sdg = mmvq_fma_rn(d8[i], (float)(dot1g * scg[i]), sdg);
                                    smg = mmvq_fma_rn(d8[i], (float)(dot2[i] * mg[i]), smg);
                                }
                                tmp_gate[u][r] += mmvq_fma_rn(dmg[r].x, sdg, -(dmg[r].y * smg));
                            }
                        }
                    }
                    }
                }
            }
        } else {
            const int iqs = threadIdx.x;
            const int bq8_offset   = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
            const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
            const int vh_shift     = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));
            const int qh_idx       = (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4);
            const int qs_idx       = iqs % QI8_1;
            const block_q6_K * x_base = (const block_q6_K *) vx + kbx_offset;
            const block_q6_K * g_base = load_gate ? (const block_q6_K *) vgate + kbx_offset : x_base;

            if (!has_fusion && blocks_per_row_x == 2) {
                int   vix0[c_rows_per_wave][QR6_K], vix1[c_rows_per_wave][QR6_K];
                int   scx0[c_rows_per_wave][QR6_K], scx1[c_rows_per_wave][QR6_K];
                float dx0[c_rows_per_wave],         dx1[c_rows_per_wave];
#pragma unroll
                for (int r = 0; r < c_rows_per_wave; ++r) {
                    const block_q6_K * bx0 = x_base + r*stride_row_x + 0;
                    const block_q6_K * bx1 = x_base + r*stride_row_x + 1;
                    const int vl0 = get_int_b2(bx0->ql, iqs);
                    const int vh0 = get_int_b2(bx0->qh, qh_idx) >> vh_shift;
                    scx0[r][0] = bx0->scales[scale_offset + 0];
                    scx0[r][1] = bx0->scales[scale_offset + 4];
                    dx0[r]     = __half2float(bx0->d);
                    const int vl1 = get_int_b2(bx1->ql, iqs);
                    const int vh1 = get_int_b2(bx1->qh, qh_idx) >> vh_shift;
                    scx1[r][0] = bx1->scales[scale_offset + 0];
                    scx1[r][1] = bx1->scales[scale_offset + 4];
                    dx1[r]     = __half2float(bx1->d);
#pragma unroll
                    for (int i = 0; i < QR6_K; ++i) {
                        const int vil0 = (vl0 >> (4*i)) & 0x0F0F0F0F;
                        const int vih0 = ((vh0 >> (4*i)) << 4) & 0x30303030;
                        const int vil1 = (vl1 >> (4*i)) & 0x0F0F0F0F;
                        const int vih1 = ((vh1 >> (4*i)) << 4) & 0x30303030;
#if defined(GGML_USE_HIP)
                        vix0[r][i] = vil0 | vih0;
                        vix1[r][i] = vil1 | vih1;
#else
                        vix0[r][i] = __vsubss4((vil0 | vih0), 0x20202020);
                        vix1[r][i] = __vsubss4((vil1 | vih1), 0x20202020);
#endif
                    }
                }
                for (int u = 0; u < m_this; ++u) {
                    const block_q8_1 * by0 = y_ptrs[u] + bq8_offset;
                    const block_q8_1 * by1 = y_ptrs[u] + (qk/QK8_1) + bq8_offset;
                    int   yq0[QR6_K], yq1[QR6_K];
                    float d80[QR6_K], d81[QR6_K];
#if defined(GGML_USE_HIP)
                    int   n32_0[QR6_K], n32_1[QR6_K];
#endif
#pragma unroll
                    for (int i = 0; i < QR6_K; ++i) {
                        yq0[i] = get_int_b4(by0[2*i].qs, qs_idx);
                        d80[i] = __low2float(by0[2*i].ds);
                        yq1[i] = get_int_b4(by1[2*i].qs, qs_idx);
                        d81[i] = __low2float(by1[2*i].ds);
#if defined(GGML_USE_HIP)
                        n32_0[i] = ggml_cuda_dp4a((int) 0xE0E0E0E0u, yq0[i], 0);
                        n32_1[i] = ggml_cuda_dp4a((int) 0xE0E0E0E0u, yq1[i], 0);
#endif
                    }
                    {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#pragma unroll
                    for (int r = 0; r < c_rows_per_wave; ++r) {
                        float sumf0 = 0.0f;
                        float sumf1 = 0.0f;
#pragma unroll
                        for (int i = 0; i < QR6_K; ++i) {
#if defined(GGML_USE_HIP)
                            const int dot0 = ggml_cuda_dp4a(vix0[r][i], yq0[i], n32_0[i]);
                            const int dot1 = ggml_cuda_dp4a(vix1[r][i], yq1[i], n32_1[i]);
#else
                            const int dot0 = ggml_cuda_dp4a(vix0[r][i], yq0[i], 0);
                            const int dot1 = ggml_cuda_dp4a(vix1[r][i], yq1[i], 0);
#endif
                            sumf0 = mmvq_fma_rn(d80[i], (float)(dot0 * scx0[r][i]), sumf0);
                            sumf1 = mmvq_fma_rn(d81[i], (float)(dot1 * scx1[r][i]), sumf1);
                        }
                        tmp[u][r] = mmvq_fma_rn(dx0[r], sumf0, tmp[u][r]);
                        tmp[u][r] = mmvq_fma_rn(dx1[r], sumf1, tmp[u][r]);
                    }
                    }
                }
            } else {
            for (int kbx = 0; kbx < blocks_per_row_x; ++kbx) {
                int   vix[c_rows_per_wave][QR6_K];
                int   scx[c_rows_per_wave][QR6_K];
                float dx[c_rows_per_wave];
                int   vig[has_fusion ? c_rows_per_wave : 1][QR6_K];
                int   scg[has_fusion ? c_rows_per_wave : 1][QR6_K];
                float dg[has_fusion ? c_rows_per_wave : 1];

#pragma unroll
                for (int r = 0; r < c_rows_per_wave; ++r) {
                    const block_q6_K * bx = x_base + r*stride_row_x + kbx;
                    const int vl = get_int_b2(bx->ql, iqs);
                    const int vh = get_int_b2(bx->qh, qh_idx) >> vh_shift;
                    scx[r][0] = bx->scales[scale_offset + 0];
                    scx[r][1] = bx->scales[scale_offset + 4];
                    dx[r]     = __half2float(bx->d);
#pragma unroll
                    for (int i = 0; i < QR6_K; ++i) {
                        const int vil = (vl >> (4*i)) & 0x0F0F0F0F;
                        const int vih = ((vh >> (4*i)) << 4) & 0x30303030;
#if defined(GGML_USE_HIP)
                        vix[r][i] = vil | vih;
#else
                        vix[r][i] = __vsubss4((vil | vih), 0x20202020);
#endif
                    }
                    if constexpr (has_fusion) {
                        if (load_gate) {
                            const block_q6_K * bg = g_base + r*stride_row_x + kbx;
                            const int gl = get_int_b2(bg->ql, iqs);
                            const int gh = get_int_b2(bg->qh, qh_idx) >> vh_shift;
                            scg[r][0] = bg->scales[scale_offset + 0];
                            scg[r][1] = bg->scales[scale_offset + 4];
                            dg[r]     = __half2float(bg->d);
#pragma unroll
                            for (int i = 0; i < QR6_K; ++i) {
                                const int gil = (gl >> (4*i)) & 0x0F0F0F0F;
                                const int gih = ((gh >> (4*i)) << 4) & 0x30303030;
#if defined(GGML_USE_HIP)
                                vig[r][i] = gil | gih;
#else
                                vig[r][i] = __vsubss4((gil | gih), 0x20202020);
#endif
                            }
                        }
                    }
                }

                for (int u = 0; u < m_this; ++u) {
                    const block_q8_1 * by = y_ptrs[u] + kbx*(qk/QK8_1) + bq8_offset;
                    int   yq[QR6_K];
                    float d8[QR6_K];
#if defined(GGML_USE_HIP)
                    int   n32[QR6_K];
#endif
#pragma unroll
                    for (int i = 0; i < QR6_K; ++i) {
                        yq[i] = get_int_b4(by[2*i].qs, qs_idx);
                        d8[i] = __low2float(by[2*i].ds);
#if defined(GGML_USE_HIP)
                        n32[i] = ggml_cuda_dp4a((int) 0xE0E0E0E0u, yq[i], 0);
#endif
                    }
                    {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#pragma unroll
                    for (int r = 0; r < c_rows_per_wave; ++r) {
                        float sumf = 0.0f;
#pragma unroll
                        for (int i = 0; i < QR6_K; ++i) {
#if defined(GGML_USE_HIP)
                            const int dot_q = ggml_cuda_dp4a(vix[r][i], yq[i], n32[i]);
#else
                            const int dot_q = ggml_cuda_dp4a(vix[r][i], yq[i], 0);
#endif
                            sumf = mmvq_fma_rn(d8[i], (float)(dot_q * scx[r][i]), sumf);
                        }
                        tmp[u][r] = mmvq_fma_rn(dx[r], sumf, tmp[u][r]);
                        if constexpr (has_fusion) {
                            if (load_gate) {
                                float sumfg = 0.0f;
#pragma unroll
                                for (int i = 0; i < QR6_K; ++i) {
#if defined(GGML_USE_HIP)
                                    const int dot_g = ggml_cuda_dp4a(vig[r][i], yq[i], n32[i]);
#else
                                    const int dot_g = ggml_cuda_dp4a(vig[r][i], yq[i], 0);
#endif
                                    sumfg = mmvq_fma_rn(d8[i], (float)(dot_g * scg[r][i]), sumfg);
                                }
                                tmp_gate[u][r] = mmvq_fma_rn(dg[r], sumfg, tmp_gate[u][r]);
                            }
                        }
                    }
                    }
                }
            }
            }
        }

        for (int u = 0; u < m_this; ++u) {
            float red[c_rows_per_wave];
            float rg[c_rows_per_wave];
#pragma unroll
            for (int r = 0; r < c_rows_per_wave; ++r) {
                red[r] = warp_reduce_sum<warp_size>(tmp[u][r]);
                if constexpr (has_fusion) {
                    rg[r] = load_gate ? warp_reduce_sum<warp_size>(tmp_gate[u][r]) : 0.0f;
                } else {
                    rg[r] = 0.0f;
                }
            }
            if (threadIdx.x < c_rows_per_wave && (uint32_t) (row0 + threadIdx.x) < nrows_x) {
                const int r_idx = row0 + (int) threadIdx.x;
                dst[slots[u]*stride_channel_dst + toks[u]*stride_col_dst + r_idx] =
                    apply_fusion_val(red[threadIdx.x], rg[threadIdx.x], r_idx);
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, vgate, x_bias,
                         gate_bias, active_glu, glu_param0, glu_param1,
                         gate_value_scale, x_value_scale);
    }
}

template <ggml_type type, int c_rows_per_wave, int c_warp_groups, int c_m_chunk>
static void mul_mat_vec_q_moe_k_exp_batched_launch_cfg(
        const void * vx, const void * vy, const int32_t * meta, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const int max_groups, const int warp_size, cudaStream_t stream) {
    constexpr int rows_per_block = c_rows_per_wave * c_warp_groups;
    const dim3 block_nums((nrows_x + rows_per_block - 1) / rows_per_block, max_groups);
    const dim3 block_dims(warp_size, c_warp_groups);
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if (has_fusion) {
        mul_mat_vec_q_moe_k_exp_batched<type, c_rows_per_wave, c_warp_groups, c_m_chunk, true><<<block_nums, block_dims, 0, stream>>>(
            vx, vy, meta, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst);
    } else {
        mul_mat_vec_q_moe_k_exp_batched<type, c_rows_per_wave, c_warp_groups, c_m_chunk, false><<<block_nums, block_dims, 0, stream>>>(
            vx, vy, meta, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst);
    }
}

template <ggml_type type>
static bool mul_mat_vec_q_moe_k_exp_batched_launch(
        const void * vx, const void * vy, const int32_t * meta, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const int max_groups, const int warp_size, cudaStream_t stream) {
    if (nrows_x % 2 != 0) return false;
    mul_mat_vec_q_moe_k_exp_batched_launch_cfg<type, 2, 2, 4>(
        vx, vy, meta, fusion, dst, ncols_x, nchannels_y, nrows_x,
        stride_row_x, stride_col_y, stride_col_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst,
        max_groups, warp_size, stream);
    return true;
}
#endif // defined(GGML_USE_HIP)

template <ggml_type type, bool fp3_packed24 = false,
          bool fp2_packed32 = false,
          int tokens_per_group = MMID_GROUPED_DEFAULT_TPG,
          bool fp2_prefetch = false>
static void mul_mat_vec_q_moe_grouped_launch(
        const void * vx, const void * vy, const int32_t * meta, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const int np, const int warp_size, cudaStream_t stream) {

    constexpr int rows_per_block = 4;
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1)/rows_per_block;
    const dim3 block_nums(
        nblocks_rows, (np + tokens_per_group - 1)/tokens_per_group);
    const dim3 block_dims(warp_size, tokens_per_group);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if constexpr (type == GGML_TYPE_IQ4_NL) {
        if (warp_size == 32 && (nrows_x % 2) == 0) {
            constexpr int rpb2 = 2;
            const dim3 bnums2((nrows_x + rpb2 - 1)/rpb2, (np + tokens_per_group - 1)/tokens_per_group);
            if (has_fusion) {
                mul_mat_vec_q_moe_grouped<
                    type, rpb2, true, fp3_packed24, fp2_packed32,
                    tokens_per_group, fp2_prefetch>
                    <<<bnums2, block_dims, 0, stream>>>(
                        vx, vy, meta, fusion, dst, (uint32_t) np, ncols_x,
                        nchannels_y, nrows_x, stride_row_x, stride_col_y,
                        stride_col_dst, stride_channel_x, stride_channel_y,
                        stride_channel_dst);
            } else {
                mul_mat_vec_q_moe_grouped<
                    type, rpb2, false, fp3_packed24, fp2_packed32,
                    tokens_per_group, fp2_prefetch>
                    <<<bnums2, block_dims, 0, stream>>>(
                        vx, vy, meta, fusion, dst, (uint32_t) np, ncols_x,
                        nchannels_y, nrows_x, stride_row_x, stride_col_y,
                        stride_col_dst, stride_channel_x, stride_channel_y,
                        stride_channel_dst);
            }
            return;
        }
    }
    if (has_fusion) {
        if constexpr (!fp3_packed24 && !fp2_packed32 && !fp2_prefetch) {
            if (nrows_x <= 1024 && nrows_x % 2 == 0) {
                constexpr int rpb2 = 2;
                const dim3 bnums2((nrows_x + rpb2 - 1)/rpb2, (np + tokens_per_group - 1)/tokens_per_group);
                mul_mat_vec_q_moe_grouped<
                    type, rpb2, true, fp3_packed24, fp2_packed32,
                    tokens_per_group, fp2_prefetch>
                    <<<bnums2, block_dims, 0, stream>>>(
                        vx, vy, meta, fusion, dst, (uint32_t) np, ncols_x,
                        nchannels_y, nrows_x, stride_row_x, stride_col_y,
                        stride_col_dst, stride_channel_x, stride_channel_y,
                        stride_channel_dst);
                return;
            }
        }
        mul_mat_vec_q_moe_grouped<
            type, rows_per_block, true, fp3_packed24, fp2_packed32,
            tokens_per_group, fp2_prefetch>
            <<<block_nums, block_dims, 0, stream>>>(
                vx, vy, meta, fusion, dst, (uint32_t) np, ncols_x,
                nchannels_y, nrows_x, stride_row_x, stride_col_y,
                stride_col_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst);
    } else {
        mul_mat_vec_q_moe_grouped<
            type, rows_per_block, false, fp3_packed24, fp2_packed32,
            tokens_per_group, fp2_prefetch>
            <<<block_nums, block_dims, 0, stream>>>(
                vx, vy, meta, fusion, dst, (uint32_t) np, ncols_x,
                nchannels_y, nrows_x, stride_row_x, stride_col_y,
                stride_col_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst);
    }
}

bool ggml_cuda_mul_mat_vec_q_grouped_dispatch(
        const ggml_type type, const void * vx, const void * vy, const int32_t * meta,
        const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int nchannels_y,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int max_groups, const int ncols_dst, cudaStream_t stream) {

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const uint3 nchannels_y_fd = init_fastdiv_values((uint32_t) nchannels_y);
    switch (type) {
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q5_0>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q4_0>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q4_1>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q5_1>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q8_0>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q2_K:
#if defined(GGML_USE_HIP)
            if (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
                mul_mat_vec_q_moe_k_exp_batched_launch<GGML_TYPE_Q2_K>(
                    vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                    max_groups, warp_size, stream)) {
                return true;
            }
#endif // defined(GGML_USE_HIP)
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q2_K>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q4_K:
#if defined(GGML_USE_HIP)
            if (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
                mul_mat_vec_q_moe_k_exp_batched_launch<GGML_TYPE_Q4_K>(
                    vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                    max_groups, warp_size, stream)) {
                return true;
            }
#endif // defined(GGML_USE_HIP)
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q4_K>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q5_K:
#if defined(GGML_USE_HIP)
            if (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
                mul_mat_vec_q_moe_k_exp_batched_launch<GGML_TYPE_Q5_K>(
                    vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                    max_groups, warp_size, stream)) {
                return true;
            }
#endif // defined(GGML_USE_HIP)
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q5_K>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q6_K:
#if defined(GGML_USE_HIP)
            if (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
                mul_mat_vec_q_moe_k_exp_batched_launch<GGML_TYPE_Q6_K>(
                    vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                    max_groups, warp_size, stream)) {
                return true;
            }
#endif // defined(GGML_USE_HIP)
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_Q6_K>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_IQ4_NL:
            if (warp_size == 32 && ncols_dst >= 5) {
                mul_mat_vec_q_moe_q_exp_batched_launch<GGML_TYPE_IQ4_NL>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
                return true;
            }
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_IQ4_NL>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_IQ3_S>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_moe_grouped_launch<GGML_TYPE_MXFP4>(vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q4_0_ROCMFP4_FAST:
            mul_mat_vec_q_moe_grouped_launch<
                GGML_TYPE_Q4_0_ROCMFP4_FAST>(
                    vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd,
                    nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst,
                    max_groups, warp_size, stream);
            return true;
        case GGML_TYPE_Q2_0_ROCMFP2:
            if (ggml_cuda_mmvq_moe_fp2_packed32_grouped_enabled()) {
                mul_mat_vec_q_moe_grouped_launch<
                    GGML_TYPE_Q2_0_ROCMFP2, false, true>(
                        vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd,
                        nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        max_groups, warp_size, stream);
            } else if (ggml_cuda_mmvq_moe_fp2_prefetch_on(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
                if (nrows_x % 4 == 0) {
                    const dim3 block_nums((nrows_x + 7) / 8, max_groups);
                    const dim3 block_dims(warp_size, 2);
                    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
                    if (has_fusion) {
                        mul_mat_vec_q_moe_fp2_exp_batched<true><<<block_nums, block_dims, 0, stream>>>(
                            vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                            stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst);
                    } else {
                        mul_mat_vec_q_moe_fp2_exp_batched<false><<<block_nums, block_dims, 0, stream>>>(
                            vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                            stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst);
                    }
                } else {
                    mul_mat_vec_q_moe_grouped_launch<
                        GGML_TYPE_Q2_0_ROCMFP2, false, false, MMID_GROUPED_DEFAULT_TPG, false>(
                            vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd,
                            nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst,
                            max_groups, warp_size, stream);
                }
            } else {
                mul_mat_vec_q_moe_grouped_launch<
                    GGML_TYPE_Q2_0_ROCMFP2>(
                        vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd,
                        nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        max_groups, warp_size, stream);
            }
            return true;
        case GGML_TYPE_Q3_0_ROCMFPX: {
            const bool packed = ggml_cuda_mmvq_moe_fp3_packed24_grouped_enabled();
            if (packed) {
                mul_mat_vec_q_moe_grouped_launch<
                    GGML_TYPE_Q3_0_ROCMFPX, true, false,
                    MMID_GROUPED_FP3_TPG>(
                        vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd,
                        nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        max_groups, warp_size, stream);
            } else {
                mul_mat_vec_q_moe_grouped_launch<
                    GGML_TYPE_Q3_0_ROCMFPX, false, false,
                    MMID_GROUPED_FP3_TPG>(
                        vx, vy, meta, fusion, dst, ncols_x, nchannels_y_fd,
                        nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        max_groups, warp_size, stream);
            }
            return true;
        }
        default:
            return false;
    }
}
