#include "mmvq-internal.cuh"

#if defined(GGML_USE_HIP)
template <int ncols_dst, int c_rows, int c_vw, int c_row_groups, bool glu = false, int c_nvu = 8, bool c_silu = false, bool c_bias = false>
__launch_bounds__(32*c_vw*c_row_groups, 1)
static __global__ void mul_mat_vec_q8_0_rdna4(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y,
        const int stride_col_dst, const uint3 channel_ratio, const int stride_channel_x,
        const int stride_channel_y, const int stride_channel_dst, const uint3 sample_ratio,
        const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int kb_off, const void * __restrict__ vx_gate, const float glu_limit, const int glu_op,
        const mmvq_q8_twin twin, const float silu_scale = 1.0f, const float silu_bias = 0.0f,
        const bool vy_is_f32 = false) {
    constexpr int nvirt = 8;               // waves of the reference block
    constexpr int nq    = c_vw == 1 ? c_nvu : nvirt / c_vw;   // virtual waves per physical wave that read blocks
    static_assert(nvirt % c_vw == 0, "c_vw must divide eight");
    static_assert(c_nvu == nvirt || (c_vw == 1 && c_nvu >= 1 && c_nvu < nvirt), "short rows need one wave per row group");

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int g    = wave % c_vw;
    const int rg   = wave / c_vw;
    const int quarter = lane & 3;
    const int boff    = lane >> 2;
    const bool in_twin = twin.count > 0 && (int) blockIdx.x >= twin.extra[0].block_start;
    int bx = (int) blockIdx.x;
    const void * vxs = vx;
    int nrows = nrows_x;
    int col_dst = stride_col_dst;
    if (in_twin) {
        int slot = 0;
        if (twin.count > 1 && bx >= twin.extra[1].block_start) slot = 1;
        if (twin.count > 2 && bx >= twin.extra[2].block_start) slot = 2;
        bx      -= twin.extra[slot].block_start;
        vxs      = twin.extra[slot].x;
        nrows    = twin.extra[slot].nrows;
        col_dst  = twin.extra[slot].stride_col_dst;
        dst      = twin.extra[slot].dst;
    }
    const int row_base = (bx*c_row_groups + rg)*c_rows;
    const int nb = ncols_x / QK8_0;

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);

    __shared__ block_q8_1 y_sh[(c_vw == 1 && c_nvu == 2 && !glu) ? ncols_dst : 1][(c_vw == 1 && c_nvu == 2 && !glu) ? 16 : 1];
    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_dst*stride_sample_y + channel_dst*stride_channel_y;
    int y_col_stride = stride_col_y;
    if constexpr (c_vw == 1 && c_nvu == 2 && !glu) {
        if (vy_is_f32) {
            const float * yf = (const float *) vy;
            for (int w = wave; w < ncols_dst * nb; w += c_row_groups) {
                const int j  = w / nb;
                const int kb = w - j * nb;
                const float v = yf[(int64_t) j * ncols_x + kb * QK8_1 + lane];
                float amax = fabsf(v);
                float bsum = v;
                amax = warp_reduce_max<QK8_1>(amax);
                bsum = warp_reduce_sum<QK8_1>(bsum);
                const float  d = amax / 127.0f;
                const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
                y_sh[j][kb].qs[lane] = q;
                if (lane == 0) {
                    y_sh[j][kb].ds = make_half2(d, bsum);
                }
            }
            __syncthreads();
            y = &y_sh[0][0];
            y_col_stride = 16;
        }
    }
    const block_q8_0 * x = ((const block_q8_0 *) vxs) + sample_x*stride_sample_x + channel_x*stride_channel_x;

    const block_q8_0 * xg = glu ? ((const block_q8_0 *) vx_gate) + sample_x*stride_sample_x + channel_x*stride_channel_x : x;

    const block_q8_0 * xr[c_rows];
    const block_q8_0 * xgr[c_rows];
    bool row_ok[c_rows];
#pragma unroll
    for (int r = 0; r < c_rows; ++r) {
        const int row = row_base + r;
        row_ok[r] = row < nrows;
        xr[r]  = x  + (int64_t) (row_ok[r] ? row : 0)*stride_row_x;
        xgr[r] = xg + (int64_t) (row_ok[r] ? row : 0)*stride_row_x;
    }

    float sum[c_rows][ncols_dst];
    float sumg[glu ? c_rows : 1][ncols_dst];
    if constexpr (c_vw == 1 && ncols_dst > 1 && (nq % 2 == 0) && (c_rows == 1 || (!glu && ncols_dst <= 4))) {
        const int k0_start = (kb_off / 64) * 64;
        for (int qp = 0; qp < nq; qp += 2) {
            float pq0[c_rows][ncols_dst];
            float pq1[c_rows][ncols_dst];
            float pg0[glu ? c_rows : 1][ncols_dst];
            float pg1[glu ? c_rows : 1][ncols_dst];
#pragma unroll
            for (int r = 0; r < c_rows; ++r)
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    pq0[r][j] = 0.0f;
                    pq1[r][j] = 0.0f;
                    if constexpr (glu) {
                        pg0[r][j] = 0.0f;
                        pg1[r][j] = 0.0f;
                    }
                }
            for (int k0 = k0_start; k0 < kb_off + nb; k0 += 64) {
                const int kbx0 = k0 + 8*(g + qp) + boff - kb_off;
                const int kbx1 = kbx0 + 8;
                const bool ok0 = kbx0 >= 0 && kbx0 < nb;
                const bool ok1 = kbx1 >= 0 && kbx1 < nb;
                int   u00[ncols_dst], u01[ncols_dst];
                float dy0[ncols_dst];
                int   u10[ncols_dst], u11[ncols_dst];
                float dy1[ncols_dst];
                int   v00[c_rows], v01[c_rows];
                float dx0[c_rows];
                int   v10[c_rows], v11[c_rows];
                float dx1[c_rows];
                int   g00[glu ? c_rows : 1], g01[glu ? c_rows : 1];
                float dg0[glu ? c_rows : 1];
                int   g10[glu ? c_rows : 1], g11[glu ? c_rows : 1];
                float dg1[glu ? c_rows : 1];
                if (ok0) {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const block_q8_1 * by = y + j*y_col_stride + kbx0;
                        u00[j] = get_int_b4(by->qs, 2*quarter + 0);
                        u01[j] = get_int_b4(by->qs, 2*quarter + 1);
                        dy0[j] = __low2half(by->ds);
                    }
#pragma unroll
                    for (int r = 0; r < c_rows; ++r) {
                        const block_q8_0 * bx = xr[r] + kbx0;
                        v00[r] = get_int_b2(bx->qs, 2*quarter + 0);
                        v01[r] = get_int_b2(bx->qs, 2*quarter + 1);
                        dx0[r] = bx->d;
                        if constexpr (glu) {
                            const block_q8_0 * bg = xgr[r] + kbx0;
                            g00[r] = get_int_b2(bg->qs, 2*quarter + 0);
                            g01[r] = get_int_b2(bg->qs, 2*quarter + 1);
                            dg0[r] = bg->d;
                        }
                    }
                }
                if (ok1) {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const block_q8_1 * by = y + j*y_col_stride + kbx1;
                        u10[j] = get_int_b4(by->qs, 2*quarter + 0);
                        u11[j] = get_int_b4(by->qs, 2*quarter + 1);
                        dy1[j] = __low2half(by->ds);
                    }
#pragma unroll
                    for (int r = 0; r < c_rows; ++r) {
                        const block_q8_0 * bx = xr[r] + kbx1;
                        v10[r] = get_int_b2(bx->qs, 2*quarter + 0);
                        v11[r] = get_int_b2(bx->qs, 2*quarter + 1);
                        dx1[r] = bx->d;
                        if constexpr (glu) {
                            const block_q8_0 * bg = xgr[r] + kbx1;
                            g10[r] = get_int_b2(bg->qs, 2*quarter + 0);
                            g11[r] = get_int_b2(bg->qs, 2*quarter + 1);
                            dg1[r] = bg->d;
                        }
                    }
                }
                if (ok0) {
#pragma unroll
                    for (int r = 0; r < c_rows; ++r) {
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            int sumi = 0;
                            sumi = ggml_cuda_dp4a(v00[r], u00[j], sumi);
                            sumi = ggml_cuda_dp4a(v01[r], u01[j], sumi);
                            pq0[r][j] += dx0[r]*dy0[j] * ((float) sumi);
                            if constexpr (glu) {
                                int sumg_i = 0;
                                sumg_i = ggml_cuda_dp4a(g00[r], u00[j], sumg_i);
                                sumg_i = ggml_cuda_dp4a(g01[r], u01[j], sumg_i);
                                pg0[r][j] += dg0[r]*dy0[j] * ((float) sumg_i);
                            }
                        }
                    }
                }
                if (ok1) {
#pragma unroll
                    for (int r = 0; r < c_rows; ++r) {
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            int sumi = 0;
                            sumi = ggml_cuda_dp4a(v10[r], u10[j], sumi);
                            sumi = ggml_cuda_dp4a(v11[r], u11[j], sumi);
                            pq1[r][j] += dx1[r]*dy1[j] * ((float) sumi);
                            if constexpr (glu) {
                                int sumg_i = 0;
                                sumg_i = ggml_cuda_dp4a(g10[r], u10[j], sumg_i);
                                sumg_i = ggml_cuda_dp4a(g11[r], u11[j], sumg_i);
                                pg1[r][j] += dg1[r]*dy1[j] * ((float) sumg_i);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < c_rows; ++r)
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    if (qp == 0) {
                        sum[r][j] = pq0[r][j] + pq1[r][j];
                        if constexpr (glu) sumg[r][j] = pg0[r][j] + pg1[r][j];
                    } else {
                        sum[r][j] += pq0[r][j];
                        sum[r][j] += pq1[r][j];
                        if constexpr (glu) {
                            sumg[r][j] += pg0[r][j];
                            sumg[r][j] += pg1[r][j];
                        }
                    }
                }
        }
        if constexpr (nq < nvirt) {
#pragma unroll
            for (int r = 0; r < c_rows; ++r)
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    sum[r][j] = __fadd_rn(sum[r][j], 0.0f);
                    if constexpr (glu) sumg[r][j] = __fadd_rn(sumg[r][j], 0.0f);
                }
        }
    } else if constexpr (c_vw == 1 && ncols_dst > 1) {
        const int k0_start = (kb_off / 64) * 64;
        for (int q = 0; q < nq; ++q) {
            float pq[c_rows][ncols_dst];
            float pqg[glu ? c_rows : 1][ncols_dst];
#pragma unroll
            for (int r = 0; r < c_rows; ++r)
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    pq[r][j] = 0.0f;
                    if constexpr (glu) pqg[r][j] = 0.0f;
                }
            for (int k0 = k0_start; k0 < kb_off + nb; k0 += 64) {
                const int kbx = k0 + 8*(g + c_vw*q) + boff - kb_off;
                if (kbx >= 0 && kbx < nb) {
                    int   u0[ncols_dst];
                    int   u1[ncols_dst];
                    float dy[ncols_dst];
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const block_q8_1 * by = y + j*y_col_stride + kbx;
                        u0[j] = get_int_b4(by->qs, 2*quarter + 0);
                        u1[j] = get_int_b4(by->qs, 2*quarter + 1);
                        dy[j] = __low2half(by->ds);
                    }
#pragma unroll
                    for (int r = 0; r < c_rows; ++r) {
                        const block_q8_0 * bx = xr[r] + kbx;
                        const int   v0 = get_int_b2(bx->qs, 2*quarter + 0);
                        const int   v1 = get_int_b2(bx->qs, 2*quarter + 1);
                        const float dx = bx->d;
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            int sumi = 0;
                            sumi = ggml_cuda_dp4a(v0, u0[j], sumi);
                            sumi = ggml_cuda_dp4a(v1, u1[j], sumi);
                            pq[r][j] += dx*dy[j] * ((float) sumi);
                        }
                        if constexpr (glu) {
                            const block_q8_0 * bg = xgr[r] + kbx;
                            const int   g0 = get_int_b2(bg->qs, 2*quarter + 0);
                            const int   g1 = get_int_b2(bg->qs, 2*quarter + 1);
                            const float dg = bg->d;
#pragma unroll
                            for (int j = 0; j < ncols_dst; ++j) {
                                int sumg_i = 0;
                                sumg_i = ggml_cuda_dp4a(g0, u0[j], sumg_i);
                                sumg_i = ggml_cuda_dp4a(g1, u1[j], sumg_i);
                                pqg[r][j] += dg*dy[j] * ((float) sumg_i);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < c_rows; ++r)
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    if (q == 0) {
                        sum[r][j] = pq[r][j];
                        if constexpr (glu) sumg[r][j] = pqg[r][j];
                    } else {
                        sum[r][j] += pq[r][j];
                        if constexpr (glu) sumg[r][j] += pqg[r][j];
                    }
                }
        }
        if constexpr (nq < nvirt) {
#pragma unroll
            for (int r = 0; r < c_rows; ++r)
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    sum[r][j] = __fadd_rn(sum[r][j], 0.0f);
                    if constexpr (glu) sumg[r][j] = __fadd_rn(sumg[r][j], 0.0f);
                }
        }
    } else {
    float part[c_rows][ncols_dst][nq];
    float partg[glu ? c_rows : 1][ncols_dst][nq];
#pragma unroll
    for (int r = 0; r < c_rows; ++r)
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j)
#pragma unroll
            for (int q = 0; q < nq; ++q) {
                part[r][j][q] = 0.0f;
                if constexpr (glu) partg[r][j][q] = 0.0f;
            }

    // kb_off > 0: the rows are a column range starting at block kb_off of
    // wider rows (ggml_backend_cuda_mul_mat_whole_row_lanes). Each block takes
    // the lane and K step it takes in the whole rows, so every partial adds
    // the same terms in the same order as the whole rows times a src1 that is
    // zero outside the range: those products only add exact zeros.
    if constexpr (nq == 2 && !glu) {
        for (int k0 = (kb_off/64)*64; k0 < kb_off + nb; k0 += 64) {
            const int kbx0 = k0 + 8*g + boff - kb_off;
            const int kbx1 = kbx0 + 8*c_vw;
            const bool ok0 = kbx0 >= 0 && kbx0 < nb;
            const bool ok1 = kbx1 >= 0 && kbx1 < nb;
            int u00[ncols_dst], u01[ncols_dst], u10[ncols_dst], u11[ncols_dst];
            float dy0[ncols_dst], dy1[ncols_dst];
            int v00[c_rows], v01[c_rows], v10[c_rows], v11[c_rows];
            float dx0[c_rows], dx1[c_rows];
            if (ok0) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const block_q8_1 * by = y + j*y_col_stride + kbx0;
                    u00[j] = get_int_b4(by->qs, 2*quarter + 0);
                    u01[j] = get_int_b4(by->qs, 2*quarter + 1);
                    dy0[j] = __low2half(by->ds);
                }
#pragma unroll
                for (int r = 0; r < c_rows; ++r) {
                    const block_q8_0 * bx = xr[r] + kbx0;
                    v00[r] = get_int_b2(bx->qs, 2*quarter + 0);
                    v01[r] = get_int_b2(bx->qs, 2*quarter + 1);
                    dx0[r] = bx->d;
                }
            }
            if (ok1) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const block_q8_1 * by = y + j*y_col_stride + kbx1;
                    u10[j] = get_int_b4(by->qs, 2*quarter + 0);
                    u11[j] = get_int_b4(by->qs, 2*quarter + 1);
                    dy1[j] = __low2half(by->ds);
                }
#pragma unroll
                for (int r = 0; r < c_rows; ++r) {
                    const block_q8_0 * bx = xr[r] + kbx1;
                    v10[r] = get_int_b2(bx->qs, 2*quarter + 0);
                    v11[r] = get_int_b2(bx->qs, 2*quarter + 1);
                    dx1[r] = bx->d;
                }
            }
            if (ok0) {
#pragma unroll
                for (int r = 0; r < c_rows; ++r) {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        int sumi = 0;
                        sumi = ggml_cuda_dp4a(v00[r], u00[j], sumi);
                        sumi = ggml_cuda_dp4a(v01[r], u01[j], sumi);
                        part[r][j][0] += dx0[r]*dy0[j] * ((float) sumi);
                    }
                }
            }
            if (ok1) {
#pragma unroll
                for (int r = 0; r < c_rows; ++r) {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        int sumi = 0;
                        sumi = ggml_cuda_dp4a(v10[r], u10[j], sumi);
                        sumi = ggml_cuda_dp4a(v11[r], u11[j], sumi);
                        part[r][j][1] += dx1[r]*dy1[j] * ((float) sumi);
                    }
                }
            }
        }
    } else if constexpr (c_vw == 8 && nq == 1 && ncols_dst == 1 && !glu) {
        if (kb_off == 0 && nb == 64) {
            const int kbx = 8 * g + boff;
            const block_q8_1 * by = y + kbx;
            const int   u0 = get_int_b4(by->qs, 2 * quarter + 0);
            const int   u1 = get_int_b4(by->qs, 2 * quarter + 1);
            const float dy = __low2half(by->ds);
#pragma unroll
            for (int r = 0; r < c_rows; ++r) {
                const block_q8_0 * bx = xr[r] + kbx;
                const int   v0 = get_int_b2(bx->qs, 2 * quarter + 0);
                const int   v1 = get_int_b2(bx->qs, 2 * quarter + 1);
                const float dx = bx->d;
                int sumi = 0;
                sumi = ggml_cuda_dp4a(v0, u0, sumi);
                sumi = ggml_cuda_dp4a(v1, u1, sumi);
                part[r][0][0] += dx * dy * ((float) sumi);
            }
        } else {
        int k0 = (kb_off / 64) * 64;
        const int k0_end = kb_off + nb;
        if (k0 < k0_end) {
            int   u0 = 0, u1 = 0;
            float dy = 0.0f;
            int   v0[c_rows], v1[c_rows];
            float dx[c_rows];
            const int kbx0 = k0 + 8 * g + boff - kb_off;
            bool ok = kbx0 >= 0 && kbx0 < nb;
            if (ok) {
                const block_q8_1 * by = y + kbx0;
                u0 = get_int_b4(by->qs, 2 * quarter + 0);
                u1 = get_int_b4(by->qs, 2 * quarter + 1);
                dy = __low2half(by->ds);
#pragma unroll
                for (int r = 0; r < c_rows; ++r) {
                    const block_q8_0 * bx = xr[r] + kbx0;
                    v0[r] = get_int_b2(bx->qs, 2 * quarter + 0);
                    v1[r] = get_int_b2(bx->qs, 2 * quarter + 1);
                    dx[r] = bx->d;
                }
            }
            for (; k0 < k0_end; k0 += 64) {
                const int k0_next = k0 + 64;
                const int kbx_next = k0_next + 8 * g + boff - kb_off;
                const bool ok_next = k0_next < k0_end && kbx_next >= 0 && kbx_next < nb;
                int   nu0 = 0, nu1 = 0;
                float ndy = 0.0f;
                int   nv0[c_rows], nv1[c_rows];
                float ndx[c_rows];
                if (ok_next) {
                    const block_q8_1 * by_n = y + kbx_next;
                    nu0 = get_int_b4(by_n->qs, 2 * quarter + 0);
                    nu1 = get_int_b4(by_n->qs, 2 * quarter + 1);
                    ndy = __low2half(by_n->ds);
#pragma unroll
                    for (int r = 0; r < c_rows; ++r) {
                        const block_q8_0 * bx_n = xr[r] + kbx_next;
                        nv0[r] = get_int_b2(bx_n->qs, 2 * quarter + 0);
                        nv1[r] = get_int_b2(bx_n->qs, 2 * quarter + 1);
                        ndx[r] = bx_n->d;
                    }
                }
                if (ok) {
#pragma unroll
                    for (int r = 0; r < c_rows; ++r) {
                        int sumi = 0;
                        sumi = ggml_cuda_dp4a(v0[r], u0, sumi);
                        sumi = ggml_cuda_dp4a(v1[r], u1, sumi);
                        part[r][0][0] += dx[r] * dy * ((float) sumi);
                    }
                }
                ok = ok_next;
                u0 = nu0;
                u1 = nu1;
                dy = ndy;
#pragma unroll
                for (int r = 0; r < c_rows; ++r) {
                    v0[r] = nv0[r];
                    v1[r] = nv1[r];
                    dx[r] = ndx[r];
                }
            }
        }
        }
    } else {
    for (int k0 = (kb_off/64)*64; k0 < kb_off + nb; k0 += 64) {
#pragma unroll
        for (int q = 0; q < nq; ++q) {
            const int kbx = k0 + 8*(g + c_vw*q) + boff - kb_off;
            if (kbx >= 0 && kbx < nb) {
                int   u0[ncols_dst];
                int   u1[ncols_dst];
                float dy[ncols_dst];
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const block_q8_1 * by = y + j*y_col_stride + kbx;
                    u0[j] = get_int_b4(by->qs, 2*quarter + 0);
                    u1[j] = get_int_b4(by->qs, 2*quarter + 1);
                    dy[j] = __low2half(by->ds);
                }
#pragma unroll
                for (int r = 0; r < c_rows; ++r) {
                    const block_q8_0 * bx = xr[r] + kbx;
                    const int v0 = get_int_b2(bx->qs, 2*quarter + 0);
                    const int v1 = get_int_b2(bx->qs, 2*quarter + 1);
                    const float dx = bx->d;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        int sumi = 0;
                        sumi = ggml_cuda_dp4a(v0, u0[j], sumi);
                        sumi = ggml_cuda_dp4a(v1, u1[j], sumi);
                        part[r][j][q] += dx*dy[j] * ((float) sumi);
                    }
                    if constexpr (glu) {
                        const block_q8_0 * bg = xgr[r] + kbx;
                        const int g0 = get_int_b2(bg->qs, 2*quarter + 0);
                        const int g1 = get_int_b2(bg->qs, 2*quarter + 1);
                        const float dg = bg->d;
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            int sumg = 0;
                            sumg = ggml_cuda_dp4a(g0, u0[j], sumg);
                            sumg = ggml_cuda_dp4a(g1, u1[j], sumg);
                            partg[r][j][q] += dg*dy[j] * ((float) sumg);
                        }
                    }
                }
            }
        }
    }
    }

    if constexpr (c_vw == 1) {
#pragma unroll
        for (int r = 0; r < c_rows; ++r)
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                float t = part[r][j][0];
#pragma unroll
                for (int q = 1; q < nq; ++q) {
                    t += part[r][j][q];
                }
                if constexpr (nq < nvirt) t = __fadd_rn(t, 0.0f);
                sum[r][j] = t;
                if constexpr (glu) {
                    float tg = partg[r][j][0];
#pragma unroll
                    for (int q = 1; q < nq; ++q) {
                        tg += partg[r][j][q];
                    }
                    if constexpr (nq < nvirt) tg = __fadd_rn(tg, 0.0f);
                    sumg[r][j] = tg;
                }
            }
    } else {
        __shared__ float sh[c_row_groups][c_vw][c_rows][ncols_dst][nq][32];
        __shared__ float shg[glu ? c_row_groups : 1][glu ? c_vw : 1][glu ? c_rows : 1][ncols_dst][glu ? nq : 1][32];
#pragma unroll
        for (int r = 0; r < c_rows; ++r)
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j)
#pragma unroll
                for (int q = 0; q < nq; ++q) {
                    sh[rg][g][r][j][q][lane] = part[r][j][q];
                    if constexpr (glu) shg[rg][g][r][j][q][lane] = partg[r][j][q];
                }
        __syncthreads();
        if constexpr (c_vw >= c_rows && ncols_dst == 1) {
            if (g >= c_rows) {
                return;
            }
            const int r = g;
            float t = sh[rg][0][r][0][0][lane];
#pragma unroll
            for (int v = 1; v < nvirt; ++v) {
                t += sh[rg][v % c_vw][r][0][v / c_vw][lane];
            }
            t = warp_reduce_sum<32>(t);
            dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst;
            if constexpr (glu) {
                float tg = shg[rg][0][r][0][0][lane];
#pragma unroll
                for (int v = 1; v < nvirt; ++v) {
                    tg += shg[rg][v % c_vw][r][0][v / c_vw][lane];
                }
                tg = warp_reduce_sum<32>(tg);
                if (lane == 0 && row_ok[r]) {
                    dst[row_base + r] = glu_op == GGML_GLU_OP_SWIGLU
                        ? t * ggml_cuda_op_silu_single(tg) : ggml_cuda_op_swiglu_ds4_single(tg, t, glu_limit);
                }
            } else if (lane == 0 && row_ok[r]) {
                float out_v = t;
                if constexpr (c_bias) {
                    out_v += ((const float *) vx_gate)[row_base + r];
                }
                dst[row_base + r] = (c_silu && !in_twin) ? ggml_cuda_op_silu_single(silu_scale * out_v + silu_bias) : out_v;
            }
            return;
        }
        if constexpr (c_vw >= 2 && ncols_dst > 1 && !glu) {
            dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst;
            for (int j = g; j < ncols_dst; j += c_vw) {
#pragma unroll
                for (int r = 0; r < c_rows; ++r) {
                    float t = sh[rg][0][r][j][0][lane];
#pragma unroll
                    for (int v = 1; v < nvirt; ++v) {
                        t += sh[rg][v % c_vw][r][j][v / c_vw][lane];
                    }
                    t = warp_reduce_sum<32>(t);
                    if (lane == 0 && row_ok[r]) {
                        dst[j*col_dst + row_base + r] = (c_silu && !in_twin) ? ggml_cuda_op_silu_single(silu_scale * t + silu_bias) : t;
                    }
                }
            }
            return;
        }
        if (g != 0) {
            return;
        }
#pragma unroll
        for (int r = 0; r < c_rows; ++r)
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                float t = sh[rg][0][r][j][0][lane];
#pragma unroll
                for (int v = 1; v < nvirt; ++v) {
                    t += sh[rg][v % c_vw][r][j][v / c_vw][lane];
                }
                sum[r][j] = t;
                if constexpr (glu) {
                    float tg = shg[rg][0][r][j][0][lane];
#pragma unroll
                    for (int v = 1; v < nvirt; ++v) {
                        tg += shg[rg][v % c_vw][r][j][v / c_vw][lane];
                    }
                    sumg[r][j] = tg;
                }
            }
    }
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst;
#pragma unroll
    for (int r = 0; r < c_rows; ++r) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float t = warp_reduce_sum<32>(sum[r][j]);
            if constexpr (glu) {
                const float tg = warp_reduce_sum<32>(sumg[r][j]);
                if (lane == 0 && row_ok[r]) {
                    dst[j*col_dst + row_base + r] = glu_op == GGML_GLU_OP_SWIGLU
                        ? t * ggml_cuda_op_silu_single(tg) : ggml_cuda_op_swiglu_ds4_single(tg, t, glu_limit);
                }
            } else if (lane == 0 && row_ok[r]) {
                float out_v = t;
                if constexpr (c_bias) {
                    out_v += ((const float *) vx_gate)[row_base + r];
                }
                dst[j*col_dst + row_base + r] = (c_silu && !in_twin) ? ggml_cuda_op_silu_single(silu_scale * out_v + silu_bias) : out_v;
            }
        }
    }
}

template <int ncols_dst, int c_rows, int c_vw, int c_row_groups, int c_nvu = 8, bool c_bias = false>
static void mul_mat_vec_q8_0_rdna4_launch_cfg(
        const void * vx, const void * vy, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y,
        const int stride_col_dst, const int nchannels_dst, const uint3 channel_ratio,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_dst, const uint3 sample_ratio, const int stride_sample_x,
        const int stride_sample_y, const int stride_sample_dst, const int kb_off, const mmvq_q8_twin & twin_in,
        cudaStream_t stream, const bool vy_is_f32 = false, const void * x_bias = nullptr) {
    constexpr int rows_per_block = c_rows*c_row_groups;
    int total_blocks = (nrows_x + rows_per_block - 1)/rows_per_block;
    mmvq_q8_twin twin = twin_in;
    if (twin.count > 0) {
        GGML_ASSERT(nchannels_dst == 1 && nsamples_dst == 1 && kb_off == 0 && twin.count <= 3);
        for (int s = 0; s < twin.count; ++s) {
            twin.extra[s].block_start = total_blocks;
            total_blocks += (twin.extra[s].nrows + rows_per_block - 1)/rows_per_block;
        }
    }
    const dim3 block_nums(total_blocks, nchannels_dst, nsamples_dst);
    const dim3 block_dims(32, c_vw*c_row_groups, 1);
    mul_mat_vec_q8_0_rdna4<ncols_dst, c_rows, c_vw, c_row_groups, false, c_nvu, false, c_bias><<<block_nums, block_dims, 0, stream>>>(
        vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, kb_off, x_bias, 0.0f, 0, twin,
        1.0f, 0.0f, (c_vw == 1 && c_nvu == 2) ? vy_is_f32 : false);
}

// The gate/up pair with SwiGLU-DS4 or SwiGLU (ggml_cuda_mmvq_rdna4_glu_pair): one block
// shape, two rows per wave over four waves, whose cross-wave partials of both
// products fit the LDS at eight columns. Every shape is bit-exact, so the pair
// gives the value of the two table-shaped products and the GLU kernel.
template <int ncols_dst>
static void mul_mat_vec_q8_0_rdna4_launch_glu(
        const void * vx, const void * vx_gate, const void * vy, float * dst, const float glu_limit, const int glu_op,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y,
        const int stride_col_dst, const int nchannels_dst, const uint3 channel_ratio,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_dst, const uint3 sample_ratio, const int stride_sample_x,
        const int stride_sample_y, const int stride_sample_dst, cudaStream_t stream) {
    constexpr int c_rows = (ncols_dst > 1) ? 1 : 2;
    constexpr int c_vw   = (ncols_dst > 1) ? 1 : 4;
    constexpr int c_row_groups = (ncols_dst > 1) ? 8 : 1;
    static_assert(c_vw == 1 || 2u*c_row_groups*c_vw*c_rows*ncols_dst*(8/c_vw)*32*sizeof(float) <= 65536,
                  "both products' partials must fit the LDS");
    constexpr int rows_per_block = c_rows*c_row_groups;
    const dim3 block_nums((nrows_x + rows_per_block - 1)/rows_per_block, nchannels_dst, nsamples_dst);
    const dim3 block_dims(32, c_vw*c_row_groups, 1);
    mul_mat_vec_q8_0_rdna4<ncols_dst, c_rows, c_vw, c_row_groups, true><<<block_nums, block_dims, 0, stream>>>(
        vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, 0, vx_gate, glu_limit, glu_op, mmvq_q8_twin{});
}

// The block shape mul_mat_vec_q8_0_rdna4_launch_nc picks for rows of nb blocks (0..3 from the table, in its order).
int ggml_cuda_mmvq_q8_rdna4_shape(const int nb, const int64_t rows, const int kb_off) {
    if (kb_off == 0 && nb <= 16) return 0;
    if (kb_off == 0 && nb <= 24) return 1;
    if (rows <= 1024 || nb <= 64) return 2;
    return 3;
}

template <int ncols_dst>
static void mul_mat_vec_q8_0_rdna4_launch_nc(
        const void * vx, const void * vy, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y,
        const int stride_col_dst, const int nchannels_dst, const uint3 channel_ratio,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_dst, const uint3 sample_ratio, const int stride_sample_x,
        const int stride_sample_y, const int stride_sample_dst, const int kb_off, const mmvq_q8_twin & twin,
        cudaStream_t stream, const bool vy_is_f32 = false, const void * x_bias = nullptr) {
#define Q8_RDNA4_LAUNCH(R, VW, G, ...) \
    mul_mat_vec_q8_0_rdna4_launch_cfg<ncols_dst, R, VW, G, ##__VA_ARGS__>(vx, vy, dst, ncols_x, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, channel_ratio, \
        stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio, \
        stride_sample_x, stride_sample_y, stride_sample_dst, kb_off, twin, stream, false, x_bias)
#define Q8_RDNA4_LAUNCH_S0(R, VW, G, ...) \
    mul_mat_vec_q8_0_rdna4_launch_cfg<ncols_dst, R, VW, G, ##__VA_ARGS__>(vx, vy, dst, ncols_x, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, channel_ratio, \
        stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio, \
        stride_sample_x, stride_sample_y, stride_sample_dst, kb_off, twin, stream, vy_is_f32, x_bias)
    // Block shapes from the gfx1201 sweep of the DS4.1 dense projections
    // (server/test/bench/bench_ds41_q8_mmvq.cpp). Few rows (attn_kv, 512) or one
    // K step per row (attn_q_b, K=1280): four waves share a row pair's eight
    // virtual waves and two row pairs share a block, which keeps enough
    // loads in flight. Long rows over many rows: eight waves per row pair.
    const int nb = ncols_x / QK8_0;
    const int64_t rows = (int64_t) nrows_x * nchannels_dst * nsamples_dst;
    const int shape = ggml_cuda_mmvq_q8_rdna4_shape(nb, rows, kb_off);
    // The twin targets' rows take the shape of their own launch (ggml_cuda_mmvq_rdna4_twin checks that it is this one).
    bool twins_tall = true;
    for (int s = 0; s < twin.count; ++s) {
        GGML_ASSERT(ggml_cuda_mmvq_q8_rdna4_shape(nb, twin.extra[s].nrows, kb_off) == shape);
        if (twin.extra[s].nrows < 1024) {
            twins_tall = false;
        }
    }
    if constexpr (ncols_dst == 1) {
        if (x_bias != nullptr) {
            if (rows >= 1024 && nb > 24 && nb <= 128 && twin.count == 0 && !vy_is_f32) {
                Q8_RDNA4_LAUNCH(4, 1, 4, 8, true);
                return;
            }
            switch (shape) {
                case 0:  Q8_RDNA4_LAUNCH_S0(4, 1, 4, 2, true); break;
                case 1:  Q8_RDNA4_LAUNCH(4, 1, 4, 3, true); break;
                case 2:  Q8_RDNA4_LAUNCH(2, 4, 2, 8, true); break;
                default: Q8_RDNA4_LAUNCH(2, 8, 1, 8, true); break;
            }
            return;
        }
        // Single-column tall projections (rows >= 1024, nb > 40 && nb <= 128, e.g. K=1152/2048/2304/4096):
        // 1 physical wave per 4-row group (c_vw=1) eliminates LDS staging, barriers,
        // and wave underutilization on nb=72 while sharing y loads across 4 rows (bit-exact).
        if (!vy_is_f32) {
            if (kb_off == 0 && nb > 24 && nb <= 32) {
                Q8_RDNA4_LAUNCH(4, 1, 4, 4);
                return;
            }
            if (kb_off == 0 && nb > 32 && nb <= 40) {
                Q8_RDNA4_LAUNCH(4, 1, 4, 5);
                return;
            }
            if (rows >= 1024 && nb > 40 && nb <= 128 && twins_tall) {
                Q8_RDNA4_LAUNCH(4, 1, 4, 8);
                return;
            }
        }
    } else {
        GGML_ASSERT(x_bias == nullptr);
    }
    // Short rows (qwen4exp's hyper-connection up projection, K = 320: 10 blocks; its shared expert's down
    // projection, K = 640: 20 blocks) leave six of the eight virtual waves without a block. One wave per row
    // group walks only the virtual waves that read, over four rows, with the same partials and sum order.
    // For multi-column invariant batches (T=2..8), use zero-LDS 2-rows-per-wave (2,1,2,8) for shape 2/3
    // to share activation loads across 2 rows while keeping high WG parallelism and zero LDS/barrier cost.
    if constexpr (ncols_dst > 1) {
        switch (shape) {
            case 0:  Q8_RDNA4_LAUNCH_S0(4, 1, 8, 2); break;
            case 1:  Q8_RDNA4_LAUNCH(4, 1, 4, 3); break;
            case 2:
                if (rows < 256 && nb < 128)       { Q8_RDNA4_LAUNCH(1, 1, 4, 8); }
                else if (rows < 512)              { Q8_RDNA4_LAUNCH(1, 4, 1, 8); }
                else if (nb <= 64 || rows < 1024) { Q8_RDNA4_LAUNCH(2, 4, 1, 8); }
                else                              { Q8_RDNA4_LAUNCH(2, 1, 4, 8); }
                break;
            default: Q8_RDNA4_LAUNCH(2, 1, 4, 8); break;
        }
    } else {
        switch (shape) {
            case 0:  Q8_RDNA4_LAUNCH_S0(4, 1, 4, 2); break;
            case 1:  Q8_RDNA4_LAUNCH(4, 1, 4, 3); break;
            case 2:
                if (rows < 256 && nb < 128) { Q8_RDNA4_LAUNCH(1, 8, 2, 8); }
                else if (rows < 512)        { Q8_RDNA4_LAUNCH(1, 4, 1, 8); }
                else                        { Q8_RDNA4_LAUNCH(2, 4, 1, 8); }
                break;
            default: Q8_RDNA4_LAUNCH(2, 8, 1, 8); break;
        }
    }
#undef Q8_RDNA4_LAUNCH_S0
#undef Q8_RDNA4_LAUNCH
}

// vx_gate set: the gate/up pair (vx is the up matrix), 1..8 columns, no column range.
// One column is a single-token decode, fused by the generic gate/GLU fusion: it
// takes the same kernel as a verify's columns, so the two stay batch-invariant.
void ggml_cuda_mul_mat_vec_q8_0_rdna4_launch(
        const void * vx, const void * vy, float * dst, const int ncols_dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y,
        const int stride_col_dst, const int nchannels_dst, const uint3 channel_ratio,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_dst, const uint3 sample_ratio, const int stride_sample_x,
        const int stride_sample_y, const int stride_sample_dst, const int kb_off,
        const void * vx_gate, const float glu_limit, const int glu_op, const mmvq_q8_twin & twin, cudaStream_t stream,
        const bool vy_is_f32, const void * x_bias) {
    if (vx_gate) {
        GGML_ASSERT(kb_off == 0 && twin.count == 0 && !vy_is_f32 && !x_bias);
#define Q8_RDNA4_GLU_NC(NC) case NC: mul_mat_vec_q8_0_rdna4_launch_glu<NC>(vx, vx_gate, vy, dst, glu_limit, glu_op, \
        ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, channel_ratio, \
        stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio, \
        stride_sample_x, stride_sample_y, stride_sample_dst, stream); break
        switch (ncols_dst) {
            Q8_RDNA4_GLU_NC(1);
            Q8_RDNA4_GLU_NC(2);
            Q8_RDNA4_GLU_NC(3);
            Q8_RDNA4_GLU_NC(4);
            Q8_RDNA4_GLU_NC(5);
            Q8_RDNA4_GLU_NC(6);
            Q8_RDNA4_GLU_NC(7);
            Q8_RDNA4_GLU_NC(8);
            default: GGML_ABORT("unreachable q8_0 rdna4 glu width");
        }
#undef Q8_RDNA4_GLU_NC
        return;
    }
#define Q8_RDNA4_NC(NC) case NC: mul_mat_vec_q8_0_rdna4_launch_nc<NC>(vx, vy, dst, ncols_x, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, channel_ratio, stride_channel_x, \
        stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio, stride_sample_x, \
        stride_sample_y, stride_sample_dst, kb_off, twin, stream, vy_is_f32, x_bias); break
    switch (ncols_dst) {
        Q8_RDNA4_NC(1);
        Q8_RDNA4_NC(2);
        Q8_RDNA4_NC(3);
        Q8_RDNA4_NC(4);
        Q8_RDNA4_NC(5);
        Q8_RDNA4_NC(6);
        Q8_RDNA4_NC(7);
        Q8_RDNA4_NC(8);
        default: GGML_ABORT("unreachable q8_0 rdna4 width");
    }
#undef Q8_RDNA4_NC
}
#endif // defined(GGML_USE_HIP)

extern "C" void ggml_backend_cuda_mul_mat_rdna4_rows(ggml_tensor * mul_mat) {
    GGML_ASSERT(mul_mat != nullptr && mul_mat->op == GGML_OP_MUL_MAT);
    ggml_set_op_params_i32(mul_mat, kMulMatRdna4RowsParam, kMulMatRdna4Rows);
}

extern "C" bool ggml_backend_cuda_rdna4_rows_device(int device) {
#if defined(GGML_USE_HIP)
    const int cc = ggml_cuda_info().devices[device].cc;
    return ggml_cuda_mmvq_rdna4_twin_device(device) ||
           (ggml_cuda_mmvq_q8_0_rdna4_enabled() && GGML_CUDA_CC_IS_RDNA3_5(cc) && ggml_cuda_info().devices[device].warp_size == 32);
#else
    GGML_UNUSED(device);
    return false;
#endif // defined(GGML_USE_HIP)
}

// A Q8_0 gate/up pair (two MUL_MATs on the same activations) whose SwiGLU-DS4 or
// SwiGLU (qwen4exp's shared expert) reads exactly their outputs, at 2..8 columns of batch-invariant products on
// RDNA4: ggml_cuda_mul_mat_vec_q with the gate as fusion runs it as one launch
// of mul_mat_vec_q8_0_rdna4, bit-identical to the two products and the GLU
// kernel (the caller rules out split buffers).
bool ggml_cuda_mmvq_rdna4_glu_pair(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * glu) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_mmvq_q8_0_rdna4_enabled() || !ggml_cuda_mmvq_batch_invariant()) return false;
    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_RDNA4(cc) || ggml_cuda_info().devices[device].warp_size != 32 ||
        get_device_table_id(cc) != MMVQ_PARAMETERS_RDNA4 ||
        calc_nwarps(GGML_TYPE_Q8_0, 1, MMVQ_PARAMETERS_RDNA4) != 8) {
        return false;
    }
    if (gate->op != GGML_OP_MUL_MAT || up->op != GGML_OP_MUL_MAT) return false;
    const ggml_tensor * g0 = gate->src[0];
    const ggml_tensor * u0 = up->src[0];
    const ggml_tensor * x  = up->src[1];
    if (g0->type != GGML_TYPE_Q8_0 || u0->type != GGML_TYPE_Q8_0 || gate->src[1] != x ||
        !ggml_are_same_shape(g0, u0) || !ggml_are_same_stride(g0, u0) ||
        x->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 ||
        x->ne[2] != 1 || x->ne[3] != 1 || g0->ne[2] != 1 || g0->ne[3] != 1) {
        return false;
    }
    if (x->ne[1] < 2 || x->ne[1] > MMVQ_Q8_RDNA4_MAX_COLS) return false;
    const ggml_glu_op op = glu->op == GGML_OP_GLU ? ggml_get_glu_op(glu) : GGML_GLU_OP_COUNT;
    if ((op != GGML_GLU_OP_SWIGLU_DS4 && op != GGML_GLU_OP_SWIGLU) ||
        glu->src[0] != gate || glu->src[1] != up || ggml_get_op_params_i32(glu, 1) != 0 ||
        glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu)) {
        return false;
    }
    return true;
#else
    GGML_UNUSED_VARS(gate, up, glu);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_mmvq_rdna4_twin_device(const int device) {
#if defined(GGML_USE_HIP)
    const int cc = ggml_cuda_info().devices[device].cc;
    return ggml_cuda_mmvq_q8_0_rdna4_enabled() && GGML_CUDA_CC_IS_RDNA4(cc) && ggml_cuda_info().devices[device].warp_size == 32 &&
           get_device_table_id(cc) == MMVQ_PARAMETERS_RDNA4 && calc_nwarps(GGML_TYPE_Q8_0, 1, MMVQ_PARAMETERS_RDNA4) == 8;
#else
    GGML_UNUSED(device);
    return false;
#endif // defined(GGML_USE_HIP)
}

// Two MUL_MATs of one F32 activation tensor by Q8_0 weights with the same row length and stride, at 1..8 columns
// (several only under batch-invariant products), where both rows counts take the same RDNA4 block shape:
// ggml_cuda_mul_mat_vec_q of a with fusion.twin_x = b's weights writes both outputs in one launch of
// mul_mat_vec_q8_0_rdna4, bit for bit the two launches (the caller checks that both products take MMVQ).
bool ggml_cuda_mmvq_rdna4_twin(const ggml_tensor * a, const ggml_tensor * b) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_mmvq_rdna4_twin_device(ggml_cuda_get_device())) return false;
    if (a->op != GGML_OP_MUL_MAT || b->op != GGML_OP_MUL_MAT || a == b) return false;
    const ggml_tensor * wa = a->src[0];
    const ggml_tensor * wb = b->src[0];
    const ggml_tensor * x  = a->src[1];
    if (b->src[1] != x || wa->type != GGML_TYPE_Q8_0 || wb->type != GGML_TYPE_Q8_0 || x->type != GGML_TYPE_F32 ||
        wa->ne[0] != wb->ne[0] || wa->nb[1] != wb->nb[1] || wa->ne[2] != 1 || wa->ne[3] != 1 || wb->ne[2] != 1 ||
        wb->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || b->src[0] == a || b->src[1] == a) {
        return false;
    }
    const int64_t ncols = x->ne[1];
    if (ncols < 1 || ncols > MMVQ_Q8_RDNA4_MAX_COLS || (ncols > 1 && !ggml_cuda_mmvq_batch_invariant())) return false;
    const int nb = (int) (wa->ne[0] / QK8_0);
    return ggml_cuda_mmvq_q8_rdna4_shape(nb, wa->ne[1], 0) == ggml_cuda_mmvq_q8_rdna4_shape(nb, wb->ne[1], 0);
#else
    GGML_UNUSED_VARS(a, b);
    return false;
#endif // defined(GGML_USE_HIP)
}


#if defined(GGML_USE_HIP)
// The hyper-connection mix after its up projection (ggml_cuda_hc_mix_rdna4). Block b owns embedding columns
// e0 = 32*b .. e0+31 of every token. Wave w computes the gate rows s*n_embd + e0 + 4*(w%8) + r of stream s = w/8
// (r < 4) with the arithmetic of the short-row launch the shape table gives the up projection (shape 0: one wave per
// four rows over virtual waves 0 and 1, their partials summed and +0.0, then the butterfly), from the q8_1 rows of
// lo (the down launch's SILU epilogue writes it), quantized here one wave per 32-value block as scale_silu_kernel's
// warps do. Then the four streams
// of each column are mixed as hc_mix_reduce_f32_hc4_parallel mixes them, which also writes the mix's q8_1 rows when
// dst_q8 is set. Every value is the bits of the separate launches.
template <int ncols_dst, int c_nwarps, int c_nq>
__launch_bounds__(32 * c_nwarps, 1)
static __global__ void hc_mix_up_q8_0_rdna4(
        const void * __restrict__ vx, const float * __restrict__ lo, const float * __restrict__ xn,
        float * __restrict__ dst, block_q8_1 * __restrict__ dst_q8, const int n_embd, const int lr,
        const int stride_row_x, const float mix_scale, const float mix_bias) {
    static_assert(32 % c_nwarps == 0 && c_nwarps >= 8, "c_nwarps must divide 32 and cover ncols_dst <= 8");
    constexpr int rows_per_wave = 128 / c_nwarps;
    constexpr int row_groups    = rows_per_wave / 4;
    const int lane    = threadIdx.x;
    const int wave    = threadIdx.y;
    const int quarter = lane & 3;
    const int boff    = lane >> 2;
    const int nb      = lr / QK8_0;
    const int e0      = blockIdx.x * 32;

    __shared__ block_q8_1 ylo[ncols_dst][8 * c_nq];
    __shared__ float      gate[ncols_dst][4][32];

    const int j = wave;
    float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (j < ncols_dst) {
        const float * xj = xn + (int64_t) j * 4 * n_embd + e0 + lane;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            xv[k] = xj[(int64_t) k * n_embd];
        }
    }

    for (int w = wave; w < ncols_dst * nb; w += c_nwarps) {
        const int j = w / nb;
        const int kb = w - j * nb;
        const float v = lo[(int64_t) j * lr + kb * QK8_1 + lane];
        float amax = fabsf(v);
        float sum = v;
        amax = warp_reduce_max<QK8_1>(amax);
        sum  = warp_reduce_sum<QK8_1>(sum);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
        ylo[j][kb].qs[lane] = q;
        if (lane == 0) {
            ylo[j][kb].ds = make_half2(d, sum);
        }
    }
    __syncthreads();

    int   hu0[c_nq][ncols_dst];
    int   hu1[c_nq][ncols_dst];
    float hdy[c_nq][ncols_dst];
    if constexpr (ncols_dst <= 2 || c_nq == 1) {
#pragma unroll
        for (int q = 0; q < c_nq; ++q) {
            const int kbx = 8 * q + boff;
            if (c_nq == 1 || kbx < nb) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const block_q8_1 * by = &ylo[j][kbx];
                    hu0[q][j] = get_int_b4(by->qs, 2 * quarter + 0);
                    hu1[q][j] = get_int_b4(by->qs, 2 * quarter + 1);
                    hdy[q][j] = __low2half(by->ds);
                }
            }
        }
    }

    if constexpr (ncols_dst == 1 && row_groups == 2) {
        float part[2][4][c_nq];
#pragma unroll
        for (int rg = 0; rg < 2; ++rg)
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int q = 0; q < c_nq; ++q) {
                    part[rg][r][q] = 0.0f;
                }
        const int gr0 = wave;
        const int gr1 = wave + c_nwarps;
        const int s0  = gr0 / 8;
        const int s1  = gr1 / 8;
        const int r00 = 4 * (gr0 % 8);
        const int r01 = 4 * (gr1 % 8);
        const block_q8_0 * x0 = ((const block_q8_0 *) vx) + (int64_t) (s0 * n_embd + e0 + r00) * stride_row_x;
        const block_q8_0 * x1 = ((const block_q8_0 *) vx) + (int64_t) (s1 * n_embd + e0 + r01) * stride_row_x;
#pragma unroll
        for (int q = 0; q < c_nq; ++q) {
            const int kbx = 8 * q + boff;
            if (c_nq == 1 || kbx < nb) {
                const int   u0 = hu0[q][0];
                const int   u1 = hu1[q][0];
                const float dy = hdy[q][0];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const block_q8_0 * bx0 = x0 + (int64_t) r * stride_row_x + kbx;
                    const int   v00 = get_int_b2(bx0->qs, 2 * quarter + 0);
                    const int   v01 = get_int_b2(bx0->qs, 2 * quarter + 1);
                    const float dx0 = bx0->d;
                    const block_q8_0 * bx1 = x1 + (int64_t) r * stride_row_x + kbx;
                    const int   v10 = get_int_b2(bx1->qs, 2 * quarter + 0);
                    const int   v11 = get_int_b2(bx1->qs, 2 * quarter + 1);
                    const float dx1 = bx1->d;
                    int sumi0 = 0;
                    sumi0 = ggml_cuda_dp4a(v00, u0, sumi0);
                    sumi0 = ggml_cuda_dp4a(v01, u1, sumi0);
                    part[0][r][q] += dx0 * dy * ((float) sumi0);
                    int sumi1 = 0;
                    sumi1 = ggml_cuda_dp4a(v10, u0, sumi1);
                    sumi1 = ggml_cuda_dp4a(v11, u1, sumi1);
                    part[1][r][q] += dx1 * dy * ((float) sumi1);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float t0 = part[0][r][0];
            float t1 = part[1][r][0];
#pragma unroll
            for (int q = 1; q < c_nq; ++q) {
                t0 += part[0][r][q];
                t1 += part[1][r][q];
            }
            t0 = __fadd_rn(t0, 0.0f);
            t0 = warp_reduce_sum<32>(t0);
            t1 = __fadd_rn(t1, 0.0f);
            t1 = warp_reduce_sum<32>(t1);
            if (lane == 0) {
                gate[0][s0][r00 + r] = t0;
                gate[0][s1][r01 + r] = t1;
            }
        }
    } else {
    if constexpr (c_nq == 1 && row_groups == 2) {
        const int kbx = boff;
        int   u0[ncols_dst], u1[ncols_dst];
        float dy[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            u0[j] = hu0[0][j];
            u1[j] = hu1[0][j];
            dy[j] = hdy[0][j];
        }
        int   v0[2][4], v1[2][4];
        float dx[2][4];
        int   s_arr[2], r0_arr[2];
#pragma unroll
        for (int rg = 0; rg < 2; ++rg) {
            const int gr = wave + rg * c_nwarps;
            s_arr[rg]  = gr / 8;
            r0_arr[rg] = 4 * (gr % 8);
            const block_q8_0 * x = ((const block_q8_0 *) vx) + (int64_t) (s_arr[rg] * n_embd + e0 + r0_arr[rg]) * stride_row_x;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const block_q8_0 * bx = x + (int64_t) r * stride_row_x + kbx;
                v0[rg][r] = get_int_b2(bx->qs, 2 * quarter + 0);
                v1[rg][r] = get_int_b2(bx->qs, 2 * quarter + 1);
                dx[rg][r] = bx->d;
            }
        }
#pragma unroll
        for (int rg = 0; rg < 2; ++rg) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    int sumi = 0;
                    sumi = ggml_cuda_dp4a(v0[rg][r], u0[j], sumi);
                    sumi = ggml_cuda_dp4a(v1[rg][r], u1[j], sumi);
                    float t = __fadd_rn(q4x_mul_rn(dx[rg][r] * dy[j], (float) sumi), 0.0f);
                    t = warp_reduce_sum<32>(t);
                    if (lane == 0) {
                        gate[j][s_arr[rg]][r0_arr[rg] + r] = t;
                    }
                }
            }
        }
    } else {
#pragma unroll
    for (int rg = 0; rg < row_groups; ++rg) {
        const int gr = wave + rg * c_nwarps;
        const int s  = gr / 8;
        const int r0 = 4 * (gr % 8);
        const block_q8_0 * x = ((const block_q8_0 *) vx) + (int64_t) (s * n_embd + e0 + r0) * stride_row_x;
        float part[4][ncols_dst];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                part[r][j] = 0.0f;
            }
#pragma unroll
        for (int q = 0; q < c_nq; ++q) {
            const int kbx = 8 * q + boff;
            if (c_nq == 1 || kbx < nb) {
                int   u0[ncols_dst];
                int   u1[ncols_dst];
                float dy[ncols_dst];
                if constexpr (ncols_dst <= 2 || c_nq == 1) {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        u0[j] = hu0[q][j];
                        u1[j] = hu1[q][j];
                        dy[j] = hdy[q][j];
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const block_q8_1 * by = &ylo[j][kbx];
                        u0[j] = get_int_b4(by->qs, 2 * quarter + 0);
                        u1[j] = get_int_b4(by->qs, 2 * quarter + 1);
                        dy[j] = __low2half(by->ds);
                    }
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const block_q8_0 * bx = x + (int64_t) r * stride_row_x + kbx;
                    const int   v0 = get_int_b2(bx->qs, 2 * quarter + 0);
                    const int   v1 = get_int_b2(bx->qs, 2 * quarter + 1);
                    const float dx = bx->d;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        int sumi = 0;
                        sumi = ggml_cuda_dp4a(v0, u0[j], sumi);
                        sumi = ggml_cuda_dp4a(v1, u1[j], sumi);
                        const float term = q4x_mul_rn(dx * dy[j], (float) sumi);
                        part[r][j] = (q == 0) ? term : q4x_add_rn(part[r][j], term);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                float t = __fadd_rn(part[r][j], 0.0f);
                t = warp_reduce_sum<32>(t);
                if (lane == 0) {
                    gate[j][s][r0 + r] = t;
                }
            }
    }
    }
    }

    __syncthreads();

    if (j < ncols_dst) {
        const int64_t index = (int64_t) j * n_embd + e0 + lane;
        float sum = q4x_mul_rn(xv[0], q4x_sigmoid(gate[j][0][lane]));
        sum = q4x_add_rn(sum, q4x_mul_rn(xv[1], q4x_sigmoid(gate[j][1][lane])));
        sum = q4x_add_rn(sum, q4x_mul_rn(xv[2], q4x_sigmoid(gate[j][2][lane])));
        sum = q4x_add_rn(sum, q4x_mul_rn(xv[3], q4x_sigmoid(gate[j][3][lane])));
        const float v = mix_scale * sum + mix_bias;
        dst[index] = v;
        if (dst_q8 != nullptr) {
            float amax = fabsf(v);
            float bsum = v;
            amax = warp_reduce_max<QK8_1>(amax);
            bsum = warp_reduce_sum<QK8_1>(bsum);
            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
            dst_q8[index / QK8_1].qs[lane] = q;
            if (lane == 0) {
                dst_q8[index / QK8_1].ds = make_half2(d, bsum);
            }
        }
    }
}
#endif // defined(GGML_USE_HIP)

bool ggml_cuda_hc_mix_rdna4_ok(const int device, const ggml_tensor * w_down, const ggml_tensor * w_up,
                               const int64_t n_embd, const int64_t T) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_mmvq_rdna4_twin_device(device) || w_down->type != GGML_TYPE_Q8_0 || w_up->type != GGML_TYPE_Q8_0 ||
        T < 1 || T > 8 || (T > 1 && !ggml_cuda_mmvq_batch_invariant()) || n_embd % 32 != 0) {
        return false;
    }
    const int64_t K = w_down->ne[0], lr = w_down->ne[1];
    if (K != 4*n_embd || K % MATRIX_ROW_PADDING != 0 || w_up->ne[0] != lr || w_up->ne[1] != K || lr % QK8_0 != 0 ||
        lr / QK8_0 > 16 || w_down->ne[2] != 1 || w_down->ne[3] != 1 || w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
        w_down->nb[1] % sizeof(block_q8_0) != 0 || w_up->nb[1] % sizeof(block_q8_0) != 0) {
        return false;
    }
    // The launches below are the table's shapes for these products (shape 2 for the down rows, 0 for the up rows).
    return ggml_cuda_mmvq_q8_rdna4_shape((int) (K / QK8_0), lr, 0) == 2 && ggml_cuda_mmvq_q8_rdna4_shape((int) (lr / QK8_0), K, 0) == 0;
#else
    GGML_UNUSED_VARS(device, w_down, w_up, n_embd, T);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_hc_mix_rdna4(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_rdna4_args & a) {
#if defined(GGML_USE_HIP)
    const int K  = (int) a.w_down->ne[0];
    const int lr = (int) a.w_down->ne[1];
    const int n_embd = (int) a.n_embd;
    const int stride_down = (int) (a.w_down->nb[1] / sizeof(block_q8_0));
    const int stride_up   = (int) (a.w_up->nb[1] / sizeof(block_q8_0));
    const uint3 one = init_fastdiv_values(1);
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> lo(ctx.pool(), (size_t) a.T*lr);   // the SILU output [lr, T], never in the graph
    // One row per wave over two row groups (c_rows=1, c_vw=4, c_row_groups=2) cuts VGPRs in half
    // for T=1..8 while keeping 128+2 blocks and 16 KB LDS across 64 RDNA4 CUs.
    constexpr int c_rows = 1, c_vw = 4, c_row_groups = 2;
    const int nblocks_down = (lr + c_rows*c_row_groups - 1) / (c_rows*c_row_groups);
    mmvq_q8_twin twin{};
    int nblocks_twin = 0;
    if (a.w_inject != nullptr) {
        twin.count = 1;
        twin.extra[0].x = a.w_inject->data;
        twin.extra[0].dst = a.inject_dst;
        twin.extra[0].block_start = nblocks_down;
        twin.extra[0].nrows = (int) a.w_inject->ne[1];
        twin.extra[0].stride_col_dst = a.inject_stride_col_dst;
        nblocks_twin = (twin.extra[0].nrows + c_rows*c_row_groups - 1) / (c_rows*c_row_groups);
    }
    const dim3 down_blocks(nblocks_down + nblocks_twin, 1, 1);
    const dim3 down_dims(32, c_vw*c_row_groups, 1);
    const dim3 up_blocks(n_embd / 32, 1, 1);
    const int nb_lr = lr / QK8_0;
    auto launch_hc = [&](auto nc_c) {
        constexpr int NC = decltype(nc_c)::value;
        mul_mat_vec_q8_0_rdna4<NC, c_rows, c_vw, c_row_groups, false, 8, true><<<down_blocks, down_dims, 0, stream>>>(
            a.w_down->data, a.xn_q8, lo.get(), K, lr, stride_down, K / QK8_1, lr, one, 0, 0, 0, one, 0, 0, 0, 0,
            nullptr, 0.0f, 0, twin, a.silu_scale, a.silu_bias);
        if (nb_lr <= 8) hc_mix_up_q8_0_rdna4<NC, 16, 1><<<up_blocks, dim3(32, 16, 1), 0, stream>>>(a.w_up->data, lo.get(), a.xn, a.dst, (block_q8_1 *) a.dst_q8, n_embd, lr, stride_up, a.mix_scale, a.mix_bias);
        else            hc_mix_up_q8_0_rdna4<NC, 16, 2><<<up_blocks, dim3(32, 16, 1), 0, stream>>>(a.w_up->data, lo.get(), a.xn, a.dst, (block_q8_1 *) a.dst_q8, n_embd, lr, stride_up, a.mix_scale, a.mix_bias);
    };
#define HC_MIX_RDNA4_NC(NC) case NC: launch_hc(std::integral_constant<int, NC>{}); break
    switch (a.T) {
        HC_MIX_RDNA4_NC(1);
        HC_MIX_RDNA4_NC(2);
        HC_MIX_RDNA4_NC(3);
        HC_MIX_RDNA4_NC(4);
        HC_MIX_RDNA4_NC(5);
        HC_MIX_RDNA4_NC(6);
        HC_MIX_RDNA4_NC(7);
        HC_MIX_RDNA4_NC(8);
        default: GGML_ABORT("hc mix rdna4: %d columns", (int) a.T);
    }
#undef HC_MIX_RDNA4_NC
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, a);
    GGML_ABORT("hc mix rdna4: HIP only");
#endif // defined(GGML_USE_HIP)
}
