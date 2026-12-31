#pragma once

#include "mmvq-internal.cuh"

#if defined(GGML_USE_HIP)
// Eight-wave LDS-staged batch-invariant Q6_K MMVQ for RDNA3/4 (where the
// single-column launch uses nwarps=8, warp_size=32). Stages all ncols_dst
// Q8_1 activation columns into LDS once per 16-row block, unpacks each
// block_q6_K once across all columns, and reduces the 8 wave partials in the
// exact same l=0..7 + warp_reduce_sum<32> order as the 1-column kernel while
// spreading column reductions across warps. Bit-identical to ncols_dst=1.
template <int ncols_dst>
__launch_bounds__(8 * 32, 1)
static __global__ void mul_mat_vec_q6_K_invariant_lds(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    constexpr int warp_size = 32;
    constexpr int nwarps = 8;
    constexpr int rows_per_block = 16;
    constexpr int ints_per_block = sizeof(block_q8_1) / sizeof(int);

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y   = channel_dst;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int ltid = warp * warp_size + lane;

    const int blocks_per_row_x = (int) (ncols_x / QK_K);
    const int blocks_y         = (int) (ncols_x / QK8_1);
    const int nints_col        = blocks_y * ints_per_block;

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y * stride_sample_y + channel_y * stride_channel_y;

    extern __shared__ int q6k_lds[];
    int   * act_lds = q6k_lds;
    float * red_lds = (float *) (q6k_lds + ncols_dst * nints_col);

    mmvq_stage_q8_1_cols<ncols_dst>(act_lds, y, stride_col_y, 0, blocks_y, ltid, nwarps * warp_size);
    __syncthreads();

    const int iqs          = lane;
    const int bq8_offset   = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift     = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int qh_idx       = (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4);
    const int qs_idx       = iqs % QI8_1;

    const uint32_t kbx_base = sample_x * stride_sample_x + channel_x * stride_channel_x;
    float * dst_base        = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst;
    const uint32_t row0     = blockIdx.x * rows_per_block;

    for (uint32_t rr = 0; rr < rows_per_block; ++rr) {
        const uint32_t row = row0 + rr;
        if (row >= nrows_x) {
            break;
        }
        if (rr > 0) {
            __syncthreads();
        }

        const uint32_t row_kbx = kbx_base + row * stride_row_x;
        float acc[ncols_dst] = { 0.0f };

        for (int kbx = warp; kbx < blocks_per_row_x; kbx += nwarps) {
            const block_q6_K * bq6_K = (const block_q6_K *) vx + row_kbx + kbx;
            const int vl = get_int_b2(bq6_K->ql, iqs);
            const int vh = get_int_b2(bq6_K->qh, qh_idx) >> vh_shift;

            const int8_t * scales = bq6_K->scales + scale_offset;
            const int sc0 = scales[0];
            const int sc1 = scales[4];
            const float d = bq6_K->d;

            const int vi0 = __vsubss4(((vl      & 0x0F0F0F0F) | (((vh     ) << 4) & 0x30303030)), 0x20202020);
            const int vi1 = __vsubss4((((vl>>4) & 0x0F0F0F0F) | (((vh >> 4) << 4) & 0x30303030)), 0x20202020);

            const int kby0 = (kbx * (QK_K / QK8_1) + bq8_offset)     * ints_per_block;
            const int kby1 = (kbx * (QK_K / QK8_1) + bq8_offset + 2) * ints_per_block;

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const int * ublk0 = act_lds + j * nints_col + kby0;
                const int * ublk1 = act_lds + j * nints_col + kby1;

                const int u0 = ublk0[1 + qs_idx];
                const int u1 = ublk1[1 + qs_idx];

                half2 ds0, ds1;
                const int ds0_bits = ublk0[0];
                const int ds1_bits = ublk1[0];
                memcpy(&ds0, &ds0_bits, sizeof(ds0));
                memcpy(&ds1, &ds1_bits, sizeof(ds1));

                float sumf = 0.0f;
                sumf += __low2float(ds0) * (ggml_cuda_dp4a(vi0, u0, 0) * sc0);
                sumf += __low2float(ds1) * (ggml_cuda_dp4a(vi1, u1, 0) * sc1);
                acc[j] += d * sumf;
            }
        }

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            red_lds[(warp * ncols_dst + j) * warp_size + lane] = acc[j];
        }
        __syncthreads();

        for (int j = warp; j < ncols_dst; j += nwarps) {
            float s = red_lds[j * warp_size + lane];
#pragma unroll
            for (int l = 1; l < nwarps; ++l) {
                s += red_lds[(l * ncols_dst + j) * warp_size + lane];
            }
            s = warp_reduce_sum<warp_size>(s);
            if (lane == 0) {
                dst_base[j * stride_col_dst + row] = s;
            }
        }
    }
}

// Barrier-free 1-wave-per-row Q6_K MMVQ for short K (blocks_per_row_x <= 8, e.g. K=2048).
template <int ncols_dst, int rows_per_warp>
__launch_bounds__(8 * 32, 4)
static __global__ void mul_mat_vec_q6_K_invariant_1wave(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    constexpr int warp_size = 32;
    constexpr int nwarps = 8;
    constexpr int rows_per_block = nwarps * rows_per_warp;
    constexpr int ints_per_block = sizeof(block_q8_1) / sizeof(int);

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y   = channel_dst;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int ltid = warp * warp_size + lane;

    const int blocks_per_row_x = (int) (ncols_x / QK_K);
    const int blocks_y         = (int) (ncols_x / QK8_1);
    const int nints_col        = blocks_y * ints_per_block;

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y * stride_sample_y + channel_y * stride_channel_y;

    extern __shared__ int q6k_lds[];
    int * act_lds = q6k_lds;

    mmvq_stage_q8_1_cols<ncols_dst>(act_lds, y, stride_col_y, 0, blocks_y, ltid, nwarps * warp_size);
    __syncthreads();

    const int iqs          = lane;
    const int bq8_offset   = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift     = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int qh_idx       = (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4);
    const int qs_idx       = iqs % QI8_1;

    const uint32_t kbx_base = sample_x * stride_sample_x + channel_x * stride_channel_x;
    float * dst_base        = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst;
    const uint32_t row0     = blockIdx.x * rows_per_block;

#pragma unroll
    for (int rr = 0; rr < rows_per_warp; ++rr) {
        const uint32_t row = row0 + (uint32_t) (rr * nwarps + warp);
        if (row >= nrows_x) {
            break;
        }
        const uint32_t row_kbx = kbx_base + row * stride_row_x;
        float acc[ncols_dst] = { 0.0f };

        for (int kbx = 0; kbx < blocks_per_row_x; ++kbx) {
            const block_q6_K * bq6_K = (const block_q6_K *) vx + row_kbx + kbx;
            const int vl = get_int_b2(bq6_K->ql, iqs);
            const int vh = get_int_b2(bq6_K->qh, qh_idx) >> vh_shift;

            const int8_t * scales = bq6_K->scales + scale_offset;
            const int sc0 = scales[0];
            const int sc1 = scales[4];
            const float d = bq6_K->d;

            const int p0 = ((vl      & 0x0F0F0F0F) | (((vh     ) << 4) & 0x30303030));
            const int p1 = (((vl>>4) & 0x0F0F0F0F) | (((vh >> 4) << 4) & 0x30303030));

            const int kby0 = (kbx * (QK_K / QK8_1) + bq8_offset)     * ints_per_block;
            const int kby1 = (kbx * (QK_K / QK8_1) + bq8_offset + 2) * ints_per_block;

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const int * ublk0 = act_lds + j * nints_col + kby0;
                const int * ublk1 = act_lds + j * nints_col + kby1;

                const int u0 = ublk0[1 + qs_idx];
                const int u1 = ublk1[1 + qs_idx];

                half2 ds0, ds1;
                const int ds0_bits = ublk0[0];
                const int ds1_bits = ublk1[0];
                memcpy(&ds0, &ds0_bits, sizeof(ds0));
                memcpy(&ds1, &ds1_bits, sizeof(ds1));

                const int n32_0 = ggml_cuda_dp4a((int) 0xE0E0E0E0u, u0, 0);
                const int n32_1 = ggml_cuda_dp4a((int) 0xE0E0E0E0u, u1, 0);
                float sumf = 0.0f;
                sumf += __low2float(ds0) * (ggml_cuda_dp4a(p0, u0, n32_0) * sc0);
                sumf += __low2float(ds1) * (ggml_cuda_dp4a(p1, u1, n32_1) * sc1);
                acc[j] = q4x_add_rn(acc[j], q4x_mul_rn(d, sumf));
            }
        }

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float s = warp_reduce_sum<warp_size>(acc[j]);
            if (lane == 0) {
                dst_base[j * stride_col_dst + row] = s;
            }
        }
    }
}

// Zero-LDS, zero-barrier 1-wave-per-row Q6_K MMVQ for T=1 and K <= 2048.
template <int rows_per_warp>
__launch_bounds__(8 * 32, 2)
static __global__ void mul_mat_vec_q6_K_1wave_nold(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    constexpr int warp_size = 32;
    constexpr int nwarps = 8;
    constexpr int rows_per_block = nwarps * rows_per_warp;

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y   = channel_dst;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int blocks_per_row_x = (int) (ncols_x / QK_K);
    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y * stride_sample_y + channel_y * stride_channel_y;

    const int iqs          = lane;
    const int bq8_offset   = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift     = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int qh_idx       = (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4);
    const int qs_idx       = iqs % QI8_1;

    const uint32_t kbx_base = sample_x * stride_sample_x + channel_x * stride_channel_x;
    float * dst_base        = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst;
    const uint32_t row0     = blockIdx.x * rows_per_block;

    if (row0 + (uint32_t) ((rows_per_warp - 1) * nwarps + warp) < nrows_x) {
        float acc[rows_per_warp];
        uint32_t row_kbx[rows_per_warp];
#pragma unroll
        for (int rr = 0; rr < rows_per_warp; ++rr) {
            acc[rr] = 0.0f;
            row_kbx[rr] = kbx_base + (row0 + (uint32_t) (rr * nwarps + warp)) * stride_row_x;
        }
        for (int kbx = 0; kbx < blocks_per_row_x; ++kbx) {
            const block_q8_1 * y0 = &y[kbx * (QK_K / QK8_1) + bq8_offset];
            const block_q8_1 * y1 = &y[kbx * (QK_K / QK8_1) + bq8_offset + 2];
            const int u0 = get_int_b4(y0->qs, qs_idx);
            const int u1 = get_int_b4(y1->qs, qs_idx);
            const float d8_0 = __low2float(y0->ds);
            const float d8_1 = __low2float(y1->ds);
            const int n32_0 = ggml_cuda_dp4a((int) 0xE0E0E0E0u, u0, 0);
            const int n32_1 = ggml_cuda_dp4a((int) 0xE0E0E0E0u, u1, 0);

            int p0[rows_per_warp], p1[rows_per_warp], sc0[rows_per_warp], sc1[rows_per_warp];
            float d[rows_per_warp];
#pragma unroll
            for (int rr = 0; rr < rows_per_warp; ++rr) {
                const block_q6_K * bq6_K = (const block_q6_K *) vx + row_kbx[rr] + kbx;
                const int vl = get_int_b2(bq6_K->ql, iqs);
                const int vh = get_int_b2(bq6_K->qh, qh_idx) >> vh_shift;
                const int8_t * scales = bq6_K->scales + scale_offset;
                sc0[rr] = scales[0];
                sc1[rr] = scales[4];
                d[rr]   = bq6_K->d;
                p0[rr]  = ((vl      & 0x0F0F0F0F) | (((vh     ) << 4) & 0x30303030));
                p1[rr]  = (((vl>>4) & 0x0F0F0F0F) | (((vh >> 4) << 4) & 0x30303030));
            }
#pragma unroll
            for (int rr = 0; rr < rows_per_warp; ++rr) {
                float sumf = 0.0f;
                sumf += d8_0 * (ggml_cuda_dp4a(p0[rr], u0, n32_0) * sc0[rr]);
                sumf += d8_1 * (ggml_cuda_dp4a(p1[rr], u1, n32_1) * sc1[rr]);
                acc[rr] = q4x_add_rn(acc[rr], q4x_mul_rn(d[rr], sumf));
            }
        }
#pragma unroll
        for (int rr = 0; rr < rows_per_warp; ++rr) {
            const float s = warp_reduce_sum<warp_size>(acc[rr]);
            if (lane == 0) {
                dst_base[row0 + (uint32_t) (rr * nwarps + warp)] = s;
            }
        }
        return;
    }

#pragma unroll
    for (int rr = 0; rr < rows_per_warp; ++rr) {
        const uint32_t row = row0 + (uint32_t) (rr * nwarps + warp);
        if (row >= nrows_x) {
            break;
        }
        const uint32_t row_kbx = kbx_base + row * stride_row_x;
        float acc = 0.0f;
        for (int kbx = 0; kbx < blocks_per_row_x; ++kbx) {
            const block_q6_K * bq6_K = (const block_q6_K *) vx + row_kbx + kbx;
            const int vl = get_int_b2(bq6_K->ql, iqs);
            const int vh = get_int_b2(bq6_K->qh, qh_idx) >> vh_shift;

            const int8_t * scales = bq6_K->scales + scale_offset;
            const int sc0 = scales[0];
            const int sc1 = scales[4];
            const float d = bq6_K->d;

            const int p0 = ((vl      & 0x0F0F0F0F) | (((vh     ) << 4) & 0x30303030));
            const int p1 = (((vl>>4) & 0x0F0F0F0F) | (((vh >> 4) << 4) & 0x30303030));

            const block_q8_1 * y0 = &y[kbx * (QK_K / QK8_1) + bq8_offset];
            const block_q8_1 * y1 = &y[kbx * (QK_K / QK8_1) + bq8_offset + 2];
            const int u0 = get_int_b4(y0->qs, qs_idx);
            const int u1 = get_int_b4(y1->qs, qs_idx);
            const float d8_0 = __low2float(y0->ds);
            const float d8_1 = __low2float(y1->ds);
            const int n32_0 = ggml_cuda_dp4a((int) 0xE0E0E0E0u, u0, 0);
            const int n32_1 = ggml_cuda_dp4a((int) 0xE0E0E0E0u, u1, 0);

            float sumf = 0.0f;
            sumf += d8_0 * (ggml_cuda_dp4a(p0, u0, n32_0) * sc0);
            sumf += d8_1 * (ggml_cuda_dp4a(p1, u1, n32_1) * sc1);
            acc = q4x_add_rn(acc, q4x_mul_rn(d, sumf));
        }
        const float s = warp_reduce_sum<warp_size>(acc);
        if (lane == 0) {
            dst_base[row] = s;
        }
    }
}

// Barrier-free 1-wave-per-row Q5_K batch-invariant MMVQ (stages Q8_1 cols in LDS).
// Bit-identical to mul_mat_vec_q5_K_1wave_nold (same kbx = lane/16; kbx += 2 traversal,
// vec_dot_q5_K_q8_1_regs_acc_dot2, and warp_reduce_sum<32>).
template <int ncols_dst, int rows_per_warp>
__launch_bounds__(8 * 32, 4)
static __global__ void mul_mat_vec_q5_K_invariant_1wave(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    constexpr int warp_size = 32;
    constexpr int nwarps = 8;
    constexpr int rows_per_block = nwarps * rows_per_warp;
    constexpr int ints_per_block = sizeof(block_q8_1) / sizeof(int);

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y   = channel_dst;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int ltid = warp * warp_size + lane;

    const int blocks_per_row_x = (int) (ncols_x / QK_K);
    const int blocks_y         = (int) (ncols_x / QK8_1);
    const int nints_col        = blocks_y * ints_per_block;

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y * stride_sample_y + channel_y * stride_channel_y;

    extern __shared__ int q5k_lds[];
    int * act_lds = q5k_lds;

    mmvq_stage_q8_1_cols<ncols_dst>(act_lds, y, stride_col_y, 0, blocks_y, ltid, nwarps * warp_size);
    __syncthreads();

    const int half_warp  = lane >> 4;
    const int lane16     = lane & 15;
    const int q8_word    = lane16 & 3;
    const int bq8_offset = QR5_K * (lane16 >> 2);
    const int q5_byte    = 16 * bq8_offset + 4 * q8_word;
    const int qh_byte    = 4 * q8_word;

    const uint32_t kbx_base = sample_x * stride_sample_x + channel_x * stride_channel_x;
    float * dst_base        = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst;
    const uint32_t row0     = blockIdx.x * rows_per_block;

    if (row0 + (uint32_t) ((rows_per_warp - 1) * nwarps + warp) < nrows_x) {
        float acc[rows_per_warp][ncols_dst];
        uint32_t row_kbx[rows_per_warp];
#pragma unroll
        for (int rr = 0; rr < rows_per_warp; ++rr) {
            row_kbx[rr] = kbx_base + (row0 + (uint32_t) (rr * nwarps + warp)) * stride_row_x;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                acc[rr][j] = 0.0f;
            }
        }
        for (int kbx = half_warp; kbx < blocks_per_row_x; kbx += 2) {
            int      vl[rows_per_warp][2];
            int      vh[rows_per_warp][2];
            uint32_t sw[rows_per_warp][3];
            half2    dm5[rows_per_warp];
#pragma unroll
            for (int rr = 0; rr < rows_per_warp; ++rr) {
                const block_q5_K * bq5_K = (const block_q5_K *) vx + row_kbx[rr] + kbx;
                const uint4 hdr = *reinterpret_cast<const uint4 *>(bq5_K);
                memcpy(&dm5[rr], &hdr.x, sizeof(dm5[rr]));
                sw[rr][0] = hdr.y;
                sw[rr][1] = hdr.z;
                sw[rr][2] = hdr.w;
                const int * ql = (const int *) (bq5_K->qs + q5_byte);
                const int * qh = (const int *) (bq5_K->qh + qh_byte);
                vl[rr][0] = ql[0];
                vl[rr][1] = ql[4];
                vh[rr][0] = qh[0] >> bq8_offset;
                vh[rr][1] = qh[4] >> bq8_offset;
            }
            const int kby0 = (kbx * (QK_K / QK8_1) + bq8_offset) * ints_per_block;
            const int kby1 = kby0 + ints_per_block;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const int * ublk0 = act_lds + j * nints_col + kby0;
                const int * ublk1 = act_lds + j * nints_col + kby1;
                int u[2 * QR5_K];
                half2 ds8[QR5_K];
                const int ds0_bits = ublk0[0];
                const int ds1_bits = ublk1[0];
                memcpy(&ds8[0], &ds0_bits, sizeof(ds8[0]));
                memcpy(&ds8[1], &ds1_bits, sizeof(ds8[1]));
                u[0] = ublk0[1 + q8_word];
                u[1] = ublk0[1 + q8_word + 4];
                u[2] = ublk1[1 + q8_word];
                u[3] = ublk1[1 + q8_word + 4];
                int dot2[QR5_K];
#pragma unroll
                for (int i = 0; i < QR5_K; ++i) {
                    dot2[i] = ggml_cuda_dp4a(0x01010101, u[2*i+0], ggml_cuda_dp4a(0x01010101, u[2*i+1], 0));
                }
#pragma unroll
                for (int rr = 0; rr < rows_per_warp; ++rr) {
                    acc[rr][j] = vec_dot_q5_K_q8_1_regs_acc_dot2(
                        acc[rr][j], vl[rr], vh[rr], sw[rr], dm5[rr], u, dot2, ds8, bq8_offset);
                }
            }
        }
#pragma unroll
        for (int rr = 0; rr < rows_per_warp; ++rr) {
            const uint32_t row = row0 + (uint32_t) (rr * nwarps + warp);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float s = warp_reduce_sum<warp_size>(acc[rr][j]);
                if (lane == 0) {
                    dst_base[j * stride_col_dst + row] = s;
                }
            }
        }
        return;
    }

#pragma unroll
    for (int rr = 0; rr < rows_per_warp; ++rr) {
        const uint32_t row = row0 + (uint32_t) (rr * nwarps + warp);
        if (row >= nrows_x) {
            break;
        }
        const uint32_t row_kbx = kbx_base + row * stride_row_x;
        float acc[ncols_dst] = { 0.0f };
        for (int kbx = half_warp; kbx < blocks_per_row_x; kbx += 2) {
            const block_q5_K * bq5_K = (const block_q5_K *) vx + row_kbx + kbx;
            const uint4 hdr = *reinterpret_cast<const uint4 *>(bq5_K);
            half2 dm5;
            memcpy(&dm5, &hdr.x, sizeof(dm5));
            const uint32_t sw[3] = { hdr.y, hdr.z, hdr.w };
            const int * ql = (const int *) (bq5_K->qs + q5_byte);
            const int * qh = (const int *) (bq5_K->qh + qh_byte);
            const int vl[2] = { ql[0], ql[4] };
            const int vh[2] = { qh[0] >> bq8_offset, qh[4] >> bq8_offset };
            const int kby0 = (kbx * (QK_K / QK8_1) + bq8_offset) * ints_per_block;
            const int kby1 = kby0 + ints_per_block;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const int * ublk0 = act_lds + j * nints_col + kby0;
                const int * ublk1 = act_lds + j * nints_col + kby1;
                int u[2 * QR5_K];
                half2 ds8[QR5_K];
                const int ds0_bits = ublk0[0];
                const int ds1_bits = ublk1[0];
                memcpy(&ds8[0], &ds0_bits, sizeof(ds8[0]));
                memcpy(&ds8[1], &ds1_bits, sizeof(ds8[1]));
                u[0] = ublk0[1 + q8_word];
                u[1] = ublk0[1 + q8_word + 4];
                u[2] = ublk1[1 + q8_word];
                u[3] = ublk1[1 + q8_word + 4];
                int dot2[QR5_K];
#pragma unroll
                for (int i = 0; i < QR5_K; ++i) {
                    dot2[i] = ggml_cuda_dp4a(0x01010101, u[2*i+0], ggml_cuda_dp4a(0x01010101, u[2*i+1], 0));
                }
                acc[j] = vec_dot_q5_K_q8_1_regs_acc_dot2(
                    acc[j], vl, vh, sw, dm5, u, dot2, ds8, bq8_offset);
            }
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float s = warp_reduce_sum<warp_size>(acc[j]);
            if (lane == 0) {
                dst_base[j * stride_col_dst + row] = s;
            }
        }
    }
}

// Zero-LDS, zero-barrier 1-wave-per-row Q5_K MMVQ for T=1.
template <int rows_per_warp>
__launch_bounds__(8 * 32, 4)
static __global__ void mul_mat_vec_q5_K_1wave_nold(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    constexpr int warp_size = 32;
    constexpr int nwarps = 8;
    constexpr int rows_per_block = nwarps * rows_per_warp;

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y   = channel_dst;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int blocks_per_row_x = (int) (ncols_x / QK_K);
    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y * stride_sample_y + channel_y * stride_channel_y;

    const int half_warp  = lane >> 4;
    const int lane16     = lane & 15;
    const int q8_word    = lane16 & 3;
    const int bq8_offset = QR5_K * (lane16 >> 2);
    const int q5_byte    = 16 * bq8_offset + 4 * q8_word;
    const int qh_byte    = 4 * q8_word;

    const uint32_t kbx_base = sample_x * stride_sample_x + channel_x * stride_channel_x;
    float * dst_base        = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst;
    const uint32_t row0     = blockIdx.x * rows_per_block;

    if (row0 + (uint32_t) ((rows_per_warp - 1) * nwarps + warp) < nrows_x) {
        float acc[rows_per_warp];
        uint32_t row_kbx[rows_per_warp];
#pragma unroll
        for (int rr = 0; rr < rows_per_warp; ++rr) {
            acc[rr] = 0.0f;
            row_kbx[rr] = kbx_base + (row0 + (uint32_t) (rr * nwarps + warp)) * stride_row_x;
        }
        for (int kbx = half_warp; kbx < blocks_per_row_x; kbx += 2) {
            const block_q8_1 * by = y + kbx * (QK_K / QK8_1) + bq8_offset;
            int u[2 * QR5_K];
            half2 ds8[QR5_K];
            int dot2[QR5_K];
#pragma unroll
            for (int i = 0; i < QR5_K; ++i) {
                ds8[i] = by[i].ds;
                const int * q8 = (const int *) by[i].qs + q8_word;
                u[2*i+0] = q8[0];
                u[2*i+1] = q8[4];
                dot2[i] = ggml_cuda_dp4a(0x01010101, u[2*i+0], ggml_cuda_dp4a(0x01010101, u[2*i+1], 0));
            }
            int      vl[rows_per_warp][2];
            int      vh[rows_per_warp][2];
            uint32_t sw[rows_per_warp][3];
            half2    dm5[rows_per_warp];
#pragma unroll
            for (int rr = 0; rr < rows_per_warp; ++rr) {
                const block_q5_K * bq5_K = (const block_q5_K *) vx + row_kbx[rr] + kbx;
                const uint4 hdr = *reinterpret_cast<const uint4 *>(bq5_K);
                memcpy(&dm5[rr], &hdr.x, sizeof(dm5[rr]));
                sw[rr][0] = hdr.y;
                sw[rr][1] = hdr.z;
                sw[rr][2] = hdr.w;
                const int * ql = (const int *) (bq5_K->qs + q5_byte);
                const int * qh = (const int *) (bq5_K->qh + qh_byte);
                vl[rr][0] = ql[0];
                vl[rr][1] = ql[4];
                vh[rr][0] = qh[0] >> bq8_offset;
                vh[rr][1] = qh[4] >> bq8_offset;
            }
#pragma unroll
            for (int rr = 0; rr < rows_per_warp; ++rr) {
                acc[rr] = vec_dot_q5_K_q8_1_regs_acc_dot2(
                    acc[rr], vl[rr], vh[rr], sw[rr], dm5[rr], u, dot2, ds8, bq8_offset);
            }
        }
#pragma unroll
        for (int rr = 0; rr < rows_per_warp; ++rr) {
            const float s = warp_reduce_sum<warp_size>(acc[rr]);
            if (lane == 0) {
                dst_base[row0 + (uint32_t) (rr * nwarps + warp)] = s;
            }
        }
        return;
    }

#pragma unroll
    for (int rr = 0; rr < rows_per_warp; ++rr) {
        const uint32_t row = row0 + (uint32_t) (rr * nwarps + warp);
        if (row >= nrows_x) {
            break;
        }
        const uint32_t row_kbx = kbx_base + row * stride_row_x;
        float acc = 0.0f;
        for (int kbx = half_warp; kbx < blocks_per_row_x; kbx += 2) {
            const block_q5_K * bq5_K = (const block_q5_K *) vx + row_kbx + kbx;
            const uint4 hdr = *reinterpret_cast<const uint4 *>(bq5_K);
            half2 dm5;
            memcpy(&dm5, &hdr.x, sizeof(dm5));
            const uint32_t sw[3] = { hdr.y, hdr.z, hdr.w };
            const int * ql = (const int *) (bq5_K->qs + q5_byte);
            const int * qh = (const int *) (bq5_K->qh + qh_byte);
            const int vl[2] = { ql[0], ql[4] };
            const int vh[2] = { qh[0] >> bq8_offset, qh[4] >> bq8_offset };
            const block_q8_1 * by = y + kbx * (QK_K / QK8_1) + bq8_offset;
            int u[2 * QR5_K];
            half2 ds8[QR5_K];
            int dot2[QR5_K];
#pragma unroll
            for (int i = 0; i < QR5_K; ++i) {
                ds8[i] = by[i].ds;
                const int * q8 = (const int *) by[i].qs + q8_word;
                u[2*i+0] = q8[0];
                u[2*i+1] = q8[4];
                dot2[i] = ggml_cuda_dp4a(0x01010101, u[2*i+0], ggml_cuda_dp4a(0x01010101, u[2*i+1], 0));
            }
            acc = vec_dot_q5_K_q8_1_regs_acc_dot2(
                acc, vl, vh, sw, dm5, u, dot2, ds8, bq8_offset);
        }
        const float s = warp_reduce_sum<warp_size>(acc);
        if (lane == 0) {
            dst_base[row] = s;
        }
    }
}
#endif // defined(GGML_USE_HIP)

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false,
          int fixed_ncols_x = 0, bool unroll_k_loop_2 = false,
          bool reuse_rocmfp4_weights = false,
          bool c_fp3_packed24 = false, bool c_fp4_x4 = false,
          bool c_width_invariant = false, int c_row_warps = 1, int c_wave_rows = 1, int c_invariant_rpb = 1,
          int c_invariant_lds_waves = 0>
__launch_bounds__(calc_nwarps(type, c_width_invariant ? 1 : ncols_dst, get_device_table_id())*(c_invariant_lds_waves > 0 ? c_invariant_lds_waves : c_row_warps)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids, const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const bool ids_tokenwise_samples) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    // Width-invariant launches keep the single-column block shape, so each
    // column's K traversal and reduction match a one-column product exactly.
    constexpr int shape_cols = c_width_invariant ? 1 : ncols_dst;
    constexpr int nwarps = calc_nwarps(type, shape_cols, table_id);
    // c_row_warps > 1 stacks independent one-wave rows in one block: warp y
    // owns c_wave_rows consecutive rows starting at
    // c_wave_rows*(blockIdx.x*c_row_warps + y). Each row keeps the one-wave
    // schedule, its own accumulator and its own warp reduction; the rows of a
    // wave share the activation loads. The host launches it only where the
    // table picks one wave and one row.
    static_assert(c_wave_rows == 1 || c_row_warps > 1, "rows per wave need the multi-row block");
    // c_invariant_rpb > 1 hands a width-invariant wave several weight rows: the per-row kbx traversal, per-lane
    // accumulation and warp reduction are those of the single-row launch, the wave only shares the activation loads.
    // Only meaningful on the single-wave block shape (the host selects it only there); other tables keep theirs.
    static_assert(c_invariant_rpb == 1 || (c_width_invariant && c_row_warps == 1),
                  "invariant rows per wave need a width-invariant single-row-warp launch");
    constexpr int rows_per_cuda_block = c_row_warps > 1 ? c_wave_rows :
        (c_invariant_rpb > 1 && nwarps == 1 && !small_k) ? c_invariant_rpb :
        calc_rows_per_block(shape_cols, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    if constexpr (c_row_warps > 1 && (nwarps != 1 || calc_rows_per_block(shape_cols, table_id, small_k, nwarps) != 1)) {
        NO_DEVICE_CODE;
        return;
    }
    // The multi-row block is a wave32 kernel (DPP / permlanex16 exchanges, 32-lane
    // row schedule); the host only launches it on wave32 parts, and a wave64
    // target (gfx9) compiles it to an inert stub.
    if constexpr (c_row_warps > 1 && warp_size != 32) {
        NO_DEVICE_CODE;
        return;
    }
    // c_invariant_lds_waves > 0: that many width-invariant waves share a block (and its LDS copy of the
    // activation), each with its own rows_per_cuda_block weight rows; same contract as c_row_warps.
    // The host launches it only where the device table runs the single-column shape as one wave (the
    // host compilation pass and other tables see a plain kernel).
    static_assert(c_invariant_lds_waves == 0 ||
                  (type == GGML_TYPE_Q8_0 && c_width_invariant && c_row_warps == 1 &&
                   mmvq_invariant_lds_chunk(ncols_dst) % (vdr*warp_size/qi) == 0),
                  "LDS-staged invariant launch needs Q8_0 width-invariant rows and whole iterations per chunk");
    constexpr int lds_waves = (c_invariant_lds_waves > 0 && nwarps == 1 && rows_per_cuda_block == c_invariant_rpb)
        ? c_invariant_lds_waves : 0;
    constexpr int block_row_waves = c_row_warps > 1 ? c_row_warps : (lds_waves > 0 ? lds_waves : 1);
#if defined(GGML_USE_HIP)
    // threadIdx.y is wave-uniform here; readfirstlane makes the row, and so
    // the weight and dst addressing, scalar.
    const     int warp_row = block_row_waves > 1 ? __builtin_amdgcn_readfirstlane(threadIdx.y) : 0;
#else
    const     int warp_row = block_row_waves > 1 ? (int) threadIdx.y : 0;
#endif // defined(GGML_USE_HIP)
    const     int tid = block_row_waves > 1 ? (int) threadIdx.x : (int) (warp_size*threadIdx.y + threadIdx.x);
    const     int row0 = rows_per_cuda_block*(block_row_waves*(int) blockIdx.x + warp_row);
    const     int blocks_per_row_x = (fixed_ncols_x > 0 ? fixed_ncols_x : ncols_x) / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    // Multi-row IQ2_XXS / IQ3_XXS blocks decode from a shared-memory grid
    // table (see the fixed-K loop) and reduce with warp_reduce_sum_wave32_dpp.
    constexpr bool iq_shared_grid = (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ3_XXS) &&
        fixed_ncols_x > 0 && c_row_warps > 1 && warp_size == 32;
#if defined(GGML_USE_HIP)
    constexpr bool iq2xxs_levels = true;
#else
    constexpr bool iq2xxs_levels = false;
#endif // defined(GGML_USE_HIP)
    GGML_UNUSED(iq2xxs_levels);
    static_assert(!iq_shared_grid || ncols_dst == 1, "the IQ shared-grid path is a one-column kernel");

    static_assert(fixed_ncols_x == 0 ||
                  type == GGML_TYPE_Q3_0_ROCMFPX ||
                  type == GGML_TYPE_Q2_0_ROCMFP2 ||
                  type == GGML_TYPE_IQ2_XXS ||
                  type == GGML_TYPE_IQ3_XXS,
                  "fixed-K decode specialization is limited to profiled ROCmFP2/FP3/IQ2_XXS/IQ3_XXS types");
    static_assert(!unroll_k_loop_2 || type == GGML_TYPE_Q4_0_ROCMFP4_FAST,
                  "partial K-loop unrolling is limited to the profiled FP4FAST path");
    static_assert(!reuse_rocmfp4_weights ||
                  (type == GGML_TYPE_Q4_0_ROCMFP4_FAST &&
                   ncols_dst >= 2 && ncols_dst <= ROCMFP4_REUSE_MAX_COLS &&
                   fixed_ncols_x == 0 && !unroll_k_loop_2),
                  "weight reuse is limited to the two- to sixteen-column FP4FAST path");
    static_assert(!c_fp3_packed24 || type == GGML_TYPE_Q3_0_ROCMFPX,
                  "packed FP3 MMVQ specialization requires ROCmFP3 weights");
    static_assert(!c_fp4_x4 ||
                      (type == GGML_TYPE_Q4_0_ROCMFP4_FAST &&
                       (ncols_dst == 4 || ncols_dst == 5)),
                  "FP4 x4 MMVQ specialization requires ROCmFP4-fast q4/q5");
    const uint32_t channel_dst = blockIdx.y;

    const bool has_ids = ids != nullptr;
    const bool ids_multi_col = has_ids && ncols_dst > 1;

    const uint32_t sample_dst = blockIdx.z;
    const uint32_t ids_col    = ids_tokenwise_samples ? sample_dst : 0;
    const int32_t  channel_x_raw = has_ids ? ids[channel_dst + ids_col*ids_stride] : 0;
    const bool     channel_valid = !has_ids || channel_x_raw >= 0;
    // Negative MUL_MAT_ID entries are masked routes.  Clamp the address to a
    // valid expert before doing any pointer arithmetic; channel_valid then
    // suppresses every expert-weight/bias read and forces a zero result.
    const uint32_t channel_x  = has_ids ? (channel_valid ? (uint32_t) channel_x_raw : 0u)
                                        : fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y  = has_ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;

    uint32_t channel_xs[ncols_dst];
    bool channel_valids[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const int32_t raw = ids_multi_col ? ids[channel_dst + j*ids_stride] : channel_x_raw;
        channel_valids[j] = !has_ids || raw >= 0;
        channel_xs[j] = channel_valids[j] ? (uint32_t) raw : 0u;
        if (!has_ids) {
            channel_xs[j] = channel_x;
        }
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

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


    float x_biases[ncols_dst]    = { 0.0f };
    float gate_biases[ncols_dst] = { 0.0f };
    if constexpr (has_fusion) {
        if (use_bias) {
            const float * x_bias_base = x_bias + sample_dst*stride_sample_dst + row0;
            // 1. Hide latency by prefetching bias and gate here
            // 2. load only on threads that won't die after partial sum calculation
            if (threadIdx.x < rows_per_cuda_block && (block_row_waves > 1 || threadIdx.y == 0) &&
                (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    if (!channel_valids[j]) {
                        continue;
                    }
                    const uint32_t channel_bias = has_ids ? channel_xs[j] : channel_dst;
                    const uint32_t col_offset   = ids_multi_col ? 0 : j*stride_col_dst;
                    x_biases[j] = x_bias_base[channel_bias*stride_channel_dst + col_offset + threadIdx.x];
                }
            }
        }
        if (use_gate_bias) {
            const float * gate_bias_base = gate_bias + sample_dst*stride_sample_dst + row0;
            if (threadIdx.x < rows_per_cuda_block && (block_row_waves > 1 || threadIdx.y == 0) &&
                (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    if (!channel_valids[j]) {
                        continue;
                    }
                    const uint32_t channel_bias = has_ids ? channel_xs[j] : channel_dst;
                    const uint32_t col_offset   = ids_multi_col ? 0 : j*stride_col_dst;
                    gate_biases[j] = gate_bias_base[channel_bias*stride_channel_dst + col_offset + threadIdx.x];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;

    if constexpr (reuse_rocmfp4_weights) {
        const int kbx_offset = sample_x*stride_sample_x +
                               channel_x*stride_channel_x + row0*stride_row_x;
        for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (tid % (qi/vdr));

#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                float dots[ncols_dst];
                vec_dot_rocmfp4_fast_q8_1_ncols<ncols_dst>(
                    vx, y, stride_col_y, kby,
                    kbx_offset + i*stride_row_x + kbx, kqs, dots);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    tmp[j][i] += dots[j];
                }
                if constexpr (has_fusion) {
                    if (use_gate) {
                        float gate_dots[ncols_dst];
                        vec_dot_rocmfp4_fast_q8_1_ncols<ncols_dst>(
                            vgate, y, stride_col_y, kby,
                            kbx_offset + i*stride_row_x + kbx, kqs, gate_dots);
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            tmp_gate[j][i] += gate_dots[j];
                        }
                    }
                }
            }
        }
    } else if constexpr (fixed_ncols_x > 0) {
        static_assert(fixed_ncols_x % qk == 0, "fixed K must contain whole quant blocks");
        constexpr int fixed_blocks = fixed_ncols_x/qk;
        constexpr int fixed_iters = (fixed_blocks + blocks_per_iter - 1) / blocks_per_iter;

        // Multi-row IQ2_XXS / IQ3_XXS blocks copy the grid (2 KiB / 1 KiB) to
        // shared memory once: the lane-divergent lookups become LDS reads
        // instead of vector-cache gathers. On HIP the IQ2_XXS copy is the
        // level table (iq2_xxs_grid_levels); the decoded weights, and so every
        // dot product, are unchanged.
        const void * iq_grid_src = nullptr;
        if constexpr (iq_shared_grid) {
            // A masked route (negative id) makes the whole block's rows zero,
            // exactly as the loop below would, and validity is per block
            // (blockIdx.y), so every wave leaves before the barrier.
            if (!channel_valids[0]) {
                if (threadIdx.x < rows_per_cuda_block &&
                    (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
                    dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x] = 0.0f;
                }
                return;
            }
            const int block_tid = warp_size*threadIdx.y + threadIdx.x;
            if constexpr (type == GGML_TYPE_IQ2_XXS) {
                // Each thread copies two adjacent entries: one 16-byte load.
                __shared__ uint2 iq2xxs_grid_shared[256];
                for (int l = 2*block_tid; l < 256; l += 2*c_row_warps*warp_size) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const uint2 grid = ((const uint2 *) iq2xxs_grid)[l + e];
#if defined(GGML_USE_HIP)
                        iq2xxs_grid_shared[l + e] = iq2_xxs_grid_levels(grid);
#else
                        iq2xxs_grid_shared[l + e] = grid;
#endif // defined(GGML_USE_HIP)
                    }
                }
                iq_grid_src = iq2xxs_grid_shared;
            } else {
                __shared__ uint32_t iq3xxs_grid_shared[256];
                for (int l = block_tid; l < 256; l += c_row_warps*warp_size) {
                    iq3xxs_grid_shared[l] = iq3xxs_grid[l];
                }
                iq_grid_src = iq3xxs_grid_shared;
            }
            __syncthreads();
        }
        GGML_UNUSED(iq_grid_src);

        // K = 2304 leaves one block for the last iteration, i.e. lanes 0-7 of
        // each row. With two rows per wave, lanes 8r..8r+7 decode row r's
        // part of it in one pass and lanes 0-7 take row 1's two factors
        // through ROW_XMASK DPP (lane n <- lane n^8), then form d*sumi and add
        // it themselves: every accumulator adds the same product in the same
        // order as before.
        constexpr bool iq_pack_tail = iq_shared_grid && !has_fusion &&
            rows_per_cuda_block == 2 && fixed_blocks % blocks_per_iter == 1;

#pragma unroll
        for (int iter = 0; iter < fixed_iters; ++iter) {
            if constexpr (iq_pack_tail) {
                if (iter == fixed_iters - 1) {
                    constexpr int lanes_per_block = qi/vdr;
                    const int tail_row = tid / lanes_per_block;
                    const int kqs = vdr * (tid % lanes_per_block);
                    const int kbx_offset = sample_x*stride_sample_x + channel_xs[0]*stride_channel_x + row0*stride_row_x;
                    float tail_d = 0.0f;
                    int tail_sumi = 0;
                    if (tail_row < rows_per_cuda_block) {
                        vec_dot_iq_shared_grid_parts<type, iq2xxs_levels>(
                            vx, &y[(fixed_blocks - 1)*(qk/QK8_1)],
                            kbx_offset + tail_row*stride_row_x + fixed_blocks - 1, kqs, iq_grid_src,
                            tail_d, tail_sumi);
                    }
                    const float tail_d1    = __int_as_float(warp_shfl_xor_wave32<lanes_per_block>(__float_as_int(tail_d)));
                    const int   tail_sumi1 = warp_shfl_xor_wave32<lanes_per_block>(tail_sumi);
                    if (tail_row == 0) {
                        tmp[0][0] += tail_d  * tail_sumi;
                        tmp[0][1] += tail_d1 * tail_sumi1;
                    }
                    continue;
                }
            }
            const int kbx = tid / (qi/vdr) + iter*blocks_per_iter;
            if constexpr (fixed_blocks % blocks_per_iter != 0) {
                if (kbx >= fixed_blocks) {
                    continue;
                }
            }
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (tid % (qi/vdr));

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (!channel_valids[j]) {
                    continue;
                }
                const int kbx_offset = sample_x*stride_sample_x + channel_xs[j]*stride_channel_x + row0*stride_row_x;
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if constexpr (iq_shared_grid) {
                        tmp[j][i] += vec_dot_iq_shared_grid<type, iq2xxs_levels>(
                            vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs, iq_grid_src);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_iq_shared_grid<type, iq2xxs_levels>(
                                    vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs,
                                    iq_grid_src);
                            }
                        }
                    } else {
                        tmp[j][i] += vec_dot_q_mmvq<type, c_fp3_packed24>(
                            vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q_mmvq<type, c_fp3_packed24>(
                                    vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                            }
                        }
                    }
                }
            }
        }
    } else if constexpr (lds_waves > 0) {
        // The block stages the T activation columns' q8_1 blocks (their 36-byte memory layout, verbatim) in
        // LDS and its waves dot weight rows against them from there. Whole-K staging (the columns fit the
        // LDS): staged once, then the waves take row groups of rows_per_cuda_block rows from a block-local
        // counter, block b owning row groups b, b + gridDim.x, b + 2 gridDim.x, ... so the launch sweeps the
        // weights front to back like the one-column kernel (ids_stride carries the row count on this launch;
        // ids is null; a per-block contiguous share put every block's stream on the same 4 KiB phase on
        // attn_qkv and cost 30%). Otherwise MMVQ_INVARIANT_LDS_CHUNK blocks per
        // column at a time for the wave's single row group. Either way each lane visits the kbx sequence of
        // the one-column kernel (chunk bounds are multiples of blocks_per_iter), the q8_0/q8_1 ints and
        // scales are the same values read from LDS instead of global memory, and the dp4a chain, per-lane
        // accumulation and warp reduction are untouched.
        extern __shared__ int mmvq_act_lds[];
        constexpr int ints_per_block = sizeof(block_q8_1)/sizeof(int);
        constexpr int lds_threads = warp_size*lds_waves;
        const int ltid = warp_size*threadIdx.y + threadIdx.x;
        const int kqs = vdr * (tid % (qi/vdr));
        const int kbx_base = sample_x*stride_sample_x + channel_x*stride_channel_x;
        if (!has_fusion && mmvq_invariant_lds_whole(ncols_dst, blocks_per_row_x)) {
            __shared__ int next_rg;
            const int nints = blocks_per_row_x*ints_per_block;
            mmvq_stage_q8_1_cols<ncols_dst>(mmvq_act_lds, y, stride_col_y, 0, blocks_per_row_x, ltid, lds_threads);
            if (ltid == 0) {
                next_rg = 0;
            }
            __syncthreads();
            const int nrg = (int) ids_stride / rows_per_cuda_block;
            float * dst_base = dst + sample_dst*stride_sample_dst + channel_dst*stride_channel_dst;
            for (;;) {
                int rg = 0;
                if (threadIdx.x == 0) {
                    rg = atomicAdd(&next_rg, 1);
                }
                rg = blockIdx.x + __shfl_sync(0xffffffff, rg, 0, warp_size)*gridDim.x;
                if (rg >= nrg) {
                    break;
                }
                const int rowp = rg*rows_per_cuda_block;
                const int kbx_offset = kbx_base + rowp*stride_row_x;
                float acc[ncols_dst][rows_per_cuda_block] = {{0.0f}};
                for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const int * ublk = mmvq_act_lds + j*nints + kbx*ints_per_block;
#pragma unroll
                        for (int i = 0; i < rows_per_cuda_block; ++i) {
                            acc[j][i] += vec_dot_q8_0_q8_1_lds(vx, kbx_offset + i*stride_row_x + kbx, kqs, ublk);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        acc[j][i] = warp_reduce_sum<warp_size>(acc[j][i]);
                    }
                    if (threadIdx.x < rows_per_cuda_block) {
                        dst_base[j*stride_col_dst + rowp + threadIdx.x] = acc[j][threadIdx.x];
                    }
                }
            }
            return;
        }
        const int kbx_offset = kbx_base + row0*stride_row_x;
        constexpr int lds_chunk = mmvq_invariant_lds_chunk(ncols_dst);
        for (int c0 = 0; c0 < blocks_per_row_x; c0 += lds_chunk) {
            const int nbc = min(lds_chunk, blocks_per_row_x - c0);
            const int nints = nbc*ints_per_block;
            if (c0 > 0) {
                __syncthreads();  // every wave is done with the previous chunk
            }
            mmvq_stage_q8_1_cols<ncols_dst>(mmvq_act_lds, y, stride_col_y, c0, nbc, ltid, lds_threads);
            __syncthreads();
            for (int kbx = c0 + tid / (qi/vdr); kbx < c0 + nbc; kbx += blocks_per_iter) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const int * ublk = mmvq_act_lds + j*nints + (kbx - c0)*ints_per_block;
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp[j][i] += vec_dot_q8_0_q8_1_lds(vx, kbx_offset + i*stride_row_x + kbx, kqs, ublk);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q8_0_q8_1_lds(vgate, kbx_offset + i*stride_row_x + kbx, kqs, ublk);
                            }
                        }
                    }
                }
            }
        }
    } else if constexpr (unroll_k_loop_2) {
#pragma unroll 2
        for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (tid % (qi/vdr));

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (!channel_valids[j]) {
                    continue;
                }
                const int kbx_offset = sample_x*stride_sample_x + channel_xs[j]*stride_channel_x + row0*stride_row_x;
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q_mmvq<type, c_fp3_packed24>(
                        vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q_mmvq<type, c_fp3_packed24>(
                                vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    } else {
        uint32_t row_off[rows_per_cuda_block];
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            const uint32_t ri = (uint32_t) (row0 + i);
            row_off[i] = (rows_per_cuda_block == 1 || ri < nrows_x ? ri : nrows_x - 1) * stride_row_x;
        }
        for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (tid % (qi/vdr));

            if constexpr (c_fp4_x4) {
                const int kbx_offset = sample_x*stride_sample_x +
                    channel_xs[0]*stride_channel_x + row0*stride_row_x;
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const float4 dots = vec_dot_rocmfp4_fast_q8_1_x4(
                        vx,
                        &y[0*stride_col_y + kby],
                        &y[1*stride_col_y + kby],
                        &y[2*stride_col_y + kby],
                        &y[3*stride_col_y + kby],
                        kbx_offset + i*stride_row_x + kbx, kqs);
                    tmp[0][i] += dots.x;
                    tmp[1][i] += dots.y;
                    tmp[2][i] += dots.z;
                    tmp[3][i] += dots.w;
                    if constexpr (ncols_dst == 5) {
                        tmp[4][i] += vec_dot_q_mmvq<type, false>(
                            vx, &y[4*stride_col_y + kby],
                            kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            const float4 gate_dots =
                                vec_dot_rocmfp4_fast_q8_1_x4(
                                    vgate,
                                    &y[0*stride_col_y + kby],
                                    &y[1*stride_col_y + kby],
                                    &y[2*stride_col_y + kby],
                                    &y[3*stride_col_y + kby],
                                    kbx_offset + i*stride_row_x + kbx,
                                    kqs);
                            tmp_gate[0][i] += gate_dots.x;
                            tmp_gate[1][i] += gate_dots.y;
                            tmp_gate[2][i] += gate_dots.z;
                            tmp_gate[3][i] += gate_dots.w;
                            if constexpr (ncols_dst == 5) {
                                tmp_gate[4][i] +=
                                    vec_dot_q_mmvq<type, false>(
                                        vgate, &y[4*stride_col_y + kby],
                                        kbx_offset + i*stride_row_x + kbx,
                                        kqs);
                            }
                        }
                    }
                }
                continue;
            }

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (!channel_valids[j]) {
                    continue;
                }
                const int kbx_base = sample_x*stride_sample_x + channel_xs[j]*stride_channel_x;
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const int kbx_row = kbx_base + (int) row_off[i] + kbx;
                    tmp[j][i] += vec_dot_q_mmvq<type, c_fp3_packed24>(
                        vx, &y[j*stride_col_y + kby], kbx_row, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q_mmvq<type, c_fp3_packed24>(
                                vgate, &y[j*stride_col_y + kby], kbx_row, kqs);
                        }
                    }
                }
            }
        }
    }

    // A one-wave specialization has no cross-wave partials. Avoid reserving
    // shared memory and issuing a block barrier in that common decode path.
    // This does not change the per-lane accumulation or warp reduction order.
    if constexpr (nwarps > 1) {
        __shared__ float tmp_shared[nwarps-1][ncols_dst][rows_per_cuda_block][warp_size];
        __shared__ float tmp_shared_gate[has_fusion ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
        if constexpr (!has_fusion) {
            (void) tmp_shared_gate;
        } else if (!use_gate) {
            (void) tmp_shared_gate;
        }

        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                        }
                    }
                }
            }
        }

        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }
            }
        }
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            if constexpr (iq_shared_grid) {
                tmp[j][i] = warp_reduce_sum_wave32_dpp(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = warp_reduce_sum_wave32_dpp(tmp_gate[j][i]);
                    }
                }
            } else {
                tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }
            }
        }

        if (threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            float result = 0.0f;
            if (channel_valids[j]) {
                result = tmp[j][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_bias) {
                        result += x_biases[j];
                    }
                    if (use_gate) {
                        float gate_value = tmp_gate[j][threadIdx.x];
                        if (use_gate_bias) {
                            gate_value += gate_biases[j];
                        }
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI: {
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result, glu_param0, glu_param1);
                                break;
                            }
                            case GGML_GLU_OP_SWIGLU_DS4: {
                                if (gate_value_scale != 1.0f) {
                                    gate_value *= gate_value_scale;
                                }
                                if (x_value_scale != 1.0f) {
                                    result *= x_value_scale;
                                }
                                result = ggml_cuda_op_swiglu_ds4_single(gate_value, result, glu_param0);
                                break;
                            }
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
            }
            dst[j*stride_col_dst + threadIdx.x] = result;
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, vgate, active_glu, glu_param0, glu_param1, gate_value_scale, x_value_scale, gate_bias, x_bias, x_biases, gate_biases, tmp_gate);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block, int c_warp_groups,
          bool has_fusion, bool sparse_warp_blocks,
          bool c_fp3_packed24 = false, bool c_fp2_packed32 = false,
          bool c_prefetch = false, int c_prefetch_iters = 0>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t nchannels_dst, const uint32_t ids_stride,
        const bool compact_masked_ids, const bool aligned_shared_ids) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    GGML_UNUSED(vec_dot_q_cuda);
    static_assert(c_warp_groups == 1 || c_warp_groups == 2 || c_warp_groups == 4,
                  "unsupported MoE warp-group count");

    // Hybrid expert ownership leaves negative IDs in either the hot or cold
    // graph.  The original (warp_size, n_tokens) block keeps invalid token
    // warps resident beside valid ones.  The sparse-owner variant gives every
    // token/route pair its own one-warp block so invalid routes retire without
    // consuming the valid block's occupancy.  The per-warp K traversal and
    // accumulation order are unchanged.
    const uint32_t token_idx = sparse_warp_blocks
        ? (uint32_t) blockIdx.y % ncols_dst
        : (uint32_t) threadIdx.y % ncols_dst;
    const uint32_t row_group = sparse_warp_blocks
        ? 0u
        : (uint32_t) threadIdx.y / ncols_dst;
    const int row0 = c_rows_per_block *
        ((int) blockIdx.x * c_warp_groups + (int) row_group);
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;
    GGML_UNUSED(blocks_per_iter);

    const uint32_t compact_slot = sparse_warp_blocks
        ? (uint32_t) blockIdx.y / ncols_dst
        : (uint32_t) blockIdx.y;

    // The final grid block can contain a row group whose first output row is
    // already outside nrows_x.  This branch is uniform within that warp and
    // the kernel has no block-wide synchronization.
    if (token_idx >= ncols_dst || (uint32_t) row0 >= nrows_x) {
        return;
    }

    // Pack owner-valid routes into the low block slots without changing the
    // logical output layout.  In the heterogeneous graph each owner receives
    // the same six route positions with non-owned IDs masked to -1.  Leaving
    // those holes interleaved makes nearly every (route, q-token) block carry
    // at least one valid warp, so invalid warps occupy the Strix wave beside
    // useful work.  The stable permutation below executes valid routes first
    // but writes every result back to its original route position.  Down MMVQ
    // and route weighting therefore retain their original indexing and
    // floating-point reduction order.
    uint32_t channel_dst = compact_slot;
    int32_t channel_x_raw = -1;
    const int32_t encoded_id = ids[compact_slot + token_idx * ids_stride];
    const bool has_aligned_id = aligned_shared_ids &&
        (((uint32_t) encoded_id & 0x7f000000u) == 0x5a000000u);
    if (has_aligned_id) {
        channel_dst = ((uint32_t) encoded_id >> 16) & 0xffu;
        if (encoded_id >= 0) {
            channel_x_raw = encoded_id & 0xffff;
        } else {
            channel_x_raw = -1;
        }
    } else if (compact_masked_ids) {
        uint32_t n_valid = 0;
        for (uint32_t c = 0; c < nchannels_dst; ++c) {
            const int32_t id = ids[c + token_idx * ids_stride];
            n_valid += id >= 0;
        }

        const bool want_valid = compact_slot < n_valid;
        uint32_t rank = want_valid ? compact_slot : compact_slot - n_valid;
        for (uint32_t c = 0; c < nchannels_dst; ++c) {
            const int32_t id = ids[c + token_idx * ids_stride];
            const bool valid = id >= 0;
            if (valid == want_valid) {
                if (rank == 0) {
                    channel_dst = c;
                    channel_x_raw = valid ? id : -1;
                    break;
                }
                --rank;
            }
        }
    } else {
        channel_x_raw = ids[channel_dst + token_idx * ids_stride];
    }
    // Expert IDs alone cannot distinguish a zero-weight padding duplicate
    // from a valid repeated route. Never suppress a route without its weight.
    const bool channel_valid = channel_x_raw >= 0;
    const uint32_t channel_x = channel_valid ? (uint32_t) channel_x_raw : 0u;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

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

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    // c_prefetch: the loop that issues several K steps of loads before the
    // dot products (ROCmFP2 and Q4_K); same terms, same order.
    if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2 && c_prefetch) {
        if (channel_valid) {
            mul_mat_vec_q_moe_fp2_prefetch<c_rows_per_block, has_fusion>(
                vx, vgate, use_gate, y, kbx_offset, stride_row_x,
                blocks_per_row_x, tmp, tmp_gate);
        }
    } else if constexpr (type == GGML_TYPE_Q4_K && c_prefetch) {
        if (channel_valid) {
            mul_mat_vec_q_moe_q4k_prefetch<c_rows_per_block, has_fusion, c_prefetch_iters>(
                vx, vgate, use_gate, y, kbx_offset, stride_row_x,
                blocks_per_row_x, tmp, tmp_gate);
        }
    } else if constexpr (type == GGML_TYPE_Q5_K && c_prefetch) {
        if (channel_valid) {
            mul_mat_vec_q_moe_q5k_prefetch<c_rows_per_block, has_fusion, c_prefetch_iters>(
                vx, vgate, use_gate, y, kbx_offset, stride_row_x,
                blocks_per_row_x, tmp, tmp_gate);
        }
    } else if constexpr (type == GGML_TYPE_Q6_K && c_prefetch) {
        if (channel_valid) {
            mul_mat_vec_q_moe_q6k_prefetch<c_rows_per_block, has_fusion, (c_prefetch_iters > 0 ? c_prefetch_iters : 2)>(
                vx, vgate, use_gate, y, kbx_offset, stride_row_x,
                blocks_per_row_x, tmp, tmp_gate);
        }
    } else if constexpr (type == GGML_TYPE_IQ4_NL) {
        if (channel_valid) {
            const int valid_rows = min(c_rows_per_block, (int) nrows_x - row0);
            mul_mat_vec_q_moe_iq4nl_cached_prefetch<c_rows_per_block, has_fusion>(
                vx, vgate, use_gate, y, kbx_offset, stride_row_x,
                blocks_per_row_x, tmp, tmp_gate, valid_rows);
        }
    } else if (channel_valid) {
        for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2 &&
                              c_fp2_packed32) {
                    tmp[i] += vec_dot_rocmfpx_fp2_q8_1_packed32(
                        vx, &y[kby], kbx_offset + i*stride_row_x + kbx,
                        kqs);
                } else if constexpr (type == GGML_TYPE_Q3_0_ROCMFPX &&
                              c_fp3_packed24) {
                    tmp[i] += vec_dot_rocmfpx_fp3_q8_1_packed24(
                        vx, &y[kby], kbx_offset + i*stride_row_x + kbx,
                        kqs);
                } else {
                    tmp[i] += vec_dot_q_mmvq<type, false>(
                        vx, &y[kby], kbx_offset + i*stride_row_x + kbx,
                        kqs);
                }
                if constexpr (has_fusion) {
                    if (use_gate) {
                        if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2 &&
                                      c_fp2_packed32) {
                            tmp_gate[i] += vec_dot_rocmfpx_fp2_q8_1_packed32(
                                vgate, &y[kby],
                                kbx_offset + i*stride_row_x + kbx, kqs);
                        } else if constexpr (type == GGML_TYPE_Q3_0_ROCMFPX &&
                                      c_fp3_packed24) {
                            tmp_gate[i] += vec_dot_rocmfpx_fp3_q8_1_packed24(
                                vgate, &y[kby],
                                kbx_offset + i*stride_row_x + kbx, kqs);
                        } else {
                            tmp_gate[i] += vec_dot_q_mmvq<type, false>(
                                vgate, &y[kby],
                                kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    }

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = 0.0f;
        if (channel_valid) {
            result = tmp[threadIdx.x];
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
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result, glu_param0, glu_param1);
                            break;
                        case GGML_GLU_OP_SWIGLU_DS4:
                            if (gate_value_scale != 1.0f) {
                                gate_value *= gate_value_scale;
                            }
                            if (x_value_scale != 1.0f) {
                                result *= x_value_scale;
                            }
                            result = ggml_cuda_op_swiglu_ds4_single(gate_value, result, glu_param0);
                            break;
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, vgate, x_bias, gate_bias, active_glu, glu_param0, glu_param1, gate_value_scale, x_value_scale, tmp_gate);
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false,
        const bool width_invariant = false, const int invariant_rpb = 1, const int invariant_lds_waves = 0) {
    const int shape_cols = width_invariant ? 1 : ncols_dst;
    const int nwarps = calc_nwarps(type, shape_cols, table_id);
    const int rpb = (width_invariant && invariant_rpb > 1 && nwarps == 1 && !small_k)
        ? invariant_rpb : calc_rows_per_block(shape_cols, table_id, small_k, nwarps);
    const int block_waves = invariant_lds_waves > 0 ? invariant_lds_waves : 1;
    const int64_t nblocks = (nrows_x + rpb*block_waves - 1) / (rpb*block_waves);
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps*block_waves, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false,
         int fixed_ncols_x = 0, bool unroll_k_loop_2 = false,
         bool reuse_rocmfp4_weights = false,
         bool fp3_packed24 = false, bool fp4_x4 = false,
         bool width_invariant = false, int row_warps = 1, int wave_rows = 1, int invariant_rpb = 1, int invariant_lds_waves = 0>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream, const bool ids_tokenwise_samples = false) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if (has_fusion) {
        mul_mat_vec_q<type, c_ncols_dst, true, small_k, fixed_ncols_x,
                      unroll_k_loop_2, reuse_rocmfp4_weights, fp3_packed24,
                      fp4_x4, width_invariant, row_warps, wave_rows, invariant_rpb, invariant_lds_waves><<<block_nums, block_dims, nbytes_shared, stream>>>
            (vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
             channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
             sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, ids_tokenwise_samples);
        return;
    }

    mul_mat_vec_q<type, c_ncols_dst, false, small_k, fixed_ncols_x,
                  unroll_k_loop_2, reuse_rocmfp4_weights, fp3_packed24,
                  fp4_x4, width_invariant, row_warps, wave_rows, invariant_rpb, invariant_lds_waves><<<block_nums, block_dims, nbytes_shared, stream>>>
        (vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, ids_tokenwise_samples);
}

#if defined(GGML_USE_HIP)
template <ggml_type type, int fixed_ncols_x, int row_warps = 1, int wave_rows = 1>
static void mul_mat_vec_rocmfpx_fixed_k_launch(
        const void * vx, const void * vy, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t nchannels_dst, const uint32_t stride_row_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t nsamples_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y,
        const uint32_t stride_sample_dst, const uint32_t ids_stride,
        const int warp_size, cudaStream_t stream, const bool ids_tokenwise_samples = false) {
    static_assert(type == GGML_TYPE_Q3_0_ROCMFPX ||
                  type == GGML_TYPE_Q2_0_ROCMFP2 ||
                  type == GGML_TYPE_IQ2_XXS ||
                  type == GGML_TYPE_IQ3_XXS,
                  "fixed-K helper is limited to profiled ROCmFP2/FP3/IQ2_XXS/IQ3_XXS kernels");
    static_assert(fixed_ncols_x == 2048 || fixed_ncols_x == 4096 ||
                  fixed_ncols_x == 2304 || fixed_ncols_x == 5120,
                  "fixed-K helper compiled an unexpected DS4/DS4.1 shape");

    GGML_ASSERT(nrows_x % (row_warps*wave_rows) == 0);
    const dim3 block_nums(nrows_x / (row_warps*wave_rows), nchannels_dst, nsamples_dst);
    const dim3 block_dims(warp_size, row_warps, 1);
    mul_mat_vec_q_switch_fusion<type, 1, false, fixed_ncols_x,
                                false, false, false, false, false, row_warps, wave_rows>(
        vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x,
        stride_col_y, stride_col_dst, channel_ratio, stride_channel_x,
        stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
        stride_sample_y, stride_sample_dst, block_nums, block_dims, 0,
        ids_stride, stream, ids_tokenwise_samples);
}

static void mul_mat_vec_rocmfp4_unroll2_launch(
        const void * vx, const void * vy, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t nchannels_dst, const uint32_t stride_row_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t nsamples_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y,
        const uint32_t stride_sample_dst, const uint32_t ids_stride,
        const int warp_size, cudaStream_t stream, const bool ids_tokenwise_samples = false) {
    const dim3 block_nums(nrows_x, nchannels_dst, nsamples_dst);
    const dim3 block_dims(warp_size, 1, 1);
    mul_mat_vec_q_switch_fusion<GGML_TYPE_Q4_0_ROCMFP4_FAST, 1, false, 0, true>(
        vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x,
        stride_col_y, stride_col_dst, channel_ratio, stride_channel_x,
        stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
        stride_sample_y, stride_sample_dst, block_nums, block_dims, 0,
        ids_stride, stream, ids_tokenwise_samples);
}

template <int ncols_dst>
static void mul_mat_vec_rocmfp4_reuse_launch(
        const void * vx, const void * vy,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t nchannels_dst, const uint32_t stride_row_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t nsamples_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y,
        const uint32_t stride_sample_dst, const uint32_t ids_stride,
        const int warp_size, const mmvq_parameter_table_id table_id,
        cudaStream_t stream) {
    static_assert(ncols_dst >= 2 && ncols_dst <= ROCMFP4_REUSE_MAX_COLS,
                  "weight reuse covers two to sixteen dense columns");
    const auto dims = calc_launch_params<GGML_TYPE_Q4_0_ROCMFP4_FAST>(
        ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
    mul_mat_vec_q<
        GGML_TYPE_Q4_0_ROCMFP4_FAST, ncols_dst, false, false, 0, false, true><<<dims.first, dims.second, 0, stream>>>(
            vx, vy, nullptr, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x,
            stride_col_y, stride_col_dst, channel_ratio, stride_channel_x,
            stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
            stride_sample_y, stride_sample_dst, ids_stride, false);
}
#endif // defined(GGML_USE_HIP)

template <ggml_type type, int rows_per_block, int warp_groups = 1,
          bool fp3_packed24 = false, bool fp2_packed32 = false,
          bool prefetch = false, int prefetch_iters = 0>
static void mul_mat_vec_q_moe_launch_rpb(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream,
        const bool sparse_warp_blocks, const bool compact_masked_ids,
        const bool aligned_shared_ids) {

    static_assert(rows_per_block == 1 || rows_per_block == 2 ||
                  rows_per_block == 4 || rows_per_block == 8,
                  "unsupported MoE rows-per-block variant");
    static_assert(warp_groups == 1 || warp_groups == 2 || warp_groups == 4,
                  "unsupported MoE warp-group variant");
    const int active_warp_groups = sparse_warp_blocks ? 1 : warp_groups;
    const int64_t rows_per_grid_block =
        (int64_t) rows_per_block * active_warp_groups;
    const int64_t nblocks_rows =
        (nrows_x + rows_per_grid_block - 1) / rows_per_grid_block;
    const dim3 block_nums(
        nblocks_rows,
        sparse_warp_blocks ? nchannels_dst * ncols_dst : nchannels_dst);
    const dim3 block_dims(
        warp_size,
        sparse_warp_blocks ? 1 : ncols_dst * active_warp_groups);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if (has_fusion) {
        if (sparse_warp_blocks) {
            mul_mat_vec_q_moe<type, rows_per_block, 1, true, true,
                              fp3_packed24, fp2_packed32, prefetch, prefetch_iters><<<block_nums, block_dims, 0, stream>>>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, nchannels_dst, ids_stride,
                compact_masked_ids, aligned_shared_ids);
        } else {
            mul_mat_vec_q_moe<type, rows_per_block, warp_groups, true, false,
                              fp3_packed24, fp2_packed32, prefetch, prefetch_iters><<<block_nums, block_dims, 0, stream>>>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, nchannels_dst, ids_stride,
                compact_masked_ids, aligned_shared_ids);
        }
    } else {
        if (sparse_warp_blocks) {
            mul_mat_vec_q_moe<type, rows_per_block, 1, false, true,
                              fp3_packed24, fp2_packed32, prefetch, prefetch_iters><<<block_nums, block_dims, 0, stream>>>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, nchannels_dst, ids_stride,
                compact_masked_ids, aligned_shared_ids);
        } else {
            mul_mat_vec_q_moe<type, rows_per_block, warp_groups, false, false,
                              fp3_packed24, fp2_packed32, prefetch, prefetch_iters><<<block_nums, block_dims, 0, stream>>>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, nchannels_dst, ids_stride,
                compact_masked_ids, aligned_shared_ids);
        }
    }
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    const int cc_dev = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_cuda_mmvq_moe_launch_opts & opts = ggml_cuda_mmvq_moe_launch_opts_cached<type>();
    const bool sparse_warp_blocks        = opts.sparse_warp_blocks;
    const bool compact_masked_ids        = opts.compact_masked_ids;
    const bool aligned_shared_ids        = ggml_cuda_mmvq_moe_align_shared_ids();
    const int  configured_rows_per_block = opts.configured_rows_per_block;
    const bool gfx1151 = is_gfx1151(cc_dev);
    const bool rdna4   = GGML_CUDA_CC_IS_RDNA4(cc_dev);
    GGML_UNUSED_VARS(gfx1151, rdna4);
    int tuned_rows_per_block =
        configured_rows_per_block > 0 ? configured_rows_per_block : 2;
    if (configured_rows_per_block == 0 && gfx1151 &&
        ncols_dst >= 2 && ncols_dst <= 5) {
        // Real DS4 shapes on wave32 prefer one output row per warp for fused
        // ROCmFP2 gate/up and unfused ROCmFP3 down.  Keep the opposite fusion
        // cases and unmeasured widths on the established two-row schedule.
        if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2) {
            if (fusion.gate != nullptr) tuned_rows_per_block = 1;
        } else if constexpr (type == GGML_TYPE_Q3_0_ROCMFPX) {
            if (fusion.gate == nullptr) tuned_rows_per_block = 1;
        }
    }
    const bool q2_warp_groups = opts.q2_warp_groups;
    const bool q4_warp_groups = opts.q4_warp_groups;
    const bool fp3_packed24 =
        (opts.fp3_packed24_setting >= 0 ? opts.fp3_packed24_setting == 1 : gfx1151) &&
        !ggml_cuda_mmvq_moe_fp3_packed24_runtime_disabled();
    const bool fp2_packed32   = opts.fp2_packed32;
    const bool fp2_prefetch   = ggml_cuda_mmvq_moe_fp2_prefetch_on(cc_dev);
    GGML_UNUSED_VARS(tuned_rows_per_block, q2_warp_groups, q4_warp_groups, fp3_packed24, fp2_packed32, fp2_prefetch);

#define GGML_MOE_LAUNCH_RPB(RPB) \
    mul_mat_vec_q_moe_launch_rpb<type, RPB, 1>( \
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, \
        stride_channel_x, stride_channel_y, stride_channel_dst, \
        ncols_dst, ids_stride, warp_size, nchannels_dst, stream, \
        sparse_warp_blocks, compact_masked_ids, aligned_shared_ids)

#define GGML_MOE_LAUNCH_TWO_WARP_GROUPS() \
    mul_mat_vec_q_moe_launch_rpb<type, 2, 2>( \
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, \
        stride_channel_x, stride_channel_y, stride_channel_dst, \
        ncols_dst, ids_stride, warp_size, nchannels_dst, stream, \
        sparse_warp_blocks, compact_masked_ids, aligned_shared_ids)

#define GGML_MOE_LAUNCH_FP3_PACKED24(RPB, WARP_GROUPS) \
    mul_mat_vec_q_moe_launch_rpb<type, RPB, WARP_GROUPS, true>( \
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, \
        stride_channel_x, stride_channel_y, stride_channel_dst, \
        ncols_dst, ids_stride, warp_size, nchannels_dst, stream, \
        sparse_warp_blocks, compact_masked_ids, aligned_shared_ids)

#define GGML_MOE_LAUNCH_FP2_PACKED32(RPB, WARP_GROUPS) \
    mul_mat_vec_q_moe_launch_rpb<type, RPB, WARP_GROUPS, false, true>( \
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, \
        stride_channel_x, stride_channel_y, stride_channel_dst, \
        ncols_dst, ids_stride, warp_size, nchannels_dst, stream, \
        sparse_warp_blocks, compact_masked_ids, aligned_shared_ids)

#define GGML_MOE_LAUNCH_PREFETCH(RPB, WARP_GROUPS) \
    mul_mat_vec_q_moe_launch_rpb<type, RPB, WARP_GROUPS, false, false, true>( \
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, \
        stride_channel_x, stride_channel_y, stride_channel_dst, \
        ncols_dst, ids_stride, warp_size, nchannels_dst, stream, \
        sparse_warp_blocks, compact_masked_ids, aligned_shared_ids)

#if defined(GGML_USE_HIP)
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) {
        if (rdna4 && configured_rows_per_block == 0 && !sparse_warp_blocks) {
            // Multi-row RDNA4 kernels read complete c_rows_per_block weight tiles; odd row counts
            // must take the single-row path so the final tile never reads past the last expert.
            if (nrows_x % 2 != 0) {
                GGML_MOE_LAUNCH_RPB(1);
                return;
            }
            if constexpr (type == GGML_TYPE_Q6_K) {
                if (ncols_dst == 1) {
                    GGML_MOE_LAUNCH_PREFETCH(2, 2);
                } else {
                    GGML_MOE_LAUNCH_PREFETCH(2, 1);
                }
                return;
            }
            if (ncols_dst == 1) {
                if (fusion.gate != nullptr && nrows_x % 4 == 0) {
                    GGML_MOE_LAUNCH_RPB(4);
                } else if (fusion.gate != nullptr) {
                    GGML_MOE_LAUNCH_RPB(2);
                } else {
                    GGML_MOE_LAUNCH_TWO_WARP_GROUPS();
                }
                return;
            }
            if constexpr (type == GGML_TYPE_Q4_K) {
                if (ncols_dst == 2 && fusion.gate != nullptr) {
                    mul_mat_vec_q_moe_launch_rpb<type, 2, 1, false, false, true, 2>(
                        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                        stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        ncols_dst, ids_stride, warp_size, nchannels_dst, stream,
                        sparse_warp_blocks, compact_masked_ids, aligned_shared_ids);
                    return;
                }
            }
            if constexpr (type == GGML_TYPE_Q5_K) {
                if (fusion.gate != nullptr) {
                    if (ncols_dst == 2 && nrows_x % 4 == 0) {
                        GGML_MOE_LAUNCH_RPB(4);
                        return;
                    }
                    if (ncols_dst == 4) {
                        mul_mat_vec_q_moe_launch_rpb<type, 1, 1, false, false, true, 1>(
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                            stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst,
                            ncols_dst, ids_stride, warp_size, nchannels_dst, stream,
                            sparse_warp_blocks, compact_masked_ids, aligned_shared_ids);
                        return;
                    }
                } else if (nrows_x % 4 == 0) {
                    GGML_MOE_LAUNCH_RPB(4);
                    return;
                }
            }
            GGML_MOE_LAUNCH_RPB(2);
            return;
        }
    }

    // gfx1151 Q4_K: the prefetching loop, two rows per wave (bench_qn_moe at
    // 3 tokens, 6 of 10 picks masked: 91 us per layer against 97 at one row
    // and 94 at four; the same bits at each, see vec_dot_q4_K_q8_1_regs_acc).
    // ggml_backend_cuda_set_mmvq_moe_prefetch_rows_override picks another
    // count for tests. An explicit LUCE_CUDA_MMVQ_MOE_ROWS_PER_BLOCK or the
    // sparse block layout keeps the generic loop.
    if constexpr (type == GGML_TYPE_Q4_K) {
        if (gfx1151 && configured_rows_per_block == 0 && !sparse_warp_blocks) {
            switch (ggml_cuda_mmvq_moe_prefetch_rows_override()) {
                case 1:  GGML_MOE_LAUNCH_PREFETCH(1, 1); return;
                case 4:  GGML_MOE_LAUNCH_PREFETCH(4, 1); return;
                default: GGML_MOE_LAUNCH_PREFETCH(2, 1); return;
            }
        }
    }
#endif // defined(GGML_USE_HIP)

    // The affine FP2 dot reads more than the packed word and scale byte, so
    // that layout keeps the generic loop.
#ifndef ROCMFP2_AFFINE
    if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2) {
        if (fp2_prefetch &&
            (tuned_rows_per_block == 1 || tuned_rows_per_block == 2) &&
            !sparse_warp_blocks) {
            if (tuned_rows_per_block == 1) {
                GGML_MOE_LAUNCH_PREFETCH(1, 1);
            } else if ((q2_warp_groups && ncols_dst == 2) ||
                (q4_warp_groups && ncols_dst == 4)) {
                GGML_MOE_LAUNCH_PREFETCH(2, 2);
            } else {
                GGML_MOE_LAUNCH_PREFETCH(2, 1);
            }
            return;
        }
    }
#endif // ROCMFP2_AFFINE

    if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2) {
        if (fp2_packed32 &&
            (tuned_rows_per_block == 1 || tuned_rows_per_block == 2) &&
            !sparse_warp_blocks) {
            if (tuned_rows_per_block == 1) {
                GGML_MOE_LAUNCH_FP2_PACKED32(1, 1);
            } else if ((q2_warp_groups && ncols_dst == 2) ||
                (q4_warp_groups && ncols_dst == 4)) {
                GGML_MOE_LAUNCH_FP2_PACKED32(2, 2);
            } else {
                GGML_MOE_LAUNCH_FP2_PACKED32(2, 1);
            }
            return;
        }
    }

    if constexpr (type == GGML_TYPE_Q3_0_ROCMFPX) {
        if (fp3_packed24 &&
            (tuned_rows_per_block == 1 || tuned_rows_per_block == 2) &&
            !sparse_warp_blocks) {
            if (tuned_rows_per_block == 1) {
                GGML_MOE_LAUNCH_FP3_PACKED24(1, 1);
            } else if ((q2_warp_groups && ncols_dst == 2) ||
                (q4_warp_groups && ncols_dst == 4)) {
                GGML_MOE_LAUNCH_FP3_PACKED24(2, 2);
            } else {
                GGML_MOE_LAUNCH_FP3_PACKED24(2, 1);
            }
            return;
        }
    }

    if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2 ||
                  type == GGML_TYPE_Q3_0_ROCMFPX) {
        if (((q2_warp_groups && ncols_dst == 2) ||
             (q4_warp_groups && ncols_dst == 4)) &&
            tuned_rows_per_block == 2 && !sparse_warp_blocks) {
            GGML_MOE_LAUNCH_TWO_WARP_GROUPS();
        } else {
            switch (tuned_rows_per_block) {
                case 1: GGML_MOE_LAUNCH_RPB(1); break;
                case 4: GGML_MOE_LAUNCH_RPB(4); break;
                case 8: GGML_MOE_LAUNCH_RPB(8); break;
                default: GGML_MOE_LAUNCH_RPB(2); break;
            }
        }
    } else {
        GGML_MOE_LAUNCH_RPB(2);
    }
#undef GGML_MOE_LAUNCH_TWO_WARP_GROUPS
#undef GGML_MOE_LAUNCH_FP2_PACKED32
#undef GGML_MOE_LAUNCH_PREFETCH
#undef GGML_MOE_LAUNCH_FP3_PACKED24
#undef GGML_MOE_LAUNCH_RPB
}

template <ggml_type type>
void ggml_cuda_mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, const bool ids_tokenwise_samples,
        const int kb_off, const bool rdna4_rows, const bool vy_is_f32) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    // Tokens as samples (see the batch-invariant MUL_MAT_ID case below) are a single-column launch.
    GGML_ASSERT(!ids_tokenwise_samples || (ids != nullptr && ncols_dst == 1));

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    // The gfx1151 ROCmFP4 dense weight-reuse kernel accepts up to sixteen
    // columns, batch-invariant products up to ggml_cuda_mmvq_invariant_max_ncols;
    // every other path keeps the generic MMVQ batch limit.
    const bool wide_rocmfp4_reuse =
        type == GGML_TYPE_Q4_0_ROCMFP4_FAST && ids == nullptr && is_gfx1151(cc);
    GGML_ASSERT(ncols_dst <= (ids ? MMVQ_MAX_MOE_BATCH_SIZE
                              : wide_rocmfp4_reuse ? ROCMFP4_REUSE_MAX_COLS
                              : ggml_cuda_mmvq_batch_invariant() ? ggml_cuda_mmvq_invariant_max_ncols()
                                                   : MMVQ_MAX_BATCH_SIZE));

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    const bool has_ids = ids != nullptr;

    const bool use_moe_kernel = ggml_cuda_mmvq_moe_kernel_enabled();

    // RDNA4 short expert rows (mmvq_rdna4_moe_short_rows) and gfx1151 Q4_K (mmvq_gfx1151_q4k_moe): the MoE kernel
    // for every width; batches wider than its per-type width run as consecutive token groups, each token's
    // arithmetic unchanged.
    const bool moe_rdna4_short = has_ids && mmvq_rdna4_moe_short_rows<type>(cc, ncols_x, table_id, warp_size);
    if (has_ids && use_moe_kernel && kb_off == 0 && !ids_tokenwise_samples && nsamples_x == 1 && nsamples_dst == 1 &&
        (moe_rdna4_short || mmvq_gfx1151_q4k_moe<type>(cc, table_id, warp_size))) {
        const int group = std::max(1, moe_rdna4_short ? get_mmvq_mmid_max_batch_rdna4(type)
                                                      : get_mmvq_mmid_max_batch_rdna3(type));
        for (int t0 = 0; t0 < ncols_dst; t0 += group) {
            mul_mat_vec_q_moe_launch<type>(
                vx, (const block_q8_1 *) vy + (int64_t) t0*stride_col_y, ids + (int64_t) t0*ids_stride, fusion,
                dst + (int64_t) t0*stride_col_dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                std::min(group, ncols_dst - t0), ids_stride, warp_size, nchannels_dst, stream);
        }
        return;
    }

    // Batch-invariant MUL_MAT_ID (ggml_backend_cuda_set_mmvq_batch_invariant, set by DS4.1 verification): every
    // token must get the single-token path's arithmetic -- the decode kernel with its launch shape and reduction
    // order -- so a verify batch reproduces decode bit for bit. The MoE kernel already does where the decode launch
    // is the generic one-wave kernel (mmvq_moe_matches_single_column); elsewhere the multi-token kernels reduce in a
    // different order (test_ds41_mmid_width_invariance). For MUL_MAT_ID the columns are tokens.
    if (has_ids && ncols_dst > 1 && ggml_cuda_mmvq_batch_invariant() &&
        !(use_moe_kernel && mmvq_moe_matches_single_column<type>(cc, ncols_x, ncols_dst, table_id))) {
        // One launch: the tokens become the sample dimension of the single-token launch, and each block reads its
        // token's expert ids, activations and output row, so every block runs the decode kernel's arithmetic for
        // its token. Expert-bias fusions index the bias by sample, so they keep one launch per token.
        if (nsamples_x == 1 && nsamples_dst == 1 && fusion.x_bias == nullptr && fusion.gate_bias == nullptr) {
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<type>(
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, 1, stride_row_x, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                /*nsamples_x=*/1, /*nsamples_dst=*/ncols_dst, /*stride_sample_x=*/0,
                /*stride_sample_y=*/stride_col_y, /*stride_sample_dst=*/stride_col_dst, ids_stride, stream,
                /*ids_tokenwise_samples=*/true);
            return;
        }
        for (int t = 0; t < ncols_dst; ++t) {
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<type>(
                vx, (const block_q8_1 *) vy + (int64_t) t*stride_col_y, ids + (int64_t) t*ids_stride, fusion,
                dst + (int64_t) t*stride_col_dst, ncols_x, nrows_x, 1, stride_row_x, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
        }
        return;
    }

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
        constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
        constexpr int vdr                   = get_vdr_mmvq(type);
        const int     blocks_per_row_x      = ncols_x / qk;
        const int     blocks_per_iter_1warp = vdr * warp_size / qi;
        const int     nwarps                = calc_nwarps(type, c_ncols_dst, table_id);
        bool          use                   = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    static const bool use_tokenwise_mmid = ggml_cuda_mmvq_tokenwise_mmid_enabled();
    static const bool use_tokenwise_mm   = ggml_cuda_mmvq_tokenwise_mm_enabled();

    if (has_ids && ncols_dst > 1 && (use_tokenwise_mmid || ggml_cuda_mmvq_mmid_invariant_tokenwise(type, cc, ncols_dst))) {
        constexpr int c_ncols_dst = 1;
        const bool use_small_k = should_use_small_k(c_ncols_dst);
        const uint3 token_sample_ratio_fd = init_fastdiv_values(ncols_dst);
        std::pair<dim3, dim3> dims = calc_launch_params<type>(
            c_ncols_dst, nrows_x, nchannels_dst, ncols_dst, warp_size, table_id, use_small_k);
        if (use_small_k) {
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                token_sample_ratio_fd, stride_sample_x, stride_col_y, stride_col_dst,
                dims.first, dims.second, 0, ids_stride, stream, true);
        } else {
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                token_sample_ratio_fd, stride_sample_x, stride_col_y, stride_col_dst,
                dims.first, dims.second, 0, ids_stride, stream, true);
        }
        return;
    }

    // Batch-invariant products (ggml_backend_cuda_set_mmvq_batch_invariant):
    // Q8_0 keeps the single-column block shape and reads each weight row once
    // for all columns; other types run the single-column kernel per column.
    const bool width_invariant = !has_ids && ncols_dst > 1 && ggml_cuda_mmvq_batch_invariant();
    // RDNA4 Q8_0 products on the eight-wave single-row block shape (one
    // column, or several columns under batch-invariant products): same
    // arithmetic, packed rows, see mul_mat_vec_q8_0_rdna4.
#if defined(GGML_USE_HIP)
    if constexpr (type == GGML_TYPE_Q8_0) {
        // A gate/up pair with SwiGLU-DS4 or SwiGLU and nothing else fused (see
        // ggml_cuda_mmvq_rdna4_glu_pair) runs as one launch of this kernel.
        const bool rdna4_glu = has_fusion && fusion.gate != nullptr && fusion.x_bias == nullptr &&
            fusion.gate_bias == nullptr &&
            (fusion.glu_op == GGML_GLU_OP_SWIGLU_DS4 || fusion.glu_op == GGML_GLU_OP_SWIGLU) &&
            fusion.gate_value_scale == 1.0f && fusion.x_value_scale == 1.0f && kb_off == 0;
        const bool rdna4_bias = ncols_dst == 1 && has_fusion && fusion.x_bias != nullptr && fusion.gate == nullptr &&
            fusion.gate_bias == nullptr && kb_off == 0 && fusion.twin_x == nullptr &&
            nchannels_dst == 1 && nsamples_dst == 1;
        // A flagged product on RDNA3.5 takes it too (ggml_backend_cuda_mul_mat_rdna4_rows): the RDNA4 device's bits.
        const bool rdna4_arch = (GGML_CUDA_CC_IS_RDNA4(cc) && table_id == MMVQ_PARAMETERS_RDNA4 &&
                                 calc_nwarps(type, 1, table_id) == 8) ||
                                (rdna4_rows && GGML_CUDA_CC_IS_RDNA3_5(cc));
        const bool rdna4_cols = (ncols_dst == 1 || width_invariant ||
                                 (GGML_CUDA_CC_IS_RDNA4(cc) && ncols_dst <= MMVQ_Q8_RDNA4_MAX_COLS));
        if (!has_ids && (!has_fusion || rdna4_glu || rdna4_bias) && rdna4_cols &&
            rdna4_arch && warp_size == 32 && ggml_cuda_mmvq_q8_0_rdna4_enabled()) {
            // Wider batch-invariant products: consecutive launches of at most MMVQ_Q8_RDNA4_MAX_COLS columns, each
            // column with this kernel's bits.
            for (int j0 = 0; j0 < ncols_dst; j0 += MMVQ_Q8_RDNA4_MAX_COLS) {
                mmvq_q8_twin tw{};
                if (fusion.twin_x) {
                    tw.extra[tw.count++] = {fusion.twin_x, fusion.twin_dst + (int64_t) j0*fusion.twin_stride_col_dst, 0, fusion.twin_nrows, fusion.twin_stride_col_dst};
                }
                if (fusion.twin2_x) {
                    tw.extra[tw.count++] = {fusion.twin2_x, fusion.twin2_dst + (int64_t) j0*fusion.twin2_stride_col_dst, 0, fusion.twin2_nrows, fusion.twin2_stride_col_dst};
                }
                if (fusion.twin3_x) {
                    tw.extra[tw.count++] = {fusion.twin3_x, fusion.twin3_dst + (int64_t) j0*fusion.twin3_stride_col_dst, 0, fusion.twin3_nrows, fusion.twin3_stride_col_dst};
                }
                if (rdna4_bias) {
                    ggml_cuda_qn_fusion_taken(GGML_CUDA_QN_MMVQ_BIAS);
                }
                ggml_cuda_mul_mat_vec_q8_0_rdna4_launch(
                    vx, vy_is_f32 ? vy : (const void *) ((const block_q8_1 *) vy + (int64_t) j0*stride_col_y),
                    dst + (int64_t) j0*stride_col_dst,
                    std::min(MMVQ_Q8_RDNA4_MAX_COLS, ncols_dst - j0), ncols_x, nrows_x, stride_row_x, stride_col_y,
                    stride_col_dst, nchannels_dst, channel_ratio_fd, stride_channel_x,
                    stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, kb_off,
                    rdna4_glu ? fusion.gate : nullptr, fusion.glu_param0, (int) fusion.glu_op,
                    tw, stream, vy_is_f32, rdna4_bias ? fusion.x_bias : nullptr);
            }
            return;
        }
    }
#else
    GGML_UNUSED_VARS(rdna4_rows, vy_is_f32);
#endif // defined(GGML_USE_HIP)
    // A twin product runs on the RDNA4 Q8_0 kernel above only (ggml_cuda_mmvq_rdna4_twin).
    GGML_ASSERT(fusion.twin_x == nullptr);
    // The generic kernels fuse one column only; several columns are the RDNA4
    // Q8_0 gate/up pair above (ggml_cuda_mmvq_rdna4_glu_pair).
    GGML_ASSERT(!has_fusion || has_ids || ncols_dst == 1);
    if constexpr (type == GGML_TYPE_Q8_0) {
        if (width_invariant) {
            const int rpb = ggml_cuda_mmvq_invariant_rows(nrows_x, table_id);
            const int lds_waves = ggml_cuda_mmvq_invariant_lds_waves(nrows_x, rpb, table_id, warp_size);
            const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
            const bool lds_whole = lds_waves > 0 && !has_fusion && mmvq_invariant_lds_whole(ncols_dst, ncols_x/QK8_0);
            const int lds_bytes = lds_waves > 0
                ? ncols_dst*(lds_whole ? ncols_x/QK8_0 : std::min<int>(mmvq_invariant_lds_chunk(ncols_dst), ncols_x/QK8_0))*
                  (int) sizeof(block_q8_1) : 0;
            // Whole-K staging runs persistent blocks up to MMVQ_INVARIANT_LDS_PERSIST_MAX_ROWS rows: at most
            // LUCE_MMVQ_INVARIANT_LDS_BLOCKS (two per CU), never more than the row groups give each wave one; the
            // kernel learns the row count through ids_stride.
            const int64_t lds_nrg = nrows_x / rpb;
            const int lds_grid = lds_whole ? (int) std::max<int64_t>(1, std::min<int64_t>(
                nrows_x <= MMVQ_INVARIANT_LDS_PERSIST_MAX_ROWS
                    ? ggml_cuda_mmvq_invariant_lds_blocks(ggml_cuda_info().devices[ggml_cuda_get_device()].nsm) : INT32_MAX,
                (lds_nrg + lds_waves - 1) / lds_waves)) : 0;
#define GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, RPB, LDSW) \
            case NC*128 + RPB*16 + LDSW/4: { \
                std::pair<dim3, dim3> dims = calc_launch_params<type>( \
                    NC, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, true, RPB, LDSW); \
                if (lds_whole) dims.first.x = lds_grid; \
                mul_mat_vec_q<type, NC, false, false, 0, false, false, false, false, true, 1, 1, RPB, LDSW><<<dims.first, dims.second, lds_bytes, stream>>>( \
                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, \
                    stride_row_x, stride_col_y, stride_col_dst, \
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, \
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, \
                    LDSW > 0 ? (uint32_t) nrows_x : ids_stride, false); \
            } break
#if defined(GGML_USE_HIP)
#define GGML_MMVQ_INVARIANT_LAUNCH(NC) \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 1, 0); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 2, 0); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 4, 0); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 1, 8); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 2, 4); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 2, 8); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 2, 16); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 2, 32); \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 4, 16)
#else
#define GGML_MMVQ_INVARIANT_LAUNCH(NC) \
            GGML_MMVQ_INVARIANT_LAUNCH_RPB(NC, 1, 0)
#endif // defined(GGML_USE_HIP)
            static_assert(MMVQ_INVARIANT_MAX_BATCH_SIZE == 16, "a launch case per width up to the ceiling");
            switch (ncols_dst*128 + rpb*16 + lds_waves/4) {
                GGML_MMVQ_INVARIANT_LAUNCH(2);
                GGML_MMVQ_INVARIANT_LAUNCH(3);
                GGML_MMVQ_INVARIANT_LAUNCH(4);
                GGML_MMVQ_INVARIANT_LAUNCH(5);
                GGML_MMVQ_INVARIANT_LAUNCH(6);
                GGML_MMVQ_INVARIANT_LAUNCH(7);
                GGML_MMVQ_INVARIANT_LAUNCH(8);
                GGML_MMVQ_INVARIANT_LAUNCH(9);
                GGML_MMVQ_INVARIANT_LAUNCH(10);
                GGML_MMVQ_INVARIANT_LAUNCH(11);
                GGML_MMVQ_INVARIANT_LAUNCH(12);
                GGML_MMVQ_INVARIANT_LAUNCH(13);
                GGML_MMVQ_INVARIANT_LAUNCH(14);
                GGML_MMVQ_INVARIANT_LAUNCH(15);
                GGML_MMVQ_INVARIANT_LAUNCH(16);
                default: GGML_ABORT("unreachable batch-invariant width");
            }
#undef GGML_MMVQ_INVARIANT_LAUNCH
#undef GGML_MMVQ_INVARIANT_LAUNCH_RPB
            return;
        }
    }
    if constexpr (type == GGML_TYPE_Q6_K) {
#if defined(GGML_USE_HIP)
        if (!has_ids && !has_fusion && ncols_dst == 1 &&
            warp_size == 32 && calc_nwarps(GGML_TYPE_Q6_K, 1, table_id) == 8 &&
            ncols_x % QK_K == 0 && ncols_x <= 2048) {
            const dim3 grid((nrows_x + 31) / 32, nchannels_dst, nsamples_dst);
            const dim3 block(32, 8, 1);
            mul_mat_vec_q6_K_1wave_nold<4><<<grid, block, 0, stream>>>(
                vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            return;
        }
#endif // defined(GGML_USE_HIP)
        if (width_invariant && !has_fusion && ncols_dst >= 2 && ncols_dst <= MMVQ_INVARIANT_MAX_BATCH_SIZE) {
#if defined(GGML_USE_HIP)
            const int act_lds_bytes = ncols_dst * (int) (ncols_x / QK8_1) * (int) sizeof(block_q8_1);
            const int red_lds_bytes = 8 * ncols_dst * 32 * (int) sizeof(float);
            const int q6k_lds_bytes = act_lds_bytes + red_lds_bytes;
            const bool use_q6k_1wave =
                warp_size == 32 &&
                calc_nwarps(GGML_TYPE_Q6_K, 1, table_id) == 8 &&
                ncols_x % QK_K == 0 &&
                ncols_x <= 2048 &&
                act_lds_bytes <= 65536;
            const bool use_q6k_lds =
                warp_size == 32 &&
                calc_nwarps(GGML_TYPE_Q6_K, 1, table_id) == 8 &&
                ncols_x % QK_K == 0 &&
                q6k_lds_bytes <= 65536;
#define GGML_MMVQ_Q6K_INVARIANT_LAUNCH(NC) \
            case NC: { \
                if (use_q6k_1wave) { \
                    const dim3 grid((nrows_x + 63) / 64, nchannels_dst, nsamples_dst); \
                    const dim3 block(32, 8, 1); \
                    mul_mat_vec_q6_K_invariant_1wave<NC, 8><<<grid, block, act_lds_bytes, stream>>>( \
                        vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, \
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, \
                        sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); \
                } else if (use_q6k_lds) { \
                    const dim3 grid((nrows_x + 15) / 16, nchannels_dst, nsamples_dst); \
                    const dim3 block(32, 8, 1); \
                    mul_mat_vec_q6_K_invariant_lds<NC><<<grid, block, q6k_lds_bytes, stream>>>( \
                        vx, vy, dst, ncols_x, nrows_x, \
                        stride_row_x, stride_col_y, stride_col_dst, \
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, \
                        sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); \
                } else { \
                    std::pair<dim3, dim3> dims = calc_launch_params<type>( \
                        NC, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, true, 1, 0); \
                    mul_mat_vec_q<type, NC, false, false, 0, false, false, false, false, true, 1, 1, 1, 0><<<dims.first, dims.second, 0, stream>>>( \
                        vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, \
                        stride_row_x, stride_col_y, stride_col_dst, \
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, \
                        sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, \
                        ids_stride, false); \
                } \
            } break
#else
#define GGML_MMVQ_Q6K_INVARIANT_LAUNCH(NC) \
            case NC: { \
                std::pair<dim3, dim3> dims = calc_launch_params<type>( \
                    NC, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, true, 1, 0); \
                mul_mat_vec_q<type, NC, false, false, 0, false, false, false, false, true, 1, 1, 1, 0><<<dims.first, dims.second, 0, stream>>>( \
                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, \
                    stride_row_x, stride_col_y, stride_col_dst, \
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, \
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, \
                    ids_stride, false); \
            } break
#endif // defined(GGML_USE_HIP)
            switch (ncols_dst) {
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(2);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(3);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(4);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(5);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(6);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(7);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(8);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(9);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(10);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(11);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(12);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(13);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(14);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(15);
                GGML_MMVQ_Q6K_INVARIANT_LAUNCH(16);
                default: GGML_ABORT("unreachable Q6_K batch-invariant width");
            }
#undef GGML_MMVQ_Q6K_INVARIANT_LAUNCH
            return;
        }
    }

#if defined(GGML_USE_HIP)
    if constexpr (type == GGML_TYPE_Q5_K) {
        if (!has_ids && !has_fusion &&
            warp_size == 32 && calc_nwarps(GGML_TYPE_Q5_K, 1, table_id) == 8 &&
            ncols_x % QK_K == 0 && ncols_x <= 512 && nrows_x >= 64) {
            if (ncols_dst == 1) {
                const int rpw = nrows_x >= 2048 ? 4 : (nrows_x >= 512 ? 2 : 1);
                const int rows_per_block = 8 * rpw;
                const dim3 grid((nrows_x + rows_per_block - 1) / rows_per_block, nchannels_dst, nsamples_dst);
                const dim3 block(32, 8, 1);
                if (rpw == 4) {
                    mul_mat_vec_q5_K_1wave_nold<4><<<grid, block, 0, stream>>>(
                        vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                        sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                } else if (rpw == 2) {
                    mul_mat_vec_q5_K_1wave_nold<2><<<grid, block, 0, stream>>>(
                        vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                        sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                } else {
                    mul_mat_vec_q5_K_1wave_nold<1><<<grid, block, 0, stream>>>(
                        vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                        sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                }
                return;
            }
            if (width_invariant && ncols_dst >= 2 && ncols_dst <= MMVQ_INVARIANT_MAX_BATCH_SIZE) {
                const int act_lds_bytes = ncols_dst * (int) (ncols_x / QK8_1) * (int) sizeof(block_q8_1);
                if (act_lds_bytes <= 65536) {
#define GGML_MMVQ_Q5K_INVARIANT_LAUNCH(NC, RPW) \
                    case NC: { \
                        constexpr int rows_per_block = 8 * RPW; \
                        const dim3 grid((nrows_x + rows_per_block - 1) / rows_per_block, nchannels_dst, nsamples_dst); \
                        const dim3 block(32, 8, 1); \
                        mul_mat_vec_q5_K_invariant_1wave<NC, RPW><<<grid, block, act_lds_bytes, stream>>>( \
                            vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, \
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, \
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); \
                    } break
                    if (nrows_x >= 2048 && ncols_dst <= 8) {
                        switch (ncols_dst) {
                            GGML_MMVQ_Q5K_INVARIANT_LAUNCH(2, 2);
                            GGML_MMVQ_Q5K_INVARIANT_LAUNCH(3, 2);
                            GGML_MMVQ_Q5K_INVARIANT_LAUNCH(4, 2);
                            GGML_MMVQ_Q5K_INVARIANT_LAUNCH(5, 2);
                            GGML_MMVQ_Q5K_INVARIANT_LAUNCH(6, 2);
                            GGML_MMVQ_Q5K_INVARIANT_LAUNCH(7, 2);
                            GGML_MMVQ_Q5K_INVARIANT_LAUNCH(8, 2);
                            default: GGML_ABORT("unreachable Q5_K invariant width <= 8");
                        }
                        return;
                    }
                    switch (ncols_dst) {
                        GGML_MMVQ_Q5K_INVARIANT_LAUNCH(2, 1);
                        GGML_MMVQ_Q5K_INVARIANT_LAUNCH(3, 1);
                        GGML_MMVQ_Q5K_INVARIANT_LAUNCH(4, 1);
                        GGML_MMVQ_Q5K_INVARIANT_LAUNCH(5, 1);
                        GGML_MMVQ_Q5K_INVARIANT_LAUNCH(6, 1);
                        GGML_MMVQ_Q5K_INVARIANT_LAUNCH(7, 1);
                        GGML_MMVQ_Q5K_INVARIANT_LAUNCH(8, 1);
                        GGML_MMVQ_Q5K_INVARIANT_LAUNCH(9, 1);
                        GGML_MMVQ_Q5K_INVARIANT_LAUNCH(10, 1);
                        GGML_MMVQ_Q5K_INVARIANT_LAUNCH(11, 1);
                        GGML_MMVQ_Q5K_INVARIANT_LAUNCH(12, 1);
                        GGML_MMVQ_Q5K_INVARIANT_LAUNCH(13, 1);
                        GGML_MMVQ_Q5K_INVARIANT_LAUNCH(14, 1);
                        GGML_MMVQ_Q5K_INVARIANT_LAUNCH(15, 1);
                        GGML_MMVQ_Q5K_INVARIANT_LAUNCH(16, 1);
                        default: GGML_ABORT("unreachable Q5_K invariant width");
                    }
#undef GGML_MMVQ_Q5K_INVARIANT_LAUNCH
                    return;
                }
            }
        }
    }
#endif // defined(GGML_USE_HIP)

    if ((use_tokenwise_mm || width_invariant) && !has_ids && ncols_dst > 1 && nsamples_dst == 1) {
        constexpr int c_ncols_dst = 1;
        const bool use_small_k = should_use_small_k(c_ncols_dst);
        const uint3 token_sample_ratio_fd = init_fastdiv_values(ncols_dst);
        std::pair<dim3, dim3> dims = calc_launch_params<type>(
            c_ncols_dst, nrows_x, nchannels_dst, ncols_dst, warp_size, table_id, use_small_k);
        if (use_small_k) {
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                token_sample_ratio_fd, stride_sample_x, stride_col_y, stride_col_dst,
                dims.first, dims.second, 0, ids_stride, stream);
        } else {
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                token_sample_ratio_fd, stride_sample_x, stride_col_y, stride_col_dst,
                dims.first, dims.second, 0, ids_stride, stream);
        }
        return;
    }

    if (has_ids && ncols_dst > 1 && (use_moe_kernel || ncols_dst > MMVQ_MAX_BATCH_SIZE)) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel; tile batches
        // wider than the kernel's compiled launch_bounds ceiling so fallback
        // paths never exceed __launch_bounds__.
        const int moe_arch_cap = std::max(1, ggml_cuda_mmvq_mmid_max_batch_arch(type, cc));
        if (ncols_dst > moe_arch_cap && nsamples_x == 1 && nsamples_dst == 1) {
            for (int t0 = 0; t0 < ncols_dst; t0 += moe_arch_cap) {
                mul_mat_vec_q_moe_launch<type>(
                    vx, (const block_q8_1 *) vy + (int64_t) t0*stride_col_y, ids + (int64_t) t0*ids_stride, fusion,
                    dst + (int64_t) t0*stride_col_dst, ncols_x, nchannels_y_fd, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst,
                    std::min(moe_arch_cap, ncols_dst - t0), ids_stride, warp_size, nchannels_dst, stream);
            }
            return;
        }
        GGML_ASSERT(ncols_dst <= moe_arch_cap);
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    if constexpr (type == GGML_TYPE_Q4_0_ROCMFP4_FAST) {
        if (!has_ids && ncols_dst == 4 && ggml_cuda_mmvq_rocmfp4_x4_enabled()) {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(
                c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst,
                warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 0,
                                        false, false, false, true>(
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y,
                stride_channel_dst, sample_ratio_fd, stride_sample_x,
                stride_sample_y, stride_sample_dst, dims.first, dims.second,
                0, ids_stride, stream);
            return;
        }
        if (!has_ids && ncols_dst == 5 && ggml_cuda_mmvq_rocmfp4_x4_enabled() &&
            ggml_cuda_mmvq_rocmfp4_q5_x4_plus1_enabled()) {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(
                c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst,
                warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 0,
                                        false, false, false, true>(
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y,
                stride_channel_dst, sample_ratio_fd, stride_sample_x,
                stride_sample_y, stride_sample_dst, dims.first, dims.second,
                0, ids_stride, stream);
            return;
        }
    }

    // The generic q4 verifier kernels previously made every FP3 lane load the
    // complete 12-byte payload even though VDR=2 assigns that lane one
    // disjoint three-byte quarter.  Keep a separately instantiated, opt-in
    // ncols=4 path so the exact packed-dot A/B does not perturb q1 or the
    // dedicated multi-token expert kernel.
    if constexpr (type == GGML_TYPE_Q3_0_ROCMFPX) {
        if (!has_ids && ncols_dst == 4 && ggml_cuda_mmvq_rocmfp3_packed24_enabled()) {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(
                c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst,
                warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 0,
                                        false, false, true>(
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y,
                stride_channel_dst, sample_ratio_fd, stride_sample_x,
                stride_sample_y, stride_sample_dst, dims.first, dims.second,
                0, ids_stride, stream);
            return;
        }
    }

    // Decode-only gfx1151 specializations. Each one preserves the original
    // per-lane K traversal and accumulation order, so exact validated shapes
    // use the faster kernel without a serving-time tuning flag.
#if defined(GGML_USE_HIP)
    if constexpr (type == GGML_TYPE_Q4_0_ROCMFP4_FAST) {
        // Two to sixteen dense columns share one decode of every weight
        // fragment. Two and three columns previously took the generic
        // per-column kernel; above the generic MMVQ limit a packed prompt
        // step previously had to split its projections into four-column
        // parts and re-read the weights per part.
        if (is_gfx1151(cc) && !has_ids && ncols_dst >= 2 &&
            ncols_dst <= ROCMFP4_REUSE_MAX_COLS) {
#define GGML_ROCMFP4_REUSE_LAUNCH(NC) \
            case NC: mul_mat_vec_rocmfp4_reuse_launch<NC>( \
                vx, vy, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, \
                nchannels_dst, stride_row_x, stride_col_y, stride_col_dst, \
                channel_ratio_fd, stride_channel_x, stride_channel_y, \
                stride_channel_dst, nsamples_dst, sample_ratio_fd, \
                stride_sample_x, stride_sample_y, stride_sample_dst, \
                ids_stride, warp_size, table_id, stream); break
            switch (ncols_dst) {
                GGML_ROCMFP4_REUSE_LAUNCH(2);
                GGML_ROCMFP4_REUSE_LAUNCH(3);
                GGML_ROCMFP4_REUSE_LAUNCH(4);
                GGML_ROCMFP4_REUSE_LAUNCH(5);
                GGML_ROCMFP4_REUSE_LAUNCH(6);
                GGML_ROCMFP4_REUSE_LAUNCH(7);
                GGML_ROCMFP4_REUSE_LAUNCH(8);
                GGML_ROCMFP4_REUSE_LAUNCH(9);
                GGML_ROCMFP4_REUSE_LAUNCH(10);
                GGML_ROCMFP4_REUSE_LAUNCH(11);
                GGML_ROCMFP4_REUSE_LAUNCH(12);
                GGML_ROCMFP4_REUSE_LAUNCH(13);
                GGML_ROCMFP4_REUSE_LAUNCH(14);
                GGML_ROCMFP4_REUSE_LAUNCH(15);
                GGML_ROCMFP4_REUSE_LAUNCH(16);
                default: GGML_ABORT("unreachable reuse width");
            }
#undef GGML_ROCMFP4_REUSE_LAUNCH
            return;
        }
        if (is_gfx1151(cc) && ncols_dst == 1) {
            mul_mat_vec_rocmfp4_unroll2_launch(
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                nchannels_dst, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_dst, sample_ratio_fd,
                stride_sample_x, stride_sample_y, stride_sample_dst,
                ids_stride, warp_size, stream, ids_tokenwise_samples);
            return;
        }
    }

    if constexpr (type == GGML_TYPE_Q3_0_ROCMFPX) {
        if (ncols_dst == 1 && mmvq_rocmfp3_fixed_k(cc, ncols_x)) {
            mul_mat_vec_rocmfpx_fixed_k_launch<type, 2048>(
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                nchannels_dst, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_dst, sample_ratio_fd,
                stride_sample_x, stride_sample_y, stride_sample_dst,
                ids_stride, warp_size, stream, ids_tokenwise_samples);
            return;
        }
    }

    if constexpr (type == GGML_TYPE_Q2_0_ROCMFP2) {
        if (ncols_dst == 1 && mmvq_rocmfp2_fixed_k(cc, ncols_x)) {
            if (ncols_x == 4096) {
                mul_mat_vec_rocmfpx_fixed_k_launch<type, 4096>(
                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                    nchannels_dst, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y,
                    stride_channel_dst, nsamples_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst,
                    ids_stride, warp_size, stream, ids_tokenwise_samples);
                return;
            }
            if (ncols_x == 2048) {
                mul_mat_vec_rocmfpx_fixed_k_launch<type, 2048>(
                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                    nchannels_dst, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y,
                    stride_channel_dst, nsamples_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst,
                    ids_stride, warp_size, stream, ids_tokenwise_samples);
                return;
            }
        }
    }

    // DS4.1 IQ2_XXS / IQ3_XXS experts (gate/up K=5120, down K=2304) on
    // one-wave AMD tables. A compile-time K fully unrolls the lane loop so
    // every weight and activation load issues before the first dot; each lane
    // still adds its blocks in the same order and the warp reduction is
    // unchanged. Both types have the same lane layout (qi 16, vdr 2).
    if constexpr (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ3_XXS) {
        // Eight waves per block, two rows per wave: the two rows share every
        // activation load and the per-wave prologue, grid fill and barrier.
        constexpr int iq_row_warps = 8;
        constexpr int iq_wave_rows = 2;
        // Mirrors the kernel's own guards (wave32, one wave and one row per
        // table): a mismatch is declined here rather than launching a stub.
        if (GGML_CUDA_CC_IS_AMD(cc) && warp_size == 32 && ncols_dst == 1 &&
            nrows_x % (iq_row_warps*iq_wave_rows) == 0 &&
            calc_nwarps(type, 1, table_id) == 1 && calc_rows_per_block(1, table_id, false, 1) == 1 &&
            !should_use_small_k(1)) {
            if (ncols_x == 5120) {
                mul_mat_vec_rocmfpx_fixed_k_launch<type, 5120, iq_row_warps, iq_wave_rows>(
                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                    nchannels_dst, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y,
                    stride_channel_dst, nsamples_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst,
                    ids_stride, warp_size, stream, ids_tokenwise_samples);
                return;
            }
            if (ncols_x == 2304) {
                mul_mat_vec_rocmfpx_fixed_k_launch<type, 2304, iq_row_warps, iq_wave_rows>(
                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd,
                    nchannels_dst, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y,
                    stride_channel_dst, nsamples_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst,
                    ids_stride, warp_size, stream, ids_tokenwise_samples);
                return;
            }
        }
    }

#endif // defined(GGML_USE_HIP)
    switch (ncols_dst) {
        case 1: {
            constexpr int c_ncols_dst = 1;

            bool use_small_k = should_use_small_k(c_ncols_dst);

            if (use_small_k) {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                        nsamples_dst, warp_size, table_id, true);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(
                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream, ids_tokenwise_samples);
            } else {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                        nsamples_dst, warp_size, table_id);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(
                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream, ids_tokenwise_samples);
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }

    GGML_UNUSED(has_fusion);
}

#define DECL_MMVQ_CASE(type) \
    template void ggml_cuda_mul_mat_vec_q_switch_ncols_dst<type>( \
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst, \
        const int ncols_x, const int nrows_x, const int ncols_dst, \
        const int stride_row_x, const int stride_col_y, const int stride_col_dst, \
        const int nchannels_x, const int nchannels_y, const int nchannels_dst, \
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst, \
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst, \
        const int ids_stride, cudaStream_t stream, const bool ids_tokenwise_samples, \
        const int kb_off, const bool rdna4_rows, const bool vy_is_f32)
