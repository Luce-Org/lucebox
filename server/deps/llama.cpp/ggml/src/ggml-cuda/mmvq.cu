#include "mmvq-internal.cuh"

static thread_local size_t g_mmvq_launch_count = 0;
static thread_local size_t g_mmvq_mmid_grouped_launch_count = 0;
static thread_local size_t g_mmvq_mmid_grouped_launch_count_on[GGML_CUDA_MAX_DEVICES] = {};

extern "C" size_t ggml_backend_cuda_get_mmvq_launch_count(void) {
    return g_mmvq_launch_count;
}

extern "C" size_t ggml_backend_cuda_get_mmvq_mmid_grouped_launch_count(void) {
    return g_mmvq_mmid_grouped_launch_count;
}

extern "C" size_t ggml_backend_cuda_get_mmvq_mmid_grouped_launch_count_on(int device) {
    return device >= 0 && device < GGML_CUDA_MAX_DEVICES ? g_mmvq_mmid_grouped_launch_count_on[device] : 0;
}


static std::pair<bool, bool> mmid_grouped_env_state() {
    // Bit-exact and measured equal-or-faster on small MoE verify batches, so
    // enabled by default on CUDA; LUCE_MMID_GROUPED=0 is the kill switch.
    // HIP (RDNA3/RDNA4) stays opt-in and default-off, but for the formats
    // mmid_grouped_selected names. Generic quantized types
    // have correctness coverage on gfx1151; ROCmFP2/ROCmFP3 are separately
    // enabled by the type mask after platform-specific qualification.
    static const std::pair<bool, bool> st = []() -> std::pair<bool, bool> {
        const char * e = std::getenv("LUCE_MMID_GROUPED");
        if (e != nullptr) {
            return { true, e[0] == '1' && e[1] == '\0' };
        }
#ifdef GGML_USE_HIP
        return { false, false };
#else
        return { false, true };
#endif
    }();
    return st;
}

static bool mmid_grouped_env() {
    return mmid_grouped_env_state().second;
}

bool ggml_cuda_mmvq_env_flag(const char * name, bool default_value) {
    const char * value = std::getenv(name);
    if (!value || !value[0]) return default_value;
    return std::strcmp(value, "0") != 0;
}

bool ggml_cuda_mmvq_moe_align_shared_ids() {
    static const bool enabled = ggml_cuda_mmvq_env_flag("LUCE_CUDA_MMVQ_MOE_ALIGN_SHARED_IDS");
    return enabled;
}

bool ggml_cuda_mmvq_moe_kernel_enabled() {
    static const bool enabled = ggml_cuda_mmvq_env_flag("LUCE_CUDA_MMVQ_MOE_KERNEL", true);
    return enabled;
}

static std::pair<bool, int> mmid_grouped_types_env() {
    // bit0 = Q4_K, bit1 = Q6_K, bit2 = Q4_0/Q8_0/Q2_K/Q5_K/IQ4_NL,
    // bit3 = Q2_0_ROCMFP2/Q3_0_ROCMFPX, bit4 = ROCmFP4-fast,
    // bit5 = ROCmFP3 only, bit6 = Q5_0, bit7 = Q4_1/Q5_1,
    // bit8 = MXFP4 (bits 7-8 are not in the default CUDA mask).
    // Q5_0 has additional architecture, batch and projection-shape guards
    // below. LUCE_MMID_GROUPED_TYPES is an explicit override; 0 disables all
    // grouped types, and 7 restores the CUDA policy without Q5_0.
    static const std::pair<bool, int> cfg = []() -> std::pair<bool, int> {
        const char * e = std::getenv("LUCE_MMID_GROUPED_TYPES");
        if (e == nullptr || e[0] == '\0') {
            return { false, 7 | 64 };
        }
        return { true, atoi(e) };
    }();
    return cfg;
}

static bool mmid_grouped_type_ok(ggml_type type) {
    const int mask = mmid_grouped_types_env().second;
    switch (type) {
        case GGML_TYPE_Q5_0:
            return (mask & 64) != 0;
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_1:
            return (mask & 128) != 0;
        case GGML_TYPE_Q4_K:
            return (mask & 1) != 0;
        case GGML_TYPE_Q6_K:
            return (mask & 2) != 0;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ4_NL:
            return (mask & 4) != 0;
        case GGML_TYPE_Q2_0_ROCMFP2:
            return (mask & 8) != 0;
        case GGML_TYPE_Q3_0_ROCMFPX:
            // Bit 8 preserves the original combined ROCmFP2/3 policy. Bit 32
            // allows gfx1151 profiles to select the independently qualified
            // ROCmFP3 path without also routing fused ROCmFP2 gate/up through
            // a schedule that is slower for that shape.
            return (mask & (8 | 32)) != 0;
        case GGML_TYPE_Q4_0_ROCMFP4_FAST:
            return (mask & 16) != 0;
        case GGML_TYPE_MXFP4:
            return (mask & 256) != 0;
        default:
            return false;
    }
}


static bool mmid_grouped_device_ok() {
    static const int selected = []() {
        const char * e = std::getenv("LUCE_MMID_GROUPED_DEVICE");
        return e == nullptr || e[0] == '\0' ? -1 : atoi(e);
    }();
    return selected < 0 || selected == ggml_cuda_get_device();
}

static bool mmid_grouped_arch_ok(int cc) {
    return (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING) ||
        GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
}

// Whether the grouped kernel serves this type on this device. With
// LUCE_MMID_GROUPED set, it decides for the types in LUCE_MMID_GROUPED_TYPES.
// Unset, CUDA groups those types and HIP only what was measured faster there:
// Q5_1 on RDNA3.5 (the gfx1151 expert owner of Qwen3.8-Flash-Next: its expert
// down projection 24% faster, split decode up to +3%, bit-exact). RDNA3.5 runs
// Q5_1 MMVQ with one warp per row, as the grouped kernel does, so batch-invariant
// verify still matches decode; RDNA3.0 uses more and is left out.
static bool mmid_grouped_selected(ggml_type type, int cc, int64_t ncols_dst = 0) {
    if (!mmid_grouped_arch_ok(cc) || !mmid_grouped_device_ok() || ggml_cuda_mmvq_moe_align_shared_ids()) {
        return false;
    }
    const bool types_env_set = mmid_grouped_types_env().first;
    const bool env_set = mmid_grouped_env_state().first;
    if (env_set) {
        if (types_env_set) {
            return mmid_grouped_env() && mmid_grouped_type_ok(type);
        }
        return mmid_grouped_env() && (mmid_grouped_type_ok(type) ||
#ifdef GGML_USE_HIP
            (type == GGML_TYPE_MXFP4 && (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)))
#else
            false
#endif
        );
    }
    if (types_env_set && !mmid_grouped_type_ok(type)) {
        return false;
    }
#ifdef GGML_USE_HIP
    const bool rdna4_wide_k = ncols_dst > MMVQ_MAX_BATCH_SIZE && GGML_CUDA_CC_IS_RDNA4(cc) &&
        (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K);
    const bool rdna4_q2k = ncols_dst >= 2 && GGML_CUDA_CC_IS_RDNA4(cc) &&
        type == GGML_TYPE_Q2_K;
    const bool rdna35_wide_q4k = ncols_dst >= 8 && GGML_CUDA_CC_IS_RDNA3_5(cc) &&
        type == GGML_TYPE_Q4_K;
    const bool mxfp4_grouped = type == GGML_TYPE_MXFP4 && ncols_dst >= 3 &&
        GGML_CUDA_CC_IS_RDNA3_5(cc);
    return (type == GGML_TYPE_Q5_1 && GGML_CUDA_CC_IS_RDNA3_5(cc)) ||
           ((type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q8_0) &&
            (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc))) ||
           mxfp4_grouped || rdna4_wide_k || rdna4_q2k || rdna35_wide_q4k;
#else
    GGML_UNUSED(ncols_dst);
    return mmid_grouped_type_ok(type);
#endif
}

// RDNA4 K-quant MoE grouped routing for T=3..8 (beats ungrouped mul_mat_vec_q_moe by
// 8.5-17.7% at T=3..4 on Qwen4 Q4_K/Q6_K and 7-21% at T=5..8 while keeping MMVQ <= 8).
static bool mmid_grouped_rdna4_k(ggml_type type, int cc, int64_t ncols_dst, int64_t routed_pairs, int64_t ncols_x) {
    if (!GGML_CUDA_CC_IS_RDNA4(cc) || !mmid_grouped_device_ok() ||
        ggml_cuda_mmvq_moe_align_shared_ids() || !ggml_cuda_mmvq_moe_kernel_enabled() ||
        ncols_dst < 3 || ncols_dst > MMVQ_MAX_BATCH_SIZE ||
        routed_pairs > MMID_GROUPED_MAX_PAIRS) {
        return false;
    }
    if (mmid_grouped_env_state().first && !mmid_grouped_env()) {
        return false;
    }
    if (mmid_grouped_types_env().first && !mmid_grouped_type_ok(type)) {
        return false;
    }
    if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) {
        return true;
    }
    if (type == GGML_TYPE_Q5_K) {
        return (ncols_dst >= 5 && ncols_x <= 512) || ncols_dst >= 6;
    }
    return false;
}

bool ggml_cuda_mmvq_mmid_grouped_enabled(
        ggml_type type, int cc, int64_t ncols_dst, int64_t routed_pairs) {
    // This shape-independent predicate also vetoes graph fusion. Q5_0 is
    // selected only at the kernel call site below, after fusion is decided,
    // so adding its shape-specific path does not disable existing fusions.
    if (type == GGML_TYPE_Q5_0) {
        return false;
    }
    const int64_t max_cols = (type == GGML_TYPE_Q2_K && GGML_CUDA_CC_IS_RDNA4(cc))
        ? MMVQ_MAX_GROUPED_MOE_BATCH_SIZE : MMVQ_MAX_MOE_BATCH_SIZE;
    return ncols_dst >= 2 && ncols_dst <= max_cols &&
        routed_pairs <= MMID_GROUPED_MAX_PAIRS && mmid_grouped_selected(type, cc, ncols_dst);
}

bool ggml_cuda_mmvq_mmid_grouped_fuses(ggml_type type, int cc) {
#ifdef GGML_USE_HIP
    return type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q8_0 ||
           type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q4_K ||
           (GGML_CUDA_CC_IS_RDNA4(cc) &&
            (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K));
#else
    GGML_UNUSED_VARS(type, cc);
    return false;
#endif
}

int ggml_cuda_mmvq_mmid_max_batch_arch(ggml_type type, int cc) {
    if (type == GGML_TYPE_LUCE_LUTVQ ||
        type == GGML_TYPE_Q2_1_ROCMFP2_MIX ||
        type == GGML_TYPE_Q3_1_ROCMFP3_MIX ||
        type == GGML_TYPE_MXFP8) {
        return 0;
    }
    static const bool moe_kernel_enabled =
        ggml_cuda_mmvq_env_flag("LUCE_CUDA_MMVQ_MOE_KERNEL", true);
    // NVIDIA: Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        if (cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return moe_kernel_enabled ? MMVQ_MAX_MOE_BATCH_SIZE : MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            const int base = get_mmvq_mmid_max_batch_turing_plus(type);
            if (moe_kernel_enabled && base >= MMVQ_MAX_BATCH_SIZE) {
                return MMVQ_MAX_MOE_BATCH_SIZE;
            }
            return base;
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

// Ordinary MMID admission, also used to select the invariant fallback below.
static int get_mmvq_mmid_max_batch_regular(ggml_type type, int cc) {
    // [TAG_MMID_GROUPED] the grouped kernel handles any supported type up to the
    // MoE batch ceiling; this also keeps CUDA graphs on for these batches.
    // RDNA3/RDNA4 (wave32) share the non-grouped kernel's wave-width warp_reduce.
    // IS_RDNA3/IS_RDNA4 are pure cc-range checks, safe above the IS_AMD guard below.
    // Only where the grouped kernel is switched on (CUDA's default, or
    // LUCE_MMID_GROUPED=1): HIP's default selection keeps the arch's ceiling under
    // batch-invariant RDNA4 multi-wave modes; any overflow tiles to the kernel's
    // compiled launch_bounds ceiling.
    if (type != GGML_TYPE_Q5_0 &&
        ((mmid_grouped_env() && mmid_grouped_type_ok(type) && mmid_grouped_arch_ok(cc) && mmid_grouped_device_ok()) ||
         ((type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K) &&
          !(ggml_cuda_mmvq_batch_invariant() && GGML_CUDA_CC_IS_RDNA4(cc)) &&
          mmid_grouped_selected(type, cc)))) {
        return MMVQ_MAX_MOE_BATCH_SIZE;
    }
    return ggml_cuda_mmvq_mmid_max_batch_arch(type, cc);
}

int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    const int limit = get_mmvq_mmid_max_batch_regular(type, cc);
    // The RDNA3 Q4_K/Q5_K/Q6_K ceiling is four, even though dense invariant
    // MMVQ admits eight. Verification must not fall through to MMQ (different
    // activation quantization). Wider invariant MMID uses the tokenwise kernel,
    // not the MoE kernel whose compiled launch_bounds still impose that ceiling.
    return limit > 0 && ggml_cuda_mmvq_batch_invariant() ? std::max(limit, MMVQ_MAX_BATCH_SIZE) : limit;
}

bool ggml_cuda_mmvq_mmid_invariant_tokenwise(ggml_type type, int cc, int64_t ncols) {
    if (!ggml_cuda_mmvq_batch_invariant() || ncols > MMVQ_MAX_BATCH_SIZE) return false;
    const int limit = get_mmvq_mmid_max_batch_regular(type, cc);
    return limit > 0 && ncols > limit;
}

int ggml_cuda_mmvq_invariant_rows(int64_t nrows_x, mmvq_parameter_table_id table_id) {
    static const int env_rows = []() {
        const char * e = std::getenv("LUCE_MMVQ_INVARIANT_ROWS");
        return e ? std::atoi(e) : 0;
    }();
    int rows = ggml_cuda_mmvq_invariant_rows_override();
    if (rows == 0) rows = env_rows;
    if (rows == 0) rows = 2;
    if (rows != 2 && rows != 4) return 1;
    if (calc_nwarps(GGML_TYPE_Q8_0, 1, table_id) != 1 || nrows_x % rows != 0) return 1;
    return rows;
}

int ggml_cuda_mmvq_invariant_lds_blocks(int nsm) {
    static const int env_blocks = []() {
        const char * e = std::getenv("LUCE_MMVQ_INVARIANT_LDS_BLOCKS");
        return e ? std::atoi(e) : 0;
    }();
    return env_blocks > 0 ? env_blocks : 2*nsm;
}

int ggml_cuda_mmvq_invariant_lds_waves(int64_t nrows_x, int rpb, mmvq_parameter_table_id table_id, int warp_size) {
    static const int env_waves = []() {
        const char * e = std::getenv("LUCE_MMVQ_INVARIANT_LDS");
        return e ? std::atoi(e) : -1;
    }();
    int waves = ggml_cuda_mmvq_invariant_lds_override();
    if (waves < 0) waves = env_waves;
    if (waves < 0) waves = MMVQ_INVARIANT_LDS_DEFAULT;
    return mmvq_invariant_lds_fit(waves, rpb, calc_nwarps(GGML_TYPE_Q8_0, 1, table_id), nrows_x, warp_size);
}

bool ggml_cuda_mmvq_rocmfp3_packed24_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LUCE_CUDA_MMVQ_FP3_PACKED24");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

bool ggml_cuda_mmvq_rocmfp4_x4_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LUCE_CUDA_MMVQ_FP4_X4");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

bool ggml_cuda_mmvq_rocmfp4_q5_x4_plus1_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LUCE_CUDA_MMVQ_FP4_Q5_X4_PLUS1");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

bool ggml_cuda_mmvq_moe_fp2_prefetch_on(const int cc) {
    static const int setting = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_FP2_PREFETCH");
        if (e == nullptr) return -1;
        return (e[0] == '1' && e[1] == '\0') ? 1 : 0;
    }();
    return setting >= 0 ? setting == 1 : is_gfx1151(cc);
}

bool ggml_cuda_mmvq_q8_0_rdna4_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_Q8_RDNA4");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}


bool ggml_cuda_mmvq_moe_fp2_packed32_grouped_enabled() {
    return ggml_cuda_mmvq_env_flag("LUCE_CUDA_MMVQ_MOE_FP2_PACKED32");
}

bool ggml_cuda_mmvq_moe_fp3_packed24_grouped_enabled() {
    return ggml_cuda_mmvq_env_flag("LUCE_CUDA_MMVQ_MOE_FP3_PACKED24") &&
        std::getenv("LUCE_CUDA_MMVQ_MOE_FP3_PACKED24_RUNTIME_DISABLE") == nullptr;
}

bool ggml_cuda_mmvq_tokenwise_mmid_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_TOKENWISE");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    return enabled;
}

bool ggml_cuda_mmvq_tokenwise_mm_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_TOKENWISE");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    return enabled;
}

bool ggml_cuda_mmvq_rdna4_moe_enabled() {
    static const bool enabled = ggml_cuda_mmvq_env_flag("LUCE_CUDA_MMVQ_RDNA4_MOE", true);
    return enabled;
}

ggml_cuda_mmvq_moe_launch_opts ggml_cuda_mmvq_get_moe_launch_opts(const int cc_dev) {
    static const bool sparse_warp_blocks = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_SPARSE_WARP_BLOCKS");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    static const bool compact_masked_ids = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_COMPACT_MASKED_IDS");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    static const int configured_rows_per_block = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_ROWS_PER_BLOCK");
        if (!e || !e[0]) return 0;
        const int value = std::atoi(e);
        return value == 1 || value == 2 || value == 4 || value == 8
            ? value : 2;
    }();
    static const bool q2_warp_groups = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_Q2_WARP_GROUPS");
        return e && e[0] == '2' && e[1] == '\0';
    }();
    static const bool q4_warp_groups = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_Q4_WARP_GROUPS");
        return e && e[0] == '2' && e[1] == '\0';
    }();
    static const int fp3_packed24_setting = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_FP3_PACKED24");
        if (e == nullptr) return -1;
        return (e[0] == '1' && e[1] == '\0') ? 1 : 0;
    }();
    static const bool fp2_packed32 = []() {
        const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_FP2_PACKED32");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    const bool gfx1151 = is_gfx1151(cc_dev);
    const bool fp3_packed24 =
        (fp3_packed24_setting >= 0 ? fp3_packed24_setting == 1 : gfx1151) &&
        std::getenv("LUCE_CUDA_MMVQ_MOE_FP3_PACKED24_RUNTIME_DISABLE") == nullptr;
    return {
        sparse_warp_blocks,
        compact_masked_ids,
        ggml_cuda_mmvq_moe_align_shared_ids(),
        configured_rows_per_block,
        q2_warp_groups,
        q4_warp_groups,
        fp3_packed24,
        fp2_packed32,
        ggml_cuda_mmvq_moe_fp2_prefetch_on(cc_dev),
    };
}


const void * ggml_cuda_mmvq_q8_memo_find(ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    // The lookup ggml_cuda_mul_mat_vec_q makes for a contiguous F32 src1 (key: the node it reshapes, its data, the
    // row length and the row count).
    if (!ggml_cuda_luce_q8_memo_on() || src1->buffer == nullptr || src1->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(src1) || !ctx.stream_context().concurrent_events.empty()) {
        return nullptr;
    }
    const ggml_tensor * key = src1;
    while (key->op == GGML_OP_RESHAPE && key->src[0]) {
        key = key->src[0];
    }
    const int64_t rows = src1->ne[1]*src1->ne[2]*src1->ne[3];
    for (const auto & e : ctx.luce_q8_memo) {
        if (e.src1_node == (const void *) key && e.src1_data == src1->data && e.src0_type == -1 &&
            e.ne[0] == src1->ne[0] && e.ne[1] == rows && e.ne[2] == 1 && e.ne[3] == 1) {
            return e.buf->ptr;
        }
    }
    return nullptr;
}

const void * ggml_cuda_mmvq_q8_memo_quantize(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
                                             const ggml_type src0_type) {
    // The entry and the quantization ggml_cuda_mul_mat_vec_q makes for a contiguous F32 src1 (same key, same
    // quantize_row_q8_1_cuda call), so its rows are the bits that product would have read.
    if (!ggml_cuda_luce_q8_memo_on() || src1->buffer == nullptr || src1->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(src1) || !ctx.stream_context().concurrent_events.empty()) {
        return nullptr;
    }
    const ggml_tensor * key = src1;
    while (key->op == GGML_OP_RESHAPE && key->src[0]) {
        key = key->src[0];
    }
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t ts = ggml_type_size(src1->type);
    ggml_backend_cuda_context::luce_q8_memo_entry ent;
    ent.src1_node = (const void *) key;
    ent.src1_data = src1->data;
    ent.src0_type = -1;
    ent.ne[0] = ne10; ent.ne[1] = ne11*ne12*ne13; ent.ne[2] = 1; ent.ne[3] = 1;
    ent.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);
    quantize_row_q8_1_cuda((const float *) src1->data, nullptr, ent.buf->ptr, src0_type, ne10, src1->nb[1] / ts,
                           src1->nb[2] / ts, src1->nb[3] / ts, ne10_padded, ne11, ne12, ne13, ctx.stream());
    const void * q8 = ent.buf->ptr;
    ctx.luce_q8_memo.push_back(std::move(ent));
    return q8;
}

static bool mmid_grouped_requested(const ggml_tensor * dst, int cc) {
    if (dst->op != GGML_OP_MUL_MAT_ID || ggml_get_op_params_i32(dst, 1) != GGML_CUDA_MMID_GROUPED) {
        return false;
    }
    static const bool switched_off = []() {
        const char * e = std::getenv("LUCE_MMID_GROUPED");
        return e != nullptr && std::strcmp(e, "0") == 0;
    }();
    const bool use_moe_kernel = ggml_cuda_mmvq_moe_kernel_enabled();
    const ggml_tensor * src0 = dst->src[0];
    const int64_t ncols_dst = dst->ne[2];
    if (switched_off || !use_moe_kernel || ggml_cuda_mmvq_moe_align_shared_ids() || !ggml_cuda_mmvq_batch_invariant() ||
        src0->type != GGML_TYPE_Q2_0_ROCMFP2 || src0->ne[1] % 4 != 0 ||
        ncols_dst < 2 || dst->ne[1]*ncols_dst > MMID_GROUPED_MAX_PAIRS || !mmid_grouped_arch_ok(cc)) {
        return false;
    }
    return mmvq_moe_matches_single_column<GGML_TYPE_Q2_0_ROCMFP2>(
        cc, (int) src0->ne[0], (int) ncols_dst, get_device_table_id(cc));
}

static bool mmid_grouped_matches_decode(const ggml_tensor * src0, int cc) {
    if (!ggml_cuda_mmvq_batch_invariant()) {
        return true;
    }
    const mmvq_parameter_table_id table_id = get_device_table_id(cc);
    const ggml_type type = src0->type;
    const int nwarps = calc_nwarps(type, 1, table_id);
    if (nwarps == 1 && calc_rows_per_block(1, table_id, false, 1) == 1) {
        return true;
    }
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    switch (type) {
        case GGML_TYPE_Q4_0:   return mmvq_rdna4_moe_short_rows<GGML_TYPE_Q4_0>(cc, (int) src0->ne[0], table_id, warp_size);
        case GGML_TYPE_Q4_1:   return mmvq_rdna4_moe_short_rows<GGML_TYPE_Q4_1>(cc, (int) src0->ne[0], table_id, warp_size);
        case GGML_TYPE_Q5_0:   return mmvq_rdna4_moe_short_rows<GGML_TYPE_Q5_0>(cc, (int) src0->ne[0], table_id, warp_size);
        case GGML_TYPE_Q5_1:   return mmvq_rdna4_moe_short_rows<GGML_TYPE_Q5_1>(cc, (int) src0->ne[0], table_id, warp_size);
        case GGML_TYPE_Q8_0:   return mmvq_rdna4_moe_short_rows<GGML_TYPE_Q8_0>(cc, (int) src0->ne[0], table_id, warp_size);
        case GGML_TYPE_Q2_K:   return mmvq_rdna4_moe_short_rows<GGML_TYPE_Q2_K>(cc, (int) src0->ne[0], table_id, warp_size);
        case GGML_TYPE_Q4_K:   return mmvq_rdna4_moe_short_rows<GGML_TYPE_Q4_K>(cc, (int) src0->ne[0], table_id, warp_size);
        case GGML_TYPE_Q5_K:   return mmvq_rdna4_moe_short_rows<GGML_TYPE_Q5_K>(cc, (int) src0->ne[0], table_id, warp_size);
        case GGML_TYPE_Q6_K:   return mmvq_rdna4_moe_short_rows<GGML_TYPE_Q6_K>(cc, (int) src0->ne[0], table_id, warp_size);
        case GGML_TYPE_IQ4_NL: return mmvq_rdna4_moe_short_rows<GGML_TYPE_IQ4_NL>(cc, (int) src0->ne[0], table_id, warp_size);
        default:               return false;
    }
}

bool ggml_cuda_mmvq_mmid_grouped_for(const ggml_tensor * mul_mat_id, int cc) {
    return ((ggml_cuda_mmvq_mmid_grouped_enabled(mul_mat_id->src[0]->type, cc, mul_mat_id->ne[2],
                                                 mul_mat_id->ne[1]*mul_mat_id->ne[2]) ||
             mmid_grouped_rdna4_k(mul_mat_id->src[0]->type, cc, mul_mat_id->ne[2],
                                  mul_mat_id->ne[1]*mul_mat_id->ne[2], mul_mat_id->src[0]->ne[0])) &&
            mmid_grouped_matches_decode(mul_mat_id->src[0], cc)) ||
           mmid_grouped_requested(mul_mat_id, cc);
}

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, const int kb_off = 0, const bool rdna4_rows = false, const bool vy_is_f32 = false) {
    switch (type_x) {
        case GGML_TYPE_Q2_0:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream,
                 /*ids_tokenwise_samples=*/false, kb_off, rdna4_rows, vy_is_f32);
            break;
        case GGML_TYPE_MXFP4:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0_ROCMFP4:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0_ROCMFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0_ROCMFP4_FAST:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0_ROCMFP4_FAST>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0_ROCMFP2:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0_ROCMFP2>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_0_ROCMFPX:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_0_ROCMFPX>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_0_ROCMFPX:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_0_ROCMFPX>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0_ROCMFPX:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0_ROCMFPX>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            ggml_cuda_mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_luce_q8_memo_on() {
    static const bool on = []() {
        const char * e = getenv("LUCE_Q8_MEMO");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_Q8_1);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    ++g_mmvq_launch_count;

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_GROUPED_MOE_BATCH_SIZE);

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        // Several columns only for the RDNA4 Q8_0 gate/up pair (a gate, no
        // biases: ggml_cuda_mmvq_rdna4_glu_pair), which switch_ncols_dst runs
        // on mul_mat_vec_q8_0_rdna4.
        GGML_ASSERT(  ids || dst->ne[1] == 1 ||
                    (src0->type == GGML_TYPE_Q8_0 && fusion->gate && !fusion->x_bias && !fusion->gate_bias) ||
                    (src0->type == GGML_TYPE_Q8_0 && fusion->twin_x && !fusion->gate && !fusion->x_bias && !fusion->gate_bias));
        if (fusion->twin_x) {
            // ggml_cuda_mmvq_rdna4_twin: same row length and stride, one column count, contiguous outputs.
            auto load_twin = [&](const ggml_tensor * tw, const ggml_tensor * td,
                                 const void * & out_x, float * & out_dst, int & out_nrows, int & out_stride) {
                GGML_ASSERT(!ids && td && tw->type == src0->type && tw->ne[0] == src0->ne[0] && tw->nb[1] == src0->nb[1]);
                GGML_ASSERT(td->type == GGML_TYPE_F32 && td->ne[0] == tw->ne[1] && td->ne[1] == dst->ne[1] &&
                            td->ne[2] == 1 && td->ne[3] == 1 && ggml_is_contiguous(td) && dst->ne[2] == 1 && dst->ne[3] == 1);
                out_x = tw->data;
                out_dst = (float *) td->data;
                out_nrows = (int) tw->ne[1];
                out_stride = (int) (td->nb[1] / sizeof(float));
            };
            load_twin(fusion->twin_x, fusion->twin_dst, fusion_local.twin_x, fusion_local.twin_dst,
                      fusion_local.twin_nrows, fusion_local.twin_stride_col_dst);
            if (fusion->twin2_x) {
                load_twin(fusion->twin2_x, fusion->twin2_dst, fusion_local.twin2_x, fusion_local.twin2_dst,
                          fusion_local.twin2_nrows, fusion_local.twin2_stride_col_dst);
            }
            if (fusion->twin3_x) {
                load_twin(fusion->twin3_x, fusion->twin3_dst, fusion_local.twin3_x, fusion_local.twin3_dst,
                          fusion_local.twin3_nrows, fusion_local.twin3_stride_col_dst);
            }
        }
        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_param0 = fusion->glu_param0;
        fusion_local.glu_param1 = fusion->glu_param1;
        fusion_local.gate_value_scale = fusion->gate_value_scale;
        fusion_local.x_value_scale = fusion->x_value_scale;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    // On by default: memoising the q8_1-quantized activations across the
    // matmuls of one token is a straight win on every backend measured, and
    // requiring an env var to get the tuned path invites running the slow one
    // by accident. LUCE_Q8_MEMO=0 opts out.
    static const bool luce_q8_memo_on = ggml_cuda_luce_q8_memo_on();
    const size_t q8_bytes = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    char * src1_q8_d = nullptr;
    if (src1->type == GGML_TYPE_Q8_1) {
        // Already the q8_1 rows read below (quantized on another device).
        GGML_ASSERT(ggml_is_contiguous(src1) && ne10 == ne10_padded);
        src1_q8_d = (char *) src1->data;
    }
    // The src1->q8_1 quantization depends only on src0->type and src1's dims/strides,
    // not on ids (ids only affects the matmul kernel's channel/dst strides below), so
    // the memo is valid for MUL_MAT_ID too: gate/up and the shared expert re-quantize
    // the same ffn_norm activation and can share one q8 buffer within an evaluation.
    // Synthetic tensors used inside a coarse fused operator do not own a
    // persistent graph allocation. Never retain their stack address as a
    // cross-node memo key.
    // The multi-stream graph optimizer runs sibling matmuls that share one
    // src1 on different streams with events only at fork and join: a memo
    // entry filled on one stream could be read on another while the
    // quantize kernel is still in flight. Skip the memo whenever concurrent
    // streams are active for this evaluation.
    const bool use_q8_memo = luce_q8_memo_on && src1->buffer != nullptr && src1->type == GGML_TYPE_F32 &&
                             ctx.stream_context().concurrent_events.empty();
    // quantize_row_q8_1_cuda ignores src0's type and writes rows in their
    // flattened order, so a contiguous src1 is keyed by the node it reshapes
    // (a reshape only reinterprets the same bytes), its address, its row
    // length and its row count: the routed experts' [n_embd, 1, T] input and
    // the shared expert's [n_embd, T] activations share one quantization.
    const ggml_tensor * q8_key_node = src1;
    int64_t q8_key_ne[4] = {ne10, ne11, ne12, ne13};
    int q8_key_type = (int) src0->type;
    if (ggml_is_contiguous(src1)) {
        // src[0], not view_src: view_src is the allocation root and would
        // skip an in-place node between the reshape and that root.
        while (q8_key_node->op == GGML_OP_RESHAPE && q8_key_node->src[0]) {
            q8_key_node = q8_key_node->src[0];
        }
        q8_key_ne[1] = ne11*ne12*ne13;
        q8_key_ne[2] = 1;
        q8_key_ne[3] = 1;
        q8_key_type = -1;
    }
    if (use_q8_memo) {
        for (const auto & e : ctx.luce_q8_memo) {
            if (e.src1_node == (const void *) q8_key_node && e.src1_data == (const void *) src1_d &&
                e.src0_type == q8_key_type &&
                e.ne[0] == q8_key_ne[0] && e.ne[1] == q8_key_ne[1] &&
                e.ne[2] == q8_key_ne[2] && e.ne[3] == q8_key_ne[3]) {
                src1_q8_d = e.buf->ptr;
                break;
            }
        }
    }
    const int cc_pre = ggml_cuda_info().devices[ctx.device].cc;
    bool vy_is_f32 = false;
#if defined(GGML_USE_HIP)
    if (src1_q8_d == nullptr && !ids && !fusion && src0->type == GGML_TYPE_Q8_0 &&
        src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) &&
        ne10 <= 512 && ne10 % QK8_1 == 0 && ne00 == ne10 &&
        src1->nb[1] == (size_t) ne10 * sizeof(float) &&
        ne11 <= MMVQ_Q8_RDNA4_MAX_COLS && ne12 == 1 && ne13 == 1 &&
        ne02 == 1 && ne03 == 1 && ne2 == 1 && ne3 == 1 &&
        !(dst->op == GGML_OP_MUL_MAT && dst->op_params[1] == GGML_CUDA_WHOLE_ROW_LANES && src0->view_src != nullptr) &&
        ggml_cuda_mmvq_q8_rdna4_shape((int) (ne10 / QK8_1), (int64_t) ne01, 0) == 0 &&
        GGML_CUDA_CC_IS_RDNA4(cc_pre) && get_device_table_id(cc_pre) == MMVQ_PARAMETERS_RDNA4 &&
        calc_nwarps(GGML_TYPE_Q8_0, 1, MMVQ_PARAMETERS_RDNA4) == 8 &&
        ggml_cuda_info().devices[ctx.device].warp_size == 32 &&
        ggml_cuda_mmvq_q8_0_rdna4_enabled() && (ne11 == 1 || ggml_cuda_mmvq_batch_invariant())) {
        vy_is_f32 = true;
        src1_q8_d = const_cast<char *>(reinterpret_cast<const char *>(src1_d));
    }
#endif
    (void) cc_pre;
    if (src1_q8_d == nullptr) {
        char * q8_dst;
        if (use_q8_memo) {
            ggml_backend_cuda_context::luce_q8_memo_entry ent;
            ent.src1_node = (const void *) q8_key_node;
            ent.src1_data = (const void *) src1_d;
            ent.src0_type = q8_key_type;
            ent.ne[0] = q8_key_ne[0]; ent.ne[1] = q8_key_ne[1]; ent.ne[2] = q8_key_ne[2]; ent.ne[3] = q8_key_ne[3];
            ent.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), q8_bytes);
            q8_dst = ent.buf->ptr;
            ctx.luce_q8_memo.push_back(std::move(ent));
        } else {
            src1_q8_1.alloc(q8_bytes);
            q8_dst = src1_q8_1.ptr;
        }
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1_d, nullptr, q8_dst, src0->type, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        src1_q8_d = q8_dst;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    static const bool mmid_telemetry = []() {
        const char * value = std::getenv("LUCE_MMID_TELEMETRY");
        return value != nullptr && std::strcmp(value, "0") != 0;
    }();

    // [TAG_MMID_GROUPED] grouped-expert path for small MUL_MAT_ID batches.
    // Qualify Q5_0 for the Gemma 4 expert-down projection. A wider shape
    // screen found regressions, so other projections retain their fallback.
    // The grouped kernel reads complete four-row tiles; the qualified row
    // count is divisible by four. Broadcast and per-slot inputs are supported.
    const bool q5_grouped = src0->type == GGML_TYPE_Q5_0 && cc == 860 &&
        ncols_dst == 16 && nchannels_dst == 8 && ne00 == 704 && ne01 == 2816 &&
        (nchannels_y == 1 || nchannels_y == 8) &&
        fusion_local.gate == nullptr && fusion_local.x_bias == nullptr && fusion_local.gate_bias == nullptr &&
        mmid_grouped_env() && mmid_grouped_type_ok(src0->type) && mmid_grouped_device_ok();
    if (ids && (q5_grouped ||
                ((ggml_cuda_mmvq_mmid_grouped_enabled(src0->type, cc, ncols_dst, nchannels_dst*ncols_dst) ||
                  mmid_grouped_rdna4_k(src0->type, cc, ncols_dst, nchannels_dst*ncols_dst, ne00)) &&
                 mmid_grouped_matches_decode(src0, cc)) ||
                mmid_grouped_requested(dst, cc))) {
        // Batches above MMID_GROUPED_MAX_PAIRS fall through to the legacy
        // per-expert kernel instead of aborting the request.
        const int np = (int) (nchannels_dst*ncols_dst);
        ggml_cuda_pool_alloc<int32_t> mmid_meta(ctx.pool());
        int32_t * meta_d = nullptr;
        float * gate_w = nullptr;
        int gate_w_stride = 0;
        float gate_tau = 0.0f;
        const mmid_gate_extra * gx = (const mmid_gate_extra *) ids->extra;  // [TAG_MMID_ADAPTIVE_K]
        if (gx != nullptr && gx->magic == MMID_GATE_MAGIC && gx->weights != nullptr && gx->weights->data != nullptr) {
            gate_w        = (float *) gx->weights->data;
            gate_w_stride = (int) (gx->weights->nb[1]/sizeof(float));
            gate_tau      = gx->tau;
        }
        // The gate, up and down products of an MoE layer read the same ids, so
        // with fixed top-k (nothing gates them) their expert grouping is the
        // same: it is computed once per evaluation and kept beside the
        // memoized q8_1 activations (same lifetime, same LIFO release), keyed
        // by the ids node like those are by their source node. Only when no
        // local pool block is outstanding, which the release order needs.
        const bool prep_memo = gate_w == nullptr && src1_q8_1.ptr == nullptr &&
                               ids->buffer != nullptr && ctx.stream_context().concurrent_events.empty();
        if (prep_memo) {
            for (const auto & e : ctx.luce_q8_memo) {
                if (e.src0_type == MMID_PREP_MEMO_KIND && e.src1_node == (const void *) ids &&
                    e.src1_data == (const void *) ids_d && e.ne[0] == np && e.ne[1] == ncols_dst &&
                    e.ne[2] == nchannels_dst && e.ne[3] == ids_stride) {
                    meta_d = (int32_t *) e.buf->ptr;
                    break;
                }
            }
        }
        if (meta_d == nullptr) {
            if (prep_memo) {
                ggml_backend_cuda_context::luce_q8_memo_entry ent;
                ent.src1_node = (const void *) ids;
                ent.src1_data = (const void *) ids_d;
                ent.src0_type = MMID_PREP_MEMO_KIND;
                ent.ne[0] = np; ent.ne[1] = ncols_dst; ent.ne[2] = nchannels_dst; ent.ne[3] = ids_stride;
                ent.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), MMID_META_INTS*sizeof(int32_t));
                meta_d = (int32_t *) ent.buf->ptr;
                ctx.luce_q8_memo.push_back(std::move(ent));
            } else {
                meta_d = mmid_meta.alloc(MMID_META_INTS);
            }
            // Adaptive-k writes -1 drop sentinels, so it must gate a scratch copy:
            // sibling weights can still take the legacy kernel, which interprets
            // ids as unsigned. Fixed top-k only reads ids and avoids both the
            // allocation and the tiny device-to-device copy on every expert op.
            ggml_cuda_pool_alloc<int32_t> ids_gated(ctx.pool());
            int32_t * prep_ids = const_cast<int32_t *>(ids_d);
            int prep_ids_stride = (int) ids_stride;
            if (gate_w != nullptr) {
                prep_ids = ids_gated.alloc((size_t) np);
                prep_ids_stride = (int) nchannels_dst;
                CUDA_CHECK(cudaMemcpy2DAsync(prep_ids, nchannels_dst*sizeof(int32_t),
                                             ids_d, ids_stride*sizeof(int32_t),
                                             nchannels_dst*sizeof(int32_t), ncols_dst,
                                             cudaMemcpyDeviceToDevice, stream));
            }
            // q4/top4 has just 16 pairs. Launch the smallest whole-warp block
            // instead of 256 threads; __syncthreads() still covers every pair.
            const int prep_warp = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
            const int prep_threads = ((np + prep_warp - 1)/prep_warp)*prep_warp;
            ggml_cuda_mmid_group_prep(
                prep_ids, meta_d, (int) nchannels_dst, (int) ncols_dst, prep_ids_stride,
                gate_w, gate_w_stride, gate_tau, prep_threads, stream);
        }
        if (ggml_cuda_mul_mat_vec_q_grouped_dispatch(
                src0->type, src0->data, src1_q8_d, meta_d, fusion_local, dst_d,
                (int) ne00, (int) ne01, (int) nchannels_y,
                (int) s01, (int) stride_col_y, (int) stride_col_dst,
                (int) s02, (int) stride_channel_y, (int) stride_channel_dst,
                np, (int) ncols_dst, stream)) {
            ++g_mmvq_mmid_grouped_launch_count;
            ++g_mmvq_mmid_grouped_launch_count_on[ggml_cuda_get_device()];
            if (mmid_telemetry) {
                std::fprintf(stderr,
                    "[dflash-mmid] event=mmvq type=%s width=%lld pairs=%d variant=grouped\n",
                    ggml_type_name(src0->type), (long long) ncols_dst, np);
            }
            return;
        }
    }

    if (mmid_telemetry && ids) {
        if (ncols_dst < 2) {
            // Single-token MUL_MAT_ID: the ordinary single-column MMVQ case, not
            // the multi-token legacy MoE launch the grouped path falls back to.
            std::fprintf(stderr,
                "[dflash-mmid] event=mmvq type=%s width=%lld pairs=%lld variant=single\n",
                ggml_type_name(src0->type), (long long) ncols_dst,
                (long long) (nchannels_dst*ncols_dst));
        } else {
            // Name the kernel mul_mat_vec_q_switch_type will actually run for this
            // ungrouped multi-token batch, so the label is not misreported when the
            // tokenwise or generic MMVQ modes are selected by env.
            static const bool tokenwise_mmid = []() {
                const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_TOKENWISE");
                return e && e[0] == '1' && e[1] == '\0';
            }();
            static const bool moe_kernel = []() {
                const char * e = std::getenv("LUCE_CUDA_MMVQ_MOE_KERNEL");
                return !(e && e[0] == '0' && e[1] == '\0');
            }();
            const char * variant =
                (tokenwise_mmid || ggml_cuda_mmvq_mmid_invariant_tokenwise(src0->type, cc, ncols_dst)) ? "tokenwise" :
                (moe_kernel || ncols_dst > MMVQ_MAX_BATCH_SIZE) ? "moe" : "generic";
            const char * reason =
                ncols_dst > MMVQ_MAX_MOE_BATCH_SIZE ? "width_gt_32" :
                (int) (nchannels_dst*ncols_dst) > MMID_GROUPED_MAX_PAIRS ? "pairs_gt_256" :
                !mmid_grouped_arch_ok(cc) ? "unsupported_arch" :
                !mmid_grouped_device_ok() ? "device_filtered" :
                !mmid_grouped_selected(src0->type, cc) ? "not_selected" : "dispatch_rejected";
            std::fprintf(stderr,
                "[dflash-mmid] event=mmvq type=%s width=%lld pairs=%lld variant=%s reason=%s\n",
                ggml_type_name(src0->type), (long long) ncols_dst,
                (long long) (nchannels_dst*ncols_dst), variant, reason);
        }
    }

    // A flagged column range of Q8_0 rows: its first block in the whole rows
    // (ggml_backend_cuda_mul_mat_whole_row_lanes).
    int kb_off = 0;
    if (!ids && src0->type == GGML_TYPE_Q8_0 && dst->op == GGML_OP_MUL_MAT &&
        dst->op_params[1] == GGML_CUDA_WHOLE_ROW_LANES &&
        src0->view_src != nullptr && src0->nb[1] == src0->view_src->nb[1]) {
        kb_off = (int) ((src0->view_offs % src0->nb[1]) / sizeof(block_q8_0));
    }
    const bool rdna4_rows = !ids && src0->type == GGML_TYPE_Q8_0 && dst->op == GGML_OP_MUL_MAT &&
                            dst->op_params[kMulMatRdna4RowsParam] == kMulMatRdna4Rows;
    if (ids && ncols_dst > MMVQ_MAX_MOE_BATCH_SIZE) {
        const size_t y_col_bytes = (size_t) stride_col_y * (vy_is_f32 ? sizeof(float) : sizeof(block_q8_1));
        for (int64_t off = 0; off < ncols_dst; off += MMVQ_MAX_MOE_BATCH_SIZE) {
            const int64_t chunk = std::min<int64_t>(MMVQ_MAX_MOE_BATCH_SIZE, ncols_dst - off);
            mul_mat_vec_q_switch_type(
                src0->data, src0->type,
                (const char *) src1_q8_d + (size_t) off * y_col_bytes,
                ids_d + off * ids_stride, fusion_local, dst_d + off * stride_col_dst, ne00,
                ne01, chunk, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03, s13, s3, ids_stride, stream, kb_off, rdna4_rows, vy_is_f32);
        }
        return;
    }
    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_d, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream, kb_off, rdna4_rows,
        vy_is_f32);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

bool ggml_cuda_mmvq_src1_q8_1_ok(const ggml_tensor * src1) {
    return src1->type == GGML_TYPE_Q8_1 && ggml_is_contiguous(src1) &&
           src1->ne[0] % MATRIX_ROW_PADDING == 0 && src1->ne[2] == 1 && src1->ne[3] == 1;
}
