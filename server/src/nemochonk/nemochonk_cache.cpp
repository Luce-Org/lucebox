// Hybrid cache + snapshots for NemoChonk.
#include "nemochonk_cache.h"
#include "common/anticone_vocab.h"
#include "common/batching/paged_kv_offload.h"
#include "common/platform_env.h"
#include "qwen4exp/qwen4exp_recall.h"

#include "common/parallel_upload.h"
#include "common/pinned_transfer.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-cuda-gdn-chain.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <utility>

namespace luce::common {

namespace {

constexpr int32_t kSnapMetaVersion = 1;
constexpr int64_t kSnapMetaElems = 7;

bool same_tensor_layout(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b) return false;
    if (a->type != b->type) return false;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (a->ne[d] != b->ne[d]) return false;
        if (a->nb[d] != b->nb[d]) return false;
    }
    return true;
}

bool same_row_layout(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b) return false;
    if (a->type != b->type) return false;
    if (a->ne[0] != b->ne[0] || a->ne[2] != b->ne[2] || a->ne[3] != b->ne[3]) return false;
    if (a->nb[0] != b->nb[0] || a->nb[1] != b->nb[1]) return false;
    return true;
}

bool is_f32_col_vec(const ggml_tensor * t, int64_t expected_rows) {
    if (!t || t->type != GGML_TYPE_F32) return false;
    if (t->ne[0] != 1 || t->ne[1] != expected_rows || t->ne[2] != 1 || t->ne[3] != 1) return false;
    if (t->nb[0] != sizeof(float) || t->nb[1] != sizeof(float)) return false;
    return true;
}

bool parse_layer_name(const char * name, const char * prefix, int & il) {
    const size_t n = std::strlen(prefix);
    if (std::strncmp(name, prefix, n) != 0) return false;
    const char * p = name + n;
    char * end = nullptr;
    const long v = std::strtol(p, &end, 10);
    if (end == p || *end != '\0' || v < 0 || v > INT_MAX) return false;
    il = (int) v;
    return true;
}

size_t snapshot_tensor_count(const NemochonkCache & cache) {
    size_t n = 2;  // snap_logits + snap_meta
    const size_t attn_t = cache.kvflash ? 1u : 3u;
    for (int il = 0; il < cache.n_layer; ++il) {
        if (il < (int) cache.k.size() && cache.k[il]) n += attn_t;
        else if (il < (int) cache.state.size() && cache.state[il]) n += 2;
    }
    if (cache.mtp_k) n += 4;
    return n;
}

// Declares the disk-layout-invariant compact tensor set inside `ctx`.
bool declare_snapshot_tensors(ggml_context * ctx,
                              const NemochonkCache & cache,
                              int kv_rows,
                              int mtp_rows,
                              size_t logits_elems,
                              size_t pending_h_elems,
                              NemochonkSnapshot & out) {
    const int n_layer = cache.n_layer;
    if (!ctx || n_layer <= 0) return false;
    if ((int) cache.k.size() != n_layer || (int) cache.v.size() != n_layer ||
        (int) cache.indexer_k.size() != n_layer || (int) cache.state.size() != n_layer ||
        (int) cache.conv.size() != n_layer) {
        return false;
    }
    const bool cache_has_mtp = cache.mtp_k != nullptr;
    if (cache_has_mtp && (!cache.mtp_v || !cache.mtp_indexer_k)) return false;

    out.k.assign(n_layer, nullptr);
    out.v.assign(n_layer, nullptr);
    out.indexer_k.assign(n_layer, nullptr);
    out.state.assign(n_layer, nullptr);
    out.conv.assign(n_layer, nullptr);

    const int64_t kv_alloc = std::max<int64_t>(1, kv_rows);
    for (int il = 0; il < n_layer; ++il) {
        char name[64];
        if (cache.k[il]) {
            if (!cache.v[il] || !cache.indexer_k[il] || cache.state[il] || cache.conv[il]) {
                return false;
            }
            if (!cache.kvflash) {
                out.k[il] = ggml_new_tensor_3d(ctx, cache.k[il]->type,
                                               cache.k[il]->ne[0], kv_alloc, cache.k[il]->ne[2]);
                out.v[il] = ggml_new_tensor_3d(ctx, cache.v[il]->type,
                                               cache.v[il]->ne[0], kv_alloc, cache.v[il]->ne[2]);
                if (!out.k[il] || !out.v[il]) return false;
                std::snprintf(name, sizeof(name), "snap_k_%03d", il);
                ggml_set_name(out.k[il], name);
                std::snprintf(name, sizeof(name), "snap_v_%03d", il);
                ggml_set_name(out.v[il], name);
            }
            out.indexer_k[il] = ggml_new_tensor_2d(ctx, cache.indexer_k[il]->type,
                                                   cache.indexer_k[il]->ne[0], kv_alloc);
            if (!out.indexer_k[il]) return false;
            std::snprintf(name, sizeof(name), "snap_idx_%03d", il);
            ggml_set_name(out.indexer_k[il], name);
        } else if (cache.state[il]) {
            if (!cache.conv[il] || cache.v[il] || cache.indexer_k[il]) {
                return false;
            }
            out.state[il] = ggml_new_tensor_3d(ctx, cache.state[il]->type,
                                               cache.state[il]->ne[0],
                                               cache.state[il]->ne[1],
                                               cache.state[il]->ne[2]);
            out.conv[il] = ggml_new_tensor_2d(ctx, cache.conv[il]->type,
                                              cache.conv[il]->ne[0],
                                              cache.conv[il]->ne[1]);
            if (!out.state[il] || !out.conv[il]) return false;
            std::snprintf(name, sizeof(name), "snap_state_%03d", il);
            ggml_set_name(out.state[il], name);
            std::snprintf(name, sizeof(name), "snap_conv_%03d", il);
            ggml_set_name(out.conv[il], name);
        } else {
            return false;
        }
    }

    if (cache_has_mtp) {
        const int64_t mtp_alloc = std::max<int64_t>(1, mtp_rows);
        out.mtp_k_snap = ggml_new_tensor_3d(ctx, cache.mtp_k->type,
                                            cache.mtp_k->ne[0], mtp_alloc, cache.mtp_k->ne[2]);
        out.mtp_v_snap = ggml_new_tensor_3d(ctx, cache.mtp_v->type,
                                            cache.mtp_v->ne[0], mtp_alloc, cache.mtp_v->ne[2]);
        out.mtp_idx_snap = ggml_new_tensor_2d(ctx, cache.mtp_indexer_k->type,
                                              cache.mtp_indexer_k->ne[0], mtp_alloc);
        out.pending_h_snap = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1,
                                                std::max<int64_t>(1, (int64_t) pending_h_elems));
        if (!out.mtp_k_snap || !out.mtp_v_snap || !out.mtp_idx_snap || !out.pending_h_snap) {
            return false;
        }
        ggml_set_name(out.mtp_k_snap, "snap_mtp_k");
        ggml_set_name(out.mtp_v_snap, "snap_mtp_v");
        ggml_set_name(out.mtp_idx_snap, "snap_mtp_idx");
        ggml_set_name(out.pending_h_snap, "snap_pending_h");
    }

    out.logits_snap = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1,
                                         std::max<int64_t>(1, (int64_t) logits_elems));
    out.meta_snap = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kSnapMetaElems);
    if (!out.logits_snap || !out.meta_snap) return false;
    ggml_set_name(out.logits_snap, "snap_logits");
    ggml_set_name(out.meta_snap, "snap_meta");
    return true;
}

bool validate_state_matches_cache(const NemochonkCache & cache,
                                  const NemochonkSnapshot & snap,
                                  const char ** why) {
    if (!cache.ctx || !cache.buf || cache.n_layer <= 0 ||
        cache.k.size() != (size_t) cache.n_layer ||
        cache.v.size() != (size_t) cache.n_layer ||
        cache.indexer_k.size() != (size_t) cache.n_layer ||
        cache.state.size() != (size_t) cache.n_layer ||
        cache.conv.size() != (size_t) cache.n_layer) {
        if (why) *why = "invalid cache";
        return false;
    }
    const int n_layer = cache.n_layer;
    if (!snap.ctx || !snap.buf) { if (why) *why = "missing context or buffer"; return false; }
    if ((int) snap.state.size() != n_layer || (int) snap.conv.size() != n_layer) {
        if (why) *why = "state layer vector size";
        return false;
    }
    for (int il = 0; il < n_layer; ++il) {
        const bool live_attn = cache.k[il] != nullptr;
        const bool live_recr = cache.state[il] != nullptr;
        if (live_attn == live_recr) { if (why) *why = "live cache layer kind"; return false; }
        if (live_recr) {
            if (!snap.state[il] || !snap.conv[il]) {
                if (why) *why = "missing recurrent tensors";
                return false;
            }
            if (!same_tensor_layout(snap.state[il], cache.state[il]) ||
                !same_tensor_layout(snap.conv[il], cache.conv[il])) {
                if (why) *why = "recurrent tensor type/shape";
                return false;
            }
        }
    }
    return true;
}

bool validate_kv_matches_cache(const NemochonkCache & cache,
                               const NemochonkSnapshot & src,
                               int rows,
                               const char ** why) {
    const int n_layer = cache.n_layer;
    if (rows < 0 || n_layer <= 0) { if (why) *why = "invalid kv rows"; return false; }
    if (!src.ctx || !src.buf || src.state_only || src.cur_pos < rows) {
        if (why) *why = "invalid kv source";
        return false;
    }
    if ((int) src.k.size() != n_layer || (int) src.v.size() != n_layer ||
        (int) src.indexer_k.size() != n_layer) {
        if (why) *why = "kv layer vector size";
        return false;
    }
    for (int il = 0; il < n_layer; ++il) {
        if (!cache.k[il]) continue;
        if (cache.kvflash) {
            if (src.k[il] || src.v[il] || !src.indexer_k[il]) {
                if (why) *why = "pooled snapshot attention tensor mismatch";
                return false;
            }
            if (!same_row_layout(src.indexer_k[il], cache.indexer_k[il])) {
                if (why) *why = "indexer tensor type/shape";
                return false;
            }
            if (src.indexer_k[il]->ne[1] < rows || cache.indexer_k[il]->ne[1] < rows) {
                if (why) *why = "indexer tensor row count";
                return false;
            }
        } else {
            if (!src.k[il] || !src.v[il] || !src.indexer_k[il]) {
                if (why) *why = "missing attention tensors";
                return false;
            }
            if (!same_row_layout(src.k[il], cache.k[il]) ||
                !same_row_layout(src.v[il], cache.v[il]) ||
                !same_row_layout(src.indexer_k[il], cache.indexer_k[il])) {
                if (why) *why = "attention tensor type/shape";
                return false;
            }
            if (src.k[il]->ne[1] < rows || src.v[il]->ne[1] < rows ||
                src.indexer_k[il]->ne[1] < rows ||
                cache.k[il]->ne[1] < rows || cache.v[il]->ne[1] < rows ||
                cache.indexer_k[il]->ne[1] < rows) {
                if (why) *why = "attention tensor row count";
                return false;
            }
        }
    }
    return true;
}

void copy_rows_d2h(const ggml_tensor * src,
                   ggml_tensor * dst,
                   int rows,
                   const ggml_tensor * base_t,
                   int base_rows,
                   bool dst_is_host,
                   PinnedTransfer::Scope * xfer,
                   std::vector<uint8_t> & scratch) {
    if (rows <= 0) return;
    const size_t row_bytes = (size_t) rows * (size_t) src->nb[1];
    const bool use_base = dst_is_host && base_t && base_t->data && base_rows > 0 &&
                          base_rows <= rows && base_rows <= base_t->ne[1] &&
                          same_row_layout(base_t, src);
    const size_t base_bytes = use_base ? (size_t) base_rows * (size_t) src->nb[1] : 0;

    for (int64_t z = 0; z < src->ne[2]; ++z) {
        const size_t src_z = (size_t) z * (size_t) src->nb[2];
        const size_t dst_z = (size_t) z * (size_t) dst->nb[2];
        if (dst_is_host && dst->data) {
            uint8_t * dst_ptr = static_cast<uint8_t *>(dst->data) + dst_z;
            size_t copied = 0;
            if (use_base) {
                const uint8_t * base_ptr =
                    static_cast<const uint8_t *>(base_t->data) + (size_t) z * (size_t) base_t->nb[2];
                std::memcpy(dst_ptr, base_ptr, base_bytes);
                copied = base_bytes;
            }
            if (copied < row_bytes) {
                if (xfer) {
                    xfer->d2h(src, src_z + copied, dst_ptr + copied, row_bytes - copied);
                } else {
                    ggml_backend_tensor_get(src, dst_ptr + copied, src_z + copied, row_bytes - copied);
                }
            }
        } else {
            if (scratch.size() < row_bytes) scratch.resize(row_bytes);
            ggml_backend_tensor_get(src, scratch.data(), src_z, row_bytes);
            ggml_backend_tensor_set(dst, scratch.data(), dst_z, row_bytes);
        }
    }
}

void copy_rows_h2d(const ggml_tensor * src,
                   ggml_tensor * dst,
                   int rows,
                   bool src_is_host,
                   PinnedTransfer::Scope * xfer,
                   std::vector<uint8_t> & scratch) {
    if (rows <= 0) return;
    const size_t row_bytes = (size_t) rows * (size_t) dst->nb[1];
    for (int64_t z = 0; z < dst->ne[2]; ++z) {
        const size_t src_z = (size_t) z * (size_t) src->nb[2];
        const size_t dst_z = (size_t) z * (size_t) dst->nb[2];
        if (src_is_host && src->data) {
            const uint8_t * src_ptr = static_cast<const uint8_t *>(src->data) + src_z;
            if (xfer) {
                xfer->h2d(dst, dst_z, src_ptr, row_bytes);
            } else {
                ggml_backend_tensor_set(dst, src_ptr, dst_z, row_bytes);
            }
        } else {
            if (scratch.size() < row_bytes) scratch.resize(row_bytes);
            ggml_backend_tensor_get(src, scratch.data(), src_z, row_bytes);
            ggml_backend_tensor_set(dst, scratch.data(), dst_z, row_bytes);
        }
    }
}

void copy_full_d2h(const ggml_tensor * src,
                   ggml_tensor * dst,
                   bool dst_is_host,
                   PinnedTransfer::Scope * xfer) {
    const size_t bytes = ggml_nbytes(src);
    if (bytes == 0) return;
    if (dst_is_host && dst->data) {
        if (xfer) {
            xfer->d2h(src, 0, dst->data, bytes);
        } else {
            ggml_backend_tensor_get(src, dst->data, 0, bytes);
        }
    } else {
        ggml_backend_tensor_copy(const_cast<ggml_tensor *>(src), dst);
    }
}

void copy_full_h2d(const ggml_tensor * src,
                   ggml_tensor * dst,
                   bool src_is_host,
                   PinnedTransfer::Scope * xfer) {
    const size_t bytes = ggml_nbytes(dst);
    if (bytes == 0) return;
    if (src_is_host && src->data) {
        if (xfer) {
            xfer->h2d(dst, 0, src->data, bytes);
        } else {
            ggml_backend_tensor_set(dst, src->data, 0, bytes);
        }
    } else {
        ggml_backend_tensor_copy(const_cast<ggml_tensor *>(src), dst);
    }
}

}  // namespace

bool create_nemochonk_cache(ggml_backend_t backend, const NemoChonkWeights & w,
                            int max_ctx, NemochonkCache & out, int pool_tokens,
                            std::shared_ptr<KvFlashHostBudget> host_budget) {
    // The graph and cache layout are fixed to head_dim 256 / indexer 128;
    // reject other variants before allocating mismatched tensors.
    if (w.n_embd_head_k != 256 || w.n_embd_head_v != 256 || w.indexer_head_size != 128) {
        std::fprintf(stderr,
                     "[nemochonk] cache: unsupported geometry head_k=%d head_v=%d indexer=%d "
                     "(expected 256/256/128)\n",
                     w.n_embd_head_k, w.n_embd_head_v, w.indexer_head_size);
        return false;
    }
    if (max_ctx <= 0) max_ctx = 8192;
    const int pad = ((max_ctx + 255) / 256) * 256;
    const int eff_pool = nemochonk_effective_kvflash_pool(max_ctx, pool_tokens);
    const int pool_pad = eff_pool > 0 ? ((eff_pool + 255) / 256) * 256 : pad;
    const int n_layer = w.n_layer;
    int count_attn = 0, count_recr = 0;
    for (const NemoChonkLayer & L : w.layers) {
        if (L.attn_kind == NemoChonkAttnKind::Attn) ++count_attn;
        else ++count_recr;
    }
    const size_t n_tensors = (size_t) count_attn * 3 + (size_t) count_recr * 2 +
                             (w.mtp.present ? 4 + (size_t) count_recr * (1 + 1 + NEMOCHONK_MTP_MAX_VERIFY) : 0);
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (n_tensors + 8) + 4096;
    ip.no_alloc = true;
    out.ctx = ggml_init(ip);
    if (!out.ctx) return false;

    out.k.assign(n_layer, nullptr);
    out.v.assign(n_layer, nullptr);
    out.indexer_k.assign(n_layer, nullptr);
    out.state.assign(n_layer, nullptr);
    out.conv.assign(n_layer, nullptr);

    const int64_t head_dim = w.n_embd_head_k;  // 256
    const int64_t idx_dim = w.indexer_head_size;  // 128
    const int64_t ssm_d = w.ssm_d_state;   // 128
    const int64_t ssm_h = w.ssm_n_group;   // 24
    const int64_t ssm_v = w.ssm_d_inner / w.ssm_n_group;  // 64 per head
    const int64_t channels = ssm_h * (ssm_d + w.ssm_householder * (ssm_d + ssm_v));
    const int64_t conv_cols = w.ssm_d_conv - 1;  // 3

    for (int il = 0; il < n_layer; ++il) {
        const NemoChonkLayer & L = w.layers[il];
        if (L.attn_kind == NemoChonkAttnKind::Attn) {
            out.k[il] = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F16, head_dim, pool_pad, 1);
            out.v[il] = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F16, head_dim, pool_pad, 1);
            out.indexer_k[il] = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F16, idx_dim, pad);
            char name[64];
            std::snprintf(name, sizeof(name), "cache_k_%03d", il);
            ggml_set_name(out.k[il], name);
            std::snprintf(name, sizeof(name), "cache_v_%03d", il);
            ggml_set_name(out.v[il], name);
            std::snprintf(name, sizeof(name), "cache_idx_%03d", il);
            ggml_set_name(out.indexer_k[il], name);
        } else {
            out.state[il] = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, ssm_d, ssm_d, ssm_h);
            out.conv[il] = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, conv_cols, channels);
            char name[64];
            std::snprintf(name, sizeof(name), "cache_state_%03d", il);
            ggml_set_name(out.state[il], name);
            std::snprintf(name, sizeof(name), "cache_conv_%03d", il);
            ggml_set_name(out.conv[il], name);
        }
    }

    out.mtp_k = nullptr;
    out.mtp_v = nullptr;
    out.mtp_indexer_k = nullptr;
    out.mtp_max_ctx = 0;
    out.mtp_max_ctx_pad = 0;
    out.mtp_cur_pos = 0;
    out.last_tok = -1;
    if (w.mtp.present) {
        const int cap = std::min(pad, (NEMOCHONK_MTP_CACHE_TOKENS / 256) * 256);
        if (cap > 0) {
            out.mtp_max_ctx = cap;
            out.mtp_max_ctx_pad = cap;
            out.mtp_k = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F16, head_dim, cap, 1);
            out.mtp_v = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F16, head_dim, cap, 1);
            out.mtp_indexer_k = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F16, idx_dim, cap);
            ggml_set_name(out.mtp_k, "mtp_cache_k");
            ggml_set_name(out.mtp_v, "mtp_cache_v");
            ggml_set_name(out.mtp_indexer_k, "mtp_cache_idx");
        }
        if (ggml_backend_is_cuda(backend) &&
            ggml_backend_cuda_gdn_chain_uses_grouped_cols(
                ggml_backend_cuda_get_device_id(backend), w.ssm_d_state)) {
            out.verify_rollback_ok = true;
            out.spec_slot0 = ggml_new_tensor_1d(out.ctx, GGML_TYPE_I32, 1);
            ggml_set_name(out.spec_slot0, "spec_slot0");
            const int64_t ssm_d = w.ssm_d_state;
            const int64_t ssm_h = w.ssm_n_group;
            const int64_t ssm_v = w.ssm_d_inner / w.ssm_n_group;
            const int64_t channels = ssm_h * (ssm_d + w.ssm_householder * (ssm_d + ssm_v));
            const int64_t conv_cols = w.ssm_d_conv - 1;
            const int64_t log_elems = (2 * ssm_d + 1) * ssm_h * NEMOCHONK_MTP_MAX_VERIFY * w.ssm_householder;
            out.spec_log.assign(n_layer, nullptr);
            out.spec_conv.assign(n_layer, nullptr);
            out.spec_conv_rows.assign(n_layer, {});
            for (int il = 0; il < n_layer; ++il) {
                if (w.layers[il].attn_kind == NemoChonkAttnKind::Attn) continue;
                out.spec_log[il] = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, log_elems);
                out.spec_conv[il] = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, conv_cols, channels,
                                                      NEMOCHONK_MTP_MAX_VERIFY);
                char name[64];
                std::snprintf(name, sizeof(name), "spec_log_%03d", il);
                ggml_set_name(out.spec_log[il], name);
                std::snprintf(name, sizeof(name), "spec_conv_%03d", il);
                ggml_set_name(out.spec_conv[il], name);
                out.spec_conv_rows[il].reserve((size_t) NEMOCHONK_MTP_MAX_VERIFY);
                for (int t = 0; t < NEMOCHONK_MTP_MAX_VERIFY; ++t) {
                    out.spec_conv_rows[il].push_back(ggml_view_2d(out.ctx, out.spec_conv[il],
                        conv_cols, channels, out.spec_conv[il]->nb[1],
                        (size_t) t * out.spec_conv[il]->nb[2]));
                }
            }
        }
    }

    out.buf = alloc_ctx_tensors_with_kfd_retry(out.ctx, backend);
    if (!out.buf) {
        free_nemochonk_cache(out);
        return false;
    }
    ggml_backend_buffer_clear(out.buf, 0);
    if (out.spec_slot0) {
        const int32_t slab = 0;
        ggml_backend_tensor_set(out.spec_slot0, &slab, 0, sizeof slab);
    }
    out.backend = backend;
    out.max_ctx = max_ctx;
    out.max_ctx_pad = pad;
    out.pool_tokens = eff_pool;
    out.pool_pad = eff_pool > 0 ? pool_pad : 0;
    out.indexer_top_k = w.indexer_top_k;
    out.cur_pos = 0;
    out.mtp_cur_pos = 0;
    out.last_tok = -1;
    out.n_layer = n_layer;
    out.n_attn = count_attn;
    out.n_recr = count_recr;
    out.n_vocab = w.n_vocab;
    out.n_embd = w.n_embd;
    if (eff_pool > 0) {
        std::vector<ggml_tensor *> attn_k, attn_v;
        attn_k.reserve((size_t) count_attn);
        attn_v.reserve((size_t) count_attn);
        for (int il = 0; il < n_layer; ++il) {
            if (out.k[il]) {
                attn_k.push_back(out.k[il]);
                attn_v.push_back(out.v[il]);
            }
        }
        KvFlashConfig pcfg;
        pcfg.chunk_tokens = 64;
        pcfg.pool_tokens = eff_pool;
        pcfg.sink_chunks = 1;
        pcfg.tail_window_chunks = 4;
        auto pager = std::make_unique<KvFlashPager>();
        if (!pager->attach(pcfg, attn_k, attn_v)) {
            std::fprintf(stderr, "[nemochonk] kvflash pager attach failed (pool=%d)\n", eff_pool);
            free_nemochonk_cache(out);
            return false;
        }
        if (host_budget) pager->set_host_budget(std::move(host_budget));
        if (ggml_backend_is_cuda(backend)) {
            pager->set_compute_stream(ggml_backend_cuda_get_stream(backend));
        }
        out.kvflash = std::move(pager);
    }
    return true;
}

std::shared_ptr<KvFlashHostBudget> nemochonk_make_kvflash_host_budget() {
    auto budget = std::make_shared<KvFlashHostBudget>();
    budget->max_bytes = kvflash_resolve_host_cap_bytes("[nemochonk][kvflash]");
    return budget;
}

int nemochonk_recall_tail_pos(const NemochonkCache & cache, int begin, int total) {
    if (!nemochonk_kvflash_recall_enabled(cache) || total <= cache.pool_tokens) return 0;
    const int raw_tail = q4_recall_tail_pos(begin, total, kQ4RecallTailDefault, cache.pool_tokens);
    if (raw_tail <= 0) return 0;
    const int tp = (raw_tail <= begin) ? begin : std::max(begin, (raw_tail / 64) * 64);
    return (tp >= begin && tp > cache.pool_tokens && tp < total) ? tp : 0;
}

int nemochonk_resolve_kvflash_pool_request(int max_ctx) {
    const char * env = std::getenv("LUCE_KVFLASH");
    if (!kvflash_pool_requested(env) || max_ctx <= 0) return 0;
    if (std::strcmp(env, "auto") == 0) return -1;
    return nemochonk_effective_kvflash_pool(max_ctx, std::atoi(env));
}

int nemochonk_resolve_kvflash_pool(int max_ctx) {
    const int req = nemochonk_resolve_kvflash_pool_request(max_ctx);
    return nemochonk_effective_kvflash_pool(max_ctx, req);
}

void nemochonk_sync_kvflash_scores(NemochonkCache & cache) {
    if (!cache.kvflash || cache.recall_live_scores.empty()) return;
    const int lim = std::min((int) cache.recall_live_scores.size(), cache.kvflash->n_chunks());
    for (int c = 0; c < lim; ++c) {
        cache.kvflash->set_chunk_score(c, cache.recall_live_scores[(size_t) c]);
    }
}

void nemochonk_restore_kvflash_scores(NemochonkCache & cache, int nc) {
    if (!cache.kvflash) return;
    cache.recall_live_scores.clear();
    cache.recall_prompt_chunks = 0;
    cache.decode_recall_accum = 0;
    cache.kvflash->set_decode_start(-1);
    bool any_scored = false;
    for (int c = 0; c < nc; ++c) {
        if (std::isfinite(cache.kvflash->chunk_score(c))) {
            any_scored = true;
            break;
        }
    }
    if (any_scored) {
        cache.recall_live_scores.assign((size_t) nc, 0.0f);
        for (int c = 0; c < nc; ++c) {
            const float sc = cache.kvflash->chunk_score(c);
            if (std::isfinite(sc)) cache.recall_live_scores[(size_t) c] = sc;
        }
        cache.recall_prompt_chunks = nc;
    }
}

void nemochonk_init_recall_state(NemochonkCache & cache, int prompt_len) {
    if (!cache.kvflash || prompt_len <= 0) return;
    if (cache.kvflash->decode_start() < 0) {
        cache.kvflash->set_decode_start(prompt_len);
    }
    if (!nemochonk_kvflash_recall_enabled(cache)) return;
    const int ct = cache.kvflash->chunk_tokens();
    const int n_chunks = (prompt_len + ct - 1) / ct;
    if (cache.recall_prompt_chunks < n_chunks) {
        cache.recall_prompt_chunks = n_chunks;
    }
    if ((int) cache.recall_live_scores.size() < cache.recall_prompt_chunks) {
        cache.recall_live_scores.resize((size_t) cache.recall_prompt_chunks, 0.0f);
    }
    nemochonk_sync_kvflash_scores(cache);
    cache.kvflash->score_hook = [&cache](int c) {
        return (c >= 0 && c < (int) cache.recall_live_scores.size())
            ? cache.recall_live_scores[(size_t) c]
            : 0.0f;
    };
}

int nemochonk_dsa_recall_prompt(NemochonkCache & cache,
                                const std::vector<int32_t> & topk_ids,
                                int n_queries, int top_k, int prompt_len) {
    if (!nemochonk_kvflash_recall_enabled(cache) || topk_ids.empty() ||
        n_queries <= 0 || top_k <= 0 || prompt_len <= 0) {
        return 0;
    }
    const int ct = cache.kvflash->chunk_tokens();
    const int n_chunks = (prompt_len + ct - 1) / ct;
    std::vector<int> visible((size_t) n_queries);
    const int q0 = prompt_len - n_queries;
    for (int q = 0; q < n_queries; ++q) {
        visible[(size_t) q] = std::max(0, q0 + q + 1);
    }
    const std::vector<float> votes = q4_recall_chunk_votes(
        topk_ids, cache.n_attn, n_queries, top_k, ct, n_chunks, &visible, /*blend_mean=*/true);
    const std::vector<float> scores = q4_recall_chunk_scores(votes);
    cache.recall_live_scores = scores;
    cache.recall_prompt_chunks = n_chunks;
    nemochonk_init_recall_state(cache, prompt_len);
    const int64_t page_ins_before = cache.kvflash->stats().page_ins;
    (void) cache.kvflash->reselect();
    cache.kvflash->synchronize_paging();
    return (int) (cache.kvflash->stats().page_ins - page_ins_before);
}

int nemochonk_dsa_recall_mid_decode(NemochonkCache & cache,
                                    const std::vector<int32_t> & topk_ids,
                                    int top_k) {
    if (!nemochonk_kvflash_recall_enabled(cache) || topk_ids.empty() || top_k <= 0) {
        return 0;
    }
    if (cache.recall_prompt_chunks <= 0) {
        nemochonk_init_recall_state(cache, std::max(cache.cur_pos, 1));
    }
    if (cache.recall_prompt_chunks <= 0) return 0;
    const int ct = cache.kvflash->chunk_tokens();
    const int n_chunks = std::max(cache.recall_prompt_chunks, cache.kvflash->n_chunks());
    std::vector<int> visible = { std::max(0, cache.cur_pos + 1) };
    const std::vector<float> fresh = q4_recall_chunk_votes(
        topk_ids, cache.n_attn, 1, top_k, ct, n_chunks, &visible, /*blend_mean=*/false);
    const std::vector<int> picks = q4_mid_decode_picks(
        cache.recall_live_scores, fresh, cache.recall_prompt_chunks,
        cache.kvflash->sink_chunks(), /*max_page_ins=*/8, /*decay=*/0.85f, /*min_votes=*/32.0f,
        [&](int c) { return cache.kvflash->is_resident(c); },
        [&](int c) { return cache.kvflash->is_evictable(c); });
    nemochonk_sync_kvflash_scores(cache);
    int paged_in = 0;
    for (int c : picks) {
        if (cache.kvflash->page_in(c)) ++paged_in;
    }
    if (paged_in > 0) cache.kvflash->synchronize_paging();
    return paged_in;
}

bool save_nemochonk_gdn_state(const NemochonkCache & cache, NemochonkGdnStateSave & out) {
    out = NemochonkGdnStateSave{};
    if (!cache.ctx || cache.n_layer <= 0) return false;
    out.state.resize((size_t) cache.n_layer);
    out.conv.resize((size_t) cache.n_layer);
    if (cache.backend) ggml_backend_synchronize(cache.backend);
    for (int il = 0; il < cache.n_layer; ++il) {
        if (!cache.state[il] || !cache.conv[il]) continue;
        out.state[(size_t) il].resize(ggml_nbytes(cache.state[il]));
        out.conv[(size_t) il].resize(ggml_nbytes(cache.conv[il]));
        ggml_backend_tensor_get(cache.state[il], out.state[(size_t) il].data(), 0,
                                out.state[(size_t) il].size());
        ggml_backend_tensor_get(cache.conv[il], out.conv[(size_t) il].data(), 0,
                                out.conv[(size_t) il].size());
    }
    out.valid = true;
    return true;
}

bool restore_nemochonk_gdn_state(NemochonkCache & cache, const NemochonkGdnStateSave & saved) {
    if (!saved.valid || (int) saved.state.size() != cache.n_layer ||
        (int) saved.conv.size() != cache.n_layer) return false;
    if (cache.backend) ggml_backend_synchronize(cache.backend);
    for (int il = 0; il < cache.n_layer; ++il) {
        if (!cache.state[il] || !cache.conv[il]) continue;
        if (saved.state[(size_t) il].size() != ggml_nbytes(cache.state[il]) ||
            saved.conv[(size_t) il].size() != ggml_nbytes(cache.conv[il])) return false;
        ggml_backend_tensor_set(cache.state[il], saved.state[(size_t) il].data(), 0,
                                saved.state[(size_t) il].size());
        ggml_backend_tensor_set(cache.conv[il], saved.conv[(size_t) il].data(), 0,
                                saved.conv[(size_t) il].size());
    }
    if (cache.backend) ggml_backend_synchronize(cache.backend);
    return true;
}

void clear_nemochonk_stable_graphs(NemochonkCache & c,
                                   ggml_backend_t target_backend,
                                   ggml_backend_t expert_backend) {
    if (target_backend) ggml_backend_synchronize(target_backend);
    if (expert_backend) ggml_backend_synchronize(expert_backend);
    for (NemochonkCache::StableCtx & e : c.stable_ctxs) {
        if (e.ctx) {
            const void * base = ggml_get_mem_buffer(e.ctx);
            const size_t size = ggml_get_mem_size(e.ctx);
            if (base && size > 0) {
                if (target_backend) {
                    ggml_backend_cuda_graph_invalidate_range(target_backend, base, size);
                }
                if (expert_backend) {
                    ggml_backend_cuda_graph_invalidate_range(expert_backend, base, size);
                }
            }
        }
        if (e.sched) {
            ggml_backend_sched_free(e.sched);
            e.sched = nullptr;
        }
        if (e.gallocr) {
            ggml_gallocr_free((ggml_gallocr_t) e.gallocr);
            e.gallocr = nullptr;
        }
        if (e.ctx) {
            ggml_free(e.ctx);
            e.ctx = nullptr;
        }
    }
    c.stable_ctxs.clear();
    c.sched_current.clear();
}

void free_nemochonk_cache(NemochonkCache & c, ggml_backend_t expert_backend) {
    clear_nemochonk_stable_graphs(c, c.backend, expert_backend);
    c.kvflash.reset();
    c.pool_tokens = 0;
    c.pool_pad = 0;
    c.recall_live_scores.clear();
    c.recall_prompt_chunks = 0;
    c.decode_recall_accum = 0;
    c.io_stage.release();
    c.io_stage_kv.release();
    c.io_stage_expert.release();
    if (c.split_cpu) { ggml_backend_free(c.split_cpu); c.split_cpu = nullptr; }
    if (c.draft_short_buf) { ggml_backend_buffer_free(c.draft_short_buf); c.draft_short_buf = nullptr; }
    if (c.draft_short_ctx) { ggml_free(c.draft_short_ctx); c.draft_short_ctx = nullptr; }
    c.draft_short_w = nullptr;
    c.draft_short_map = nullptr;
    c.draft_short_orig.clear();
    c.draft_short_l2g.clear();
    c.draft_short_g2l.clear();
    c.draft_short_dirty.clear();
    c.draft_short_dirty_mark.clear();
    c.draft_short_ring_head = 0;
    c.draft_short_init_attempted = false;
    c.draft_short_base_ready = false;
    c.draft_short_active = false;
    c.draft_short_obs = 0;
    c.draft_short_miss_ema = 0.0;
    if (c.buf) { ggml_backend_buffer_free(c.buf); c.buf = nullptr; }
    if (c.ctx) { ggml_free(c.ctx); c.ctx = nullptr; }
    c.k.clear(); c.v.clear(); c.indexer_k.clear();
    c.state.clear(); c.conv.clear();
    c.mtp_k = nullptr; c.mtp_v = nullptr; c.mtp_indexer_k = nullptr;
    c.mtp_max_ctx = 0; c.mtp_max_ctx_pad = 0;
    c.mtp_cur_pos = 0;
    c.last_tok = -1;
    c.spec_slot0 = nullptr;
    c.spec_log.clear(); c.spec_conv.clear(); c.spec_conv_rows.clear();
    c.verify_rollback_ok = false;
    c.backend = nullptr;
    c.n_layer = 0;
    c.n_attn = 0;
    c.n_recr = 0;
    c.n_vocab = 0;
    c.max_ctx = 0;
    c.max_ctx_pad = 0;
    c.cur_pos = 0;
}

namespace {

bool copy_draft_rows_async(ggml_backend_t backend,
                           ggml_tensor * src_table, int64_t src_row,
                           ggml_tensor * dst_table, int64_t dst_row,
                           int64_t n_rows) {
    if (!backend || !src_table || !dst_table || n_rows <= 0) return false;
    // Stack-backed zero-heap metadata context for two transient views.
    alignas(16) char mem[4096];
    ggml_init_params ip{sizeof(mem), mem, /*no_alloc=*/true};
    ggml_context * vctx = ggml_init(ip);
    if (!vctx) return false;
    ggml_tensor * sv = ggml_view_2d(vctx, src_table, src_table->ne[0], n_rows,
                                    src_table->nb[1], (size_t) src_row * src_table->nb[1]);
    ggml_tensor * dv = ggml_view_2d(vctx, dst_table, dst_table->ne[0], n_rows,
                                    dst_table->nb[1], (size_t) dst_row * dst_table->nb[1]);
    if (!sv || !dv ||
        ggml_backend_view_init(sv) != GGML_STATUS_SUCCESS ||
        ggml_backend_view_init(dv) != GGML_STATUS_SUCCESS) {
        ggml_free(vctx);
        return false;
    }
    ggml_backend_tensor_copy_async(backend, backend, sv, dv);
    ggml_free(vctx);
    return true;
}

bool copy_shortlist_rows_batch(ggml_backend_t backend,
                               ggml_tensor * src_table,
                               ggml_tensor * dst_table,
                               const std::vector<std::pair<int32_t, int32_t>> & dst_src_pairs) {
    if (!backend || !src_table || !dst_table) return false;
    if (src_table->type != dst_table->type ||
        src_table->ne[0] != dst_table->ne[0] ||
        src_table->nb[1] != dst_table->nb[1] ||
        !ggml_is_contiguous(src_table) ||
        !ggml_is_contiguous(dst_table)) {
        return false;
    }
    if (dst_src_pairs.empty()) return true;
    for (const auto & p : dst_src_pairs) {
        if (p.first < 0 || (int64_t) p.first >= dst_table->ne[1] ||
            p.second < 0 || (int64_t) p.second >= src_table->ne[1]) {
            return false;
        }
    }
    const size_t row_bytes = (size_t) src_table->nb[1];
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_dev_t src_dev = src_table->buffer
        ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(src_table->buffer)) : nullptr;
    ggml_backend_dev_t dst_dev = dst_table->buffer
        ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(dst_table->buffer)) : nullptr;
    if (ggml_backend_is_cuda(backend) && src_table->data && dst_table->data &&
        dev && src_dev == dev && dst_dev == dev) {
        const uint8_t * src_base = static_cast<const uint8_t *>(src_table->data);
        uint8_t * dst_base = static_cast<uint8_t *>(dst_table->data);
        std::vector<ggml_cuda_copy_desc> descs;
        descs.reserve(dst_src_pairs.size());
        for (const auto & p : dst_src_pairs) {
            descs.push_back({
                src_base + (size_t) p.second * row_bytes,
                dst_base + (size_t) p.first * row_bytes,
                row_bytes,
            });
        }
        ggml_backend_cuda_copy_batch_async(backend, descs.data(), (int) descs.size());
        return true;
    }
    for (const auto & p : dst_src_pairs) {
        if (!copy_draft_rows_async(backend, src_table, (int64_t) p.second,
                                   dst_table, (int64_t) p.first, 1)) {
            return false;
        }
    }
    return true;
}

// Lazily allocate the optional request-local 32K Q4_0 Anti-Cone draft shortlist
// (54 MiB for n_embd=3072: fits inside R9700's 64 MiB Infinity Cache and cuts
// Strix Halo draft head traffic 8x) AFTER mandatory caches and warmup are
// live, requiring >= 512 MiB of known free device VRAM headroom.
void ensure_draft_shortlist_allocated(NemochonkCache & cache, const NemoChonkWeights & w) {
    if (cache.draft_short_w != nullptr || cache.draft_short_init_attempted) return;
    cache.draft_short_init_attempted = true;
    if (!w.mtp.present || !cache.verify_rollback_ok ||
        w.mtp.draft_output == nullptr ||
        w.mtp.draft_output->type != GGML_TYPE_Q4_0 ||
        w.mtp.draft_output->buffer == nullptr ||
        w.n_vocab < 2 * kNemochonkDraftShortVocab ||
        w.n_embd <= 0 || !cache.backend || !ggml_backend_is_cuda(cache.backend)) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(cache.backend);
    ggml_backend_dev_t src_dev = ggml_backend_buft_get_device(
        ggml_backend_buffer_get_type(w.mtp.draft_output->buffer));
    if (!dev || !src_dev || dev != src_dev) return;

    const size_t w_bytes = ggml_row_size(GGML_TYPE_Q4_0, w.n_embd) * (size_t) kNemochonkDraftShortVocab;
    const size_t m_bytes = sizeof(int32_t) * (size_t) kNemochonkDraftShortVocab;
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(dev, &free_b, &total_b);
    if (free_b < w_bytes + m_bytes + (512ull << 20)) return;

    ggml_init_params sip{};
    sip.mem_size = ggml_tensor_overhead() * 8 + 4096;
    sip.no_alloc = true;
    cache.draft_short_ctx = ggml_init(sip);
    if (!cache.draft_short_ctx) return;

    cache.draft_short_w = ggml_new_tensor_2d(
        cache.draft_short_ctx, GGML_TYPE_Q4_0, w.n_embd, kNemochonkDraftShortVocab);
    cache.draft_short_map = ggml_new_tensor_2d(
        cache.draft_short_ctx, GGML_TYPE_I32, 1, kNemochonkDraftShortVocab);
    ggml_set_name(cache.draft_short_w, "mtp.draft_short_w");
    ggml_set_name(cache.draft_short_map, "mtp.draft_short_map");
    cache.draft_short_buf = ggml_backend_alloc_ctx_tensors(cache.draft_short_ctx, cache.backend);
    if (!cache.draft_short_buf) {
        ggml_free(cache.draft_short_ctx);
        cache.draft_short_ctx = nullptr;
        cache.draft_short_w = nullptr;
        cache.draft_short_map = nullptr;
        return;
    }
    // Derive canonical hot vocabulary directly from frozen draft_output Anti-Cone
    // geometry (works identically on Tekken, BPE, SentencePiece, and any language).
    std::vector<int32_t> req_ids;
    if (w.eos_id >= 0 && w.eos_id < w.n_vocab) req_ids.push_back(w.eos_id);
    if (w.eos_chat_id >= 0 && w.eos_chat_id < w.n_vocab) req_ids.push_back(w.eos_chat_id);
    cache.draft_short_orig = anticone_rank_vocab(
        cache.backend, w.mtp.draft_output, w.n_vocab, kNemochonkDraftShortVocab, req_ids);
    if ((int) cache.draft_short_orig.size() != kNemochonkDraftShortVocab) {
        cache.draft_short_orig.resize((size_t) kNemochonkDraftShortVocab);
        for (int i = 0; i < kNemochonkDraftShortVocab; ++i) cache.draft_short_orig[(size_t) i] = i;
    }
    cache.draft_short_l2g = cache.draft_short_orig;
    cache.draft_short_g2l.assign((size_t) w.n_vocab, -1);
    for (int i = 0; i < kNemochonkDraftShortVocab; ++i) {
        const int32_t g = cache.draft_short_l2g[(size_t) i];
        if (g >= 0 && g < w.n_vocab) cache.draft_short_g2l[(size_t) g] = i;
    }
    cache.draft_short_dirty.reserve((size_t) kNemochonkDraftShortRing);
    cache.draft_short_dirty_mark.assign((size_t) kNemochonkDraftShortRing, 0);
    cache.draft_short_ring_head = 0;
    cache.draft_short_base_ready = false;
    cache.draft_short_active = false;
}

bool admit_shortlist_token(NemochonkCache & cache, const NemoChonkWeights & w,
                           int32_t tok, bool upload_map,
                           std::vector<std::pair<int32_t, int32_t>> * deferred_copies = nullptr,
                           std::vector<uint8_t> * protected_ring = nullptr) {
    if (!cache.draft_short_w || !cache.draft_short_map || !w.mtp.draft_output) return false;
    if (tok < 0 || tok >= (int32_t) cache.draft_short_g2l.size()) return false;
    if (cache.draft_short_g2l[(size_t) tok] >= 0) return true;  // already resident

    int pick = -1;
    if (protected_ring && (int) protected_ring->size() == kNemochonkDraftShortRing) {
        for (int tries = 0; tries < kNemochonkDraftShortRing; ++tries) {
            const int r = (cache.draft_short_ring_head + tries) % kNemochonkDraftShortRing;
            if (!(*protected_ring)[(size_t) r]) {
                pick = r;
                (*protected_ring)[(size_t) r] = 1;
                cache.draft_short_ring_head = (r + 1) % kNemochonkDraftShortRing;
                break;
            }
        }
        if (pick < 0) return false;  // all ring slots reserved by selected prompt/stop tokens
    } else {
        pick = cache.draft_short_ring_head % kNemochonkDraftShortRing;
        cache.draft_short_ring_head = (cache.draft_short_ring_head + 1) % kNemochonkDraftShortRing;
    }
    const int slot = kNemochonkDraftShortBase + pick;
    if (deferred_copies) {
        deferred_copies->push_back({slot, tok});
    } else if (!copy_draft_rows_async(cache.backend, w.mtp.draft_output, (int64_t) tok,
                                      cache.draft_short_w, (int64_t) slot, 1)) {
        return false;
    }
    const int32_t old_tok = cache.draft_short_l2g[(size_t) slot];
    if (old_tok >= 0 && old_tok < (int32_t) cache.draft_short_g2l.size()) {
        cache.draft_short_g2l[(size_t) old_tok] = -1;
    }
    cache.draft_short_l2g[(size_t) slot] = tok;
    cache.draft_short_g2l[(size_t) tok] = slot;
    const size_t ring_idx = (size_t) (slot - kNemochonkDraftShortBase);
    if (ring_idx < cache.draft_short_dirty_mark.size() && !cache.draft_short_dirty_mark[ring_idx]) {
        cache.draft_short_dirty_mark[ring_idx] = 1;
        cache.draft_short_dirty.push_back(slot);
    }
    if (upload_map) {
        ggml_backend_tensor_set_async(cache.backend, cache.draft_short_map,
                                      &cache.draft_short_l2g[(size_t) slot],
                                      (size_t) slot * sizeof(int32_t), sizeof(int32_t));
    }
    return true;
}

}  // namespace

void nemochonk_draft_shortlist_reset(NemochonkCache & cache,
                                     const NemoChonkWeights & w,
                                     const int32_t * prompt_tokens,
                                     int n_prompt) {
    ensure_draft_shortlist_allocated(cache, w);
    if (!cache.draft_short_w || !cache.draft_short_map || !w.mtp.draft_output) {
        cache.draft_short_active = false;
        return;
    }
    if ((int) cache.draft_short_orig.size() != kNemochonkDraftShortVocab) {
        cache.draft_short_orig.resize((size_t) kNemochonkDraftShortVocab);
        for (int i = 0; i < kNemochonkDraftShortVocab; ++i) {
            cache.draft_short_orig[(size_t) i] =
                (i < (int) cache.draft_short_l2g.size()) ? cache.draft_short_l2g[(size_t) i] : i;
        }
    }
    bool ring_map_dirty = false;
    if (!cache.draft_short_base_ready) {
        std::vector<std::pair<int32_t, int32_t>> init_pairs;
        init_pairs.reserve((size_t) kNemochonkDraftShortVocab);
        for (int i = 0; i < kNemochonkDraftShortVocab; ++i) {
            init_pairs.push_back({i, cache.draft_short_orig[(size_t) i]});
        }
        if (!copy_shortlist_rows_batch(cache.backend, w.mtp.draft_output, cache.draft_short_w, init_pairs)) {
            cache.draft_short_active = false;
            return;
        }
        ggml_backend_tensor_set(cache.draft_short_map, cache.draft_short_l2g.data(),
                                0, cache.draft_short_l2g.size() * sizeof(int32_t));
        cache.draft_short_base_ready = true;
    } else if (!cache.draft_short_dirty.empty()) {
        // Restore every dynamic ring slot dirtied by a previous request back to
        // its canonical Anti-Cone row so no prior tenant's vocabulary ever leaks.
        // Two passes prevent clearing g2l[cur_tok] from clobbering a slot that
        // was already restored in an earlier iteration when ring tokens wrap.
        std::vector<std::pair<int32_t, int32_t>> restore_pairs;
        restore_pairs.reserve(cache.draft_short_dirty.size());
        for (int32_t slot : cache.draft_short_dirty) {
            restore_pairs.push_back({slot, cache.draft_short_orig[(size_t) slot]});
        }
        if (!copy_shortlist_rows_batch(cache.backend, w.mtp.draft_output, cache.draft_short_w, restore_pairs)) {
            cache.draft_short_active = false;
            return;
        }
        for (int32_t slot : cache.draft_short_dirty) {
            const int32_t cur_tok = cache.draft_short_l2g[(size_t) slot];
            if (cur_tok >= 0 && cur_tok < (int32_t) cache.draft_short_g2l.size()) {
                cache.draft_short_g2l[(size_t) cur_tok] = -1;
            }
        }
        for (int32_t slot : cache.draft_short_dirty) {
            const int32_t orig_tok = cache.draft_short_orig[(size_t) slot];
            cache.draft_short_l2g[(size_t) slot] = orig_tok;
            if (orig_tok >= 0 && orig_tok < (int32_t) cache.draft_short_g2l.size()) {
                cache.draft_short_g2l[(size_t) orig_tok] = slot;
            }
            const size_t ring_idx = (size_t) (slot - kNemochonkDraftShortBase);
            if (ring_idx < cache.draft_short_dirty_mark.size()) {
                cache.draft_short_dirty_mark[ring_idx] = 0;
            }
        }
        cache.draft_short_dirty.clear();
        ring_map_dirty = true;
    }
    cache.draft_short_ring_head = 0;
    cache.draft_short_obs = 0;
    cache.draft_short_miss_ema = 0.0;
    cache.draft_short_active = true;

    // Warm model-declared stop tokens + most recent unique prompt tokens into the
    // dynamic ring, protecting already-resident ring slots selected by this prompt
    // so admitting an older token never evicts a newer prompt token.
    constexpr int kMaxPromptWarm = kNemochonkDraftShortRing / 2;
    std::vector<uint8_t> protected_ring((size_t) kNemochonkDraftShortRing, 0);
    std::vector<uint8_t> queued((size_t) cache.draft_short_g2l.size(), 0);
    std::vector<int32_t> to_admit;
    to_admit.reserve((size_t) kMaxPromptWarm + 2);
    auto consider_warm = [&](int32_t tok, bool count_budget, int & budget_used) {
        if (tok < 0 || tok >= (int32_t) cache.draft_short_g2l.size()) return;
        const int32_t cur = cache.draft_short_g2l[(size_t) tok];
        if (cur >= 0) {
            if (cur >= kNemochonkDraftShortBase) {
                protected_ring[(size_t) (cur - kNemochonkDraftShortBase)] = 1;
            }
            return;
        }
        if (queued[(size_t) tok]) return;
        if (count_budget && budget_used >= kMaxPromptWarm) return;
        queued[(size_t) tok] = 1;
        to_admit.push_back(tok);
        if (count_budget) ++budget_used;
    };
    int budget_used = 0;
    consider_warm(w.eos_id, false, budget_used);
    consider_warm(w.eos_chat_id, false, budget_used);
    if (prompt_tokens && n_prompt > 0) {
        for (int i = n_prompt - 1; i >= 0 && budget_used < kMaxPromptWarm; --i) {
            consider_warm(prompt_tokens[i], true, budget_used);
        }
    }
    std::vector<std::pair<int32_t, int32_t>> warm_pairs;
    for (int32_t tok : to_admit) {
        if (cache.draft_short_g2l[(size_t) tok] < 0) {
            if (admit_shortlist_token(cache, w, tok, /*upload_map=*/false, &warm_pairs, &protected_ring)) {
                ring_map_dirty = true;
            }
        }
    }
    if (!warm_pairs.empty()) {
        if (!copy_shortlist_rows_batch(cache.backend, w.mtp.draft_output, cache.draft_short_w, warm_pairs)) {
            cache.draft_short_active = false;
            return;
        }
    }
    if (ring_map_dirty) {
        ggml_backend_tensor_set(cache.draft_short_map,
                                cache.draft_short_l2g.data() + kNemochonkDraftShortBase,
                                (size_t) kNemochonkDraftShortBase * sizeof(int32_t),
                                (size_t) kNemochonkDraftShortRing * sizeof(int32_t));
    }
}

void nemochonk_draft_shortlist_observe(NemochonkCache & cache,
                                       const NemoChonkWeights & w,
                                       const int32_t * emitted_tokens,
                                       int n_emitted) {
    if (!cache.draft_short_active || !cache.draft_short_w || !emitted_tokens || n_emitted <= 0) {
        return;
    }
    for (int i = 0; i < n_emitted; ++i) {
        const int32_t tok = emitted_tokens[i];
        if (tok < 0 || tok >= (int32_t) cache.draft_short_g2l.size()) continue;
        const bool missed = (cache.draft_short_g2l[(size_t) tok] < 0);
        if (missed) {
            admit_shortlist_token(cache, w, tok, /*upload_map=*/true);
        }
        ++cache.draft_short_obs;
        // Track rolling miss rate after initial warm-in; if a stream continually
        // emits unseen out-of-shortlist IDs (>10% rolling miss rate), fall back
        // to full draft_output for the rest of this request so acceptance never
        // erodes the 4x-8x draft-head bandwidth savings. Use alpha=0.02 post-warmup
        // (~50-token horizon) so isolated hits/misses do not cause false fallback.
        const double alpha = (cache.draft_short_obs <= 16) ? (1.0 / (double) cache.draft_short_obs) : 0.02;
        cache.draft_short_miss_ema = (1.0 - alpha) * cache.draft_short_miss_ema + alpha * (missed ? 1.0 : 0.0);
        if (cache.draft_short_obs >= 24 && cache.draft_short_miss_ema > 0.10) {
            cache.draft_short_active = false;
            return;
        }
    }
}

size_t nemochonk_snapshot_actual_bytes(const NemochonkSnapshot & s) {
    return (s.buf ? ggml_backend_buffer_get_size(s.buf) : 0) +
           (s.logits.capacity() + s.pending_h.capacity()) * sizeof(float) +
           s.tokens.capacity() * sizeof(int32_t) +
           s.kvflash_snap.host_bytes();
}

size_t nemochonk_snapshot_bytes_estimate(const NemochonkCache & cache, int tokens,
                                         bool state_only) {
    if (tokens < 0 || cache.max_ctx <= 0 || cache.n_layer <= 0 || !cache.ctx) return 0;
    if (cache.kvflash && state_only) return 0;
    const int clamped_tokens = std::min(tokens, cache.max_ctx);
    const int kv_rows = state_only ? 0 : clamped_tokens;
    const int mtp_rows = (cache.mtp_k && !state_only)
                             ? std::min(clamped_tokens, cache.mtp_max_ctx)
                             : 0;
    const size_t pending_h_elems = (cache.mtp_k && cache.n_embd > 0) ? (size_t) cache.n_embd : 0;
    const size_t logits_elems = (!state_only && cache.n_vocab > 0) ? (size_t) cache.n_vocab : 0;
    const size_t n_tensors = snapshot_tensor_count(cache);
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (n_tensors + 8) + 4096;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return 0;
    NemochonkSnapshot layout;
    size_t bytes = 0;
    if (declare_snapshot_tensors(ctx, cache, kv_rows, mtp_rows, logits_elems, pending_h_elems, layout)) {
        bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(
            ctx, ggml_backend_cpu_buffer_type());
    }
    ggml_free(ctx);
    if (bytes == 0) return 0;
    if (cache.kvflash && clamped_tokens > 0) {
        const int ct = cache.kvflash->chunk_tokens();
        const int n_chunks = (clamped_tokens + ct - 1) / ct;
        bytes += cache.kvflash->serialized_bytes_estimate(n_chunks);
    }
    bytes += (logits_elems + pending_h_elems) * sizeof(float) +
             (size_t) clamped_tokens * sizeof(int32_t);
    return bytes;
}

bool save_nemochonk_snapshot(const NemochonkCache & cache,
                             ggml_backend_t snap_backend,
                             NemochonkSnapshot & out,
                             const float * logits,
                             int n_vocab,
                             int last_tok,
                             const NemochonkSnapshot * base_snap,
                             PinnedTransfer * transfer,
                             const std::vector<float> * pending_h,
                             bool capture_mtp,
                             bool state_only) {
    if (!snap_backend || !cache.ctx || !cache.buf || cache.n_layer <= 0) return false;
    if (cache.kvflash && state_only) return false;
    const int cur_pos = cache.cur_pos;
    if (cur_pos < 0 || cur_pos > cache.max_ctx) return false;
    if (n_vocab < 0) return false;
    const bool has_logits = logits != nullptr && n_vocab > 0;
    if (has_logits && cache.n_vocab > 0 && n_vocab != cache.n_vocab) return false;

    const bool cache_has_mtp = cache.mtp_k != nullptr;
    if (cache_has_mtp && (!cache.mtp_v || !cache.mtp_indexer_k)) return false;

    int mtp_tokens = 0;
    bool has_mtp = false;
    if (capture_mtp && cache_has_mtp) {
        mtp_tokens = (cache.mtp_cur_pos == cur_pos && cache.mtp_cur_pos <= cache.mtp_max_ctx)
                         ? cache.mtp_cur_pos
                         : 0;
        has_mtp = (mtp_tokens > 0);
    }

    const bool has_pending_h = has_mtp && pending_h != nullptr && !pending_h->empty();
    if (has_pending_h && pending_h->size() > (size_t) INT_MAX) return false;
    const size_t pending_h_elems = has_pending_h ? pending_h->size() : 0;
    const size_t logits_elems = has_logits ? (size_t) n_vocab : 0;

    const int kv_rows = state_only ? 0 : cur_pos;
    const int mtp_rows = (has_mtp && !state_only) ? mtp_tokens : 0;

    const int n_layer = cache.n_layer;
    // Validate all layer and MTP row bounds before allocating tmp.buf or
    // starting async PinnedTransfer D2H copies. When KVFlash is active,
    // attention K/V tensors are sized to physical pool_pad while indexer_k
    // spans the logical context length.
    for (int il = 0; il < n_layer; ++il) {
        if (cache.k[il] && kv_rows > 0) {
            if (!cache.v[il] || !cache.indexer_k[il] ||
                kv_rows > cache.indexer_k[il]->ne[1] ||
                (!cache.kvflash && (kv_rows > cache.k[il]->ne[1] || kv_rows > cache.v[il]->ne[1]))) {
                return false;
            }
        }
    }
    if (cache_has_mtp && mtp_rows > 0) {
        if (mtp_rows > cache.mtp_k->ne[1] ||
            mtp_rows > cache.mtp_v->ne[1] ||
            mtp_rows > cache.mtp_indexer_k->ne[1]) {
            return false;
        }
    }
    const size_t n_tensors = snapshot_tensor_count(cache);
    NemochonkSnapshot tmp;
    struct SnapGuard {
        NemochonkSnapshot & s;
        bool armed = true;
        ~SnapGuard() { if (armed) free_nemochonk_snapshot(s); }
    } guard{tmp};
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (n_tensors + 8) + 4096;
    ip.no_alloc = true;
    tmp.ctx = ggml_init(ip);
    if (!tmp.ctx) return false;
    if (!declare_snapshot_tensors(tmp.ctx, cache, kv_rows, mtp_rows,
                                  logits_elems, pending_h_elems, tmp)) {
        free_nemochonk_snapshot(tmp);
        return false;
    }

    tmp.buf = ggml_backend_alloc_ctx_tensors(tmp.ctx, snap_backend);
    if (!tmp.buf) {
        free_nemochonk_snapshot(tmp);
        return false;
    }
    ggml_backend_buffer_clear(tmp.buf, 0);

    const bool dst_is_host = ggml_backend_buffer_is_host(tmp.buf);
    const bool base_valid =
        !state_only &&
        !cache.kvflash &&
        base_snap != nullptr &&
        base_snap != &out &&
        !base_snap->state_only &&
        !base_snap->kvflash_snap.valid() &&
        base_snap->ctx != nullptr &&
        base_snap->buf != nullptr &&
        ggml_backend_buffer_is_host(base_snap->buf) &&
        base_snap->cur_pos > 0 &&
        base_snap->cur_pos <= cur_pos &&
        (int) base_snap->k.size() == n_layer &&
        (int) base_snap->v.size() == n_layer &&
        (int) base_snap->indexer_k.size() == n_layer;
    const int base_rows = base_valid ? base_snap->cur_pos : 0;
    const bool base_mtp_valid =
        base_valid &&
        cache_has_mtp &&
        mtp_rows > 0 &&
        base_snap->has_mtp &&
        base_snap->mtp_tokens > 0 &&
        base_snap->mtp_tokens <= mtp_rows &&
        base_snap->mtp_k_snap != nullptr &&
        base_snap->mtp_v_snap != nullptr &&
        base_snap->mtp_idx_snap != nullptr;
    const int base_mtp_rows = base_mtp_valid ? base_snap->mtp_tokens : 0;

    if (cache.backend) ggml_backend_synchronize(cache.backend);
    {
        std::vector<uint8_t> scratch;
        std::optional<PinnedTransfer::Scope> xfer_opt;
        PinnedTransfer::Scope * xfer = nullptr;
        if (transfer && dst_is_host) {
            xfer_opt.emplace(*transfer, cache.backend);
            xfer = &(*xfer_opt);
        }

        for (int il = 0; il < n_layer; ++il) {
            if (cache.k[il]) {
                if (kv_rows > 0) {
                    const ggml_tensor * bk = base_valid ? base_snap->k[il] : nullptr;
                    const ggml_tensor * bv = base_valid ? base_snap->v[il] : nullptr;
                    const ggml_tensor * bi = base_valid ? base_snap->indexer_k[il] : nullptr;
                    if (!cache.kvflash) {
                        copy_rows_d2h(cache.k[il], tmp.k[il], kv_rows, bk, base_rows,
                                      dst_is_host, xfer, scratch);
                        copy_rows_d2h(cache.v[il], tmp.v[il], kv_rows, bv, base_rows,
                                      dst_is_host, xfer, scratch);
                    }
                    copy_rows_d2h(cache.indexer_k[il], tmp.indexer_k[il], kv_rows, bi, base_rows,
                                  dst_is_host, xfer, scratch);
                }
            } else if (cache.state[il]) {
                copy_full_d2h(cache.state[il], tmp.state[il], dst_is_host, xfer);
                copy_full_d2h(cache.conv[il], tmp.conv[il], dst_is_host, xfer);
            }
        }

        if (cache_has_mtp && mtp_rows > 0) {
            copy_rows_d2h(cache.mtp_k, tmp.mtp_k_snap, mtp_rows,
                          base_mtp_valid ? base_snap->mtp_k_snap : nullptr,
                          base_mtp_rows, dst_is_host, xfer, scratch);
            copy_rows_d2h(cache.mtp_v, tmp.mtp_v_snap, mtp_rows,
                          base_mtp_valid ? base_snap->mtp_v_snap : nullptr,
                          base_mtp_rows, dst_is_host, xfer, scratch);
            copy_rows_d2h(cache.mtp_indexer_k, tmp.mtp_idx_snap, mtp_rows,
                          base_mtp_valid ? base_snap->mtp_idx_snap : nullptr,
                          base_mtp_rows, dst_is_host, xfer, scratch);
        }
    }

    if (has_pending_h) {
        ggml_backend_tensor_set(tmp.pending_h_snap, pending_h->data(), 0,
                                pending_h->size() * sizeof(float));
        tmp.pending_h = *pending_h;
    }
    if (has_logits) {
        ggml_backend_tensor_set(tmp.logits_snap, logits, 0,
                                (size_t) n_vocab * sizeof(float));
        tmp.logits.assign(logits, logits + n_vocab);
    }

    const int32_t meta[kSnapMetaElems] = {
        kSnapMetaVersion,
        cur_pos,
        has_logits ? 1 : 0,
        mtp_tokens,
        has_pending_h ? 1 : 0,
        has_logits ? n_vocab : 0,
        has_pending_h ? (int32_t) pending_h->size() : 0,
    };
    ggml_backend_tensor_set(tmp.meta_snap, meta, 0, sizeof(meta));

    if (cache.kvflash && cur_pos > 0) {
        nemochonk_sync_kvflash_scores(const_cast<NemochonkCache &>(cache));
        const int nc = (cur_pos + cache.kvflash->chunk_tokens() - 1) / cache.kvflash->chunk_tokens();
        tmp.kvflash_snap = cache.kvflash->export_cow_snapshot(
            nc, nemochonk_snapshot_host_reserve_bytes(cache));
        if (!tmp.kvflash_snap.valid()) {
            return false;
        }
    }
    tmp.cur_pos = cur_pos;
    tmp.last_tok = last_tok;
    tmp.mtp_tokens = mtp_tokens;
    tmp.has_mtp = has_mtp;
    tmp.has_tokens = false;
    tmp.state_only = state_only;
    tmp.deferred = false;
    tmp.live_slot = -1;
    tmp.stored_bytes = nemochonk_snapshot_actual_bytes(tmp);

    guard.armed = false;
    free_nemochonk_snapshot(out);
    std::swap(out, tmp);
    return true;
}

bool restore_nemochonk_snapshot(const NemochonkSnapshot & snap,
                                NemochonkCache & cache,
                                const NemochonkSnapshot * kv_source,
                                bool skip_kv,
                                bool skip_mtp_kv,
                                PinnedTransfer * transfer,
                                std::vector<float> * out_pending_h,
                                bool * out_has_mtp) {
    const char * why = nullptr;
    if (snap.cur_pos < 0 || snap.cur_pos > cache.max_ctx) return false;
    if (!validate_state_matches_cache(cache, snap, &why)) {
        std::fprintf(stderr, "[nemochonk] snapshot restore rejected: %s\n", why ? why : "mismatch");
        return false;
    }

    const int rows = snap.cur_pos;
    if (cache.kvflash) {
        if (skip_kv || snap.state_only || kv_source != nullptr) {
            std::fprintf(stderr,
                         "[nemochonk] snapshot restore rejected: pooled KVFlash requires full archive\n");
            return false;
        }
        if (rows > 0) {
            const int nc = (rows + cache.kvflash->chunk_tokens() - 1) / cache.kvflash->chunk_tokens();
            if (!snap.kvflash_snap.valid() || (int) snap.kvflash_snap.chunks.size() != nc ||
                !cache.kvflash->validate_cow_snapshot(snap.kvflash_snap)) {
                std::fprintf(stderr, "[nemochonk] snapshot restore rejected: invalid kvflash archive\n");
                return false;
            }
        }
    } else if (snap.kvflash_snap.valid()) {
        std::fprintf(stderr, "[nemochonk] snapshot restore rejected: pooled snapshot on dense cache\n");
        return false;
    }

    const bool valid_kv_override =
        kv_source != nullptr &&
        kv_source != &snap &&
        !kv_source->state_only &&
        !kv_source->kvflash_snap.valid() &&
        kv_source->ctx != nullptr &&
        kv_source->buf != nullptr &&
        kv_source->cur_pos >= rows;

    if (snap.state_only && !skip_kv && !valid_kv_override) {
        std::fprintf(stderr,
                     "[nemochonk] snapshot restore rejected: state-only snapshot without kv_source\n");
        return false;
    }

    const NemochonkSnapshot * kv_src = nullptr;
    if (!skip_kv) {
        if (kv_source) {
            if (!valid_kv_override) {
                std::fprintf(stderr, "[nemochonk] snapshot restore rejected: invalid kv_source\n");
                return false;
            }
            kv_src = kv_source;
        } else {
            kv_src = &snap;
        }
        if (!validate_kv_matches_cache(cache, *kv_src, rows, &why)) {
            std::fprintf(stderr, "[nemochonk] snapshot restore rejected: %s\n",
                         why ? why : "kv mismatch");
            return false;
        }
    }

    const bool cache_has_mtp = cache.mtp_k != nullptr;
    bool restore_mtp = false;
    const NemochonkSnapshot * mtp_src = nullptr;
    if (cache_has_mtp && cache.mtp_v && cache.mtp_indexer_k &&
        snap.has_mtp && snap.mtp_tokens == rows && rows > 0 &&
        snap.mtp_tokens <= cache.mtp_max_ctx &&
        (!snap.state_only || skip_mtp_kv ||
         (kv_source && kv_source != &snap && !kv_source->state_only &&
          kv_source->ctx && kv_source->buf &&
          kv_source->has_mtp && kv_source->mtp_tokens >= rows))) {
        if (skip_mtp_kv) {
            restore_mtp = true;
        } else {
            const NemochonkSnapshot * cand =
                (kv_source && kv_source->has_mtp && kv_source->mtp_tokens >= rows)
                    ? kv_source
                    : (!snap.state_only ? &snap : nullptr);
            if (cand && cand->mtp_k_snap && cand->mtp_v_snap && cand->mtp_idx_snap &&
                same_row_layout(cand->mtp_k_snap, cache.mtp_k) &&
                same_row_layout(cand->mtp_v_snap, cache.mtp_v) &&
                same_row_layout(cand->mtp_idx_snap, cache.mtp_indexer_k) &&
                cand->mtp_k_snap->ne[1] >= rows &&
                cand->mtp_v_snap->ne[1] >= rows &&
                cand->mtp_idx_snap->ne[1] >= rows &&
                cache.mtp_k->ne[1] >= rows &&
                cache.mtp_v->ne[1] >= rows &&
                cache.mtp_indexer_k->ne[1] >= rows) {
                mtp_src = cand;
                restore_mtp = true;
            }
        }
    }

    const bool snap_is_host = ggml_backend_buffer_is_host(snap.buf);
    const bool kv_is_host = kv_src ? ggml_backend_buffer_is_host(kv_src->buf) : false;
    const bool mtp_is_host = mtp_src ? ggml_backend_buffer_is_host(mtp_src->buf) : false;
    bool used_xfer = false;

    if (cache.backend) ggml_backend_synchronize(cache.backend);
    {
        std::vector<uint8_t> scratch;
        std::optional<PinnedTransfer::Scope> xfer_opt;
        PinnedTransfer::Scope * xfer = nullptr;
        if (transfer && (snap_is_host || kv_is_host || mtp_is_host)) {
            xfer_opt.emplace(*transfer, cache.backend);
            xfer = &(*xfer_opt);
            used_xfer = true;
        }

        const int n_layer = cache.n_layer;
        for (int il = 0; il < n_layer; ++il) {
            if (cache.k[il]) {
                if (!skip_kv && rows > 0) {
                    if (!cache.kvflash) {
                        copy_rows_h2d(kv_src->k[il], cache.k[il], rows, kv_is_host,
                                      kv_is_host ? xfer : nullptr, scratch);
                        copy_rows_h2d(kv_src->v[il], cache.v[il], rows, kv_is_host,
                                      kv_is_host ? xfer : nullptr, scratch);
                    }
                    copy_rows_h2d(kv_src->indexer_k[il], cache.indexer_k[il], rows, kv_is_host,
                                  kv_is_host ? xfer : nullptr, scratch);
                }
            }
            if (cache.state[il]) {
                copy_full_h2d(snap.state[il], cache.state[il], snap_is_host,
                              snap_is_host ? xfer : nullptr);
                copy_full_h2d(snap.conv[il], cache.conv[il], snap_is_host,
                              snap_is_host ? xfer : nullptr);
            }
        }

        if (restore_mtp && !skip_mtp_kv && mtp_src) {
            copy_rows_h2d(mtp_src->mtp_k_snap, cache.mtp_k, rows, mtp_is_host,
                          mtp_is_host ? xfer : nullptr, scratch);
            copy_rows_h2d(mtp_src->mtp_v_snap, cache.mtp_v, rows, mtp_is_host,
                          mtp_is_host ? xfer : nullptr, scratch);
            copy_rows_h2d(mtp_src->mtp_idx_snap, cache.mtp_indexer_k, rows, mtp_is_host,
                          mtp_is_host ? xfer : nullptr, scratch);
        }
    }
    if (cache.backend && !used_xfer) ggml_backend_synchronize(cache.backend);

    if (cache.kvflash) {
        if (rows == 0) {
            cache.recall_live_scores.clear();
            cache.recall_prompt_chunks = 0;
            cache.decode_recall_accum = 0;
            cache.kvflash->reset();
        } else {
            const int nc = (rows + cache.kvflash->chunk_tokens() - 1) / cache.kvflash->chunk_tokens();
            if (!cache.kvflash->import_cow_snapshot(snap.kvflash_snap)) {
                return false;
            }
            nemochonk_restore_kvflash_scores(cache, nc);
        }
    }

    if (cache_has_mtp) {
        if (restore_mtp) {
            cache.mtp_cur_pos = rows;
            if (out_pending_h) *out_pending_h = snap.pending_h;
            if (out_has_mtp) *out_has_mtp = true;
        } else {
            cache.mtp_cur_pos = 0;
            if (out_pending_h) out_pending_h->clear();
            if (out_has_mtp) *out_has_mtp = false;
        }
    } else {
        cache.mtp_cur_pos = 0;
        if (out_pending_h) out_pending_h->clear();
        if (out_has_mtp) *out_has_mtp = false;
    }

    cache.cur_pos = snap.cur_pos;
    cache.last_tok = snap.last_tok;
    return true;
}

bool drop_nemochonk_snapshot_rows(NemochonkSnapshot & snap) {
    if (!snap.ctx || !snap.buf || snap.state_only || snap.kvflash_snap.valid() ||
        !snap.meta_snap || !snap.logits_snap) {
        return false;
    }
    const size_t n_layer = snap.k.size();
    if (snap.v.size() != n_layer || snap.indexer_k.size() != n_layer ||
        snap.state.size() != n_layer || snap.conv.size() != n_layer) {
        return false;
    }
    const bool has_mtp_tensors = snap.mtp_k_snap != nullptr;
    if (has_mtp_tensors &&
        (!snap.mtp_v_snap || !snap.mtp_idx_snap || !snap.pending_h_snap)) {
        return false;
    }

    size_t n_tensors = 2;
    for (size_t il = 0; il < n_layer; ++il) {
        if (snap.k[il]) n_tensors += 3;
        else if (snap.state[il]) n_tensors += 2;
    }
    if (has_mtp_tensors) n_tensors += 4;

    NemochonkSnapshot kept;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (n_tensors + 8) + 4096;
    ip.no_alloc = true;
    kept.ctx = ggml_init(ip);
    if (!kept.ctx) return false;

    std::vector<std::pair<const ggml_tensor *, ggml_tensor *>> copies;
    copies.reserve(n_tensors);
    const auto like = [&](const ggml_tensor * t) -> ggml_tensor * {
        if (!t) return nullptr;
        ggml_tensor * dst = ggml_dup_tensor(kept.ctx, t);
        if (!dst) return nullptr;
        ggml_set_name(dst, t->name);
        copies.emplace_back(t, dst);
        return dst;
    };
    const auto shrink_row = [&](const ggml_tensor * t) -> ggml_tensor * {
        if (!t) return nullptr;
        ggml_tensor * dst = ggml_new_tensor_3d(kept.ctx, t->type, t->ne[0], 1, t->ne[2]);
        if (!dst) return nullptr;
        ggml_set_name(dst, t->name);
        return dst;
    };
    const auto shrink_row_2d = [&](const ggml_tensor * t) -> ggml_tensor * {
        if (!t) return nullptr;
        ggml_tensor * dst = ggml_new_tensor_2d(kept.ctx, t->type, t->ne[0], 1);
        if (!dst) return nullptr;
        ggml_set_name(dst, t->name);
        return dst;
    };

    kept.k.assign(n_layer, nullptr);
    kept.v.assign(n_layer, nullptr);
    kept.indexer_k.assign(n_layer, nullptr);
    kept.state.assign(n_layer, nullptr);
    kept.conv.assign(n_layer, nullptr);

    for (size_t il = 0; il < n_layer; ++il) {
        if (snap.k[il]) {
            kept.k[il] = shrink_row(snap.k[il]);
            kept.v[il] = shrink_row(snap.v[il]);
            kept.indexer_k[il] = shrink_row_2d(snap.indexer_k[il]);
            if (!kept.k[il] || !kept.v[il] || !kept.indexer_k[il]) {
                free_nemochonk_snapshot(kept);
                return false;
            }
        } else if (snap.state[il]) {
            kept.state[il] = like(snap.state[il]);
            kept.conv[il] = like(snap.conv[il]);
            if (!kept.state[il] || !kept.conv[il]) {
                free_nemochonk_snapshot(kept);
                return false;
            }
        } else {
            free_nemochonk_snapshot(kept);
            return false;
        }
    }

    if (has_mtp_tensors) {
        kept.mtp_k_snap = shrink_row(snap.mtp_k_snap);
        kept.mtp_v_snap = shrink_row(snap.mtp_v_snap);
        kept.mtp_idx_snap = shrink_row_2d(snap.mtp_idx_snap);
        kept.pending_h_snap = like(snap.pending_h_snap);
        if (!kept.mtp_k_snap || !kept.mtp_v_snap || !kept.mtp_idx_snap || !kept.pending_h_snap) {
            free_nemochonk_snapshot(kept);
            return false;
        }
    }

    kept.logits_snap = ggml_new_tensor_2d(kept.ctx, GGML_TYPE_F32, 1, 1);
    if (kept.logits_snap) ggml_set_name(kept.logits_snap, snap.logits_snap->name);
    kept.meta_snap = ggml_dup_tensor(kept.ctx, snap.meta_snap);
    if (kept.meta_snap) ggml_set_name(kept.meta_snap, snap.meta_snap->name);
    if (!kept.logits_snap || !kept.meta_snap) {
        free_nemochonk_snapshot(kept);
        return false;
    }

    kept.buf = ggml_backend_alloc_ctx_tensors_from_buft(
        kept.ctx, ggml_backend_buffer_get_type(snap.buf));
    if (!kept.buf) {
        free_nemochonk_snapshot(kept);
        return false;
    }
    ggml_backend_buffer_clear(kept.buf, 0);

    for (const auto & copy : copies) {
        ggml_backend_tensor_copy(const_cast<ggml_tensor *>(copy.first), copy.second);
    }

    int32_t meta[kSnapMetaElems] = {};
    ggml_backend_tensor_get(snap.meta_snap, meta, 0, sizeof(meta));
    meta[2] = 0;  // has_logits
    meta[5] = 0;  // n_vocab
    ggml_backend_tensor_set(kept.meta_snap, meta, 0, sizeof(meta));

    kept.cur_pos = snap.cur_pos;
    kept.last_tok = snap.last_tok;
    kept.mtp_tokens = snap.mtp_tokens;
    kept.has_mtp = snap.has_mtp;
    std::vector<float>().swap(kept.logits);
    kept.pending_h = snap.pending_h;
    kept.tokens = snap.tokens;
    kept.has_tokens = snap.has_tokens;
    kept.state_only = true;
    kept.deferred = false;
    kept.live_slot = -1;
    kept.stored_bytes = nemochonk_snapshot_actual_bytes(kept);

    free_nemochonk_snapshot(snap);
    std::swap(snap, kept);
    return true;
}

void free_nemochonk_snapshot(NemochonkSnapshot & s) {
    if (s.buf) { ggml_backend_buffer_free(s.buf); s.buf = nullptr; }
    if (s.ctx) { ggml_free(s.ctx); s.ctx = nullptr; }
    s.k.clear(); s.v.clear(); s.indexer_k.clear();
    s.kvflash_snap = KvFlashCowSnapshot{};
    s.state.clear(); s.conv.clear();
    s.mtp_k_snap = nullptr;
    s.mtp_v_snap = nullptr;
    s.mtp_idx_snap = nullptr;
    s.pending_h_snap = nullptr;
    s.logits_snap = nullptr;
    s.meta_snap = nullptr;
    s.mtp_tokens = 0;
    s.has_mtp = false;
    std::vector<float>().swap(s.logits);
    std::vector<float>().swap(s.pending_h);
    std::vector<int32_t>().swap(s.tokens);
    s.has_tokens = false;
    s.state_only = false;
    s.deferred = false;
    s.live_slot = -1;
    s.stored_bytes = 0;
    s.cur_pos = 0;
    s.last_tok = -1;
}

bool adopt_nemochonk_snapshot(const NemochonkCache & ref_cache,
                              ggml_context * ctx,
                              ggml_backend_buffer_t buf,
                              int cur_pos,
                              int last_tok,
                              NemochonkSnapshot & out) {
    if (!ctx || !buf) return false;
    if (!ref_cache.ctx || !ref_cache.buf || ref_cache.n_layer <= 0 ||
        ref_cache.k.size() != (size_t) ref_cache.n_layer) {
        std::fprintf(stderr, "[nemochonk] snapshot adopt rejected: cache not allocated\n");
        return false;
    }
    if (cur_pos < 0 || cur_pos > ref_cache.max_ctx) {
        std::fprintf(stderr,
                     "[nemochonk] snapshot adopt rejected: position %d out of range (max_ctx=%d)\n",
                     cur_pos, ref_cache.max_ctx);
        return false;
    }
    if (ref_cache.kvflash != nullptr) {
        std::fprintf(stderr,
                     "[nemochonk] snapshot adopt rejected: on-disk snapshot adopt unsupported with KVFlash paging\n");
        return false;
    }
    const int n_layer = ref_cache.n_layer;

    NemochonkSnapshot tmp;
    tmp.k.assign(n_layer, nullptr);
    tmp.v.assign(n_layer, nullptr);
    tmp.indexer_k.assign(n_layer, nullptr);
    tmp.state.assign(n_layer, nullptr);
    tmp.conv.assign(n_layer, nullptr);

    bool ok = true;
    const char * why = nullptr;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t && ok; t = ggml_get_next_tensor(ctx, t)) {
        if (!t->name[0] || !t->buffer || !t->data) { ok = false; why = "invalid tensor"; break; }
        int il = -1;
        if (parse_layer_name(t->name, "snap_k_", il)) {
            if (il >= n_layer || tmp.k[il]) { ok = false; why = "attention K layer/duplicate"; break; }
            tmp.k[il] = t;
        } else if (parse_layer_name(t->name, "snap_v_", il)) {
            if (il >= n_layer || tmp.v[il]) { ok = false; why = "attention V layer/duplicate"; break; }
            tmp.v[il] = t;
        } else if (parse_layer_name(t->name, "snap_idx_", il)) {
            if (il >= n_layer || tmp.indexer_k[il]) { ok = false; why = "indexer layer/duplicate"; break; }
            tmp.indexer_k[il] = t;
        } else if (parse_layer_name(t->name, "snap_state_", il)) {
            if (il >= n_layer || tmp.state[il]) { ok = false; why = "recurrent state layer/duplicate"; break; }
            tmp.state[il] = t;
        } else if (parse_layer_name(t->name, "snap_conv_", il)) {
            if (il >= n_layer || tmp.conv[il]) { ok = false; why = "conv state layer/duplicate"; break; }
            tmp.conv[il] = t;
        } else if (std::strcmp(t->name, "snap_mtp_k") == 0) {
            if (tmp.mtp_k_snap) { ok = false; why = "duplicate mtp_k tensor"; break; }
            tmp.mtp_k_snap = t;
        } else if (std::strcmp(t->name, "snap_mtp_v") == 0) {
            if (tmp.mtp_v_snap) { ok = false; why = "duplicate mtp_v tensor"; break; }
            tmp.mtp_v_snap = t;
        } else if (std::strcmp(t->name, "snap_mtp_idx") == 0) {
            if (tmp.mtp_idx_snap) { ok = false; why = "duplicate mtp_idx tensor"; break; }
            tmp.mtp_idx_snap = t;
        } else if (std::strcmp(t->name, "snap_pending_h") == 0) {
            if (tmp.pending_h_snap) { ok = false; why = "duplicate pending_h tensor"; break; }
            tmp.pending_h_snap = t;
        } else if (std::strcmp(t->name, "snap_logits") == 0) {
            if (tmp.logits_snap) { ok = false; why = "duplicate logits tensor"; break; }
            tmp.logits_snap = t;
        } else if (std::strcmp(t->name, "snap_meta") == 0) {
            if (tmp.meta_snap) { ok = false; why = "duplicate meta tensor"; break; }
            tmp.meta_snap = t;
        } else {
            ok = false;
            why = "unexpected tensor";
            break;
        }
    }

    int32_t meta[kSnapMetaElems] = {};
    int mtp_tokens = 0;
    bool has_logits = false;
    bool has_pending_h = false;
    int32_t meta_n_vocab = 0;
    int32_t meta_n_embd = 0;

    if (ok) {
        if (!tmp.meta_snap || tmp.meta_snap->type != GGML_TYPE_I32 ||
            tmp.meta_snap->ne[0] != kSnapMetaElems || tmp.meta_snap->ne[1] != 1 ||
            tmp.meta_snap->ne[2] != 1 || tmp.meta_snap->ne[3] != 1) {
            ok = false;
            why = "missing or invalid snap_meta";
        } else {
            ggml_backend_tensor_get(tmp.meta_snap, meta, 0, sizeof(meta));
            if (meta[0] != kSnapMetaVersion) { ok = false; why = "unsupported snap_meta version"; }
            else if (meta[1] != cur_pos) { ok = false; why = "snap_meta cur_pos mismatch"; }
            else if (meta[2] != 0 && meta[2] != 1) { ok = false; why = "invalid has_logits flag"; }
            else if (meta[3] < 0 || meta[3] > cur_pos) { ok = false; why = "invalid mtp_tokens"; }
            else if (meta[4] != 0 && meta[4] != 1) { ok = false; why = "invalid has_pending_h flag"; }
            else {
                has_logits = (meta[2] == 1);
                mtp_tokens = meta[3];
                has_pending_h = (meta[4] == 1);
                meta_n_vocab = meta[5];
                meta_n_embd = meta[6];
                if (has_logits) {
                    if (meta_n_vocab <= 0 ||
                        (ref_cache.n_vocab > 0 && meta_n_vocab != ref_cache.n_vocab)) {
                        ok = false;
                        why = "invalid snap_meta n_vocab";
                    }
                } else if (meta_n_vocab != 0) {
                    ok = false;
                    why = "unexpected snap_meta n_vocab";
                }
                if (ok) {
                    if (has_pending_h) {
                        if (meta_n_embd <= 0 ||
                            (ref_cache.n_embd > 0 && meta_n_embd != ref_cache.n_embd)) {
                            ok = false;
                            why = "invalid snap_meta n_embd";
                        }
                    } else if (meta_n_embd != 0) {
                        ok = false;
                        why = "unexpected snap_meta n_embd";
                    }
                }
            }
        }
    }

    if (ok) {
        const int64_t expected_kv_rows = std::max<int64_t>(1, cur_pos);
        for (int il = 0; il < n_layer && ok; ++il) {
            const bool live_attn = ref_cache.k[il] != nullptr;
            const bool live_recr = ref_cache.state[il] != nullptr;
            if (live_attn == live_recr) { ok = false; why = "live cache layer kind"; break; }
            if (live_attn) {
                if (!tmp.k[il] || !tmp.v[il] || !tmp.indexer_k[il]) {
                    ok = false; why = "missing attention tensors"; break;
                }
                if (tmp.state[il] || tmp.conv[il]) {
                    ok = false; why = "recurrent tensors on attention layer"; break;
                }
                if (!same_row_layout(tmp.k[il], ref_cache.k[il]) ||
                    !same_row_layout(tmp.v[il], ref_cache.v[il]) ||
                    !same_row_layout(tmp.indexer_k[il], ref_cache.indexer_k[il]) ||
                    tmp.k[il]->ne[1] != expected_kv_rows ||
                    tmp.v[il]->ne[1] != expected_kv_rows ||
                    tmp.indexer_k[il]->ne[1] != expected_kv_rows) {
                    ok = false; why = "attention tensor type/shape"; break;
                }
            } else {
                if (!tmp.state[il] || !tmp.conv[il]) {
                    ok = false; why = "missing recurrent tensors"; break;
                }
                if (tmp.k[il] || tmp.v[il] || tmp.indexer_k[il]) {
                    ok = false; why = "attention tensors on recurrent layer"; break;
                }
                if (!same_tensor_layout(tmp.state[il], ref_cache.state[il]) ||
                    !same_tensor_layout(tmp.conv[il], ref_cache.conv[il])) {
                    ok = false; why = "recurrent tensor type/shape"; break;
                }
            }
        }
    }

    if (ok) {
        if (ref_cache.mtp_k != nullptr) {
            const int64_t expected_mtp_rows = std::max<int64_t>(1, mtp_tokens);
            const int64_t expected_embd_rows = std::max<int64_t>(1, meta_n_embd);
            if (!ref_cache.mtp_v || !ref_cache.mtp_indexer_k) {
                ok = false; why = "incomplete live cache MTP tensors";
            } else if (mtp_tokens > ref_cache.mtp_max_ctx) {
                ok = false; why = "mtp_tokens exceeds cache mtp_max_ctx";
            } else if (!tmp.mtp_k_snap || !tmp.mtp_v_snap || !tmp.mtp_idx_snap ||
                       !tmp.pending_h_snap) {
                ok = false; why = "missing MTP tensors";
            } else if (!same_row_layout(tmp.mtp_k_snap, ref_cache.mtp_k) ||
                       !same_row_layout(tmp.mtp_v_snap, ref_cache.mtp_v) ||
                       !same_row_layout(tmp.mtp_idx_snap, ref_cache.mtp_indexer_k) ||
                       tmp.mtp_k_snap->ne[1] != expected_mtp_rows ||
                       tmp.mtp_v_snap->ne[1] != expected_mtp_rows ||
                       tmp.mtp_idx_snap->ne[1] != expected_mtp_rows) {
                ok = false; why = "MTP tensor type/shape";
            } else if (!is_f32_col_vec(tmp.pending_h_snap, expected_embd_rows)) {
                ok = false; why = "pending_h tensor type/shape";
            }
        } else {
            if (tmp.mtp_k_snap || tmp.mtp_v_snap || tmp.mtp_idx_snap || tmp.pending_h_snap ||
                mtp_tokens != 0 || has_pending_h) {
                ok = false; why = "unexpected MTP tensors";
            }
        }
    }

    if (ok) {
        const int64_t expected_logits_rows = std::max<int64_t>(1, meta_n_vocab);
        if (!is_f32_col_vec(tmp.logits_snap, expected_logits_rows)) {
            ok = false; why = "logits tensor type/shape";
        }
    }

    if (!ok) {
        std::fprintf(stderr, "[nemochonk] snapshot adopt rejected: %s\n", why ? why : "mismatch");
        return false;
    }

    if (has_logits) {
        tmp.logits.resize((size_t) meta_n_vocab);
        ggml_backend_tensor_get(tmp.logits_snap, tmp.logits.data(), 0,
                                (size_t) meta_n_vocab * sizeof(float));
    }
    if (has_pending_h) {
        tmp.pending_h.resize((size_t) meta_n_embd);
        ggml_backend_tensor_get(tmp.pending_h_snap, tmp.pending_h.data(), 0,
                                (size_t) meta_n_embd * sizeof(float));
    }

    tmp.ctx = ctx;
    tmp.buf = buf;
    tmp.cur_pos = cur_pos;
    tmp.last_tok = last_tok;
    tmp.mtp_tokens = mtp_tokens;
    tmp.has_mtp = (mtp_tokens > 0);
    tmp.has_tokens = false;
    tmp.state_only = false;
    tmp.deferred = false;
    tmp.live_slot = -1;
    tmp.stored_bytes = nemochonk_snapshot_actual_bytes(tmp);

    free_nemochonk_snapshot(out);
    std::swap(out, tmp);
    return true;
}

}  // namespace luce::common
