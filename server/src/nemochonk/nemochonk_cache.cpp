// Hybrid cache + snapshots for NemoChonk.
#include "nemochonk_cache.h"

#include "common/parallel_upload.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-cuda-gdn-chain.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace luce::common {

namespace {

bool same_tensor_layout(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b) return false;
    if (a->type != b->type) return false;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (a->ne[d] != b->ne[d]) return false;
        if (a->nb[d] != b->nb[d]) return false;
    }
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

// Validate that a snapshot matches the live cache's per-layer kinds and exact
// tensor types/shapes/layouts.
bool snapshot_matches_cache(const NemochonkCache & cache,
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
    if ((int) snap.k.size() != n_layer || (int) snap.v.size() != n_layer ||
        (int) snap.indexer_k.size() != n_layer || (int) snap.state.size() != n_layer ||
        (int) snap.conv.size() != n_layer) {
        if (why) *why = "layer vector size";
        return false;
    }
    for (int il = 0; il < n_layer; ++il) {
        const bool live_attn = cache.k[il] != nullptr;
        const bool live_recr = cache.state[il] != nullptr;
        if (live_attn == live_recr) { if (why) *why = "live cache layer kind"; return false; }
        if (live_attn) {
            if (!snap.k[il] || !snap.v[il] || !snap.indexer_k[il]) {
                if (why) *why = "missing attention tensors";
                return false;
            }
            if (snap.state[il] || snap.conv[il]) {
                if (why) *why = "recurrent tensors on attention layer";
                return false;
            }
            if (!same_tensor_layout(snap.k[il], cache.k[il]) ||
                !same_tensor_layout(snap.v[il], cache.v[il]) ||
                !same_tensor_layout(snap.indexer_k[il], cache.indexer_k[il])) {
                if (why) *why = "attention tensor type/shape";
                return false;
            }
        } else {
            if (!snap.state[il] || !snap.conv[il]) {
                if (why) *why = "missing recurrent tensors";
                return false;
            }
            if (snap.k[il] || snap.v[il] || snap.indexer_k[il]) {
                if (why) *why = "attention tensors on recurrent layer";
                return false;
            }
            if (!same_tensor_layout(snap.state[il], cache.state[il]) ||
                !same_tensor_layout(snap.conv[il], cache.conv[il])) {
                if (why) *why = "recurrent tensor type/shape";
                return false;
            }
        }
    }
    if (snap.logits_tensor) {
        if (cache.n_vocab <= 0 || snap.logits_tensor->type != GGML_TYPE_F32 ||
            snap.logits_tensor->ne[0] != cache.n_vocab || snap.logits_tensor->ne[1] != 1 ||
            snap.logits_tensor->ne[2] != 1 || snap.logits_tensor->ne[3] != 1) {
            if (why) *why = "logits tensor type/shape";
            return false;
        }
    }
    if (!snap.logits.empty() && (int) snap.logits.size() != cache.n_vocab) {
        if (why) *why = "logits size";
        return false;
    }
    return true;
}

}  // namespace

bool create_nemochonk_cache(ggml_backend_t backend, const NemoChonkWeights & w,
                            int max_ctx, NemochonkCache & out) {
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
            out.k[il] = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F16, head_dim, pad, 1);
            out.v[il] = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F16, head_dim, pad, 1);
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
    out.cur_pos = 0;
    out.n_layer = n_layer;
    out.n_attn = count_attn;
    out.n_recr = count_recr;
    out.n_vocab = w.n_vocab;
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
    c.io_stage.release();
    c.io_stage_kv.release();
    c.io_stage_expert.release();
    if (c.split_cpu) { ggml_backend_free(c.split_cpu); c.split_cpu = nullptr; }
    if (c.buf) { ggml_backend_buffer_free(c.buf); c.buf = nullptr; }
    if (c.ctx) { ggml_free(c.ctx); c.ctx = nullptr; }
    c.k.clear(); c.v.clear(); c.indexer_k.clear();
    c.state.clear(); c.conv.clear();
    c.mtp_k = nullptr; c.mtp_v = nullptr; c.mtp_indexer_k = nullptr;
    c.mtp_max_ctx = 0; c.mtp_max_ctx_pad = 0;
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

size_t nemochonk_snapshot_bytes_estimate(const NemochonkCache & cache, int tokens) {
    if (tokens <= 0 || cache.max_ctx <= 0 || cache.n_layer <= 0 || !cache.ctx) return 0;
    // Snapshots keep the full padded cache tensors, so the cost is the same at
    // any positive position. Pad each tensor to a conservative alignment margin
    // to match the CPU buffer allocation closely enough for budget planning.
    const size_t align = 64;
    const auto padded = [align](size_t n) { return (n + align - 1) / align * align; };
    size_t bytes = 0;
    for (int il = 0; il < cache.n_layer; ++il) {
        if (cache.k[il]) {
            bytes += padded(ggml_nbytes(cache.k[il]));
            bytes += padded(ggml_nbytes(cache.v[il]));
            bytes += padded(ggml_nbytes(cache.indexer_k[il]));
        }
        if (cache.state[il]) {
            bytes += padded(ggml_nbytes(cache.state[il]));
            bytes += padded(ggml_nbytes(cache.conv[il]));
        }
    }
    if (cache.n_vocab > 0) {
        bytes += padded((size_t) cache.n_vocab * sizeof(float));
    }
    return bytes;
}

bool save_nemochonk_snapshot(ggml_backend_t snap_backend, const NemochonkCache & cache,
                             NemochonkSnapshot & snap, int cur_pos, int32_t last_tok,
                             const std::vector<float> & logits) {
    if (!snap_backend || !cache.ctx || !cache.buf || cache.n_layer <= 0) return false;
    if (cur_pos < 0 || cur_pos > cache.max_ctx) return false;

    // Allocate and fill a fresh snapshot before touching the destination slot:
    // a failure leaves the existing snapshot intact.
    const int n_layer = cache.n_layer;
    const bool with_logits = !logits.empty() && (int) logits.size() == cache.n_vocab;
    const size_t n_tensors = (size_t) cache.n_attn * 3 + (size_t) cache.n_recr * 2 +
                             (with_logits ? 1u : 0u);
    NemochonkSnapshot tmp;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (n_tensors + 8) + 4096;
    ip.no_alloc = true;
    tmp.ctx = ggml_init(ip);
    if (!tmp.ctx) return false;
    auto fail_ctx = [&]() {
        ggml_free(tmp.ctx);
        tmp.ctx = nullptr;
        return false;
    };

    tmp.k.assign(n_layer, nullptr);
    tmp.v.assign(n_layer, nullptr);
    tmp.indexer_k.assign(n_layer, nullptr);
    tmp.state.assign(n_layer, nullptr);
    tmp.conv.assign(n_layer, nullptr);

    for (int il = 0; il < n_layer; ++il) {
        char name[64];
        if (cache.k[il]) {
            tmp.k[il] = ggml_dup_tensor(tmp.ctx, cache.k[il]);
            tmp.v[il] = ggml_dup_tensor(tmp.ctx, cache.v[il]);
            tmp.indexer_k[il] = ggml_dup_tensor(tmp.ctx, cache.indexer_k[il]);
            if (!tmp.k[il] || !tmp.v[il] || !tmp.indexer_k[il]) return fail_ctx();
            std::snprintf(name, sizeof(name), "snap_k_%03d", il);
            ggml_set_name(tmp.k[il], name);
            std::snprintf(name, sizeof(name), "snap_v_%03d", il);
            ggml_set_name(tmp.v[il], name);
            std::snprintf(name, sizeof(name), "snap_idx_%03d", il);
            ggml_set_name(tmp.indexer_k[il], name);
        } else if (cache.state[il]) {
            tmp.state[il] = ggml_dup_tensor(tmp.ctx, cache.state[il]);
            tmp.conv[il] = ggml_dup_tensor(tmp.ctx, cache.conv[il]);
            if (!tmp.state[il] || !tmp.conv[il]) return fail_ctx();
            std::snprintf(name, sizeof(name), "snap_state_%03d", il);
            ggml_set_name(tmp.state[il], name);
            std::snprintf(name, sizeof(name), "snap_conv_%03d", il);
            ggml_set_name(tmp.conv[il], name);
        } else {
            return fail_ctx();
        }
    }
    if (with_logits) {
        tmp.logits_tensor = ggml_new_tensor_1d(tmp.ctx, GGML_TYPE_F32, cache.n_vocab);
        if (!tmp.logits_tensor) return fail_ctx();
        ggml_set_name(tmp.logits_tensor, "snap_logits");
    }

    tmp.buf = ggml_backend_alloc_ctx_tensors(tmp.ctx, snap_backend);
    if (!tmp.buf) return fail_ctx();

    if (cache.backend) ggml_backend_synchronize(cache.backend);
    for (int il = 0; il < n_layer; ++il) {
        if (tmp.k[il]) {
            ggml_backend_tensor_copy(cache.k[il], tmp.k[il]);
            ggml_backend_tensor_copy(cache.v[il], tmp.v[il]);
            ggml_backend_tensor_copy(cache.indexer_k[il], tmp.indexer_k[il]);
        }
        if (tmp.state[il]) {
            ggml_backend_tensor_copy(cache.state[il], tmp.state[il]);
            ggml_backend_tensor_copy(cache.conv[il], tmp.conv[il]);
        }
    }
    if (with_logits) {
        ggml_backend_tensor_set(tmp.logits_tensor, logits.data(), 0,
                                logits.size() * sizeof(float));
        tmp.logits = logits;
    }
    tmp.cur_pos = cur_pos;
    tmp.last_tok = last_tok;

    free_nemochonk_snapshot(snap);
    std::swap(snap, tmp);
    return true;
}

bool restore_nemochonk_snapshot(NemochonkCache & cache, const NemochonkSnapshot & snap) {
    const char * why = nullptr;
    if (snap.cur_pos < 0 || snap.cur_pos > cache.max_ctx) return false;
    if (!snapshot_matches_cache(cache, snap, &why)) {
        std::fprintf(stderr, "[nemochonk] snapshot restore rejected: %s\n", why ? why : "mismatch");
        return false;
    }
    const int n_layer = cache.n_layer;
    if (cache.backend) ggml_backend_synchronize(cache.backend);
    for (int il = 0; il < n_layer; ++il) {
        if (cache.k[il]) {
            ggml_backend_tensor_copy(snap.k[il], cache.k[il]);
            ggml_backend_tensor_copy(snap.v[il], cache.v[il]);
            ggml_backend_tensor_copy(snap.indexer_k[il], cache.indexer_k[il]);
        }
        if (cache.state[il]) {
            ggml_backend_tensor_copy(snap.state[il], cache.state[il]);
            ggml_backend_tensor_copy(snap.conv[il], cache.conv[il]);
        }
    }
    if (cache.backend) ggml_backend_synchronize(cache.backend);
    cache.cur_pos = snap.cur_pos;
    return true;
}

void free_nemochonk_snapshot(NemochonkSnapshot & s) {
    if (s.buf) { ggml_backend_buffer_free(s.buf); s.buf = nullptr; }
    if (s.ctx) { ggml_free(s.ctx); s.ctx = nullptr; }
    s.k.clear(); s.v.clear(); s.indexer_k.clear();
    s.state.clear(); s.conv.clear();
    s.logits_tensor = nullptr;
    s.logits.clear();
    s.cur_pos = 0;
    s.last_tok = -1;
}

bool adopt_nemochonk_snapshot(ggml_context * ctx, ggml_backend_buffer_t buf,
                              int cur_pos, int32_t last_tok,
                              const NemochonkCache & cache, NemochonkSnapshot & snap) {
    free_nemochonk_snapshot(snap);
    if (!ctx || !buf) return false;
    if (!cache.ctx || !cache.buf || cache.n_layer <= 0 ||
        cache.k.size() != (size_t) cache.n_layer) {
        std::fprintf(stderr, "[nemochonk] snapshot adopt rejected: cache not allocated\n");
        return false;
    }
    if (cur_pos < 0 || cur_pos > cache.max_ctx) {
        std::fprintf(stderr, "[nemochonk] snapshot adopt rejected: position %d out of range (max_ctx=%d)\n",
                     cur_pos, cache.max_ctx);
        return false;
    }
    const int n_layer = cache.n_layer;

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
        } else if (std::strcmp(t->name, "snap_logits") == 0) {
            if (tmp.logits_tensor) { ok = false; why = "duplicate logits tensor"; break; }
            tmp.logits_tensor = t;
        } else {
            ok = false;
            why = "unexpected tensor";
            break;
        }
    }
    if (ok) {
        tmp.ctx = ctx;
        tmp.buf = buf;
        ok = snapshot_matches_cache(cache, tmp, &why);
        tmp.ctx = nullptr;
        tmp.buf = nullptr;
    }
    if (ok && tmp.logits_tensor) {
        tmp.logits.resize((size_t) cache.n_vocab);
        ggml_backend_tensor_get(tmp.logits_tensor, tmp.logits.data(), 0,
                                (size_t) cache.n_vocab * sizeof(float));
    }
    if (!ok) {
        std::fprintf(stderr, "[nemochonk] snapshot adopt rejected: %s\n", why ? why : "mismatch");
        // Leave `snap` empty; no vectors point into the caller-owned ctx.
        tmp.k.clear(); tmp.v.clear(); tmp.indexer_k.clear();
        tmp.state.clear(); tmp.conv.clear();
        tmp.logits_tensor = nullptr;
        tmp.logits.clear();
        return false;
    }
    tmp.ctx = ctx;
    tmp.buf = buf;
    tmp.cur_pos = cur_pos;
    tmp.last_tok = last_tok;
    snap = std::move(tmp);
    return true;
}

}  // namespace luce::common
