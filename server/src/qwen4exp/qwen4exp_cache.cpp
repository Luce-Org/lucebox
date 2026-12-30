#include "qwen4exp_cache.h"
#include "common/layer_split_kvflash.h"
#include "common/parallel_upload.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-cuda-gdn-chain.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <string>

namespace luce::common {

namespace {

// The ring engages on the gfx1151 iGPU, which reads the pinned host buffer
// type in place (the device stays reported as a GPU for every other model).
bool qwen4exp_uma_ring_supported(ggml_backend_t backend) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) return false;
    if (!ggml_backend_cuda_qwen4exp_supported(backend)) return false;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    return dev != nullptr && ggml_backend_dev_host_buffer_type(dev) != nullptr;
}

}  // namespace

bool create_qwen4exp_slot_states(ggml_backend_t backend, const Qwen4ExpWeights & w,
                                 int n_slots, Qwen4ExpSlotStates & out) {
    int n_linear = 0;
    for (int il = 0; il < w.n_layer; ++il) n_linear += !w.layers[il].is_full_attention;
    if (n_slots < 1 || n_linear == 0) return false;
    const int64_t conv_channels = 2 * static_cast<int64_t>(w.ssm_n_group) * w.ssm_d_state + w.ssm_d_inner;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (2 * (size_t) n_linear + 4);
    ip.no_alloc = true;
    out.ctx = ggml_init(ip);
    if (!out.ctx) return false;
    for (int i = 0; i < n_linear; ++i) {
        out.ssm.push_back(ggml_new_tensor_4d(out.ctx, GGML_TYPE_F32, w.ssm_d_state, w.ssm_d_state,
                                             w.linear_value_heads, n_slots));
        out.conv.push_back(ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, w.ssm_d_conv - 1, conv_channels, n_slots));
    }
    out.buf = ggml_backend_alloc_ctx_tensors(out.ctx, backend);
    if (!out.buf || !clear_backend_buffer_async(backend, out.buf)) { free_qwen4exp_slot_states(out); return false; }
    out.n_slots = n_slots;
    return true;
}

void free_qwen4exp_slot_states(Qwen4ExpSlotStates & s) {
    if (s.buf) ggml_backend_buffer_free(s.buf);
    if (s.ctx) ggml_free(s.ctx);
    s = {};
}

bool create_qwen4exp_cache(ggml_backend_t backend, const Qwen4ExpWeights & w,
                           int max_ctx, Qwen4ExpCache & out, bool mtp, int mtp_draft,
                           const Qwen4ExpSlotStates * slot_states, int state_slot, int remote_layers,
                           int kvflash_pool, ggml_backend_buffer_t reuse_remote_buf, int recall_queries,
                           ggml_type kv_type, Qwen4ExpMtpSkip skip) {
    const Qwen4ExpCudaScope profile(w.graph_fusions());
    // The QSA cell-id kernel is exact for positions below 2^24.
    if (max_ctx <= 0 || max_ctx >= (1 << 24)) {
        std::fprintf(stderr, "[qwen4exp] cache: context %d out of range (1..%d)\n",
                     max_ctx, (1 << 24) - 1);
        return false;
    }
    if (mtp_draft < 1 || mtp_draft > QWEN4EXP_MTP_MAX_DRAFT ||
        skip.limit < 0 || skip.limit > std::min(mtp_draft, QWEN4EXP_MTP_MAX_DRAFT - mtp_draft)) return false;
    if (slot_states && (state_slot < 0 || state_slot >= slot_states->n_slots)) return false;
    // The pager pages one device's rows: a pooled cache keeps every full-attention layer's on the target.
    if (kvflash_pool < 0 || (kvflash_pool > 0 && (kvflash_pool >= max_ctx || remote_layers > 0))) {
        std::fprintf(stderr, "[qwen4exp] cache: KVFlash pool %d needs a context above it (%d) and no remote layers (%d)\n",
                     kvflash_pool, max_ctx, remote_layers);
        return false;
    }
    if (kv_type != GGML_TYPE_F16 && kv_type != GGML_TYPE_Q8_0) {
        std::fprintf(stderr, "[qwen4exp] cache: unsupported kv_type '%s' (supported: f16, q8_0)\n",
                     ggml_type_name(kv_type));
        return false;
    }

    out.full_layer_ids.clear();
    out.linear_layer_ids.clear();
    for (int il = 0; il < w.n_layer; ++il) {
        if (w.layers[il].is_full_attention) out.full_layer_ids.push_back(il);
        else                                 out.linear_layer_ids.push_back(il);
    }
    const size_t n_full   = out.full_layer_ids.size();
    const size_t n_linear = out.linear_layer_ids.size();
    if (n_full + n_linear != static_cast<size_t>(w.n_layer)) return false;

    // conv_channels = 2 * n_group * d_state + d_inner, the width of the fused
    // q|k|v projection the depthwise conv runs over.
    const int64_t conv_channels =
        2 * static_cast<int64_t>(w.ssm_n_group) * w.ssm_d_state + w.ssm_d_inner;
    const int64_t S_v = w.ssm_d_state;
    const int64_t H_v = w.linear_value_heads;
    const int64_t kernel = w.ssm_d_conv;

    if (w.n_embd_head_k != 256 || w.n_head_kv != 2 || S_v != 128 ||
        kernel < 2 || conv_channels <= 0) {
        std::fprintf(stderr,
            "[qwen4exp] cache: unsupported state shape (head=%d kv=%d d_state=%lld conv=%lld)\n",
            w.n_embd_head_k, w.n_head_kv, static_cast<long long>(S_v),
            static_cast<long long>(conv_channels));
        return false;
    }

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (static_cast<size_t>(w.n_layer) * (8 + 3 * QWEN4EXP_MTP_MAX_VERIFY) + 16) + 4096;
    ip.no_alloc = true;
    out.ctx = ggml_init(ip);
    if (!out.ctx) return false;

    out.attn_k.assign(n_full, nullptr);
    out.attn_v.assign(n_full, nullptr);
    out.indexer_k.assign(n_full, nullptr);
    out.indexer_raw.assign(n_full, nullptr);
    out.ssm_state.assign(n_linear, nullptr);
    out.conv_state.assign(n_linear, nullptr);

    // PLE conv history (only PLE layers carry one).
    const int64_t hc_dim  = static_cast<int64_t>(w.n_embd) * w.n_hc;
    const int64_t ple_hist = static_cast<int64_t>(w.ple_conv_kernel - 1) * w.ple_ngram_size;
    out.ple_layer_ids.clear();
    if (ple_hist > 0) {
        for (int il = 0; il < w.n_layer; ++il) {
            if (w.layers[il].is_ple) out.ple_layer_ids.push_back(il);
        }
    }
    out.ple_conv_state.assign(out.ple_layer_ids.size(), nullptr);
    for (size_t i = 0; i < out.ple_layer_ids.size(); ++i) {
        out.ple_conv_state[i] = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, ple_hist, hc_dim);
    }

    if (remote_layers < 0 || remote_layers > (int) n_full || (remote_layers > 0 && !w.expert_backend)) return false;
    out.remote_layers = remote_layers;
    out.remote_backend = remote_layers > 0 ? w.expert_backend : nullptr;
    if (remote_layers > 0) {
        out.remote_ctx = ggml_init({4 * (size_t) remote_layers * ggml_tensor_overhead(), nullptr, true});
        if (!out.remote_ctx) return false;
    }

    // Packed attention reads groups of four keys even for an unaligned
    // logical context limit. Padding is masked by the causal cell IDs.
    const int64_t align = w.qsa ? 4 : 1;
    const int64_t kv_capacity = (static_cast<int64_t>(max_ctx) + align - 1) / align * align;
    const int64_t attn_rows = kvflash_pool > 0 ? kvflash_pool : kv_capacity;
    for (size_t i = 0; i < n_full; ++i) {
        ggml_context * rows = out.remote((int) i) ? out.remote_ctx : out.ctx;
        out.attn_k[i] = ggml_new_tensor_3d(rows, kv_type,
            w.n_embd_head_k, attn_rows, w.n_head_kv);
        out.attn_v[i] = ggml_new_tensor_3d(rows, kv_type,
            w.n_embd_head_v, attn_rows, w.n_head_kv);
        const int il = out.full_layer_ids[i];
        const int ratio = il < (int) w.compress_ratios.size() ? w.compress_ratios[il] : 0;
        // QSA selects blocks of positions laid out in order, which pool slots are not: a pooled cache attends densely
        // unless pool_qsa is active. Pooled KVFlash recall stores indexer_raw in F16 (~max_ctx * 256 B per full-attn
        // layer) to cut VRAM across concurrent slots; unpooled full-context QSA keeps F32 (~max_ctx * 512 B).
        if (w.indexer_head_size > 0 && ratio > 0 && (kvflash_pool == 0 || recall_queries > 0)) {
            const int64_t max_blocks = (static_cast<int64_t>(max_ctx) + ratio - 1) / ratio;
            out.indexer_k[i] = ggml_new_tensor_2d(rows, GGML_TYPE_F32,
                w.indexer_head_size, max_blocks + 1);
            out.indexer_raw[i] = ggml_new_tensor_2d(rows, kvflash_pool > 0 ? GGML_TYPE_F16 : GGML_TYPE_F32,
                w.indexer_head_size, max_ctx);
        }
    }
    out.recall_q.assign(n_full, nullptr);
    out.recall_queries = 0;
    if (recall_queries > 0) {
        size_t bytes = 0;
        for (size_t i = 0; i < n_full; ++i) {
            if (!out.indexer_raw[i] || out.remote((int) i)) continue;   // ponytail: remote layers are refused
            out.recall_q[i] = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, w.indexer_head_size, w.indexer_n_head, recall_queries);
            bytes += ggml_nbytes(out.indexer_raw[i]) + ggml_nbytes(out.indexer_k[i]) + ggml_nbytes(out.recall_q[i]);
        }
        out.recall_queries = recall_queries;
        std::fprintf(stderr, "[qwen4exp] indexer recall: %zu bytes of indexer_raw/indexer_k/query tensors (%d queries)\n",
                     bytes, recall_queries);
    }
    if (slot_states && slot_states->ssm.size() != n_linear) return false;
    for (size_t i = 0; i < n_linear; ++i) {
        // Recurrent state is independent of context length.
        if (slot_states) {
            ggml_tensor * ssm = slot_states->ssm[i];
            ggml_tensor * conv = slot_states->conv[i];
            out.ssm_state[i] = ggml_view_3d(out.ctx, ssm, S_v, S_v, H_v, ssm->nb[1], ssm->nb[2],
                                            (size_t) state_slot * ssm->nb[3]);
            out.conv_state[i] = ggml_view_2d(out.ctx, conv, kernel - 1, conv_channels, conv->nb[1],
                                             (size_t) state_slot * conv->nb[2]);
            continue;
        }
        out.ssm_state[i] = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, S_v, S_v, H_v);
        out.conv_state[i] = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, kernel - 1, conv_channels);
    }
    out.slot_states = slot_states;
    out.state_slot = slot_states ? state_slot : -1;
    out.spec_conv.clear(); out.spec_conv_rows.clear();
    out.spec_slot0 = nullptr; out.spec_log.clear();
    out.spec_ple_rows = {};
    out.mtp_skip = skip;
    out.mtp_draft = mtp_draft + skip.limit;
    out.spec_ple = nullptr;
    if (mtp && w.mtp_eh_proj) {   // the MTP draft layer's own K/V (dense attention, no indexer) and the verify rollback
        out.mtp_k = ggml_new_tensor_3d(out.ctx, kv_type, w.n_embd_head_k, kv_capacity, w.n_head_kv);
        out.mtp_v = ggml_new_tensor_3d(out.ctx, kv_type, w.n_embd_head_v, kv_capacity, w.n_head_kv);
        out.mtp_prev_hidden = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, hc_dim, 1);
        out.mtp_chain_hidden = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, hc_dim, 1);
        out.mtp_chain_ids = ggml_new_tensor_1d(out.ctx, GGML_TYPE_I32, out.mtp_draft);
        if (skip.limit) out.mtp_confidence = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, skip.limit);
        const int count = out.mtp_draft + 1;
        // Rollback replays the verify's log with the grouped-cols GDN kernel's update; on a device whose verify takes
        // another kernel the replay would not be bitwise, so the cache does not verify (qwen4exp_verify_supported).
        if (ggml_backend_is_cuda(backend) &&
            ggml_backend_cuda_gdn_chain_uses_grouped_cols(ggml_backend_cuda_get_device_id(backend), S_v)) {
            out.spec_slot0 = ggml_new_tensor_1d(out.ctx, GGML_TYPE_I32, 1);
        }
        for (size_t i = 0; i < n_linear; ++i) {
            ggml_tensor * conv = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, kernel - 1, conv_channels, count);
            out.spec_conv.push_back(conv);
            Qwen4ExpCache::SpecRows cr{};
            for (int t = 0; t < count; ++t) {
                cr[t] = ggml_view_2d(out.ctx, conv, kernel - 1, conv_channels, conv->nb[1], t * conv->nb[2]);
            }
            out.spec_conv_rows.push_back(cr);
        }
        if (!out.ple_conv_state.empty()) {
            out.spec_ple = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, ple_hist, hc_dim, count);
            for (int t = 0; t < count; ++t) {
                out.spec_ple_rows[t] = ggml_view_2d(out.ctx, out.spec_ple, ple_hist, hc_dim,
                    out.spec_ple->nb[1], t * out.spec_ple->nb[2]);
            }
        }
        size_t rollback_bytes = out.spec_ple ? ggml_nbytes(out.spec_ple) : 0;
        for (auto * t : out.spec_conv) rollback_bytes += ggml_nbytes(t);
        std::fprintf(stderr, "[qwen4exp-mtp] k=%d rollback_bytes=%zu (%.3f MiB), draft_kv_bytes=%zu; allocated once\n",
            out.mtp_draft, rollback_bytes, rollback_bytes / (1024.0 * 1024.0),
            ggml_nbytes(out.mtp_k) + ggml_nbytes(out.mtp_v));
    }

    out.buf = ggml_backend_alloc_ctx_tensors(out.ctx, backend);
    if (out.remote_ctx && reuse_remote_buf) {
        // The same tensors in the same order take the same offsets in the kept buffer.
        out.remote_buf = reuse_remote_buf;
        ggml_tallocr talloc = ggml_tallocr_new(reuse_remote_buf);
        for (ggml_tensor * t = ggml_get_first_tensor(out.remote_ctx); t; t = ggml_get_next_tensor(out.remote_ctx, t)) {
            if (talloc.offset + ggml_backend_buffer_get_alloc_size(reuse_remote_buf, t) >
                    ggml_backend_buffer_get_size(reuse_remote_buf) ||
                ggml_tallocr_alloc(&talloc, t) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "[qwen4exp] cache: the kept expert-device buffer does not fit the rows\n");
                free_qwen4exp_cache(out);
                return false;
            }
        }
    } else if (reuse_remote_buf) {
        ggml_backend_buffer_free(reuse_remote_buf);   // nothing remote any more
    } else if (out.remote_ctx) {
        out.remote_buf = ggml_backend_alloc_ctx_tensors(out.remote_ctx, w.expert_backend);
    }
    if (!out.buf || (out.remote_ctx && !out.remote_buf)) {
        free_qwen4exp_cache(out);
        return false;
    }
    if (kvflash_pool > 0) {
        // Attached right after the target's allocation, so the pager's page stream is the target's. Slots read before
        // any write (masked) must hold zeros: a masked NaN row would still poison its query.
        KvFlashConfig cfg;
        cfg.pool_tokens = kvflash_pool;
        out.kvflash = std::make_unique<KvFlashPager>();
        if (!out.kvflash->attach(cfg, out.attn_k, out.attn_v)) {
            free_qwen4exp_cache(out);
            return false;
        }
        ggml_backend_buffer_clear(out.buf, 0);
    } else {
        // Masked bucket suffixes (attn_k/attn_v/mtp_k/mtp_v/indexer_raw/indexer_k) are read by stable FlashAttention
        // and QSA scoring: a dirty NaN/Inf bit pattern in uninitialized VRAM poisons softmax/attention (0 * NaN = NaN).
        // Zero both local and remote cache buffers once via async memset (also clears small state tensors & spec_slot0).
        if (!clear_backend_buffer_async(backend, out.buf) ||
            (out.remote_buf && !clear_backend_buffer_async(out.remote_backend, out.remote_buf))) {
            free_qwen4exp_cache(out);
            return false;
        }
    }

    out.max_ctx = max_ctx;
    out.cur_pos = 0;
    out.indexer_blocks = 0;
    out.kv_dirty_rows = reuse_remote_buf ? static_cast<int>(attn_rows) : 0;
    out.indexer_dirty_blocks = reuse_remote_buf ? max_ctx : 0;
    out.input_ring.enabled = qwen4exp_uma_ring_supported(backend);
    if (out.input_ring.enabled) {
        std::fprintf(stderr,
            "[qwen4exp] cache: integrated GPU detected, graph inputs will be "
            "ring-buffered in pinned host memory\n");
    }

    // State tensors are already zeroed above; reset host metadata without redundant GPU zeroing.
    reset_qwen4exp_state(backend, out, /*skip_zero_state=*/true);

    const size_t kv_bytes_per_token =
        n_full * (static_cast<size_t>(w.n_embd_head_k) + w.n_embd_head_v) *
        w.n_head_kv * ggml_type_size(kv_type) / ggml_blck_size(kv_type);
    std::fprintf(stderr,
        "[qwen4exp] cache: %zu full + %zu linear layers, kv=%s %.2f MiB @ ctx=%d, "
        "ssm_state %.1f MiB, conv_state %.1f MiB\n",
        n_full, n_linear, ggml_type_name(kv_type),
        kv_bytes_per_token * static_cast<size_t>(attn_rows) / (1024.0 * 1024.0),
        max_ctx,
        n_linear * static_cast<double>(S_v * S_v * H_v * 4) / (1024.0 * 1024.0),
        n_linear * static_cast<double>((kernel - 1) * conv_channels * 4) / (1024.0 * 1024.0));
    if (out.kvflash) {
        std::fprintf(stderr, "[qwen4exp] cache: KVFlash pool of %d rows for a %d-token context, dense attention\n",
                     kvflash_pool, max_ctx);
    }
    return true;
}

void clear_qwen4exp_decode_workspace(Qwen4ExpDecodeWorkspace & workspace) {
    if (workspace.ctx && workspace.backend) {
        ggml_backend_cuda_graph_invalidate_range(workspace.backend,
            ggml_get_mem_buffer(workspace.ctx), ggml_get_mem_size(workspace.ctx));
    }
    if (workspace.sched) ggml_backend_sched_free(workspace.sched);
    if (workspace.alloc) ggml_gallocr_free(workspace.alloc);
    if (workspace.host_in || workspace.host_out) {
        if (workspace.backend) ggml_backend_synchronize(workspace.backend);   // its transfers may be in flight
        if (workspace.host_in) ggml_backend_buffer_free(workspace.host_in);
        if (workspace.host_out) ggml_backend_buffer_free(workspace.host_out);
    }
    if (workspace.ctx) ggml_free(workspace.ctx);
    workspace = {};
}

void clear_qwen4exp_batched_decode_workspace(Qwen4ExpBatchedDecodeWorkspace & workspace) {
    clear_qwen4exp_decode_workspace(workspace);
    workspace = {};
}

// A tensor of the expert GPU's layers, whose copies go through its own stream.
static bool on_remote_buf(const Qwen4ExpCache & c, const ggml_tensor * t) {
    const ggml_tensor * base = t && t->view_src ? t->view_src : t;
    return c.remote_backend && c.remote_buf && base && base->buffer == c.remote_buf;
}

// Every retained graph of the cache: the stable T=1 decode graph, the verify graph per width and the MTP graphs.
static void clear_retained_graphs(Qwen4ExpCache & c) {
    clear_qwen4exp_decode_workspace(c.decode_workspace);
    for (auto & ws : c.verify_workspace) clear_qwen4exp_decode_workspace(ws);
    clear_qwen4exp_decode_workspace(c.mtp_workspace);
    for (auto & ws : c.mtp_catchup_workspace) clear_qwen4exp_decode_workspace(ws);
    for (auto & ws : c.mtp_rank_workspace) clear_qwen4exp_decode_workspace(ws);
}

// A jump in the cache's position (reset, snapshot restore). The stable T=1 graph replays only from the position it
// stopped at and its captures hold the old sequence's recurrent and K/V state, so it goes. The verify and MTP graphs
// stay: they are keyed by their spans and upload every position-dependent input on each replay.
static void clear_position_bound_graphs(Qwen4ExpCache & c) {
    clear_qwen4exp_decode_workspace(c.decode_workspace);
}

void free_qwen4exp_cache(Qwen4ExpCache & c) {
    c.local_transfer.release();
    c.remote_transfer.release();
    clear_retained_graphs(c);
    c.kvflash.reset();   // waits for its page work on the rows freed below
    c.kvflash_slot_pos.clear();
    if (c.split_sched) { ggml_backend_sched_free(c.split_sched); c.split_sched = nullptr; }
    if (c.split_sched_short) { ggml_backend_sched_free(c.split_sched_short); c.split_sched_short = nullptr; }
    if (c.split_cpu) { ggml_backend_free(c.split_cpu); c.split_cpu = nullptr; }
    c.split_owner = nullptr;
    if (c.input_ring.buf) {
        ggml_backend_buffer_free(c.input_ring.buf);
        c.input_ring.buf = nullptr;
        c.input_ring.base = nullptr;
        c.input_ring.enabled = false;
    }
    if (c.buf) { ggml_backend_buffer_free(c.buf); c.buf = nullptr; }
    if (c.ctx) { ggml_free(c.ctx); c.ctx = nullptr; }
    if (c.remote_buf) { ggml_backend_buffer_free(c.remote_buf); c.remote_buf = nullptr; }
    if (c.remote_ctx) { ggml_free(c.remote_ctx); c.remote_ctx = nullptr; }
    c.remote_layers = 0;
    c.remote_backend = nullptr;
    c.slot_states = nullptr;
    c.state_slot = -1;
    c.attn_k.clear();
    c.attn_v.clear();
    c.mtp_k = c.mtp_v = nullptr;
    c.mtp_prev_hidden = nullptr;
    c.mtp_chain_hidden = c.mtp_chain_ids = nullptr;
    c.mtp_confidence = nullptr;
    c.mtp_skip = {};
    if (c.mtp_ids_host) { ggml_backend_buffer_free(c.mtp_ids_host); c.mtp_ids_host = nullptr; }
    if (c.mtp_draft_ev) { ggml_backend_event_free(c.mtp_draft_ev); c.mtp_draft_ev = nullptr; }
    c.mtp_prev_pos = -1;
    c.spec_slot0 = nullptr;
    c.spec_log.clear();
    c.spec_conv_rows.clear();
    c.spec_conv.clear();
    c.spec_ple = nullptr;
    c.spec_ple_rows = {};
    for (auto & tail : c.spec_ple_prev) tail.clear();
    c.indexer_k.clear();
    c.indexer_raw.clear();
    c.recall_q.clear();
    c.recall_queries = c.recall_q_n = c.recall_q_pos0 = c.decode_recall_n = c.decode_recall_pos0 = 0;
    c.recall_capture = false;
    c.ssm_state.clear();
    c.conv_state.clear();
    c.ple_conv_state.clear();
    c.ple_layer_ids.clear();
    c.full_layer_ids.clear();
    c.linear_layer_ids.clear();
    c.ple_prev.clear();
    c.rope.clear();
    c.cur_pos = 0;
    c.max_ctx = 0;
    c.kv_dirty_rows = std::numeric_limits<int>::max();
    c.indexer_dirty_blocks = std::numeric_limits<int>::max();
}

void reset_qwen4exp_state(ggml_backend_t backend, Qwen4ExpCache & c, bool skip_zero_state) {
    if (!skip_zero_state) {
        // A rejected final MTP verify leaves rollback copies queued on the backend
        // stream; the memsets below must not race them.
        ggml_backend_synchronize(backend);
    }
    clear_position_bound_graphs(c);
    if (c.kvflash) c.kvflash->reset();
    // Preserve high-water dirty row bounds across state resets (KV tensors are
    // intentionally left intact here so restore_qwen4exp_snapshot knows what
    // suffix may still hold non-zero rows).
    if (c.cur_pos > c.kv_dirty_rows) c.kv_dirty_rows = c.cur_pos;
    if (c.indexer_blocks > c.indexer_dirty_blocks) c.indexer_dirty_blocks = c.indexer_blocks;
    if (!skip_zero_state) {
        std::vector<ggml_tensor *> to_zero;
        to_zero.reserve(c.ssm_state.size() + c.conv_state.size() + c.ple_conv_state.size());
        for (ggml_tensor * t : c.ssm_state) {
            if (t) to_zero.push_back(t);
        }
        for (ggml_tensor * t : c.conv_state) {
            if (t) to_zero.push_back(t);
        }
        for (ggml_tensor * t : c.ple_conv_state) {
            if (t) to_zero.push_back(t);
        }
        (void) zero_backend_tensors_async(backend, to_zero);
    }
    c.cur_pos = 0;
    c.spec_pos = -1;
    c.mtp_prev_pos = -1;
    c.spec_tokens = 0;
    c.indexer_blocks = 0;
    c.recall_q_n = 0;
    c.decode_recall_n = 0;
    c.decode_recall_pos0 = 0;
    c.recall_capture = false;
    c.kv_bucket_base = 0;
    c.ple_prev.clear();
    c.rope.clear();
}

namespace {
// One contiguous strip per KV head; recurrent tensors are copied in full.
// The same enumeration sizes, saves and restores the snapshot. The MTP draft
// layer's strips come last (`mtp`: visit them), so a snapshot's trunk is the
// same leading strips whether or not the cache it came from has the layer.
// visit(t, offset, bytes, rows): `rows` marks a per-position strip, rows
// [0, n) of one head, which is the leading part of the same strip of a deeper
// snapshot; the others are point state.
template<class F>
void snapshot_strips(const Qwen4ExpCache & c, int pos, int blocks, bool mtp, F visit,
                     bool include_attn_kv = true) {
    auto prefix = [&](ggml_tensor * t, int64_t rows) {
        rows = t ? std::min(rows, t->ne[1]) : 0;   // a KVFlash pool's rows
        if (rows <= 0) return;
        for (int64_t h = 0; h < t->ne[2]; ++h) visit(t, h * t->nb[2], rows * t->nb[1], true);
    };
    if (include_attn_kv) {
        for (auto * t : c.attn_k) prefix(t, pos);
        for (auto * t : c.attn_v) prefix(t, pos);
    }
    for (auto * t : c.indexer_raw) prefix(t, pos);
    for (auto * t : c.indexer_k) prefix(t, blocks);
    for (const auto * group : {&c.ssm_state, &c.conv_state, &c.ple_conv_state}) {
        for (auto * t : *group) if (t) visit(t, 0, ggml_nbytes(t), false);
    }
    if (!mtp) return;
    prefix(c.mtp_k, pos - 1);
    prefix(c.mtp_v, pos - 1);
    if (c.mtp_prev_hidden) visit(c.mtp_prev_hidden, 0, ggml_nbytes(c.mtp_prev_hidden), false);
}

// A strip of the target cache and the snapshot copy it restores from (a donor's copy may be longer: its leading
// `bytes` are the rows).
struct RestoreStrip {
    ggml_tensor * t;
    size_t off, bytes;
    bool rows;
    ggml_tensor * src;
};

// The strips of `c` that `s` holds at its position, each with its copy: every strip of a whole snapshot, the point
// state of a state-only one. `mtp`: the draft layer's strips come along. False when `s` does not fit c's layout.
bool held_strips(const Qwen4ExpCache & c, const Qwen4ExpSnapshot & s, bool mtp, std::vector<RestoreStrip> & out) {
    out.clear();
    snapshot_strips(c, s.cur_pos, s.indexer_blocks, mtp, [&](ggml_tensor * t, size_t off, size_t bytes, bool rows) {
        if (!rows || !(s.state_only || s.rows_in_pager)) out.push_back({t, off, bytes, rows, nullptr});
    }, /*include_attn_kv=*/!s.kvflash_snap);
    // A snapshot that has the draft layer, restored without it, leaves its trailing strips out.
    if (out.size() > s.strips.size() || (out.size() < s.strips.size()) != (s.mtp && !mtp)) return false;
    for (size_t i = 0; i < out.size(); ++i) {
        ggml_tensor * copy = s.strips[i].second;
        if (out[i].t->type != copy->type || out[i].bytes != ggml_nbytes(copy)) return false;
        out[i].src = copy;
    }
    return true;
}
} // namespace

size_t qwen4exp_snapshot_bytes(ggml_backend_t store, const Qwen4ExpCache & c, int tokens, size_t * host_bytes,
                               bool rows, bool include_pager) {
    if (host_bytes) *host_bytes = 0;
    const int pos = std::clamp(tokens, 0, c.max_ctx);
    if (!pos) return 0;
    const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(store));
    const bool pager_archive = include_pager && rows && c.kvflash && pos > c.kvflash->pool_tokens();
    size_t bytes = 0, count = 0;
    // The supported QSA layout pools four rows per block. Dense prefill can
    // have fewer valid blocks; this bound also covers its later completion.
    snapshot_strips(c, pos, pos / 4, true, [&](ggml_tensor *, size_t, size_t n, bool per_position) {
        if (per_position && !rows) return;
        bytes += (n + alignment - 1) / alignment * alignment;
        ++count;
    }, /*include_attn_kv=*/!pager_archive);
    if (pager_archive) {
        const int ct = c.kvflash->chunk_tokens();
        const size_t nc = ct > 0 ? (size_t)((pos + ct - 1) / ct) : 0;
        bytes += nc * c.kvflash->chunk_bytes();
    }
    if (host_bytes) *host_bytes = (2 * count + 1) * ggml_tensor_overhead() +
        count * sizeof(std::pair<ggml_tensor *, ggml_tensor *>);
    return bytes;
}

size_t qwen4exp_snapshot_resident_bytes(const Qwen4ExpSnapshot & s) {
    return (s.buf ? ggml_backend_buffer_get_size(s.buf) : 0) +
           (s.kvflash_snap ? s.kvflash_snap->host_bytes() : 0);
}

void free_qwen4exp_snapshot(Qwen4ExpSnapshot & s) {
    if (s.buf) ggml_backend_buffer_free(s.buf);
    if (s.ctx) ggml_free(s.ctx);
    s = {};
}

bool qwen4exp_snapshot_rows_in_pager(const Qwen4ExpCache & c) {
    return c.kvflash && !c.kvflash->identity_prefix_covers(c.cur_pos);
}

bool save_qwen4exp_snapshot(ggml_backend_t backend, ggml_backend_t store, const Qwen4ExpCache & c,
                            Qwen4ExpSnapshot & s, const Qwen4ExpSnapshot * ancestor,
                            bool capture_pager) {
    free_qwen4exp_snapshot(s);
    if (c.cur_pos <= 0 || (c.mtp_k && c.mtp_prev_pos >= 0 && c.mtp_prev_pos != c.cur_pos - 1)) return false;
    const bool save_mtp = c.mtp_k != nullptr && c.mtp_prev_pos >= 0;
    // Past the pool (or once paging relocated the prefix): capture_pager=false keeps point state alone
    // (rows_in_pager, for in-place truncate); capture_pager=true exports a CoW pager archive plus non-KV strips.
    const bool relocated = qwen4exp_snapshot_rows_in_pager(c);
    const bool pager_point_only = relocated && !capture_pager;
    const bool pager_archive    = relocated && capture_pager;
    size_t count = 0;
    snapshot_strips(c, c.cur_pos, c.indexer_blocks, save_mtp,
                    [&](ggml_tensor *, size_t, size_t, bool rows) { count += !(pager_point_only && rows); },
                    /*include_attn_kv=*/!pager_archive);
    s.ctx = ggml_init({(2 * count + 1) * ggml_tensor_overhead(), nullptr, true});
    if (!s.ctx) return false;
    s.strips.reserve(count);
    struct SaveMeta { ggml_tensor * t; size_t off; size_t bytes; bool rows; };
    std::vector<SaveMeta> metas;
    metas.reserve(count);
    snapshot_strips(c, c.cur_pos, c.indexer_blocks, save_mtp, [&](ggml_tensor * t, size_t off, size_t bytes, bool rows) {
        if (pager_point_only && rows) return;
        const int64_t n = bytes / ggml_type_size(t->type) * ggml_blck_size(t->type);
        auto * live = ggml_view_1d(s.ctx, t, n, off);
        auto * copy = ggml_new_tensor_1d(s.ctx, t->type, n);
        s.strips.emplace_back(live, copy);
        metas.push_back({t, off, bytes, rows});
    }, /*include_attn_kv=*/!pager_archive);
    s.buf = ggml_backend_alloc_ctx_tensors(s.ctx, store);
    if (!s.buf) { free_qwen4exp_snapshot(s); return false; }
    if (c.remote_backend) ggml_backend_synchronize(c.remote_backend);   // its layers' last K/V writes

    // Delta snapshot save: when saving a prefix extending an existing host-RAM ancestor snapshot,
    // memcpy the shared [0, anc_bytes) KV/indexer rows in system RAM and DMA only the new tail rows from GPU.
    std::vector<RestoreStrip> anc_strips;
    const bool host_store = ggml_backend_buffer_is_host(s.buf);
    const bool can_delta = !pager_point_only && ancestor && ancestor != &s && ancestor->buf &&
                           !ancestor->state_only && !ancestor->rows_in_pager &&
                           (bool(ancestor->kvflash_snap) == pager_archive) &&
                           ancestor->cur_pos > 0 && ancestor->cur_pos <= c.cur_pos &&
                           ancestor->indexer_blocks <= c.indexer_blocks &&
                           host_store && ggml_backend_buffer_is_host(ancestor->buf) &&
                           held_strips(c, *ancestor, ancestor->mtp && save_mtp, anc_strips);
    if (host_store) {
        // Double-buffered pinned host DMA routed to each strip's owning backend
        // (target vs. remote expert device), avoiding device-mismatch sync
        // fallbacks and pageable-memory stalls on ROCm/HIP.
        ggml_backend_synchronize(backend);
        c.local_transfer.begin(backend);
        if (c.remote_backend) c.remote_transfer.begin(c.remote_backend);
        for (size_t i = 0; i < s.strips.size(); ++i) {
            auto [live, copy] = s.strips[i];
            (void) live;
            const auto & m = metas[i];
            PinnedTransfer & xfer = on_remote_buf(c, m.t) ? c.remote_transfer : c.local_transfer;
            bool did_delta = false;
            if (can_delta && m.rows) {
                for (const auto & a : anc_strips) {
                    if (a.rows && a.t == m.t && a.off == m.off && a.bytes > 0 && a.bytes <= m.bytes &&
                        a.src && a.src->type == copy->type) {
                        std::memcpy(copy->data, a.src->data, a.bytes);
                        const size_t tail = m.bytes - a.bytes;
                        if (tail > 0) {
                            xfer.d2h(m.t, m.off + a.bytes,
                                     static_cast<uint8_t *>(copy->data) + a.bytes, tail);
                        }
                        did_delta = true;
                        break;
                    }
                }
            }
            if (!did_delta) {
                xfer.d2h(m.t, m.off, copy->data, m.bytes);
            }
        }
        c.local_transfer.finish();
        if (c.remote_backend) c.remote_transfer.finish();
    } else {
        for (size_t i = 0; i < s.strips.size(); ++i) {
            auto [live, copy] = s.strips[i];
            const auto & m = metas[i];
            ggml_backend_t strip_backend = on_remote_buf(c, m.t) ? c.remote_backend : backend;
            ggml_backend_tensor_copy_async(strip_backend, store, live, copy);
        }
        ggml_backend_synchronize(backend);
        if (c.remote_backend) ggml_backend_synchronize(c.remote_backend);
    }
    if (pager_archive) {
        const int ct = c.kvflash->chunk_tokens();
        const int nc = (c.cur_pos + ct - 1) / ct;
        KvFlashCowSnapshot cow = c.kvflash->export_cow_snapshot(nc);
        if (!cow.valid()) {
            free_qwen4exp_snapshot(s);
            return false;
        }
        s.kvflash_snap = std::make_shared<KvFlashCowSnapshot>(std::move(cow));
    }
    s.rows_in_pager = pager_point_only;
    s.cur_pos = c.cur_pos;
    s.indexer_blocks = c.indexer_blocks;
    s.mtp = save_mtp;
    s.mtp_prev_pos = save_mtp ? c.mtp_prev_pos : -1;
    s.kv_bucket_base = c.kv_bucket_base;
    s.ple_prev = c.ple_prev;
    s.rope = c.rope;
    return true;
}

bool restore_qwen4exp_snapshot(ggml_backend_t backend, const Qwen4ExpSnapshot & s, Qwen4ExpCache & c,
                               const Qwen4ExpSnapshot * rows_from,
                               bool skip_live_kv,
                               bool refill_pager) {
    if (!s.buf || !c.buf || s.cur_pos <= 0 || s.cur_pos > c.max_ctx) return false;
    if (s.rows_in_pager ? !c.kvflash || c.cur_pos < s.cur_pos
                        : s.kvflash_snap ? !c.kvflash
                                         : c.kvflash && s.cur_pos > c.kvflash->pool_tokens())
        return false;
    // A state-only snapshot's rows come from a whole snapshot at least as deep, of a prompt that extends its own.
    if (!s.state_only) {
        rows_from = nullptr;
    } else if (!rows_from || rows_from == &s || !rows_from->buf || rows_from->state_only ||
               rows_from->cur_pos < s.cur_pos || rows_from->tokens.size() < s.tokens.size() ||
               !std::equal(s.tokens.begin(), s.tokens.end(), rows_from->tokens.begin())) {
        return false;
    }
    // The target's strips at the snapshot's position, in the order they were saved. The draft layer's come only when
    // both caches (and a state-only snapshot's donor) have the layer; a snapshot that has it and a target that does
    // not leave its trailing strips out.
    const bool mtp = s.mtp && c.mtp_k && (!rows_from || rows_from->mtp);
    std::vector<RestoreStrip> target, donor;
    if (!held_strips(c, s, mtp, target)) return false;
    if (rows_from) {
        if (!held_strips(c, *rows_from, rows_from->mtp && c.mtp_k, donor)) return false;
        // Each row strip is the leading part of the donor's strip of the same tensor and head. snapshot_strips skips
        // an empty one (no pooled blocks yet, the MTP rows at position 1), so strips match by place, not index.
        bool covered = true;
        snapshot_strips(c, s.cur_pos, s.indexer_blocks, mtp,
                        [&](ggml_tensor * t, size_t off, size_t bytes, bool rows) {
            if (!rows || !covered) return;
            const auto d = std::find_if(donor.begin(), donor.end(),
                                        [&](const RestoreStrip & x) { return x.t == t && x.off == off; });
            covered = d != donor.end() && d->rows && d->bytes >= bytes;
            if (covered) target.push_back({t, off, bytes, true, d->src});
        });
        if (!covered) return false;
    }
    ggml_backend_synchronize(backend); // finish rollback before clearing its source/destination buffer
    if (c.remote_backend) ggml_backend_synchronize(c.remote_backend);
    clear_position_bound_graphs(c);
    // Clear masked suffixes too: stable QSA scores the entire bucket. Stacked slot
    // states are not in c.buf; the snapshot rewrites this slot's slabs in full.
    // Only a donor's leading rows are copied, so the rows past them are zero as after a whole restore.
    // Pager-held rows: drop the live positions past the snapshot instead; the point state is overwritten below.
    auto clear_rows_range = [](ggml_tensor * t, int64_t from_row, int64_t to_row) {
        if (!t) return;
        from_row = std::max<int64_t>(0, from_row);
        to_row = std::min<int64_t>(to_row, t->ne[1]);
        if (from_row >= to_row) return;
        const size_t row_bytes = (size_t) (to_row - from_row) * t->nb[1];
        for (int64_t h = 0; h < t->ne[2]; ++h) {
            ggml_backend_tensor_memset(
                t, 0, (size_t) h * t->nb[2] + (size_t) from_row * t->nb[1], row_bytes);
        }
    };
    if (s.rows_in_pager) {
        c.kvflash->truncate(s.cur_pos, refill_pager);
    } else {
        // Rows at or above the high-water dirty bounds are already zero from
        // initial buffer clear; zero only the written suffix past the snapshot
        // instead of clearing the entire max_ctx buffer (several GiB at 256K).
        const int64_t dirty_rows = std::max(c.kv_dirty_rows, c.cur_pos);
        const int64_t dirty_kv_end = (dirty_rows + 3) & ~int64_t(3);
        const int64_t dirty_blocks = std::max(c.indexer_dirty_blocks, c.indexer_blocks);
        if (!s.kvflash_snap) {
            for (auto * t : c.attn_k) clear_rows_range(t, s.cur_pos, dirty_kv_end);
            for (auto * t : c.attn_v) clear_rows_range(t, s.cur_pos, dirty_kv_end);
        }
        for (auto * t : c.indexer_raw) clear_rows_range(t, s.cur_pos, dirty_rows);
        for (auto * t : c.indexer_k) {
            if (!t) continue;
            clear_rows_range(t, s.indexer_blocks, std::min<int64_t>(dirty_blocks, t->ne[1] - 1));
            if (dirty_rows > 0 || dirty_blocks > 0) {
                clear_rows_range(t, t->ne[1] - 1, t->ne[1]);  // permanent decode scratch row
            }
        }
        const int64_t mtp_from = mtp ? std::max(0, s.cur_pos - 1) : 0;
        clear_rows_range(c.mtp_k, mtp_from, dirty_kv_end);
        clear_rows_range(c.mtp_v, mtp_from, dirty_kv_end);
        if (!mtp && c.mtp_prev_hidden) {
            ggml_backend_tensor_memset(c.mtp_prev_hidden, 0, 0, ggml_nbytes(c.mtp_prev_hidden));
        }
    }

    bool used_local_xfer = false;
    bool used_remote_xfer = false;
    bool used_async_local = false;
    bool used_async_remote = false;
    ggml_context * views = nullptr;

    const bool skip_mtp_rows = skip_live_kv && mtp && c.mtp_prev_pos >= s.cur_pos - 1;
    for (const RestoreStrip & strip : target) {
        const bool is_mtp_strip = (strip.t == c.mtp_k || strip.t == c.mtp_v);
        if (skip_live_kv && strip.rows && (!is_mtp_strip || skip_mtp_rows)) continue;
        const bool remote = on_remote_buf(c, strip.t);
        const bool src_is_host = strip.src && strip.src->buffer &&
                                 ggml_backend_buffer_is_host(strip.src->buffer);
        if (src_is_host) {
            if (remote) {
                if (!used_remote_xfer) {
                    c.remote_transfer.begin(c.remote_backend);
                    used_remote_xfer = true;
                }
                c.remote_transfer.h2d(strip.t, strip.off, strip.src->data, strip.bytes);
            } else {
                if (!used_local_xfer) {
                    c.local_transfer.begin(backend);
                    used_local_xfer = true;
                }
                c.local_transfer.h2d(strip.t, strip.off, strip.src->data, strip.bytes);
            }
            continue;
        }
        if (!views) {
            views = ggml_init({2 * target.size() * ggml_tensor_overhead(), nullptr, true});
            if (!views) {
                if (used_local_xfer) c.local_transfer.finish();
                if (used_remote_xfer) c.remote_transfer.finish();
                return false;
            }
        }
        const int64_t n = (int64_t) (strip.bytes / ggml_type_size(strip.t->type)) * ggml_blck_size(strip.t->type);
        ggml_tensor * live = ggml_view_1d(views, strip.t, n, strip.off);
        ggml_backend_view_init(live);
        ggml_tensor * src = strip.src;
        if (ggml_nelements(src) != n) {
            src = ggml_view_1d(views, strip.src, n, 0);
            ggml_backend_view_init(src);
        }
        ggml_backend_t dst_backend = remote ? c.remote_backend : backend;
        ggml_backend_tensor_copy_async(backend, dst_backend, src, live);
        if (remote) used_async_remote = true;
        else        used_async_local = true;
    }
    if (used_local_xfer) c.local_transfer.finish();
    if (used_remote_xfer) c.remote_transfer.finish();
    if (used_async_local) ggml_backend_synchronize(backend);
    if (used_async_remote) ggml_backend_synchronize(c.remote_backend);
    if (views) ggml_free(views);
    c.cur_pos = s.cur_pos;
    c.indexer_blocks = s.indexer_blocks;
    // The dirty tail was cleared above. A pager-held restore clears nothing:
    // the pager drops its rows, the indexer and draft rows stay written.
    if (!s.rows_in_pager) {
        c.kv_dirty_rows = s.cur_pos;
        c.indexer_dirty_blocks = s.indexer_blocks;
    }
    c.mtp_prev_pos = mtp ? s.mtp_prev_pos : -1;   // no draft state: its request decodes without drafts
    c.kv_bucket_base = s.kv_bucket_base;
    c.ple_prev = s.ple_prev;
    c.rope = s.rope;
    c.spec_pos = -1;
    c.spec_tokens = 0;
    // Restore KVFlash pager state: CoW archive restores exact pool + host chunks; identity snapshots sync identity.
    if (c.kvflash && s.kvflash_snap) {
        c.kv_dirty_rows = std::max(c.kv_dirty_rows, c.kvflash->pool_tokens());
        if (!c.kvflash->import_cow_snapshot(*s.kvflash_snap)) {
            reset_qwen4exp_state(backend, c);
            return false;
        }
        c.kvflash_slot_pos.resize((size_t) c.kvflash->pool_tokens());
        c.kvflash->fill_slot_pos(c.kvflash_slot_pos.data());
    } else if (c.kvflash && !s.rows_in_pager && !layer_split_kvflash_sync_identity(*c.kvflash, s.cur_pos, c.kvflash->pool_tokens(), "qwen4exp")) {
        reset_qwen4exp_state(backend, c);
        return false;
    } else if (c.kvflash && s.rows_in_pager) {
        c.kvflash_slot_pos.resize((size_t) c.kvflash->pool_tokens());
        c.kvflash->fill_slot_pos(c.kvflash_slot_pos.data());
    }
    return true;
}

bool drop_qwen4exp_snapshot_rows(const Qwen4ExpCache & c, Qwen4ExpSnapshot & s) {
    if (!s.ctx || !s.buf || s.state_only || s.rows_in_pager || s.kvflash_snap) return false;
    // Which saved strips are rows: the layout `s` was saved with, every strip of it.
    std::vector<RestoreStrip> layout;
    if (!held_strips(c, s, s.mtp, layout)) return false;
    size_t count = 0;
    for (const RestoreStrip & strip : layout) count += !strip.rows;
    // The point strips, in a buffer of their own: a ggml buffer cannot give back part of itself. Their views are of
    // `c`'s tensors (held_strips), never the ones `s` kept, whose cache may be freed (Qwen4ExpSnapshot).
    Qwen4ExpSnapshot kept;
    kept.ctx = ggml_init({(2 * count + 1) * ggml_tensor_overhead(), nullptr, true});
    if (!kept.ctx) return false;
    kept.strips.reserve(count);
    for (size_t i = 0; i < layout.size(); ++i) {
        if (layout[i].rows) continue;
        const ggml_tensor * copy = s.strips[i].second;
        kept.strips.emplace_back(ggml_view_1d(kept.ctx, layout[i].t, ggml_nelements(copy), layout[i].off),
                                 ggml_new_tensor_1d(kept.ctx, copy->type, ggml_nelements(copy)));
    }
    kept.buf = ggml_backend_alloc_ctx_tensors_from_buft(kept.ctx, ggml_backend_buffer_get_type(s.buf));
    if (!kept.buf) {
        free_qwen4exp_snapshot(kept);
        return false;
    }
    for (size_t i = 0, k = 0; i < layout.size(); ++i) {
        if (!layout[i].rows) ggml_backend_tensor_copy(s.strips[i].second, kept.strips[k++].second);
    }
    kept.mtp = s.mtp;
    kept.state_only = true;
    kept.cur_pos = s.cur_pos;
    kept.indexer_blocks = s.indexer_blocks;
    kept.mtp_prev_pos = s.mtp_prev_pos;
    kept.kv_bucket_base = s.kv_bucket_base;
    kept.ple_prev = std::move(s.ple_prev);
    kept.tokens = std::move(s.tokens);
    kept.logits = std::move(s.logits);
    kept.rope = std::move(s.rope);
    free_qwen4exp_snapshot(s);
    s = std::move(kept);
    return true;
}

namespace {
// The disk form's metadata (export_qwen4exp_snapshot): a version, the host fields, each strip's place and type, then
// ple_prev, the tokens and the logits' bits.
constexpr int32_t kQwen4ExpDiskVersion = 0x51344401;
constexpr int kQwen4ExpDiskHeader = 13;
constexpr int kQwen4ExpDiskStrip = 5;
constexpr const char * kQwen4ExpDiskMeta = "qwen4exp.meta";

void put64(std::vector<int32_t> & m, uint64_t v) {
    m.push_back((int32_t) (uint32_t) v);
    m.push_back((int32_t) (uint32_t) (v >> 32));
}
uint64_t get64(const int32_t * m) {
    return (uint64_t) (uint32_t) m[0] | ((uint64_t) (uint32_t) m[1] << 32);
}

} // namespace

// Every strip a snapshot of `c` can hold, as types and row widths: the same for every position of one layout.
std::string qwen4exp_disk_layout(const Qwen4ExpCache & c) {
    if (!c.buf) return {};
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](uint64_t v) {
        for (int i = 0; i < 8; ++i) { h ^= (v >> (8 * i)) & 0xff; h *= 1099511628211ull; }
    };
    const int all = std::numeric_limits<int>::max() / 2;
    snapshot_strips(c, all, all, c.mtp_k != nullptr, [&](ggml_tensor * t, size_t, size_t, bool rows) {
        mix((uint64_t) t->type);
        mix((uint64_t) t->ne[0]);
        mix((uint64_t) rows);
    });
    char name[GGML_MAX_NAME];
    std::snprintf(name, sizeof name, "qwen4exp.%016llx", (unsigned long long) h);
    return name;
}

// `take`: export_qwen4exp_snapshot's snapshot, handed over (take_qwen4exp_snapshot).
static OwnedSnapshot qwen4exp_disk_form(const std::string & layout, const Qwen4ExpSnapshot & s,
                                        Qwen4ExpSnapshot * take) {
    if (layout.empty() || !s.ctx || !s.buf || s.state_only || s.rows_in_pager || s.kvflash_snap ||
        s.cur_pos <= 0 || s.rope.active()) return {};
    const size_t size = ggml_backend_buffer_get_size(s.buf);
    auto * base = (uint8_t *) ggml_backend_buffer_get_base(s.buf);
    std::vector<int32_t> meta = {kQwen4ExpDiskVersion, s.cur_pos, s.indexer_blocks, s.mtp ? 1 : 0, s.mtp_prev_pos};
    put64(meta, (uint64_t) s.kv_bucket_base);
    meta.push_back((int32_t) s.strips.size());
    meta.push_back((int32_t) s.ple_prev.size());
    meta.push_back((int32_t) s.tokens.size());
    meta.push_back((int32_t) s.logits.size());
    put64(meta, size);
    for (const auto & [live, copy] : s.strips) {
        (void) live;
        put64(meta, (uint64_t) ((uint8_t *) copy->data - base));
        put64(meta, ggml_nbytes(copy));
        meta.push_back((int32_t) copy->type);
    }
    meta.insert(meta.end(), s.ple_prev.begin(), s.ple_prev.end());
    meta.insert(meta.end(), s.tokens.begin(), s.tokens.end());
    const size_t logits_at = meta.size();
    meta.resize(meta.size() + s.logits.size());
    if (!s.logits.empty()) std::memcpy(meta.data() + logits_at, s.logits.data(), s.logits.size() * sizeof(float));

    ggml_context * ctx = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
    if (!ctx) return {};
    ggml_tensor * blob = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 1, (int64_t) size);
    ggml_set_name(blob, layout.c_str());
    ggml_tensor * info = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, (int64_t) meta.size());
    ggml_set_name(info, kQwen4ExpDiskMeta);
    const int32_t last_tok = s.tokens.empty() ? -1 : s.tokens.back();
    const int pos = s.cur_pos;
    // Only a plain system-memory buffer is handed over: the disk writer frees it on its own thread, maybe after the
    // backends are gone.
    if (take && ggml_backend_buffer_get_type(s.buf) == ggml_backend_cpu_buffer_type()) {
        // The snapshot's buffer becomes the payload; only the metadata gets a buffer of its own.
        if (ggml_backend_tensor_alloc(s.buf, blob, base) != GGML_STATUS_SUCCESS) { ggml_free(ctx); return {}; }
        ggml_backend_buffer_t info_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        if (!info_buf) { ggml_free(ctx); return {}; }
        std::memcpy(info->data, meta.data(), meta.size() * sizeof(int32_t));
        OwnedSnapshot out(ctx, take->buf, pos, last_tok);
        out.own_buffer(info_buf);
        ggml_free(take->ctx);
        *take = {};
        return out;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    if (!buf) { ggml_free(ctx); return {}; }
    if (ggml_backend_buffer_is_host(s.buf)) {
        std::memcpy(blob->data, base, size);
    } else {
        std::memset(blob->data, 0, size);   // alignment gaps
        for (const auto & [live, copy] : s.strips) {
            (void) live;
            ggml_backend_tensor_get(copy, (uint8_t *) blob->data + ((uint8_t *) copy->data - base), 0, ggml_nbytes(copy));
        }
    }
    std::memcpy(info->data, meta.data(), meta.size() * sizeof(int32_t));
    return OwnedSnapshot(ctx, buf, pos, last_tok);
}

OwnedSnapshot export_qwen4exp_snapshot(const std::string & layout, const Qwen4ExpSnapshot & s) {
    return qwen4exp_disk_form(layout, s, nullptr);
}

OwnedSnapshot take_qwen4exp_snapshot(const std::string & layout, Qwen4ExpSnapshot & s) {
    OwnedSnapshot out = qwen4exp_disk_form(layout, s, &s);
    free_qwen4exp_snapshot(s);   // no disk form, or copied rather than handed over
    return out;
}

bool import_qwen4exp_snapshot(ggml_backend_t store, const Qwen4ExpCache & c, OwnedSnapshot & in, Qwen4ExpSnapshot & out) {
    if (in.empty() || !c.buf) return false;
    const std::string name = qwen4exp_disk_layout(c);
    ggml_tensor * blob = nullptr, * info = nullptr;
    for (ggml_tensor * t = ggml_get_first_tensor(in.ctx()); t; t = ggml_get_next_tensor(in.ctx(), t)) {
        if (name == t->name) blob = t;
        else if (std::strcmp(t->name, kQwen4ExpDiskMeta) == 0) info = t;
        else return false;
    }
    if (!blob || !info || blob->type != GGML_TYPE_I8 || info->type != GGML_TYPE_I32 ||
        !blob->data || !info->data || !ggml_backend_buffer_is_host(blob->buffer) ||
        !ggml_backend_buffer_is_host(info->buffer)) return false;
    const int64_t n_meta = ggml_nelements(info);
    const auto * m = (const int32_t *) info->data;
    if (n_meta < kQwen4ExpDiskHeader || m[0] != kQwen4ExpDiskVersion) return false;
    const int pos = m[1], blocks = m[2], n_strips = m[7], n_ple = m[8], n_tokens = m[9], n_logits = m[10];
    const bool mtp = (m[3] & 1) != 0;
    const uint64_t size = get64(m + 11);
    if (pos <= 0 || pos > c.max_ctx || blocks < 0 || n_strips <= 0 || n_ple < 0 || n_tokens < 0 || n_logits < 0 ||
        size != (uint64_t) ggml_nbytes(blob) || (mtp && !c.mtp_k) ||
        n_meta != kQwen4ExpDiskHeader + (int64_t) n_strips * kQwen4ExpDiskStrip + n_ple + n_tokens + n_logits) return false;
    // The strips a snapshot of `c` at this position holds, in the order they were saved: each must match in type
    // and bytes, and lie inside the payload.
    struct Strip { ggml_tensor * t; size_t off, bytes; uint64_t at; };
    std::vector<Strip> strips;
    snapshot_strips(c, pos, blocks, mtp, [&](ggml_tensor * t, size_t off, size_t bytes, bool) {
        strips.push_back({t, off, bytes, 0});
    });
    if ((int) strips.size() != n_strips) return false;
    for (int i = 0; i < n_strips; ++i) {
        const int32_t * e = m + kQwen4ExpDiskHeader + i * kQwen4ExpDiskStrip;
        const uint64_t at = get64(e), bytes = get64(e + 2);
        if (e[4] != (int32_t) strips[(size_t) i].t->type || bytes != strips[(size_t) i].bytes ||
            at > size || bytes > size - at) return false;
        strips[(size_t) i].at = at;
    }
    Qwen4ExpSnapshot s;
    s.ctx = ggml_init({(2 * strips.size() + 1) * ggml_tensor_overhead(), nullptr, true});
    if (!s.ctx) return false;
    s.strips.reserve(strips.size());
    for (const Strip & strip : strips) {
        const int64_t n = strip.bytes / ggml_type_size(strip.t->type) * ggml_blck_size(strip.t->type);
        s.strips.emplace_back(ggml_view_1d(s.ctx, strip.t, n, strip.off), ggml_new_tensor_1d(s.ctx, strip.t->type, n));
    }
    const bool in_place = ggml_backend_get_default_buffer_type(store) == ggml_backend_cpu_buffer_type() &&
        in.single_buffer() && blob->buffer == in.buf() &&
        ggml_backend_buffer_get_type(in.buf()) == ggml_backend_cpu_buffer_type();
    if (in_place) {
        // The strips stay where the disk read put them.
        for (size_t i = 0; i < strips.size(); ++i) {
            if (ggml_backend_view_init(s.strips[i].first) != GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(in.buf(), s.strips[i].second, (uint8_t *) blob->data + strips[i].at) !=
                    GGML_STATUS_SUCCESS) {
                ggml_free(s.ctx);
                return false;
            }
        }
    } else {
        s.buf = ggml_backend_alloc_ctx_tensors(s.ctx, store);
        if (!s.buf) { free_qwen4exp_snapshot(s); return false; }
        for (size_t i = 0; i < strips.size(); ++i) {
            ggml_backend_tensor_set(s.strips[i].second, (const uint8_t *) blob->data + strips[i].at, 0, strips[i].bytes);
        }
    }
    s.cur_pos = pos;
    s.indexer_blocks = blocks;
    s.mtp = mtp;
    s.mtp_prev_pos = m[4];
    s.kv_bucket_base = (int64_t) get64(m + 5);
    const int32_t * tail = m + kQwen4ExpDiskHeader + (int64_t) n_strips * kQwen4ExpDiskStrip;
    s.ple_prev.assign(tail, tail + n_ple);
    s.tokens.assign(tail + n_ple, tail + n_ple + n_tokens);
    s.logits.resize((size_t) n_logits);
    if (n_logits) std::memcpy(s.logits.data(), tail + n_ple + n_tokens, (size_t) n_logits * sizeof(float));
    if (in_place) {
        s.buf = in.buf();
        ggml_context * read_ctx = in.ctx();
        in.release();
        ggml_free(read_ctx);
    }
    free_qwen4exp_snapshot(out);
    out = std::move(s);
    return true;
}

int64_t qwen4exp_attn_cap(const Qwen4ExpCache & c) {
    return c.kvflash ? c.kvflash->pool_tokens() : c.max_ctx;
}

int64_t qwen4exp_attn_rows(const Qwen4ExpCache & c, int64_t kv_len) {
    return std::min(kv_len, qwen4exp_attn_cap(c));
}

int qwen4exp_max_forward_rows(const Qwen4ExpCache & c) {
    // An unaligned forward touches one chunk more than its rows fill.
    return c.kvflash ? c.kvflash->pool_tokens() - 2 * c.kvflash->chunk_tokens() : std::numeric_limits<int>::max();
}

bool qwen4exp_kvflash_reserve(Qwen4ExpCache & c, int pos0, int n) {
    if (!c.kvflash) return true;
    if (n > qwen4exp_max_forward_rows(c)) {
        std::fprintf(stderr, "[qwen4exp][kvflash] a %d-row forward exceeds the %d rows a %d-slot pool keeps resident\n",
                     n, qwen4exp_max_forward_rows(c), c.kvflash->pool_tokens());
        return false;
    }
    if (!c.kvflash->alloc_span(pos0, n)) return false;
    c.kvflash_slot_pos.resize((size_t) c.kvflash->pool_tokens());
    c.kvflash->fill_slot_pos(c.kvflash_slot_pos.data());
    return true;
}

int32_t qwen4exp_kv_row(const Qwen4ExpCache & c, int64_t pos) {
    return c.kvflash ? (int32_t) c.kvflash->slot_of(pos) : (int32_t) pos;
}

void qwen4exp_causal_mask(const Qwen4ExpCache & c, ggml_fp16_t * row, int64_t cols, int64_t q) {
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
    if (!c.kvflash) {
        const int64_t seen = std::clamp<int64_t>(q + 1, 0, cols);
        std::fill_n(row, seen, zero);
        std::fill(row + seen, row + cols, ninf);
        return;
    }
    const int32_t * pos = c.kvflash_slot_pos.data();
    for (int64_t s = 0; s < cols; ++s) row[s] = pos[s] >= 0 && pos[s] <= q ? zero : ninf;
}

}  // namespace luce::common
