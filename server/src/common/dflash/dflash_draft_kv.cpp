#include "dflash_draft_kv.h"
#include "step_graph.h"
#include "common/cuda_graph_overrides.h"
#include "ggml-cuda.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace luce::common {

static constexpr int MASK_KV_PAD = 32;
static inline int mask_align_up(int x, int a) { return ((x + a - 1) / a) * a; }

static constexpr uint16_t F16_ZERO    = 0x0000;
static constexpr uint16_t F16_NEG_INF = 0xFC00;

static void draft_kv_reset_mask_buffers(DraftKvState & st) {
    st.mask_full_lo = st.mask_full_hi = -1;
    st.mask_full_noise_width = -1;
    st.mask_full_uploaded = false;
    st.mask_swa_lo = st.mask_swa_hi = -1;
    st.last_mask_lo = st.last_mask_hi = -1;
    st.last_mask_width = -1;
    st.mask_initialized = false;
    if (st.mem_buf && st.kv_total > 0 && st.q_len > 0) {
        const size_t total_elems = (size_t)st.kv_total * (size_t)st.q_len;
        st.mask_hbuf.assign(total_elems, F16_NEG_INF);
        const size_t bytes = sizeof(uint16_t) * total_elems;
        if (st.mask_full && st.mask_full->buffer) {
            ggml_backend_tensor_set(st.mask_full, st.mask_hbuf.data(), 0, bytes);
        }
        if (st.mask_swa && st.mask_swa->buffer) {
            ggml_backend_tensor_set(st.mask_swa, st.mask_hbuf.data(), 0, bytes);
        }
    }
}

static bool draft_kv_init_impl(DraftKvState & st,
                               const DraftWeights & dw,
                               ggml_backend_t backend,
                               int cap,
                               ggml_tensor * lm_head,
                               bool batched,
                               int a_step_override = 0) {
    if (cap <= 0 || dw.block_size <= 0) return false;
    static const bool disable_swa =
        std::getenv("LUCE_DISABLE_DRAFT_SWA") != nullptr;

    st.cap        = cap;
    st.q_len      = dw.block_size;
    st.a_step     = (a_step_override > 0) ? a_step_override : (2 * dw.block_size + 2);
    st.trash_slot = cap + dw.block_size;
    st.kv_total   = mask_align_up(cap + dw.block_size + 1, MASK_KV_PAD);
    st.fc_in      = dw.n_target_layers * dw.n_embd;
    st.any_full = st.any_swa = false;
    for (int i = 0; i < dw.n_layer; i++) {
        if (dw.layers[i].is_swa && !disable_swa) st.any_swa = true;
        else                                     st.any_full = true;
    }

    // ── persistent memory: caches + inputs (outside gallocr, stable, zeroed)
    const size_t n_mem_tensors = 2 * (size_t)dw.n_layer + 10;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * n_mem_tensors;
    ip.no_alloc = true;
    st.mem_ctx = ggml_init(ip);
    if (!st.mem_ctx) return false;

    const int64_t kv_row = (int64_t)dw.head_dim * dw.n_head_kv;
    st.cache.kv_total = st.kv_total;
    st.cache.k.resize(dw.n_layer);
    st.cache.v.resize(dw.n_layer);
    for (int il = 0; il < dw.n_layer; il++) {
        st.cache.k[il] = ggml_new_tensor_2d(st.mem_ctx, GGML_TYPE_F16, kv_row, st.kv_total);
        st.cache.v[il] = ggml_new_tensor_2d(st.mem_ctx, GGML_TYPE_F16, kv_row, st.kv_total);
    }
    st.inp_embed  = ggml_new_tensor_2d(st.mem_ctx, GGML_TYPE_F32, dw.n_embd, st.q_len);
    st.pos_q      = ggml_new_tensor_1d(st.mem_ctx, GGML_TYPE_I32, st.q_len);
    st.noise_rows = ggml_new_tensor_1d(st.mem_ctx, GGML_TYPE_I32, st.q_len);
    if (st.any_full)
        st.mask_full = ggml_new_tensor_2d(st.mem_ctx, GGML_TYPE_F16, st.kv_total, st.q_len);
    if (st.any_swa)
        st.mask_swa  = ggml_new_tensor_2d(st.mem_ctx, GGML_TYPE_F16, st.kv_total, st.q_len);
    st.ap_feat = ggml_new_tensor_2d(st.mem_ctx, GGML_TYPE_F32, st.fc_in, st.a_step);
    st.ap_pos  = ggml_new_tensor_1d(st.mem_ctx, GGML_TYPE_I32, st.a_step);
    st.ap_rows = ggml_new_tensor_1d(st.mem_ctx, GGML_TYPE_I32, st.a_step);

    st.mem_buf = ggml_backend_alloc_ctx_tensors(st.mem_ctx, backend);
    if (!st.mem_buf) {
        std::fprintf(stderr, "[draft-kv] cache alloc failed\n");
        return false;
    }
    // Zero everything: empty/pad cache slots are read by FA (masked -inf) and
    // must be finite; pad feature rows must be finite for the trash-slot rows.
    ggml_backend_buffer_clear(st.mem_buf, 0);
    // Override zero-init on mask buffers with F16_NEG_INF (0xFC00) so any
    // unmasked-later or inactive rows/columns stay strictly masked.
    draft_kv_reset_mask_buffers(st);

    // Static lane state used by both single-lane and batched graphs.
    std::vector<int32_t> nrows((size_t)st.q_len);
    for (int i = 0; i < st.q_len; i++) nrows[(size_t)i] = st.cap + i;
    ggml_backend_tensor_set(st.noise_rows, nrows.data(), 0,
                            sizeof(int32_t) * nrows.size());

    st.built_for = &dw;
    st.slot_pos.assign((size_t)st.cap, -1);
    st.next_pos = 0;
    std::fprintf(stderr,
        "[draft-kv] ctx-KV ring active: cap=%d kv_total=%d a_step=%d "
        "layers=%d f16 cache %.1f MiB\n",
        st.cap, st.kv_total, st.a_step, dw.n_layer,
        (double)(2ull * dw.n_layer * (size_t)kv_row * st.kv_total * 2) / (1024.0 * 1024.0));
    if (batched) return true;

    // ── build the fixed-topology step graph once
    const size_t arena_sz = 16u * 1024 * 1024;
    st.meta_arena.resize(arena_sz);
    ggml_init_params gp{};
    gp.mem_size   = st.meta_arena.size();
    gp.mem_buffer = st.meta_arena.data();
    gp.no_alloc   = true;
    st.g_ctx = ggml_init(gp);
    if (!st.g_ctx) return false;
    st.gf = ggml_new_graph_custom(st.g_ctx, 4096, false);

    const std::vector<DraftKvAppendLane> append_lanes{
        {&st.cache, st.ap_feat, st.ap_pos, st.ap_rows},
    };
    if (!build_draft_kv_appends(st.g_ctx, st.gf, dw, append_lanes)) return false;

    DraftKvStepInputs si{};
    si.noise_embed = st.inp_embed;
    si.positions_q = st.pos_q;
    si.noise_rows  = st.noise_rows;
    si.mask_full   = st.mask_full;
    si.mask_swa    = st.mask_swa;
    si.lm_head     = lm_head;
    const std::vector<DraftKvLaneInputs> lanes{{&st.cache, si}};
    const std::vector<DraftGraphOutputs> outputs =
        build_draft_kv_steps(st.g_ctx, st.gf, dw, lanes);
    if (outputs.size() != 1 || !outputs.front().hidden_states) return false;
    st.hidden_states = outputs.front().hidden_states;
    st.logits        = outputs.front().logits;
    ggml_set_output(st.hidden_states);
    ggml_build_forward_expand(st.gf, st.hidden_states);
    if (st.logits) {
        ggml_set_output(st.logits);
        ggml_build_forward_expand(st.gf, st.logits);
    }

    st.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!st.galloc || !ggml_gallocr_alloc_graph(st.galloc, st.gf)) {
        std::fprintf(stderr, "[draft-kv] graph alloc failed\n");
        return false;
    }
    st.graph_backend = backend;
    if (st.gf) {
        st.gf->uid = ggml_graph_next_uid();
    }

    return true;
}

bool draft_kv_init(DraftKvState & st,
                   const DraftWeights & dw,
                   ggml_backend_t backend,
                   int cap,
                   ggml_tensor * lm_head,
                   int a_step_override) {
    return draft_kv_init_impl(st, dw, backend, cap, lm_head, false, a_step_override);
}

bool draft_kv_init_batched(DraftKvState & st,
                           const DraftWeights & dw,
                           ggml_backend_t backend,
                           int cap) {
    return draft_kv_init_impl(st, dw, backend, cap, nullptr, true);
}

void draft_kv_reset(DraftKvState & st) {
    std::fill(st.slot_pos.begin(), st.slot_pos.end(), -1);
    st.next_pos = 0;
    draft_kv_reset_mask_buffers(st);
}

void draft_kv_free(DraftKvState & st) {
    retire_cuda_graph_arena(st.graph_backend, st.g_ctx, st.meta_arena);
    st.graph_backend = nullptr;
    if (st.galloc)  { ggml_gallocr_free(st.galloc); st.galloc = nullptr; }
    if (st.g_ctx)   { ggml_free(st.g_ctx); st.g_ctx = nullptr; }
    st.gf = nullptr;
    if (st.mem_buf) { ggml_backend_buffer_free(st.mem_buf); st.mem_buf = nullptr; }
    if (st.mem_ctx) { ggml_free(st.mem_ctx); st.mem_ctx = nullptr; }
    st.inp_embed = nullptr;
    st.pos_q = nullptr;
    st.noise_rows = nullptr;
    st.mask_full = nullptr;
    st.mask_swa = nullptr;
    st.ap_feat = nullptr;
    st.ap_pos = nullptr;
    st.ap_rows = nullptr;
    st.cap = st.q_len = st.kv_total = st.a_step = st.trash_slot = st.fc_in = 0;
    st.any_full = st.any_swa = false;
    st.cache.kv_total = 0;
    st.meta_arena.clear();
    st.meta_arena.shrink_to_fit();
    st.hidden_states = st.logits = nullptr;
    st.cache.k.clear();
    st.cache.v.clear();
    st.slot_pos.clear();
    st.mask_full_row0.clear();
    st.mask_swa_row0.clear();
    st.mask_hbuf.clear();
    st.mask_full_lo = st.mask_full_hi = -1;
    st.mask_full_noise_width = -1;
    st.mask_full_uploaded = false;
    st.mask_swa_lo = st.mask_swa_hi = -1;
    st.last_mask_lo = st.last_mask_hi = -1;
    st.last_mask_width = -1;
    st.mask_initialized = false;
    st.next_pos = 0;
    st.built_for = nullptr;
}

// One-shot append of [start, start+n) via temporary exact-size graphs
// (used to fill the window after prefill or a rewind; runs once per request).
static bool draft_kv_bulk_append(DraftKvState & st,
                                 const DraftWeights & dw,
                                 ggml_backend_t backend,
                                 const DraftFeatureMirror & ring,
                                 int start, int n) {
    constexpr int A_BULK = 1024;
    std::vector<int32_t> pos, rows;
    while (n > 0) {
        const int c = std::min(n, A_BULK);
        ggml_init_params tp{};
        tp.mem_size = ggml_tensor_overhead() * 8;
        tp.no_alloc = true;
        ggml_context * tctx = ggml_init(tp);
        if (!tctx) return false;
        ggml_tensor * feat = ggml_new_tensor_2d(tctx, GGML_TYPE_F32, st.fc_in, c);
        ggml_tensor * tpos = ggml_new_tensor_1d(tctx, GGML_TYPE_I32, c);
        ggml_tensor * trow = ggml_new_tensor_1d(tctx, GGML_TYPE_I32, c);
        ggml_backend_buffer_t tbuf = ggml_backend_alloc_ctx_tensors(tctx, backend);
        if (!tbuf) {
            std::fprintf(stderr, "[draft-kv] bulk: input alloc failed (n=%d fc_in=%d)\n", c, st.fc_in);
            ggml_free(tctx);
            return false;
        }

        void * be_stream = (ring.device == ggml_backend_cuda_get_device_id(backend))
            ? ggml_backend_cuda_enter_stream(backend)
            : nullptr;
        bool ok = copy_feature_ring_range_to_tensor(
            ring, feat, start, c, /*sync=*/be_stream == nullptr, be_stream);
        if (!ok) std::fprintf(stderr, "[draft-kv] bulk: ring copy failed (start=%d n=%d ring_cap=%d fc_in=%d ring_type=%d)\n",
                              start, c, ring.cap, st.fc_in, (int)ring.storage_type);
        if (ok) {
            pos.resize((size_t)c);
            rows.resize((size_t)c);
            for (int i = 0; i < c; i++) {
                const int p = start + i;
                pos[(size_t)i]  = p;
                rows[(size_t)i] = p % st.cap;
                st.slot_pos[(size_t)(p % st.cap)] = p;
            }
            ggml_backend_tensor_set(tpos, pos.data(), 0, sizeof(int32_t) * pos.size());
            ggml_backend_tensor_set(trow, rows.data(), 0, sizeof(int32_t) * rows.size());

            std::vector<uint8_t> arena(16u * 1024 * 1024);
            ggml_init_params gp{};
            gp.mem_size   = arena.size();
            gp.mem_buffer = arena.data();
            gp.no_alloc   = true;
            ggml_context * gctx = ggml_init(gp);
            ok = gctx != nullptr;
            if (ok) {
                ggml_cgraph * g = ggml_new_graph_custom(gctx, 4096, false);
                const std::vector<DraftKvAppendLane> append_lanes{
                    {&st.cache, feat, tpos, trow},
                };
                ok = build_draft_kv_appends(gctx, g, dw, append_lanes);
                if (!ok) std::fprintf(stderr, "[draft-kv] bulk: append build failed\n");
                if (ok) {
                    ggml_gallocr_t ga =
                        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                    {
                        ScopedCudaGraphOverrides transient_guard(/*disable_graphs=*/true);
                        ok = ga && ggml_gallocr_alloc_graph(ga, g) &&
                             ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS;
                    }
                    if (!ok) std::fprintf(stderr, "[draft-kv] bulk: graph alloc/compute failed (n=%d)\n", c);
                    if (ga) ggml_gallocr_free(ga);
                }
                ggml_free(gctx);
            }
        }
        ggml_backend_buffer_free(tbuf);
        ggml_free(tctx);
        if (!ok) return false;
        start += c;
        n -= c;
    }
    return true;
}

bool draft_kv_begin_step(DraftKvState & st,
                         const DraftWeights & dw,
                         ggml_backend_t backend,
                         const DraftFeatureMirror & ring,
                         int committed,
                         int width,
                         int append_cap,
                         bool defer_sync,
                         PinnedStage * stage,
                         int min_valid_pos) {
    if (!st.mem_buf || st.built_for != static_cast<const void *>(&dw) ||
        committed <= 0 || width < 0 || width > st.q_len) return false;
    // Single-lane mode pre-builds st.gf at st.q_len; reject narrower widths
    // that would leave the tail of the single-lane graph uninitialized.
    if (st.gf && width > 0 && width != st.q_len) return false;
    const int noise_width = width > 0 ? width : st.q_len;
    const int active_a_step =
        (append_cap > 0 && append_cap < st.a_step) ? append_cap : st.a_step;
    // Rewind (prefix-cache restore / new shorter request): stale slots would
    // shadow live window positions, so rebuild from scratch.
    if (st.next_pos > committed) draft_kv_reset(st);

    const int win = std::min(committed, st.cap);
    const int lo  = std::max(committed - win, std::min(committed, std::max(0, min_valid_pos)));
    int64_t start = std::max<int64_t>(st.next_pos, lo);
    int n_new = (int)(committed - start);
    if (n_new > active_a_step) {
        if (!draft_kv_bulk_append(st, dw, backend, ring, (int)start, n_new)) {
            std::fprintf(stderr, "[draft-kv] bulk append failed\n");
            return false;
        }
        start = committed;
        n_new = 0;
    }

    // fold-in append inputs: real rows then trash-slot pads; then the noise
    // positions
    st.i32_hbuf.resize((size_t)active_a_step * 2 + (size_t)noise_width);
    int32_t * ap_pos  = st.i32_hbuf.data();
    int32_t * ap_rows = st.i32_hbuf.data() + active_a_step;
    int32_t * pq      = st.i32_hbuf.data() + 2 * active_a_step;
    for (int i = 0; i < active_a_step; i++) {
        if (i < n_new) {
            const int p = (int)start + i;
            ap_pos[i]  = p;
            ap_rows[i] = p % st.cap;
            st.slot_pos[(size_t)(p % st.cap)] = p;
        } else {
            ap_pos[i]  = 0;
            ap_rows[i] = st.trash_slot;
        }
    }
    if (n_new > 0) {
        void * be_stream = (!defer_sync && ring.device == ggml_backend_cuda_get_device_id(backend))
            ? ggml_backend_cuda_enter_stream(backend)
            : nullptr;
        const bool ok_feat = copy_feature_ring_range_to_tensor(
            ring, st.ap_feat, (int)start, n_new,
            /*sync=*/!defer_sync && be_stream == nullptr, be_stream);
        if (!ok_feat) {
            std::fprintf(stderr, "[draft-kv] feature copy failed\n");
            return false;
        }
    }
    auto upload = [&](ggml_tensor * t, const void * src, size_t bytes) {
        if (stage) {
            stage->set(backend, t, src, 0, bytes);
        } else {
            ggml_backend_tensor_set(t, src, 0, bytes);
        }
    };
    upload(st.ap_pos, ap_pos, sizeof(int32_t) * (size_t)active_a_step);
    upload(st.ap_rows, ap_rows, sizeof(int32_t) * (size_t)active_a_step);
    st.next_pos = committed;

    // noise positions (absolute); only leading noise_width entries are read
    // when the step runs narrower than st.q_len.
    for (int i = 0; i < noise_width; i++) pq[i] = committed + i;
    upload(st.pos_q, pq, sizeof(int32_t) * (size_t)noise_width);

    // masks: skip H2D copies completely when (lo, committed, noise_width) is
    // unchanged; otherwise update row-0 templates incrementally and upload
    // only the active noise_width rows (keeping F16_NEG_INF everywhere outside
    // active columns/rows).
    const bool masks_unchanged =
        st.mask_initialized &&
        n_new == 0 &&
        st.last_mask_lo == lo &&
        st.last_mask_hi == committed &&
        st.last_mask_width == noise_width;
    if (!masks_unchanged) {
        const size_t mask_elems = (size_t)st.kv_total * (size_t)noise_width;
        const size_t mask_bytes = sizeof(uint16_t) * mask_elems;
        const size_t row_bytes  = sizeof(uint16_t) * (size_t)st.kv_total;
        if (st.mask_full) {
            // Once the full-context ring is saturated (committed >= cap), every
            // ring slot [0..cap-1] stays F16_ZERO continuously, so if noise_width
            // is unchanged and mask_full was already uploaded, skip the 132 KB H2D.
            const bool full_ring_static =
                st.mask_full_uploaded &&
                st.mask_full_noise_width == noise_width &&
                st.mask_full_lo >= 0 &&
                (st.mask_full_hi - st.mask_full_lo) == st.cap &&
                (committed - lo) == st.cap;
            if (full_ring_static) {
                st.mask_full_lo = lo;
                st.mask_full_hi = committed;
            } else {
                const bool incremental =
                    st.mask_full_row0.size() == (size_t)st.kv_total &&
                    st.mask_full_lo >= 0 && lo >= st.mask_full_lo &&
                    committed >= st.mask_full_hi &&
                    (lo - st.mask_full_lo) + (committed - st.mask_full_hi) < st.cap / 2;
                if (incremental) {
                    for (int64_t p = st.mask_full_lo; p < lo; ++p) {
                        const int s = (int)(p % st.cap);
                        const int32_t cur = st.slot_pos[(size_t)s];
                        if (cur < lo || cur >= committed) st.mask_full_row0[(size_t)s] = F16_NEG_INF;
                    }
                    for (int64_t p = st.mask_full_hi; p < committed; ++p) {
                        const int s = (int)(p % st.cap);
                        const int32_t cur = st.slot_pos[(size_t)s];
                        if (cur >= lo && cur < committed) st.mask_full_row0[(size_t)s] = F16_ZERO;
                    }
                    if (st.mask_full_noise_width != noise_width) {
                        for (int j = 0; j < st.q_len; ++j) {
                            st.mask_full_row0[(size_t)(st.cap + j)] =
                                j < noise_width ? F16_ZERO : F16_NEG_INF;
                        }
                    }
                } else {
                    st.mask_full_row0.assign((size_t)st.kv_total, F16_NEG_INF);
                    for (int s = 0; s < st.cap; s++) {
                        const int32_t p = st.slot_pos[(size_t)s];
                        if (p >= lo && p < committed) st.mask_full_row0[(size_t)s] = F16_ZERO;
                    }
                    for (int j = 0; j < noise_width; j++) {
                        st.mask_full_row0[(size_t)(st.cap + j)] = F16_ZERO;
                    }
                }
                st.mask_full_lo = lo;
                st.mask_full_hi = committed;
                st.mask_full_noise_width = noise_width;

                void * pinned = stage ? stage->take(mask_bytes) : nullptr;
                if (pinned) {
                    uint16_t * dst = static_cast<uint16_t *>(pinned);
                    for (int q = 0; q < noise_width; ++q) {
                        std::memcpy(dst + (size_t)q * (size_t)st.kv_total,
                                    st.mask_full_row0.data(), row_bytes);
                    }
                    ggml_backend_tensor_set_async(backend, st.mask_full, pinned, 0, mask_bytes);
                } else {
                    st.mask_hbuf.resize(mask_elems);
                    for (int q = 0; q < noise_width; ++q) {
                        std::memcpy(st.mask_hbuf.data() + (size_t)q * (size_t)st.kv_total,
                                    st.mask_full_row0.data(), row_bytes);
                    }
                    ggml_backend_tensor_set(st.mask_full, st.mask_hbuf.data(), 0, mask_bytes);
                }
                st.mask_full_uploaded = true;
            }
        }
        if (st.mask_swa) {
            // The window is anchored at `committed` for ALL noise rows on purpose:
            // this replicates the legacy one-shot drafter graph, which windows the
            // ctx via a single view [ctx_len - swa_window, ctx_len) shared by every
            // query row. A per-row lower bound would change the trained drafter's
            // attention pattern (and measured acceptance).
            const int eff_win = (dw.swa_window > 0 && win > dw.swa_window)
                                    ? dw.swa_window : win;
            const int swa_lo = std::max(lo, committed - eff_win);
            const bool incremental =
                st.mask_swa_row0.size() == (size_t)st.kv_total &&
                st.mask_swa_lo >= 0 && swa_lo >= st.mask_swa_lo &&
                committed >= st.mask_swa_hi &&
                (swa_lo - st.mask_swa_lo) + (committed - st.mask_swa_hi) < st.cap / 2;
            if (incremental) {
                for (int64_t p = st.mask_swa_lo; p < swa_lo; ++p) {
                    const int s = (int)(p % st.cap);
                    const int32_t cur = st.slot_pos[(size_t)s];
                    if (cur < swa_lo || cur >= committed) st.mask_swa_row0[(size_t)s] = F16_NEG_INF;
                }
                for (int64_t p = st.mask_swa_hi; p < committed; ++p) {
                    const int s = (int)(p % st.cap);
                    const int32_t cur = st.slot_pos[(size_t)s];
                    if (cur >= swa_lo && cur < committed) st.mask_swa_row0[(size_t)s] = F16_ZERO;
                }
            } else {
                st.mask_swa_row0.assign((size_t)st.kv_total, F16_NEG_INF);
                for (int s = 0; s < st.cap; s++) {
                    const int32_t p = st.slot_pos[(size_t)s];
                    if (p >= swa_lo && p < committed) st.mask_swa_row0[(size_t)s] = F16_ZERO;
                }
            }
            st.mask_swa_lo = swa_lo;
            st.mask_swa_hi = committed;

            void * pinned = stage ? stage->take(mask_bytes) : nullptr;
            uint16_t * dst = pinned
                ? static_cast<uint16_t *>(pinned)
                : (st.mask_hbuf.resize(mask_elems), st.mask_hbuf.data());
            for (int q = 0; q < noise_width; ++q) {
                uint16_t * row = dst + (size_t)q * (size_t)st.kv_total;
                std::memcpy(row, st.mask_swa_row0.data(), row_bytes);
                if (dw.attn_causal) {
                    for (int j = 0; j <= q; ++j) row[st.cap + j] = F16_ZERO;
                } else {
                    // DFlash2 block-diffusion drafters are non-causal: every
                    // noise query sees the whole noise block.
                    for (int j = 0; j < noise_width; ++j) row[st.cap + j] = F16_ZERO;
                }
            }
            if (pinned) {
                ggml_backend_tensor_set_async(backend, st.mask_swa, pinned, 0, mask_bytes);
            } else {
                ggml_backend_tensor_set(st.mask_swa, dst, 0, mask_bytes);
            }
        }
        st.last_mask_lo = lo;
        st.last_mask_hi = committed;
        st.last_mask_width = noise_width;
        st.mask_initialized = true;
    }
    return true;
}

void draft_kv_batch_free(DraftKvBatchGraph & batch) {
    retire_cuda_graph_arena(batch.backend, batch.g_ctx, batch.meta_arena);
    if (batch.owns_galloc && batch.galloc) {
        ggml_gallocr_free(batch.galloc);
    }
    batch.galloc = nullptr;
    if (batch.g_ctx) {
        ggml_free(batch.g_ctx);
        batch.g_ctx = nullptr;
    }
    batch.gf = nullptr;
    batch.hidden_by_lane.clear();
    batch.owned_tensors.clear();
    batch.lane_states.clear();
    batch.meta_arena.clear();
    batch.n_lanes = 0;
    batch.q_len = 0;
    batch.a_step = 0;
    batch.backend = nullptr;
    batch.built_for = nullptr;
}

static bool draft_kv_batch_build(
        DraftKvBatchGraph & batch,
        const DraftWeights & dw,
        ggml_backend_t backend,
        const std::vector<DraftKvState *> & lane_states,
        int width,
        int append_cap) {
    if (!backend || lane_states.empty() || width <= 1 ||
        width > dw.block_size) {
        return false;
    }
    int active_a_step = 0;
    for (DraftKvState * state : lane_states) {
        if (!state || !state->mem_buf || width > state->q_len ||
            state->built_for != static_cast<const void *>(&dw)) {
            return false;
        }
        const int lane_a =
            (append_cap > 0 && append_cap < state->a_step)
                ? append_cap : state->a_step;
        if (active_a_step == 0) active_a_step = lane_a;
        else if (lane_a != active_a_step) return false;
    }

    ggml_gallocr_t external_galloc = (!batch.owns_galloc) ? batch.galloc : nullptr;
    draft_kv_batch_free(batch);
    const size_t graph_nodes_per_lane = std::max<size_t>(
        768, static_cast<size_t>(std::max(1, dw.n_layer)) * 96);
    constexpr size_t shared_graph_nodes = 1024;
    const size_t n_lanes_size = lane_states.size();
    if (n_lanes_size >
        (static_cast<size_t>(std::numeric_limits<int>::max()) -
            shared_graph_nodes) /
            graph_nodes_per_lane) {
        return false;
    }
    const int n_lanes = static_cast<int>(n_lanes_size);
    const size_t graph_capacity =
        graph_nodes_per_lane * n_lanes_size + shared_graph_nodes;
    if (graph_capacity > std::numeric_limits<size_t>::max() / 2) {
        return false;
    }
    const size_t tensor_capacity = 2 * graph_capacity;
    const size_t tensor_overhead = ggml_tensor_overhead();
    if (tensor_overhead != 0 &&
        tensor_capacity >
            std::numeric_limits<size_t>::max() / tensor_overhead) {
        return false;
    }
    const size_t tensor_bytes = tensor_capacity * tensor_overhead;
    const size_t graph_bytes =
        ggml_graph_overhead_custom(graph_capacity, false);
    if (tensor_bytes >
        std::numeric_limits<size_t>::max() - graph_bytes) {
        return false;
    }
    const size_t arena_size = graph_bytes + tensor_bytes;
    batch.meta_arena.resize(arena_size);
    ggml_init_params params{};
    params.mem_size = batch.meta_arena.size();
    params.mem_buffer = batch.meta_arena.data();
    params.no_alloc = true;
    batch.g_ctx = ggml_init(params);
    if (!batch.g_ctx) {
        draft_kv_batch_free(batch);
        return false;
    }
    batch.gf = ggml_new_graph_custom(
        batch.g_ctx, graph_capacity, false);

    batch.hidden_by_lane.reserve(static_cast<size_t>(n_lanes));
    std::vector<DraftKvAppendLane> append_lanes;
    append_lanes.reserve(n_lanes_size);
    std::vector<DraftKvLaneInputs> lanes;
    lanes.reserve(n_lanes_size);
    for (DraftKvState * state : lane_states) {
        ggml_tensor * ap_feat = state->ap_feat;
        ggml_tensor * ap_pos  = state->ap_pos;
        ggml_tensor * ap_rows = state->ap_rows;
        if (active_a_step < state->a_step) {
            ap_feat = ggml_view_2d(batch.g_ctx, state->ap_feat,
                                   state->ap_feat->ne[0], active_a_step,
                                   state->ap_feat->nb[1], 0);
            ap_pos  = ggml_view_1d(batch.g_ctx, state->ap_pos, active_a_step, 0);
            ap_rows = ggml_view_1d(batch.g_ctx, state->ap_rows, active_a_step, 0);
        }
        append_lanes.push_back({&state->cache, ap_feat, ap_pos, ap_rows});

        DraftKvStepInputs step{};
        step.noise_embed = state->inp_embed;
        step.positions_q = state->pos_q;
        step.noise_rows = state->noise_rows;
        step.mask_full = state->mask_full;
        step.mask_swa = state->mask_swa;
        if (width < state->q_len) {
            const auto leading_rows = [&](ggml_tensor * t) -> ggml_tensor * {
                return t ? ggml_view_2d(batch.g_ctx, t, t->ne[0], width,
                                        t->nb[1], 0)
                         : nullptr;
            };
            step.noise_embed = leading_rows(state->inp_embed);
            step.positions_q =
                ggml_view_1d(batch.g_ctx, state->pos_q, width, 0);
            step.noise_rows =
                ggml_view_1d(batch.g_ctx, state->noise_rows, width, 0);
            step.mask_full = leading_rows(state->mask_full);
            step.mask_swa = leading_rows(state->mask_swa);
        }
        lanes.push_back({&state->cache, step});
    }

    if (!build_draft_kv_appends(
            batch.g_ctx, batch.gf, dw, append_lanes)) {
        draft_kv_batch_free(batch);
        return false;
    }
    const std::vector<DraftGraphOutputs> outputs = build_draft_kv_steps(
        batch.g_ctx, batch.gf, dw, lanes, width);
    if (outputs.size() != lane_states.size()) {
        draft_kv_batch_free(batch);
        return false;
    }
    for (const DraftGraphOutputs & output : outputs) {
        if (!output.hidden_states) {
            draft_kv_batch_free(batch);
            return false;
        }
        ggml_set_output(output.hidden_states);
        ggml_build_forward_expand(batch.gf, output.hidden_states);
        batch.hidden_by_lane.push_back(output.hidden_states);
    }

    if (ggml_used_mem(batch.g_ctx) > batch.meta_arena.size() ||
        ggml_graph_n_nodes(batch.gf) > static_cast<int>(graph_capacity)) {
        draft_kv_batch_free(batch);
        return false;
    }

    bool alloc_ok = false;
    if (external_galloc) {
        batch.galloc = external_galloc;
        collect_graph_owned_tensors(batch.gf, batch.owned_tensors);
        alloc_ok = rebind_shared_graph(
            batch.galloc, batch.gf, batch.owned_tensors);
    } else {
        batch.owns_galloc = true;
        batch.galloc =
            ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        alloc_ok = batch.galloc &&
            ggml_gallocr_alloc_graph(batch.galloc, batch.gf);
    }
    if (!alloc_ok) {
        std::fprintf(stderr,
            "[draft-kv-batch] graph alloc failed lanes=%d\n", n_lanes);
        draft_kv_batch_free(batch);
        return false;
    }

    batch.n_lanes = n_lanes;
    batch.q_len = width;
    batch.a_step = active_a_step;
    batch.built_for = &dw;
    batch.backend = backend;
    if (batch.gf) {
        batch.gf->uid = ggml_graph_next_uid();
    }
    batch.lane_states = lane_states;
    std::fprintf(stderr,
        "[draft-kv-batch] packed backbone ready lanes=%d q_len=%d a_step=%d "
        "metadata=%.1f MiB compute=%.1f MiB\n",
        n_lanes, width, active_a_step,
        static_cast<double>(batch.meta_arena.size()) /
            (1024.0 * 1024.0),
        static_cast<double>(ggml_gallocr_get_buffer_size(batch.galloc, 0)) /
            (1024.0 * 1024.0));
    return true;
}

bool draft_kv_batch_reusable(
        const DraftKvBatchGraph & batch,
        const DraftWeights & dw,
        ggml_backend_t backend,
        const std::vector<DraftKvState *> & lane_states,
        int width,
        int append_cap) {
    if (lane_states.empty() || !lane_states.front()) return false;
    const int q_len = width > 0 ? width : dw.block_size;
    const int a_step = lane_states.front()->a_step;
    const int active_a_step = append_cap > 0 && append_cap < a_step ? append_cap : a_step;
    return batch.gf && batch.built_for == static_cast<const void *>(&dw) &&
           batch.backend == backend && batch.lane_states == lane_states &&
           batch.q_len == q_len && batch.a_step == active_a_step;
}

bool draft_kv_batch_compute_device(
        DraftKvBatchGraph & batch,
        const DraftWeights & dw,
        ggml_backend_t backend,
        const std::vector<DraftKvState *> & lane_states,
        int width,
        int append_cap) {
    if (lane_states.empty()) return false;
    const int q_len = width > 0 ? width : dw.block_size;
    if (!draft_kv_batch_reusable(batch, dw, backend, lane_states, width, append_cap) &&
        !draft_kv_batch_build(
            batch, dw, backend, lane_states, q_len, append_cap)) {
        return false;
    }
    if (ggml_backend_graph_compute(backend, batch.gf) !=
        GGML_STATUS_SUCCESS) {
        std::fprintf(stderr,
            "[draft-kv-batch] graph compute failed lanes=%d\n",
            batch.n_lanes);
        return false;
    }
    return true;
}

bool draft_kv_batch_compute(
        DraftKvBatchGraph & batch,
        const DraftWeights & dw,
        ggml_backend_t backend,
        const std::vector<DraftKvState *> & lane_states,
        std::vector<std::vector<float>> & hidden_by_lane,
        int width,
        int append_cap) {
    hidden_by_lane.clear();
    if (!draft_kv_batch_compute_device(
            batch, dw, backend, lane_states, width, append_cap)) {
        return false;
    }

    const size_t elements =
        static_cast<size_t>(dw.n_embd) * static_cast<size_t>(batch.q_len);
    hidden_by_lane.assign(
        static_cast<size_t>(batch.n_lanes),
        std::vector<float>(elements));
    for (int lane = 0; lane < batch.n_lanes; ++lane) {
        ggml_backend_tensor_get_async(
            backend, batch.hidden_by_lane[static_cast<size_t>(lane)],
            hidden_by_lane[static_cast<size_t>(lane)].data(), 0,
            sizeof(float) * elements);
    }
    ggml_backend_synchronize(backend);
    return true;
}

DraftKvBatchGraphCache::DraftKvBatchGraphCache(size_t capacity)
    : cap_(capacity) {}

DraftKvBatchGraphCache::~DraftKvBatchGraphCache() {
    release_all();
}

DraftKvBatchGraphCache::DraftKvBatchGraphCache(
        DraftKvBatchGraphCache && other) noexcept
    : cap_(other.cap_),
      shared_galloc_(other.shared_galloc_),
      shared_buft_(other.shared_buft_),
      active_entry_(other.active_entry_),
      entries_(std::move(other.entries_)) {
    other.shared_galloc_ = nullptr;
    other.shared_buft_ = nullptr;
    other.active_entry_ = nullptr;
}

DraftKvBatchGraphCache & DraftKvBatchGraphCache::operator=(
        DraftKvBatchGraphCache && other) noexcept {
    if (this != &other) {
        release_all();
        cap_ = other.cap_;
        shared_galloc_ = other.shared_galloc_;
        shared_buft_ = other.shared_buft_;
        active_entry_ = other.active_entry_;
        entries_ = std::move(other.entries_);
        other.shared_galloc_ = nullptr;
        other.shared_buft_ = nullptr;
        other.active_entry_ = nullptr;
    }
    return *this;
}

void DraftKvBatchGraphCache::release_all() {
    active_entry_ = nullptr;
    for (Entry & entry : entries_) {
        draft_kv_batch_free(entry.batch);
    }
    entries_.clear();
    if (shared_galloc_) {
        ggml_gallocr_free(shared_galloc_);
        shared_galloc_ = nullptr;
    }
    shared_buft_ = nullptr;
}

size_t DraftKvBatchGraphCache::size() const {
    return entries_.size();
}

size_t DraftKvBatchGraphCache::capacity() const {
    return cap_;
}

void DraftKvBatchGraphCache::set_capacity(size_t cap) {
    cap_ = cap;
    if (cap_ == 0) {
        release_all();
        return;
    }
    while (entries_.size() > cap_) {
        if (active_entry_ == &entries_.back()) {
            active_entry_ = nullptr;
        }
        draft_kv_batch_free(entries_.back().batch);
        entries_.pop_back();
    }
}

DraftKvBatchGraph * DraftKvBatchGraphCache::acquire_and_compute(
        const DraftWeights & dw,
        ggml_backend_t backend,
        const std::vector<DraftKvState *> & states,
        int width,
        int a_step) {
    if (!backend || states.empty() || cap_ == 0) {
        return nullptr;
    }
    ggml_backend_buffer_type_t buft =
        ggml_backend_get_default_buffer_type(backend);
    if (!buft) return nullptr;
    if (shared_galloc_ && shared_buft_ != buft) {
        release_all();
    }
    if (!shared_galloc_) {
        shared_galloc_ = ggml_gallocr_new(buft);
        if (!shared_galloc_) return nullptr;
        shared_buft_ = buft;
    }

    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (draft_kv_batch_reusable(
                it->batch, dw, backend, states, width, a_step)) {
            if (it != entries_.begin()) {
                entries_.splice(entries_.begin(), entries_, it);
            }
            Entry & entry = entries_.front();
            entry.batch.owns_galloc = false;
            entry.batch.galloc = shared_galloc_;
            if (&entry != active_entry_) {
                active_entry_ = nullptr;
                bool pointers_changed = false;
                bool ok = rebind_shared_graph(
                    shared_galloc_, entry.batch.gf, entry.batch.owned_tensors,
                    &pointers_changed);
                while (!ok && entries_.size() > 1) {
                    draft_kv_batch_free(entries_.back().batch);
                    entries_.pop_back();
                    ok = rebind_shared_graph(
                        shared_galloc_, entry.batch.gf, entry.batch.owned_tensors,
                        &pointers_changed);
                }
                if (!ok) {
                    draft_kv_batch_free(entry.batch);
                    entries_.pop_front();
                    return nullptr;
                }
                if (pointers_changed && entry.batch.gf && entry.batch.gf->uid != 0) {
                    entry.batch.gf->uid = ggml_graph_next_uid();
                }
                active_entry_ = &entry;
            }
            if (ggml_backend_graph_compute(backend, entry.batch.gf) !=
                GGML_STATUS_SUCCESS) {
                std::fprintf(stderr,
                    "[draft-kv-batch] graph compute failed lanes=%d\n",
                    entry.batch.n_lanes);
                return nullptr;
            }
            return &entry.batch;
        }
    }

    while (entries_.size() >= cap_) {
        if (active_entry_ == &entries_.back()) {
            active_entry_ = nullptr;
        }
        draft_kv_batch_free(entries_.back().batch);
        entries_.pop_back();
    }

    entries_.emplace_front();
    Entry & entry = entries_.front();
    const int q_len = width > 0 ? width : dw.block_size;
    active_entry_ = nullptr;
    entry.batch.owns_galloc = false;
    entry.batch.galloc = shared_galloc_;
    bool built = draft_kv_batch_build(
        entry.batch, dw, backend, states, q_len, a_step);
    while (!built && entries_.size() > 1) {
        draft_kv_batch_free(entries_.back().batch);
        entries_.pop_back();
        entry.batch.owns_galloc = false;
        entry.batch.galloc = shared_galloc_;
        built = draft_kv_batch_build(
            entry.batch, dw, backend, states, q_len, a_step);
    }
    if (!built) {
        active_entry_ = nullptr;
        draft_kv_batch_free(entry.batch);
        entries_.pop_front();
        return nullptr;
    }

    active_entry_ = &entry;
    if (ggml_backend_graph_compute(backend, entry.batch.gf) !=
        GGML_STATUS_SUCCESS) {
        std::fprintf(stderr,
            "[draft-kv-batch] graph compute failed lanes=%d\n",
            entry.batch.n_lanes);
        return nullptr;
    }
    return &entry.batch;
}

}  // namespace luce::common
