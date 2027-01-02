#include "inkling2_cache.h"

#include "common/parallel_upload.h"
#include "common/pinned_transfer.h"
#include "common/step_graph.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <utility>

namespace luce::common {

void free_inkling2_workspace(Inkling2GraphWorkspace & ws,
                             ggml_backend_t target_backend,
                             ggml_backend_t expert_backend) {
    const bool had_sched = (ws.sched != nullptr);
    if (ws.sample_alloc) { ggml_gallocr_free(ws.sample_alloc); ws.sample_alloc = nullptr; }
    if (ws.sample_ctx)   { retire_cuda_graph_arena(target_backend, ws.sample_ctx, nullptr, 0); ggml_free(ws.sample_ctx); ws.sample_ctx = nullptr; }
    ws.sample_gf = nullptr;
    ws.sample_logits = nullptr;
    ws.sample_cands = nullptr;
    if (ws.sched) { ggml_backend_sched_free(ws.sched); ws.sched = nullptr; }
    if (ws.alloc) { ggml_gallocr_free(ws.alloc); ws.alloc = nullptr; }
    if (ws.ctx) {
        retire_cuda_graph_arena(target_backend, ws.ctx, nullptr, 0);
        if (had_sched && expert_backend && expert_backend != target_backend) {
            retire_cuda_graph_arena(expert_backend, ws.ctx, nullptr, 0);
        }
        ggml_free(ws.ctx);
        ws.ctx = nullptr;
    }
    ws.gf = nullptr;
    ws.built = false;
    ws.inp_tokens = nullptr;
    ws.inp_pos = nullptr;
    ws.inp_meta = nullptr;
    ws.inp_meta_l = nullptr;
    ws.inp_pos_r = nullptr;
    ws.inp_meta_r = nullptr;
    ws.local_saturated = false;
    ws.logits = nullptr;
    ws.greedy = nullptr;
    ws.taps_out = nullptr;
    ws.expert_nodes.clear();
}

static void free_dspark_workspace(Inkling2DSparkWorkspace & ws, ggml_backend_t target_backend) {
    for (auto & sl : ws.store) {
        if (sl.alloc) { ggml_gallocr_free(sl.alloc); sl.alloc = nullptr; }
        if (sl.ctx)   { retire_cuda_graph_arena(target_backend, sl.ctx, nullptr, 0); ggml_free(sl.ctx); sl.ctx = nullptr; }
        sl.gf = nullptr; sl.taps = nullptr; sl.pos = nullptr; sl.built = false;
    }
    for (auto & ds : ws.draft_slots) {
        if (ds.alloc_draft) { ggml_gallocr_free(ds.alloc_draft); ds.alloc_draft = nullptr; }
        if (ds.ctx_draft)   { retire_cuda_graph_arena(target_backend, ds.ctx_draft, nullptr, 0); ggml_free(ds.ctx_draft); ds.ctx_draft = nullptr; }
        ds.gf_draft = nullptr;
        ds.draft_compact = false;
        ds.draft_built = false;
    }
    for (auto & ss : ws.stoch_slots) {
        for (auto & sg : ss.steps) {
            if (sg.alloc) { ggml_gallocr_free(sg.alloc); sg.alloc = nullptr; }
            if (sg.ctx)   { retire_cuda_graph_arena(target_backend, sg.ctx, nullptr, 0); ggml_free(sg.ctx); sg.ctx = nullptr; }
            sg.gf = nullptr; sg.prev_tok = nullptr; sg.base_ref = nullptr; sg.ctx_ref = nullptr; sg.cands = nullptr;
        }
        if (ss.buf_state) { ggml_backend_buffer_free(ss.buf_state); ss.buf_state = nullptr; }
        if (ss.ctx_state) { ggml_free(ss.ctx_state); ss.ctx_state = nullptr; }
        ss.state_buf[0] = nullptr; ss.state_buf[1] = nullptr;
        if (ss.alloc_pref) { ggml_gallocr_free(ss.alloc_pref); ss.alloc_pref = nullptr; }
        if (ss.ctx_pref)   { retire_cuda_graph_arena(target_backend, ss.ctx_pref, nullptr, 0); ggml_free(ss.ctx_pref); ss.ctx_pref = nullptr; }
        ss.gf_pref = nullptr; ss.base_logits = nullptr; ss.rnn_ctx = nullptr;
        ss.kv_span = 0; ss.n_spec = 0; ss.temp = 0.0f; ss.compact = false; ss.built = false;
    }
    if (ws.alloc_rb)    { ggml_gallocr_free(ws.alloc_rb); ws.alloc_rb = nullptr; }
    if (ws.ctx_rb)      { retire_cuda_graph_arena(target_backend, ws.ctx_rb, nullptr, 0); ggml_free(ws.ctx_rb); ws.ctx_rb = nullptr; }
    ws.gf_rb = nullptr;
    ws.rb_built = false;
}

static void free_tree_cache(Inkling2TreeCache & tc,
                            ggml_backend_t target_backend,
                            ggml_backend_t expert_backend) {
    for (auto & kv : tc.phase_graphs) {
        auto & g = kv.second;
        const bool had_sched = (g.sched != nullptr);
        if (g.sample_alloc) { ggml_gallocr_free(g.sample_alloc); g.sample_alloc = nullptr; }
        if (g.sample_ctx)   { ggml_free(g.sample_ctx); g.sample_ctx = nullptr; }
        g.sample_gf = nullptr;
        g.sample_logits = nullptr;
        g.sample_cands = nullptr;
        if (g.sched) { ggml_backend_sched_free(g.sched); g.sched = nullptr; }
        if (g.alloc) { ggml_gallocr_free(g.alloc); g.alloc = nullptr; }
        if (g.ctx) {
            retire_cuda_graph_arena(target_backend, g.ctx, nullptr, 0);
            if (had_sched && expert_backend && expert_backend != target_backend) {
                retire_cuda_graph_arena(expert_backend, g.ctx, nullptr, 0);
            }
            ggml_free(g.ctx);
            g.ctx = nullptr;
        }
    }
    tc.phase_graphs.clear();
    for (auto & kv : tc.draft_graphs) {
        auto & g = kv.second;
        if (g.alloc) { ggml_gallocr_free(g.alloc); g.alloc = nullptr; }
        if (g.ctx)   { retire_cuda_graph_arena(target_backend, g.ctx, nullptr, 0); ggml_free(g.ctx); g.ctx = nullptr; }
    }
    tc.draft_graphs.clear();
    if (tc.commit_graph.alloc) { ggml_gallocr_free(tc.commit_graph.alloc); tc.commit_graph.alloc = nullptr; }
    if (tc.commit_graph.ctx)   { retire_cuda_graph_arena(target_backend, tc.commit_graph.ctx, nullptr, 0); ggml_free(tc.commit_graph.ctx); tc.commit_graph.ctx = nullptr; }
    tc.commit_graph.gf = nullptr;
    tc.commit_graph.built = false;
    for (auto & g : tc.prefix_store_graphs) {
        if (g.alloc) { ggml_gallocr_free(g.alloc); g.alloc = nullptr; }
        if (g.ctx)   { retire_cuda_graph_arena(target_backend, g.ctx, nullptr, 0); ggml_free(g.ctx); g.ctx = nullptr; }
        g.gf = nullptr;
        g.built = false;
    }
    if (tc.alias_ctx) { ggml_free(tc.alias_ctx); tc.alias_ctx = nullptr; }
    tc.planes.clear();
    tc.prefix_k.clear();
    tc.prefix_v.clear();
    tc.tree_k.clear();
    tc.tree_v.clear();
    tc.prefix_conv.clear();
    tc.tree_conv.clear();
    tc.pre_blocks.clear();
    tc.core_blocks.clear();
    tc.pre_partial = nullptr;
    tc.pre_tap = nullptr;
    tc.core_partial = nullptr;
    tc.core_taps = {};
    tc.node_features = nullptr;
    tc.draft_k.clear();
    tc.draft_v.clear();
    tc.draft_cap = 0;
    tc.prefix_len = 0;
    tc.n_seq_slots = 1;
    tc.is_slot_view = false;
    tc.active = false;
}

bool create_inkling2_cache(ggml_backend_t target_backend,
                           ggml_backend_t expert_backend,
                           const Inkling2Weights & w,
                           int max_ctx,
                           int max_chunk,
                           ggml_type kv_type,
                           Inkling2Cache & out,
                           std::string & error,
                           int fixed_remote_split_pos,
                           size_t extra_target_reserve,
                           int n_seq_slots) {
    free_inkling2_cache(out);
    out.target_backend = target_backend;
    out.expert_backend = expert_backend;
    n_seq_slots = std::max(1, n_seq_slots);
    out.max_ctx = std::max(2048, max_ctx);
    out.kv_type = (kv_type == GGML_TYPE_F16 || kv_type == GGML_TYPE_Q8_0) ? kv_type : GGML_TYPE_Q8_0;
    // SWA ring capacity: must hold at least swa_window + max_chunk + verify slack without overwrite
    const int64_t swa_cap64 =
        (int64_t) w.swa_window + (int64_t) std::max(max_chunk, 1536) + (int64_t) kInkling2MaxVerify;
    if (swa_cap64 <= 0 || swa_cap64 > INT_MAX) {
        error = "inkling2 cache: chunk size overflows sliding-window capacity";
        return false;
    }
    out.swa_cap = (int) swa_cap64;
    out.cur_pos = 0;
    out.dspark_ctx_pos = 0;

    // Check whether global KV fits on target_backend or should split with expert_backend (Strix Halo).
    // When fixed_remote_split_pos >= 0 (reinstate), replay the exact split boundary frozen at first load.
    const int n_global = (int) w.global_slots.size();
    const size_t kv_row_bytes = ggml_row_size(out.kv_type, w.head_dim);
    const size_t global_bytes_per_tok = (size_t) n_global * 2 * w.n_head_kv * kv_row_bytes;

    out.remote_backend = nullptr;
    out.split_cpu = expert_backend ? ggml_backend_cpu_init() : nullptr;
    out.remote_split_pos = 0;
    out.remote_cap = 0;
    out.global_local_cap = out.max_ctx;

    const bool is_2dsd = (w.draft_mode == Inkling2DraftMode::TwoDSD && w.twodsd.loaded);

    if (!is_2dsd && expert_backend && n_global > 0) {
        if (fixed_remote_split_pos >= 0) {
            if (fixed_remote_split_pos > 0 && fixed_remote_split_pos < out.max_ctx) {
                out.remote_backend = expert_backend;
                out.remote_split_pos = fixed_remote_split_pos;
                out.global_local_cap = fixed_remote_split_pos;
                out.remote_cap = out.max_ctx - fixed_remote_split_pos;
            }
        } else {
            const int tgpu = ggml_backend_cuda_get_device_id(target_backend);
            size_t tfree = 0, ttotal = 0;
            ggml_backend_cuda_get_device_memory(tgpu, &tfree, &ttotal);
            const size_t need_global = (size_t) out.max_ctx * global_bytes_per_tok;
            const size_t dspark_need = w.dspark.loaded
                ? (((size_t) out.max_ctx + (size_t) w.dspark.block_size + 16u) *
                   (size_t) w.dspark.n_layer * 2 * w.dspark.n_head_kv * w.dspark.head_dim * sizeof(uint16_t))
                : 0;
            // Leave >= 4.5 GiB headroom on target for graph workspaces, wavefront prefill, activations,
            // SWA & conv states, plus the target-resident DSpark KV cache and any resident PFlash drafter.
            const size_t reserve = ((size_t) 9 << 29) + extra_target_reserve + dspark_need;
            if (tfree <= reserve || need_global > tfree - reserve) {
                const size_t local_budget = tfree > reserve ? (tfree - reserve) : 0;
                int local_toks = (int) std::min<size_t>(
                    out.max_ctx,
                    std::max<size_t>(4096, local_budget / std::max<size_t>(1, global_bytes_per_tok)));
                local_toks = (local_toks / 256) * 256;
                if (local_toks < out.max_ctx) {
                    out.remote_backend = expert_backend;
                    out.remote_split_pos = local_toks;
                    out.global_local_cap = local_toks;
                    out.remote_cap = out.max_ctx - local_toks;
                    std::fprintf(stderr,
                        "[inkling2] Split-KV Global Attention enabled: Target=[0, %d) (%.2f GiB), Remote=[%d, %d) (%.2f GiB)\n",
                        out.global_local_cap, (double) out.global_local_cap * global_bytes_per_tok / 1073741824.0,
                        out.remote_split_pos, out.max_ctx, (double) out.remote_cap * global_bytes_per_tok / 1073741824.0);
                }
            }
        }
    }
    const int n_slots = w.n_layer_eff;

    if (is_2dsd) {
        // 60-plane contiguous target prefix + tree scratch + per-node pools (ZERO duplicate KV!).
        // When n_seq_slots > 1, each tensor's outermost dimension scales by n_seq_slots so every
        // sequence slot `s` is a 100% contiguous slice (for zero-copy prefill/commit/draft views)
        // AND all slots share ONE batched Prelude/Core/Coda target pass via plane_eff = s*P + p.
        auto & tc = out.tree;
        tc.active = true;
        tc.is_slot_view = false;
        tc.n_seq_slots = n_seq_slots;
        tc.max_nodes = kInkling2TwoDSDMaxNodes;
        tc.n_depths = w.n_passes; // 3 readout depths {1, 2, 3}
        tc.prefix_len = 0;
        const int S = tc.max_nodes + 1; // last slot = scratch padding

        int pre_n_blk = 0;
        for (int ip = 0; ip < w.core_start; ++ip) {
            if (ip % w.attn_res_block == 0) ++pre_n_blk;
        }
        int core_n_blk = 0;
        for (int ip = w.core_start; ip < w.core_end; ++ip) {
            if (ip % w.attn_res_block == 0) ++core_n_blk;
        }

        const size_t n_tensors = (size_t) w.n_layer_phys * 6 + (size_t) pre_n_blk + (size_t) core_n_blk + 16;
        struct ggml_init_params gp = { n_tensors * ggml_tensor_overhead() + 8192, nullptr, true };
        out.ctx = ggml_init(gp);
        if (!out.ctx) {
            error = "inkling2_cache: ggml_init failed for 2DSD tree cache";
            return false;
        }

        tc.planes.resize(w.n_layer_phys, 1);
        tc.prefix_k.resize(w.n_layer_phys, nullptr);
        tc.prefix_v.resize(w.n_layer_phys, nullptr);
        tc.tree_k.resize(w.n_layer_phys, nullptr);
        tc.tree_v.resize(w.n_layer_phys, nullptr);
        tc.prefix_conv.resize(w.n_layer_phys, nullptr);
        tc.tree_conv.resize(w.n_layer_phys, nullptr);

        for (int ip = 0; ip < w.n_layer_phys; ++ip) {
            const int P = (ip < w.core_start) ? 1 : (ip < w.core_end ? w.n_passes : tc.n_depths);
            const int P_tot = P * n_seq_slots;
            tc.planes[ip] = P;
            const bool is_swa = w.layers[ip].is_swa;
            const int cap = is_swa ? out.swa_cap : out.max_ctx;
            tc.prefix_k[ip]    = ggml_new_tensor_4d(out.ctx, out.kv_type, w.head_dim, cap, w.n_head_kv, P_tot);
            tc.prefix_v[ip]    = ggml_new_tensor_4d(out.ctx, out.kv_type, w.head_dim, cap, w.n_head_kv, P_tot);
            tc.tree_k[ip]      = ggml_new_tensor_4d(out.ctx, out.kv_type, w.head_dim, S,   w.n_head_kv, P_tot);
            tc.tree_v[ip]      = ggml_new_tensor_4d(out.ctx, out.kv_type, w.head_dim, S,   w.n_head_kv, P_tot);
            tc.prefix_conv[ip] = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, w.sconv_kernel - 1, w.sconv_channels, P_tot);
            tc.tree_conv[ip]   = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, w.sconv_channels, S, P_tot);
        }

        tc.pre_blocks.resize(pre_n_blk, nullptr);
        for (int b = 0; b < pre_n_blk; ++b) {
            tc.pre_blocks[b] = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, w.n_embd, (int64_t) S * n_seq_slots);
        }
        tc.pre_partial = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, w.n_embd, (int64_t) S * n_seq_slots);
        tc.pre_tap     = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, w.n_embd, (int64_t) S * n_seq_slots);

        tc.core_blocks.resize(core_n_blk, nullptr);
        for (int b = 0; b < core_n_blk; ++b) {
            tc.core_blocks[b] = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, w.n_embd, (int64_t) S * w.n_passes * n_seq_slots);
        }
        tc.core_partial = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, w.n_embd, (int64_t) S * w.n_passes * n_seq_slots);
        for (int ti = 0; ti < 3; ++ti) {
            tc.core_taps[ti] = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, w.n_embd, (int64_t) S * w.n_passes * n_seq_slots);
        }
        tc.node_features = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F16, 5 * w.n_embd, (int64_t) S * tc.n_depths * n_seq_slots);
        out.last_taps_dev = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, w.n_embd, 4, 1);

        out.buf = ggml_backend_alloc_ctx_tensors(out.ctx, target_backend);
        if (!out.buf) {
            error = "inkling2_cache: failed to allocate 2DSD 60-plane + tree cache buffer";
            free_inkling2_cache(out);
            return false;
        }

        // Disable Split-KV remote pool in 2DSD v1 (all 60 planes live on target GPU).
        out.remote_backend = nullptr;
        out.remote_split_pos = 0;
        out.remote_cap = 0;
        out.global_local_cap = out.max_ctx;

        // Zero-copy alias legacy 48-slot k_cache/v_cache/conv_state into tree.prefix_* (slot 0)
        // so warm_up() and single-slot AR fallback use the exact same physical buffer with 0 extra VRAM.
        {
            struct ggml_init_params agp = { ((size_t) n_slots * 3 + 8) * ggml_tensor_overhead() + 4096, nullptr, true };
            tc.alias_ctx = ggml_init(agp);
            out.k_cache.resize(n_slots, nullptr);
            out.v_cache.resize(n_slots, nullptr);
            out.conv_state.resize(n_slots, nullptr);
            out.conv_ring.assign(n_slots, nullptr);
            for (const auto & vi : w.schedule) {
                const int il = vi.slot;
                const int ip = vi.phys;
                const int plane = (ip < w.core_start) ? 0 : (ip < w.core_end ? vi.pass : (tc.n_depths - 1));
                ggml_tensor * pk = tc.prefix_k[ip];
                ggml_tensor * pv = tc.prefix_v[ip];
                ggml_tensor * pc = tc.prefix_conv[ip];
                out.k_cache[il] = ggml_new_tensor_3d(tc.alias_ctx, out.kv_type, w.head_dim, pk->ne[1], w.n_head_kv);
                out.k_cache[il]->data   = (char *) pk->data + (size_t) plane * pk->nb[3];
                out.k_cache[il]->buffer = pk->buffer;
                out.v_cache[il] = ggml_new_tensor_3d(tc.alias_ctx, out.kv_type, w.head_dim, pv->ne[1], w.n_head_kv);
                out.v_cache[il]->data   = (char *) pv->data + (size_t) plane * pv->nb[3];
                out.v_cache[il]->buffer = pv->buffer;
                out.conv_state[il] = ggml_new_tensor_2d(tc.alias_ctx, GGML_TYPE_F32, w.sconv_kernel - 1, w.sconv_channels);
                out.conv_state[il]->data   = (char *) pc->data + (size_t) plane * pc->nb[2];
                out.conv_state[il]->buffer = pc->buffer;
            }
        }

        // Allocate 5-layer loop-context drafter prefix KV cache (slack = 256 for multi-leaf span + block)
        const int d_layers = w.twodsd.n_layer;
        tc.draft_cap = out.max_ctx + 256;
        struct ggml_init_params dgp = { ((size_t) d_layers * 2 + 4) * ggml_tensor_overhead() + 1024, nullptr, true };
        out.dspark_kv_ctx = ggml_init(dgp);
        tc.draft_k.resize(d_layers, nullptr);
        tc.draft_v.resize(d_layers, nullptr);
        for (int i = 0; i < d_layers; ++i) {
            if (n_seq_slots > 1) {
                tc.draft_k[i] = ggml_new_tensor_4d(out.dspark_kv_ctx, GGML_TYPE_F16, w.twodsd.head_dim, tc.draft_cap, w.twodsd.n_head_kv, n_seq_slots);
                tc.draft_v[i] = ggml_new_tensor_4d(out.dspark_kv_ctx, GGML_TYPE_F16, w.twodsd.head_dim, tc.draft_cap, w.twodsd.n_head_kv, n_seq_slots);
            } else {
                tc.draft_k[i] = ggml_new_tensor_3d(out.dspark_kv_ctx, GGML_TYPE_F16, w.twodsd.head_dim, tc.draft_cap, w.twodsd.n_head_kv);
                tc.draft_v[i] = ggml_new_tensor_3d(out.dspark_kv_ctx, GGML_TYPE_F16, w.twodsd.head_dim, tc.draft_cap, w.twodsd.n_head_kv);
            }
        }
        out.dspark_kv_buf = ggml_backend_alloc_ctx_tensors(out.dspark_kv_ctx, target_backend);
        if (!out.dspark_kv_buf) {
            error = "inkling2_cache: failed to allocate 2DSD 5-layer drafter KV cache";
            free_inkling2_cache(out);
            return false;
        }
    } else {
        const size_t n_tensors = (size_t) n_slots * 4 + 8;
        struct ggml_init_params gp = { n_tensors * ggml_tensor_overhead() + 4096, nullptr, true };
        out.ctx = ggml_init(gp);
        if (!out.ctx) {
            error = "inkling2_cache: ggml_init failed";
            return false;
        }

        out.k_cache.resize(n_slots, nullptr);
        out.v_cache.resize(n_slots, nullptr);
        out.conv_state.resize(n_slots, nullptr);
        out.conv_ring.resize(n_slots, nullptr);

        for (int il = 0; il < n_slots; ++il) {
            const int ip = w.phys_layer_for_slot(il);
            const bool is_swa = w.layers[ip].is_swa;
            const int cap = is_swa ? out.swa_cap : out.global_local_cap;
            out.k_cache[il] = ggml_new_tensor_3d(out.ctx, out.kv_type, w.head_dim, cap, w.n_head_kv);
            out.v_cache[il] = ggml_new_tensor_3d(out.ctx, out.kv_type, w.head_dim, cap, w.n_head_kv);
            out.conv_state[il] = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, w.sconv_kernel - 1, w.sconv_channels);
            out.conv_ring[il]  = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, w.sconv_kernel - 1, w.sconv_channels, kInkling2MaxVerify);
        }
        out.last_taps_dev = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, w.n_embd, 4, 1);

        out.buf = ggml_backend_alloc_ctx_tensors(out.ctx, target_backend);
        if (!out.buf) {
            error = "inkling2_cache: failed to allocate target KV/conv cache buffer";
            free_inkling2_cache(out);
            return false;
        }

        if (out.remote_backend && out.remote_cap > 0) {
            struct ggml_init_params rgp = { ((size_t) n_global * 2 + 4) * ggml_tensor_overhead() + 1024, nullptr, true };
            out.remote_ctx = ggml_init(rgp);
            out.remote_k.resize(n_global, nullptr);
            out.remote_v.resize(n_global, nullptr);
            for (int g = 0; g < n_global; ++g) {
                out.remote_k[g] = ggml_new_tensor_3d(out.remote_ctx, out.kv_type, w.head_dim, out.remote_cap, w.n_head_kv);
                out.remote_v[g] = ggml_new_tensor_3d(out.remote_ctx, out.kv_type, w.head_dim, out.remote_cap, w.n_head_kv);
            }
            out.remote_buf = ggml_backend_alloc_ctx_tensors(out.remote_ctx, out.remote_backend);
            if (!out.remote_buf) {
                error = "inkling2_cache: failed to allocate remote Split-KV buffer on expert device";
                free_inkling2_cache(out);
                return false;
            }
        }

        if (w.dspark.loaded) {
            const int d_layers = w.dspark.n_layer;
            struct ggml_init_params dgp = { ((size_t) d_layers * 2 + 4) * ggml_tensor_overhead() + 1024, nullptr, true };
            out.dspark_kv_ctx = ggml_init(dgp);
            out.dspark_k.resize(d_layers, nullptr);
            out.dspark_v.resize(d_layers, nullptr);
            for (int i = 0; i < d_layers; ++i) {
                const int cap = out.max_ctx + w.dspark.block_size + 16;
                out.dspark_k[i] = ggml_new_tensor_3d(out.dspark_kv_ctx, GGML_TYPE_F16, w.dspark.head_dim, cap, w.dspark.n_head_kv);
                out.dspark_v[i] = ggml_new_tensor_3d(out.dspark_kv_ctx, GGML_TYPE_F16, w.dspark.head_dim, cap, w.dspark.n_head_kv);
            }
            out.dspark_kv_buf = ggml_backend_alloc_ctx_tensors(out.dspark_kv_ctx, target_backend);
            if (!out.dspark_kv_buf) {
                error = "inkling2_cache: failed to allocate DSpark draft KV cache";
                free_inkling2_cache(out);
                return false;
            }
        }
    }

    reset_inkling2_cache(out);
    std::fprintf(stderr,
        "[inkling2] cache ready: max_ctx=%d swa_cap=%d kv=%s target=%.2f MiB remote=%.2f MiB dspark=%.2f MiB\n",
        out.max_ctx, out.swa_cap, ggml_type_name(out.kv_type),
        (double) ggml_backend_buffer_get_size(out.buf) / 1048576.0,
        out.remote_buf ? (double) ggml_backend_buffer_get_size(out.remote_buf) / 1048576.0 : 0.0,
        out.dspark_kv_buf ? (double) ggml_backend_buffer_get_size(out.dspark_kv_buf) / 1048576.0 : 0.0);
    return true;
}

bool make_inkling2_slot_view(Inkling2Cache & multi,
                             const Inkling2Weights & w,
                             int seq_slot,
                             Inkling2Cache & view_out) {
    free_inkling2_cache(view_out);
    const auto & mtc = multi.tree;
    if (!mtc.active || seq_slot < 0 || seq_slot >= mtc.n_seq_slots) return false;

    view_out.target_backend   = multi.target_backend;
    view_out.expert_backend   = multi.expert_backend;
    view_out.remote_backend   = multi.remote_backend;
    view_out.kv_type          = multi.kv_type;
    view_out.max_ctx          = multi.max_ctx;
    view_out.swa_cap          = multi.swa_cap;
    view_out.global_local_cap = multi.global_local_cap;
    view_out.cur_pos          = 0;
    view_out.dspark_ctx_pos   = 0;

    auto & tc = view_out.tree;
    tc.active        = true;
    tc.is_slot_view  = true;
    tc.n_seq_slots   = 1;
    tc.max_nodes     = mtc.max_nodes;
    tc.n_depths      = mtc.n_depths;
    tc.prefix_len    = 0;
    tc.draft_pref_start = 0;
    tc.tree_synced   = true;
    tc.draft_cap     = mtc.draft_cap;
    tc.planes        = mtc.planes;

    const int S = tc.max_nodes + 1;
    const size_t n_tensors = (size_t) w.n_layer_phys * 6 + mtc.pre_blocks.size() + mtc.core_blocks.size()
                           + mtc.draft_k.size() * 2 + 16;
    struct ggml_init_params gp = { n_tensors * ggml_tensor_overhead() + 8192, nullptr, true };
    view_out.ctx = ggml_init(gp);
    if (!view_out.ctx) return false;

    auto alias_4d = [&](ggml_tensor * src, int64_t ne3, size_t off) -> ggml_tensor * {
        ggml_tensor * t = ggml_new_tensor_4d(view_out.ctx, src->type, src->ne[0], src->ne[1], src->ne[2], ne3);
        t->data   = (char *) src->data + off;
        t->buffer = src->buffer;
        return t;
    };
    auto alias_3d = [&](ggml_tensor * src, int64_t ne2, size_t off) -> ggml_tensor * {
        ggml_tensor * t = ggml_new_tensor_3d(view_out.ctx, src->type, src->ne[0], src->ne[1], ne2);
        t->data   = (char *) src->data + off;
        t->buffer = src->buffer;
        return t;
    };
    auto alias_2d = [&](ggml_tensor * src, int64_t ne1, size_t off) -> ggml_tensor * {
        ggml_tensor * t = ggml_new_tensor_2d(view_out.ctx, src->type, src->ne[0], ne1);
        t->data   = (char *) src->data + off;
        t->buffer = src->buffer;
        return t;
    };

    tc.prefix_k.resize(w.n_layer_phys, nullptr);
    tc.prefix_v.resize(w.n_layer_phys, nullptr);
    tc.tree_k.resize(w.n_layer_phys, nullptr);
    tc.tree_v.resize(w.n_layer_phys, nullptr);
    tc.prefix_conv.resize(w.n_layer_phys, nullptr);
    tc.tree_conv.resize(w.n_layer_phys, nullptr);
    for (int ip = 0; ip < w.n_layer_phys; ++ip) {
        const int P = mtc.planes[ip];
        const size_t p_off = (size_t) seq_slot * P;
        tc.prefix_k[ip]    = alias_4d(mtc.prefix_k[ip],    P, p_off * mtc.prefix_k[ip]->nb[3]);
        tc.prefix_v[ip]    = alias_4d(mtc.prefix_v[ip],    P, p_off * mtc.prefix_v[ip]->nb[3]);
        tc.tree_k[ip]      = alias_4d(mtc.tree_k[ip],      P, p_off * mtc.tree_k[ip]->nb[3]);
        tc.tree_v[ip]      = alias_4d(mtc.tree_v[ip],      P, p_off * mtc.tree_v[ip]->nb[3]);
        tc.prefix_conv[ip] = alias_3d(mtc.prefix_conv[ip], P, p_off * mtc.prefix_conv[ip]->nb[2]);
        tc.tree_conv[ip]   = alias_3d(mtc.tree_conv[ip],   P, p_off * mtc.tree_conv[ip]->nb[2]);
    }

    tc.pre_blocks.resize(mtc.pre_blocks.size(), nullptr);
    for (size_t b = 0; b < mtc.pre_blocks.size(); ++b) {
        tc.pre_blocks[b] = alias_2d(mtc.pre_blocks[b], S, (size_t) seq_slot * S * mtc.pre_blocks[b]->nb[1]);
    }
    tc.pre_partial = alias_2d(mtc.pre_partial, S, (size_t) seq_slot * S * mtc.pre_partial->nb[1]);
    tc.pre_tap     = alias_2d(mtc.pre_tap,     S, (size_t) seq_slot * S * mtc.pre_tap->nb[1]);

    const int S3 = S * w.n_passes;
    tc.core_blocks.resize(mtc.core_blocks.size(), nullptr);
    for (size_t b = 0; b < mtc.core_blocks.size(); ++b) {
        tc.core_blocks[b] = alias_2d(mtc.core_blocks[b], S3, (size_t) seq_slot * S3 * mtc.core_blocks[b]->nb[1]);
    }
    tc.core_partial = alias_2d(mtc.core_partial, S3, (size_t) seq_slot * S3 * mtc.core_partial->nb[1]);
    for (int ti = 0; ti < 3; ++ti) {
        tc.core_taps[ti] = alias_2d(mtc.core_taps[ti], S3, (size_t) seq_slot * S3 * mtc.core_taps[ti]->nb[1]);
    }
    tc.node_features = alias_2d(mtc.node_features, S * tc.n_depths,
                                (size_t) seq_slot * S * tc.n_depths * mtc.node_features->nb[1]);

    const size_t d_layers = mtc.draft_k.size();
    tc.draft_k.resize(d_layers, nullptr);
    tc.draft_v.resize(d_layers, nullptr);
    for (size_t i = 0; i < d_layers; ++i) {
        const size_t dk_off = (mtc.n_seq_slots > 1) ? ((size_t) seq_slot * mtc.draft_k[i]->nb[3]) : 0;
        const size_t dv_off = (mtc.n_seq_slots > 1) ? ((size_t) seq_slot * mtc.draft_v[i]->nb[3]) : 0;
        tc.draft_k[i] = alias_3d(mtc.draft_k[i], mtc.draft_k[i]->ne[2], dk_off);
        tc.draft_v[i] = alias_3d(mtc.draft_v[i], mtc.draft_v[i]->ne[2], dv_off);
    }
    return true;
}

void reset_inkling2_cache(Inkling2Cache & cache) {
    // Synchronize async backend streams before cudaStreamPerThread memsets below.
    if (cache.target_backend) ggml_backend_synchronize(cache.target_backend);
    if (cache.expert_backend && cache.expert_backend != cache.target_backend) {
        ggml_backend_synchronize(cache.expert_backend);
    }
    if (cache.remote_backend && cache.remote_backend != cache.target_backend &&
        cache.remote_backend != cache.expert_backend) {
        ggml_backend_synchronize(cache.remote_backend);
    }
    cache.cur_pos = 0;
    cache.dspark_ctx_pos = 0;
    cache.tree.prefix_len = 0;
    cache.tree.draft_pref_start = 0;
    cache.tree.tree_synced = true;
    if (!cache.buf && !cache.tree.is_slot_view) return;

    std::vector<ggml_tensor *> to_zero;
    if (cache.tree.active) {
        for (ggml_tensor * pc : cache.tree.prefix_conv) if (pc) to_zero.push_back(pc);
        for (ggml_tensor * tc : cache.tree.tree_conv) if (tc) to_zero.push_back(tc);
        for (ggml_tensor * pb : cache.tree.pre_blocks) if (pb) to_zero.push_back(pb);
        if (cache.tree.pre_partial) to_zero.push_back(cache.tree.pre_partial);
        if (cache.tree.pre_tap) to_zero.push_back(cache.tree.pre_tap);
        for (ggml_tensor * cb : cache.tree.core_blocks) if (cb) to_zero.push_back(cb);
        if (cache.tree.core_partial) to_zero.push_back(cache.tree.core_partial);
        for (ggml_tensor * ct : cache.tree.core_taps) if (ct) to_zero.push_back(ct);
        if (cache.tree.node_features) to_zero.push_back(cache.tree.node_features);
    } else {
        // Zero conv states & last_taps_dev selectively (KV slots are masked by kv_len/pos; never clear cache.buf).
        for (ggml_tensor * st : cache.conv_state) if (st) to_zero.push_back(st);
    }
    if (cache.last_taps_dev) to_zero.push_back(cache.last_taps_dev);
    (void) zero_backend_tensors_async(cache.target_backend, to_zero);
}

void reset_inkling2_tree_scratch(Inkling2Cache & cache) {
    if (!cache.tree.active) return;
    if (cache.target_backend) ggml_backend_synchronize(cache.target_backend);
    if (!cache.buf && !cache.tree.is_slot_view) return;

    std::vector<ggml_tensor *> to_zero;
    for (ggml_tensor * tc : cache.tree.tree_conv) if (tc) to_zero.push_back(tc);
    for (ggml_tensor * pb : cache.tree.pre_blocks) if (pb) to_zero.push_back(pb);
    if (cache.tree.pre_partial) to_zero.push_back(cache.tree.pre_partial);
    if (cache.tree.pre_tap) to_zero.push_back(cache.tree.pre_tap);
    for (ggml_tensor * cb : cache.tree.core_blocks) if (cb) to_zero.push_back(cb);
    if (cache.tree.core_partial) to_zero.push_back(cache.tree.core_partial);
    for (ggml_tensor * ct : cache.tree.core_taps) if (ct) to_zero.push_back(ct);
    if (cache.tree.node_features) to_zero.push_back(cache.tree.node_features);
    if (!to_zero.empty()) {
        (void) zero_backend_tensors_async(cache.target_backend, to_zero);
    }
}

bool rebase_inkling2_draft_window(Inkling2Cache & cache,
                                  int restored_pos,
                                  int prompt_len,
                                  int window) {
    if (!cache.tree.active) return true;
    const int target_start = (window > 0 && prompt_len > window) ? (prompt_len - window) : 0;
    if (restored_pos <= 0) {
        cache.tree.draft_pref_start = target_start;
        return true;
    }
    const int old_start = cache.tree.draft_pref_start;
    if (target_start <= old_start) {
        return true;
    }
    if (target_start >= restored_pos) {
        cache.tree.draft_pref_start = target_start;
        return true;
    }
    if (cache.tree.n_seq_slots != 1) return false;
    if (cache.tree.draft_k.size() != cache.tree.draft_v.size()) return false;

    const int shift = target_start - old_start;
    const int keep_rows = restored_pos - target_start;
    if (shift + keep_rows > cache.tree.draft_cap) return false;

    for (size_t d = 0; d < cache.tree.draft_k.size(); ++d) {
        const ggml_tensor * dk = cache.tree.draft_k[d];
        const ggml_tensor * dv = cache.tree.draft_v[d];
        if (!dk || !dv || dk->ne[1] < shift + keep_rows || dv->ne[1] < shift + keep_rows) {
            return false;
        }
    }

    if (cache.target_backend) ggml_backend_synchronize(cache.target_backend);

    std::vector<uint8_t> tmp;
    auto shift_tensor = [&](ggml_tensor * t) {
        const size_t row_nb = (size_t) t->nb[1];
        const size_t copy_bytes = (size_t) keep_rows * row_nb;
        if (tmp.size() < copy_bytes) tmp.resize(copy_bytes);
        const size_t src_rel = (size_t) shift * row_nb;
        for (int64_t h = 0; h < t->ne[2]; ++h) {
            const size_t base = (size_t) h * t->nb[2];
            ggml_backend_tensor_get(t, tmp.data(), base + src_rel, copy_bytes);
            ggml_backend_tensor_set(t, tmp.data(), base, copy_bytes);
        }
    };

    for (size_t d = 0; d < cache.tree.draft_k.size(); ++d) {
        shift_tensor(cache.tree.draft_k[d]);
        shift_tensor(cache.tree.draft_v[d]);
    }
    if (cache.target_backend) ggml_backend_synchronize(cache.target_backend);
    cache.tree.draft_pref_start = target_start;
    return true;
}

void free_inkling2_cache(Inkling2Cache & cache) {
    free_inkling2_workspace(cache.decode_ws, cache.target_backend, cache.expert_backend);
    for (auto & ws : cache.verify_ws) free_inkling2_workspace(ws, cache.target_backend, cache.expert_backend);
    cache.remote_inputs.release();
    free_dspark_workspace(cache.dspark_ws, cache.target_backend);
    cache.dspark_shortlist.release();
    free_tree_cache(cache.tree, cache.target_backend, cache.expert_backend);
    cache.target_backend = nullptr;
    cache.expert_backend = nullptr;

    if (cache.dspark_kv_buf) { ggml_backend_buffer_free(cache.dspark_kv_buf); cache.dspark_kv_buf = nullptr; }
    if (cache.dspark_kv_ctx) { ggml_free(cache.dspark_kv_ctx); cache.dspark_kv_ctx = nullptr; }
    cache.dspark_k.clear();
    cache.dspark_v.clear();

    if (cache.remote_buf) { ggml_backend_buffer_free(cache.remote_buf); cache.remote_buf = nullptr; }
    if (cache.remote_ctx) { ggml_free(cache.remote_ctx); cache.remote_ctx = nullptr; }
    if (cache.split_cpu)  { ggml_backend_free(cache.split_cpu); cache.split_cpu = nullptr; }
    cache.remote_k.clear();
    cache.remote_v.clear();

    if (cache.buf) { ggml_backend_buffer_free(cache.buf); cache.buf = nullptr; }
    if (cache.ctx) { ggml_free(cache.ctx); cache.ctx = nullptr; }
    cache.k_cache.clear();
    cache.v_cache.clear();
    cache.conv_state.clear();
    cache.conv_ring.clear();
    cache.last_taps_dev = nullptr;
    cache.cur_pos = 0;
    cache.dspark_ctx_pos = 0;
}

// ─── Unified Disk-Layout-Invariant Snapshots (1D + 2DSD) ────────────────

namespace {

constexpr int32_t kInkling2SnapMetaVersion = 1;
constexpr int64_t kInkling2SnapMetaElems   = 10;
constexpr int     kInkling2MaxDraftSnapRows = 2048;

bool same_exact_layout(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || a->type != b->type) return false;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (a->ne[d] != b->ne[d] || a->nb[d] != b->nb[d]) return false;
    }
    return true;
}

bool same_row_layout_3d(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || a->type != b->type) return false;
    return a->ne[0] == b->ne[0] && a->ne[2] == b->ne[2] && a->ne[3] == b->ne[3] &&
           a->nb[0] == b->nb[0] && a->nb[1] == b->nb[1];
}

bool same_row_layout_4d(const ggml_tensor * a, const ggml_tensor * b, int64_t expected_p) {
    if (!a || !b || a->type != b->type) return false;
    return a->ne[0] == b->ne[0] && a->ne[2] == b->ne[2] && a->ne[3] == expected_p &&
           a->nb[0] == b->nb[0] && a->nb[1] == b->nb[1];
}

bool is_f32_col_vec(const ggml_tensor * t, int64_t expected_rows) {
    if (!t || t->type != GGML_TYPE_F32) return false;
    return t->ne[0] == 1 && t->ne[1] == expected_rows && t->ne[2] == 1 && t->ne[3] == 1 &&
           t->nb[0] == sizeof(float) && t->nb[1] == sizeof(float);
}

bool parse_indexed_name(const char * name, const char * prefix, int & idx) {
    const size_t n = std::strlen(prefix);
    if (std::strncmp(name, prefix, n) != 0) return false;
    const char * p = name + n;
    char * end = nullptr;
    const long v = std::strtol(p, &end, 10);
    if (end == p || *end != '\0' || v < 0 || v > INT_MAX) return false;
    idx = (int) v;
    return true;
}

size_t inkling2_snapshot_tensor_count(const Inkling2Weights & w, const Inkling2Cache & cache) {
    size_t n = 2; // snap_logits + snap_meta
    if (cache.tree.active) {
        n += (size_t) w.n_layer_phys * 3 + (size_t) w.twodsd.n_layer * 2;
    } else {
        n += (size_t) w.n_layer_eff * 3;
        if (w.dspark.loaded) n += (size_t) w.dspark.n_layer * 2 + 1;
    }
    return n;
}

bool declare_inkling2_snapshot_tensors(ggml_context * ctx,
                                       const Inkling2Weights & w,
                                       const Inkling2Cache & cache,
                                       int global_rows,
                                       int swa_rows,
                                       int draft_rows,
                                       int dspark_rows,
                                       size_t logits_elems,
                                       Inkling2Snapshot & out) {
    if (!ctx) return false;
    const int64_t g_alloc = std::max<int64_t>(1, global_rows);
    const int64_t s_alloc = std::max<int64_t>(1, swa_rows);
    char name[64];

    if (cache.tree.active) {
        if ((int) cache.tree.planes.size() != w.n_layer_phys) return false;
        if (w.twodsd.n_layer <= 0) return false;
        out.layout_kind = 1;
        out.prefix_k.assign((size_t) w.n_layer_phys, nullptr);
        out.prefix_v.assign((size_t) w.n_layer_phys, nullptr);
        out.prefix_conv.assign((size_t) w.n_layer_phys, nullptr);
        for (int ip = 0; ip < w.n_layer_phys; ++ip) {
            const int P = cache.tree.planes[(size_t) ip];
            if (P <= 0) return false;
            const bool is_swa = w.layers[(size_t) ip].is_swa;
            const int64_t rows = is_swa ? s_alloc : g_alloc;
            out.prefix_k[(size_t) ip]    = ggml_new_tensor_4d(ctx, cache.kv_type, w.head_dim, rows, w.n_head_kv, P);
            out.prefix_v[(size_t) ip]    = ggml_new_tensor_4d(ctx, cache.kv_type, w.head_dim, rows, w.n_head_kv, P);
            out.prefix_conv[(size_t) ip] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w.sconv_kernel - 1, w.sconv_channels, P);
            if (!out.prefix_k[(size_t) ip] || !out.prefix_v[(size_t) ip] || !out.prefix_conv[(size_t) ip]) {
                return false;
            }
            std::snprintf(name, sizeof(name), "snap_pk_%02d", ip);
            ggml_set_name(out.prefix_k[(size_t) ip], name);
            std::snprintf(name, sizeof(name), "snap_pv_%02d", ip);
            ggml_set_name(out.prefix_v[(size_t) ip], name);
            std::snprintf(name, sizeof(name), "snap_pc_%02d", ip);
            ggml_set_name(out.prefix_conv[(size_t) ip], name);
        }
        const int64_t d_alloc = std::max<int64_t>(1, draft_rows);
        out.draft_k.assign((size_t) w.twodsd.n_layer, nullptr);
        out.draft_v.assign((size_t) w.twodsd.n_layer, nullptr);
        for (int d = 0; d < w.twodsd.n_layer; ++d) {
            out.draft_k[(size_t) d] = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, w.twodsd.head_dim, d_alloc, w.twodsd.n_head_kv);
            out.draft_v[(size_t) d] = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, w.twodsd.head_dim, d_alloc, w.twodsd.n_head_kv);
            if (!out.draft_k[(size_t) d] || !out.draft_v[(size_t) d]) return false;
            std::snprintf(name, sizeof(name), "snap_dk_%d", d);
            ggml_set_name(out.draft_k[(size_t) d], name);
            std::snprintf(name, sizeof(name), "snap_dv_%d", d);
            ggml_set_name(out.draft_v[(size_t) d], name);
        }
    } else {
        out.layout_kind = 0;
        const int n_slots = w.n_layer_eff;
        if (n_slots <= 0) return false;
        out.k_cache.assign((size_t) n_slots, nullptr);
        out.v_cache.assign((size_t) n_slots, nullptr);
        out.conv_state.assign((size_t) n_slots, nullptr);
        for (int il = 0; il < n_slots; ++il) {
            const bool is_swa = w.layers[(size_t) w.phys_layer_for_slot(il)].is_swa;
            const int64_t rows = is_swa ? s_alloc : g_alloc;
            out.k_cache[(size_t) il]    = ggml_new_tensor_3d(ctx, cache.kv_type, w.head_dim, rows, w.n_head_kv);
            out.v_cache[(size_t) il]    = ggml_new_tensor_3d(ctx, cache.kv_type, w.head_dim, rows, w.n_head_kv);
            out.conv_state[(size_t) il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.sconv_kernel - 1, w.sconv_channels);
            if (!out.k_cache[(size_t) il] || !out.v_cache[(size_t) il] || !out.conv_state[(size_t) il]) {
                return false;
            }
            std::snprintf(name, sizeof(name), "snap_k_%02d", il);
            ggml_set_name(out.k_cache[(size_t) il], name);
            std::snprintf(name, sizeof(name), "snap_v_%02d", il);
            ggml_set_name(out.v_cache[(size_t) il], name);
            std::snprintf(name, sizeof(name), "snap_conv_%02d", il);
            ggml_set_name(out.conv_state[(size_t) il], name);
        }
        if (w.dspark.loaded) {
            const int dl = w.dspark.n_layer;
            const int64_t ds_alloc = std::max<int64_t>(1, dspark_rows);
            out.dspark_k.assign((size_t) dl, nullptr);
            out.dspark_v.assign((size_t) dl, nullptr);
            for (int d = 0; d < dl; ++d) {
                out.dspark_k[(size_t) d] = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, w.dspark.head_dim, ds_alloc, w.dspark.n_head_kv);
                out.dspark_v[(size_t) d] = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, w.dspark.head_dim, ds_alloc, w.dspark.n_head_kv);
                if (!out.dspark_k[(size_t) d] || !out.dspark_v[(size_t) d]) return false;
                std::snprintf(name, sizeof(name), "snap_ds_k_%d", d);
                ggml_set_name(out.dspark_k[(size_t) d], name);
                std::snprintf(name, sizeof(name), "snap_ds_v_%d", d);
                ggml_set_name(out.dspark_v[(size_t) d], name);
            }
            out.last_taps = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w.n_embd, 4, 1);
            if (!out.last_taps) return false;
            ggml_set_name(out.last_taps, "snap_ds_taps");
        }
    }

    out.logits_snap = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, std::max<int64_t>(1, (int64_t) logits_elems));
    out.meta_snap   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kInkling2SnapMetaElems);
    if (!out.logits_snap || !out.meta_snap) return false;
    ggml_set_name(out.logits_snap, "snap_logits");
    ggml_set_name(out.meta_snap, "snap_meta");
    return true;
}

void copy_slice_d2h(const ggml_tensor * src, size_t src_off,
                    ggml_tensor * dst, size_t dst_off,
                    size_t bytes, bool dst_is_host,
                    PinnedTransfer::Scope * xfer,
                    std::vector<uint8_t> & scratch) {
    if (bytes == 0) return;
    if (dst_is_host && dst->data) {
        uint8_t * dp = static_cast<uint8_t *>(dst->data) + dst_off;
        if (xfer) {
            xfer->d2h(src, src_off, dp, bytes);
        } else {
            ggml_backend_tensor_get(src, dp, src_off, bytes);
        }
    } else {
        if (scratch.size() < bytes) scratch.resize(bytes);
        ggml_backend_tensor_get(src, scratch.data(), src_off, bytes);
        ggml_backend_tensor_set(dst, scratch.data(), dst_off, bytes);
    }
}

void copy_slice_h2d(const ggml_tensor * src, size_t src_off,
                    ggml_tensor * dst, size_t dst_off,
                    size_t bytes, bool src_is_host,
                    PinnedTransfer::Scope * xfer,
                    std::vector<uint8_t> & scratch) {
    if (bytes == 0) return;
    if (src_is_host && src->data) {
        const uint8_t * sp = static_cast<const uint8_t *>(src->data) + src_off;
        if (xfer) {
            xfer->h2d(dst, dst_off, sp, bytes);
        } else {
            ggml_backend_tensor_set(dst, sp, dst_off, bytes);
        }
    } else {
        if (scratch.size() < bytes) scratch.resize(bytes);
        ggml_backend_tensor_get(src, scratch.data(), src_off, bytes);
        ggml_backend_tensor_set(dst, scratch.data(), dst_off, bytes);
    }
}

void copy_full_tensor_d2h(const ggml_tensor * src, ggml_tensor * dst,
                          bool dst_is_host, PinnedTransfer::Scope * xfer) {
    const size_t bytes = ggml_nbytes(src);
    if (bytes == 0) return;
    if (dst_is_host && dst->data) {
        if (xfer) xfer->d2h(src, 0, dst->data, bytes);
        else      ggml_backend_tensor_get(src, dst->data, 0, bytes);
    } else {
        ggml_backend_tensor_copy(const_cast<ggml_tensor *>(src), dst);
    }
}

void copy_full_tensor_h2d(const ggml_tensor * src, ggml_tensor * dst,
                          bool src_is_host, PinnedTransfer::Scope * xfer) {
    const size_t bytes = ggml_nbytes(dst);
    if (bytes == 0) return;
    if (src_is_host && src->data) {
        if (xfer) xfer->h2d(dst, 0, src->data, bytes);
        else      ggml_backend_tensor_set(dst, src->data, 0, bytes);
    } else {
        ggml_backend_tensor_copy(const_cast<ggml_tensor *>(src), dst);
    }
}

// Copy logical [pos - swa_rows .. pos - 1] from wrapped ring buffer (slot = p % swa_cap)
// into contiguous host rows [0 .. swa_rows) across all planes (ne[3]) and heads (ne[2]).
void copy_swa_d2h(const ggml_tensor * src, ggml_tensor * dst,
                  int pos, int swa_rows, int swa_cap,
                  bool dst_is_host, PinnedTransfer::Scope * xfer,
                  std::vector<uint8_t> & scratch) {
    if (swa_rows <= 0) return;
    const int first_pos  = pos - swa_rows;
    const int start_slot = first_pos % swa_cap;
    const int seg1 = std::min(swa_rows, swa_cap - start_slot);
    const int seg2 = swa_rows - seg1;
    const size_t row_nb = (size_t) src->nb[1];
    const size_t b1 = (size_t) seg1 * row_nb;
    const size_t b2 = (size_t) seg2 * row_nb;

    for (int64_t p = 0; p < src->ne[3]; ++p) {
        for (int64_t h = 0; h < src->ne[2]; ++h) {
            const size_t sbase = (size_t) p * src->nb[3] + (size_t) h * src->nb[2];
            const size_t dbase = (size_t) p * dst->nb[3] + (size_t) h * dst->nb[2];
            copy_slice_d2h(src, sbase + (size_t) start_slot * row_nb,
                           dst, dbase, b1, dst_is_host, xfer, scratch);
            if (seg2 > 0) {
                copy_slice_d2h(src, sbase,
                               dst, dbase + b1, b2, dst_is_host, xfer, scratch);
            }
        }
    }
}

// Inverse scatter: contiguous host rows [0 .. swa_rows) back to (pos - swa_rows + i) % swa_cap.
void copy_swa_h2d(const ggml_tensor * src, ggml_tensor * dst,
                  int pos, int swa_rows, int swa_cap,
                  bool src_is_host, PinnedTransfer::Scope * xfer,
                  std::vector<uint8_t> & scratch) {
    if (swa_rows <= 0) return;
    const int first_pos  = pos - swa_rows;
    const int start_slot = first_pos % swa_cap;
    const int seg1 = std::min(swa_rows, swa_cap - start_slot);
    const int seg2 = swa_rows - seg1;
    const size_t row_nb = (size_t) dst->nb[1];
    const size_t b1 = (size_t) seg1 * row_nb;
    const size_t b2 = (size_t) seg2 * row_nb;

    for (int64_t p = 0; p < dst->ne[3]; ++p) {
        for (int64_t h = 0; h < dst->ne[2]; ++h) {
            const size_t sbase = (size_t) p * src->nb[3] + (size_t) h * src->nb[2];
            const size_t dbase = (size_t) p * dst->nb[3] + (size_t) h * dst->nb[2];
            copy_slice_h2d(src, sbase,
                           dst, dbase + (size_t) start_slot * row_nb,
                           b1, src_is_host, xfer, scratch);
            if (seg2 > 0) {
                copy_slice_h2d(src, sbase + b1,
                               dst, dbase, b2, src_is_host, xfer, scratch);
            }
        }
    }
}

void copy_rows_with_base_d2h(const ggml_tensor * src, ggml_tensor * dst,
                             int src_row_start, int dst_row_start, int rows,
                             const ggml_tensor * base_t, int base_total_rows,
                             bool dst_is_host, PinnedTransfer::Scope * xfer,
                             std::vector<uint8_t> & scratch) {
    if (rows <= 0) return;
    const size_t row_nb = (size_t) src->nb[1];
    const bool use_base = dst_is_host && base_t && base_t->data &&
                          base_total_rows > dst_row_start &&
                          base_total_rows <= base_t->ne[1] &&
                          base_t->type == src->type &&
                          base_t->ne[0] == src->ne[0] &&
                          base_t->ne[2] == src->ne[2] &&
                          base_t->ne[3] == src->ne[3] &&
                          base_t->nb[0] == src->nb[0] &&
                          base_t->nb[1] == src->nb[1];
    const int base_copy_rows = use_base ? std::min(rows, base_total_rows - dst_row_start) : 0;
    const int tail_rows = rows - base_copy_rows;
    const size_t base_bytes = (size_t) base_copy_rows * row_nb;
    const size_t tail_bytes = (size_t) tail_rows * row_nb;

    for (int64_t p = 0; p < src->ne[3]; ++p) {
        for (int64_t h = 0; h < src->ne[2]; ++h) {
            const size_t sbase = (size_t) p * src->nb[3] + (size_t) h * src->nb[2] + (size_t) src_row_start * row_nb;
            const size_t dbase = (size_t) p * dst->nb[3] + (size_t) h * dst->nb[2] + (size_t) dst_row_start * row_nb;
            if (base_copy_rows > 0) {
                const size_t bbase = (size_t) p * base_t->nb[3] + (size_t) h * base_t->nb[2] + (size_t) dst_row_start * row_nb;
                std::memcpy(static_cast<uint8_t *>(dst->data) + dbase,
                            static_cast<const uint8_t *>(base_t->data) + bbase,
                            base_bytes);
            }
            if (tail_rows > 0) {
                copy_slice_d2h(src, sbase + base_bytes,
                               dst, dbase + base_bytes,
                               tail_bytes, dst_is_host, xfer, scratch);
            }
        }
    }
}

void copy_rows_h2d_range(const ggml_tensor * src, int src_row_start,
                         ggml_tensor * dst, int dst_row_start, int rows,
                         bool src_is_host, PinnedTransfer::Scope * xfer,
                         std::vector<uint8_t> & scratch) {
    if (rows <= 0) return;
    const size_t row_nb = (size_t) dst->nb[1];
    const size_t bytes  = (size_t) rows * row_nb;
    for (int64_t p = 0; p < dst->ne[3]; ++p) {
        for (int64_t h = 0; h < dst->ne[2]; ++h) {
            const size_t sbase = (size_t) p * src->nb[3] + (size_t) h * src->nb[2] + (size_t) src_row_start * row_nb;
            const size_t dbase = (size_t) p * dst->nb[3] + (size_t) h * dst->nb[2] + (size_t) dst_row_start * row_nb;
            copy_slice_h2d(src, sbase, dst, dbase, bytes, src_is_host, xfer, scratch);
        }
    }
}

} // namespace

void free_inkling2_snapshot(Inkling2Snapshot & s) {
    if (s.buf) { ggml_backend_buffer_free(s.buf); s.buf = nullptr; }
    if (s.ctx) { ggml_free(s.ctx); s.ctx = nullptr; }
    std::vector<ggml_tensor *>().swap(s.k_cache);
    std::vector<ggml_tensor *>().swap(s.v_cache);
    std::vector<ggml_tensor *>().swap(s.conv_state);
    std::vector<ggml_tensor *>().swap(s.dspark_k);
    std::vector<ggml_tensor *>().swap(s.dspark_v);
    s.last_taps = nullptr;
    std::vector<ggml_tensor *>().swap(s.prefix_k);
    std::vector<ggml_tensor *>().swap(s.prefix_v);
    std::vector<ggml_tensor *>().swap(s.prefix_conv);
    std::vector<ggml_tensor *>().swap(s.draft_k);
    std::vector<ggml_tensor *>().swap(s.draft_v);
    s.logits_snap = nullptr;
    s.meta_snap = nullptr;
    std::vector<float>().swap(s.logits);
    std::vector<int32_t>().swap(s.tokens);
    s.used = false;
    s.layout_kind = 0;
    s.cur_pos = 0;
    s.swa_rows = 0;
    s.draft_pref_start = 0;
    s.draft_rows = 0;
    s.dspark_ctx_pos = 0;
    s.last_tok = -1;
    s.has_tokens = false;
    s.state_only = false;
    s.deferred = false;
    s.live_slot = -1;
    s.stored_bytes = 0;
}

size_t inkling2_snapshot_bytes_estimate(const Inkling2Weights & w,
                                        const Inkling2Cache & cache,
                                        int tokens,
                                        bool state_only) {
    if (tokens < 0 || cache.max_ctx <= 0 || (!cache.buf && !cache.tree.is_slot_view)) return 0;
    const int clamped = std::min(tokens, cache.max_ctx);
    const int global_rows = state_only ? 0 : clamped;
    const int swa_rows    = std::min(clamped, w.swa_window);
    const int draft_rows  = cache.tree.active ? std::min(clamped, kInkling2MaxDraftSnapRows) : 0;
    const int dspark_rows = (!cache.tree.active && w.dspark.loaded) ? clamped : 0;
    const size_t logits_elems = (w.n_vocab_unpadded > 0) ? (size_t) w.n_vocab_unpadded : 0;

    const size_t n_tensors = inkling2_snapshot_tensor_count(w, cache);
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (n_tensors + 8) + 4096;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return 0;

    Inkling2Snapshot layout;
    size_t bytes = 0;
    if (declare_inkling2_snapshot_tensors(ctx, w, cache, global_rows, swa_rows,
                                          draft_rows, dspark_rows, logits_elems, layout)) {
        bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(
            ctx, ggml_backend_cpu_buffer_type());
    }
    ggml_free(ctx);
    return bytes;
}

bool save_inkling2_snapshot(const Inkling2Weights & w,
                            const Inkling2Cache & cache,
                            ggml_backend_t snap_backend,
                            Inkling2Snapshot & out,
                            const float * logits,
                            int n_vocab,
                            int32_t last_tok,
                            const Inkling2Snapshot * base_snap,
                            PinnedTransfer * transfer,
                            bool state_only) {
    if (!snap_backend || !cache.ctx || (!cache.buf && !cache.tree.is_slot_view)) return false;
    const bool is_2dsd = cache.tree.active;
    if (is_2dsd && (cache.tree.n_seq_slots != 1 || !cache.tree.tree_synced ||
                    cache.tree.prefix_len != cache.cur_pos)) {
        return false;
    }

    const int pos = is_2dsd ? cache.tree.prefix_len : cache.cur_pos;
    if (pos < 0 || pos > cache.max_ctx) return false;
    if (n_vocab < 0) return false;
    const bool has_logits = (logits != nullptr && n_vocab > 0);
    if (has_logits && w.n_vocab_unpadded > 0 && n_vocab != w.n_vocab_unpadded) return false;

    const int swa_rows = std::min(pos, w.swa_window);
    if (swa_rows > cache.swa_cap) return false;
    const int global_rows = state_only ? 0 : pos;

    int draft_pref_start = 0;
    int draft_rows = 0;
    int draft_src_start = 0;
    int dspark_rows = 0;

    // Validate ALL row bounds and tensor layouts before allocating tmp.buf or starting DMA.
    if (is_2dsd) {
        if ((int) cache.tree.planes.size() != w.n_layer_phys ||
            (int) cache.tree.prefix_k.size() != w.n_layer_phys ||
            (int) cache.tree.prefix_v.size() != w.n_layer_phys ||
            (int) cache.tree.prefix_conv.size() != w.n_layer_phys) {
            return false;
        }
        for (int ip = 0; ip < w.n_layer_phys; ++ip) {
            const ggml_tensor * pk = cache.tree.prefix_k[(size_t) ip];
            const ggml_tensor * pv = cache.tree.prefix_v[(size_t) ip];
            const ggml_tensor * pc = cache.tree.prefix_conv[(size_t) ip];
            if (!pk || !pv || !pc) return false;
            const bool is_swa = w.layers[(size_t) ip].is_swa;
            if (is_swa) {
                if (swa_rows > 0 && (pk->ne[1] < cache.swa_cap || pv->ne[1] < cache.swa_cap)) return false;
            } else if (global_rows > 0) {
                if (pk->ne[1] < global_rows || pv->ne[1] < global_rows) return false;
            }
        }
        if (w.twodsd.n_layer <= 0 ||
            (int) cache.tree.draft_k.size() != w.twodsd.n_layer ||
            (int) cache.tree.draft_v.size() != w.twodsd.n_layer) {
            return false;
        }
        const int live_draft_start = cache.tree.draft_pref_start;
        if (live_draft_start < 0) return false;
        const int live_draft_rows = std::max(0, pos - live_draft_start);
        if (live_draft_rows > cache.tree.draft_cap) return false;
        draft_rows = std::min(live_draft_rows, kInkling2MaxDraftSnapRows);
        draft_pref_start = pos - draft_rows;
        draft_src_start = live_draft_rows - draft_rows;
        for (int d = 0; d < w.twodsd.n_layer; ++d) {
            const ggml_tensor * dk = cache.tree.draft_k[(size_t) d];
            const ggml_tensor * dv = cache.tree.draft_v[(size_t) d];
            if (!dk || !dv) return false;
            if (draft_rows > 0 && (dk->ne[1] < live_draft_rows || dv->ne[1] < live_draft_rows)) return false;
        }
    } else {
        const int n_slots = w.n_layer_eff;
        if ((int) cache.k_cache.size() != n_slots ||
            (int) cache.v_cache.size() != n_slots ||
            (int) cache.conv_state.size() != n_slots) {
            return false;
        }
        const int local_rows  = std::min(global_rows, cache.global_local_cap);
        const int remote_rows = global_rows - local_rows;
        if (remote_rows > 0 && (!cache.remote_backend || remote_rows > cache.remote_cap)) return false;
        for (int il = 0; il < n_slots; ++il) {
            const ggml_tensor * kc = cache.k_cache[(size_t) il];
            const ggml_tensor * vc = cache.v_cache[(size_t) il];
            const ggml_tensor * cs = cache.conv_state[(size_t) il];
            if (!kc || !vc || !cs) return false;
            const bool is_swa = w.layers[(size_t) w.phys_layer_for_slot(il)].is_swa;
            if (is_swa) {
                if (swa_rows > 0 && (kc->ne[1] < cache.swa_cap || vc->ne[1] < cache.swa_cap)) return false;
            } else {
                if (local_rows > 0 && (kc->ne[1] < local_rows || vc->ne[1] < local_rows)) return false;
                if (remote_rows > 0) {
                    if (il >= (int) w.slot_to_global_idx.size()) return false;
                    const int gidx = w.slot_to_global_idx[(size_t) il];
                    if (gidx < 0 || gidx >= (int) cache.remote_k.size() || gidx >= (int) cache.remote_v.size()) {
                        return false;
                    }
                    if (!cache.remote_k[(size_t) gidx] || !cache.remote_v[(size_t) gidx] ||
                        cache.remote_k[(size_t) gidx]->ne[1] < remote_rows ||
                        cache.remote_v[(size_t) gidx]->ne[1] < remote_rows) {
                        return false;
                    }
                }
            }
        }
        if (w.dspark.loaded) {
            const int dl = w.dspark.n_layer;
            if ((int) cache.dspark_k.size() != dl || (int) cache.dspark_v.size() != dl || !cache.last_taps_dev) {
                return false;
            }
            dspark_rows = (cache.dspark_ctx_pos == pos && pos > 0) ? pos : 0;
            for (int d = 0; d < dl; ++d) {
                if (!cache.dspark_k[(size_t) d] || !cache.dspark_v[(size_t) d]) return false;
                if (dspark_rows > 0 &&
                    (cache.dspark_k[(size_t) d]->ne[1] < dspark_rows ||
                     cache.dspark_v[(size_t) d]->ne[1] < dspark_rows)) {
                    return false;
                }
            }
        }
    }

    const size_t logits_elems = has_logits ? (size_t) n_vocab : 0;
    const size_t n_tensors = inkling2_snapshot_tensor_count(w, cache);
    Inkling2Snapshot tmp;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (n_tensors + 8) + 4096;
    ip.no_alloc = true;
    tmp.ctx = ggml_init(ip);
    if (!tmp.ctx) return false;
    if (!declare_inkling2_snapshot_tensors(tmp.ctx, w, cache, global_rows, swa_rows,
                                           draft_rows, dspark_rows, logits_elems, tmp)) {
        free_inkling2_snapshot(tmp);
        return false;
    }

    tmp.buf = ggml_backend_alloc_ctx_tensors(tmp.ctx, snap_backend);
    if (!tmp.buf) {
        free_inkling2_snapshot(tmp);
        return false;
    }
    ggml_backend_buffer_clear(tmp.buf, 0);

    const bool dst_is_host = ggml_backend_buffer_is_host(tmp.buf);
    const int expected_layout = is_2dsd ? 1 : 0;
    const bool base_valid =
        !state_only &&
        base_snap != nullptr &&
        base_snap != &out &&
        !base_snap->state_only &&
        base_snap->layout_kind == expected_layout &&
        base_snap->ctx != nullptr &&
        base_snap->buf != nullptr &&
        ggml_backend_buffer_is_host(base_snap->buf) &&
        base_snap->cur_pos > 0 &&
        base_snap->cur_pos <= pos &&
        (is_2dsd
            ? ((int) base_snap->prefix_k.size() == w.n_layer_phys && (int) base_snap->prefix_v.size() == w.n_layer_phys)
            : ((int) base_snap->k_cache.size() == w.n_layer_eff && (int) base_snap->v_cache.size() == w.n_layer_eff));
    const int base_rows = base_valid ? base_snap->cur_pos : 0;

    if (cache.target_backend) ggml_backend_synchronize(cache.target_backend);
    const bool need_remote = (!is_2dsd && global_rows > cache.global_local_cap && cache.remote_backend);
    if (need_remote && cache.remote_backend != cache.target_backend) {
        ggml_backend_synchronize(cache.remote_backend);
    }

    {
        std::vector<uint8_t> scratch;
        std::optional<PinnedTransfer::Scope> xfer_opt;
        PinnedTransfer::Scope * xfer = nullptr;
        if (transfer && dst_is_host) {
            xfer_opt.emplace(*transfer, cache.target_backend);
            xfer = &(*xfer_opt);
        }

        if (is_2dsd) {
            for (int ip_l = 0; ip_l < w.n_layer_phys; ++ip_l) {
                const bool is_swa = w.layers[(size_t) ip_l].is_swa;
                if (is_swa) {
                    copy_swa_d2h(cache.tree.prefix_k[(size_t) ip_l], tmp.prefix_k[(size_t) ip_l],
                                 pos, swa_rows, cache.swa_cap, dst_is_host, xfer, scratch);
                    copy_swa_d2h(cache.tree.prefix_v[(size_t) ip_l], tmp.prefix_v[(size_t) ip_l],
                                 pos, swa_rows, cache.swa_cap, dst_is_host, xfer, scratch);
                } else if (global_rows > 0) {
                    const ggml_tensor * bk = base_valid ? base_snap->prefix_k[(size_t) ip_l] : nullptr;
                    const ggml_tensor * bv = base_valid ? base_snap->prefix_v[(size_t) ip_l] : nullptr;
                    copy_rows_with_base_d2h(cache.tree.prefix_k[(size_t) ip_l], tmp.prefix_k[(size_t) ip_l],
                                            0, 0, global_rows, bk, base_rows, dst_is_host, xfer, scratch);
                    copy_rows_with_base_d2h(cache.tree.prefix_v[(size_t) ip_l], tmp.prefix_v[(size_t) ip_l],
                                            0, 0, global_rows, bv, base_rows, dst_is_host, xfer, scratch);
                }
                copy_full_tensor_d2h(cache.tree.prefix_conv[(size_t) ip_l], tmp.prefix_conv[(size_t) ip_l],
                                     dst_is_host, xfer);
            }
            if (draft_rows > 0) {
                for (int d = 0; d < w.twodsd.n_layer; ++d) {
                    copy_rows_with_base_d2h(cache.tree.draft_k[(size_t) d], tmp.draft_k[(size_t) d],
                                            draft_src_start, 0, draft_rows, nullptr, 0,
                                            dst_is_host, xfer, scratch);
                    copy_rows_with_base_d2h(cache.tree.draft_v[(size_t) d], tmp.draft_v[(size_t) d],
                                            draft_src_start, 0, draft_rows, nullptr, 0,
                                            dst_is_host, xfer, scratch);
                }
            }
        } else {
            const int n_slots = w.n_layer_eff;
            const int local_rows  = std::min(global_rows, cache.global_local_cap);
            const int remote_rows = global_rows - local_rows;
            for (int il = 0; il < n_slots; ++il) {
                const bool is_swa = w.layers[(size_t) w.phys_layer_for_slot(il)].is_swa;
                if (is_swa) {
                    copy_swa_d2h(cache.k_cache[(size_t) il], tmp.k_cache[(size_t) il],
                                 pos, swa_rows, cache.swa_cap, dst_is_host, xfer, scratch);
                    copy_swa_d2h(cache.v_cache[(size_t) il], tmp.v_cache[(size_t) il],
                                 pos, swa_rows, cache.swa_cap, dst_is_host, xfer, scratch);
                } else if (global_rows > 0) {
                    const ggml_tensor * bk = base_valid ? base_snap->k_cache[(size_t) il] : nullptr;
                    const ggml_tensor * bv = base_valid ? base_snap->v_cache[(size_t) il] : nullptr;
                    copy_rows_with_base_d2h(cache.k_cache[(size_t) il], tmp.k_cache[(size_t) il],
                                            0, 0, local_rows, bk, base_rows, dst_is_host, xfer, scratch);
                    copy_rows_with_base_d2h(cache.v_cache[(size_t) il], tmp.v_cache[(size_t) il],
                                            0, 0, local_rows, bv, base_rows, dst_is_host, xfer, scratch);
                    if (remote_rows > 0) {
                        const int gidx = w.slot_to_global_idx[(size_t) il];
                        copy_rows_with_base_d2h(cache.remote_k[(size_t) gidx], tmp.k_cache[(size_t) il],
                                                0, local_rows, remote_rows, bk, base_rows,
                                                dst_is_host, /*xfer=*/nullptr, scratch);
                        copy_rows_with_base_d2h(cache.remote_v[(size_t) gidx], tmp.v_cache[(size_t) il],
                                                0, local_rows, remote_rows, bv, base_rows,
                                                dst_is_host, /*xfer=*/nullptr, scratch);
                    }
                }
                copy_full_tensor_d2h(cache.conv_state[(size_t) il], tmp.conv_state[(size_t) il],
                                     dst_is_host, xfer);
            }
            if (w.dspark.loaded) {
                if (dspark_rows > 0) {
                    for (int d = 0; d < w.dspark.n_layer; ++d) {
                        copy_rows_with_base_d2h(cache.dspark_k[(size_t) d], tmp.dspark_k[(size_t) d],
                                                0, 0, dspark_rows, nullptr, 0, dst_is_host, xfer, scratch);
                        copy_rows_with_base_d2h(cache.dspark_v[(size_t) d], tmp.dspark_v[(size_t) d],
                                                0, 0, dspark_rows, nullptr, 0, dst_is_host, xfer, scratch);
                    }
                }
                copy_full_tensor_d2h(cache.last_taps_dev, tmp.last_taps, dst_is_host, xfer);
            }
        }
    }

    if (has_logits) {
        ggml_backend_tensor_set(tmp.logits_snap, logits, 0, (size_t) n_vocab * sizeof(float));
        tmp.logits.assign(logits, logits + n_vocab);
    }

    const int32_t meta[kInkling2SnapMetaElems] = {
        kInkling2SnapMetaVersion,
        expected_layout,
        pos,
        swa_rows,
        draft_pref_start,
        draft_rows,
        dspark_rows,
        has_logits ? 1 : 0,
        has_logits ? n_vocab : 0,
        state_only ? 1 : 0,
    };
    ggml_backend_tensor_set(tmp.meta_snap, meta, 0, sizeof(meta));

    tmp.used = true;
    tmp.layout_kind = expected_layout;
    tmp.cur_pos = pos;
    tmp.swa_rows = swa_rows;
    tmp.draft_pref_start = draft_pref_start;
    tmp.draft_rows = draft_rows;
    tmp.dspark_ctx_pos = dspark_rows;
    tmp.last_tok = last_tok;
    tmp.has_tokens = false;
    tmp.state_only = state_only;
    tmp.deferred = false;
    tmp.live_slot = -1;
    tmp.stored_bytes = ggml_backend_buffer_get_size(tmp.buf);

    free_inkling2_snapshot(out);
    std::swap(out, tmp);
    return true;
}

bool restore_inkling2_snapshot(const Inkling2Weights & w,
                               const Inkling2Snapshot & snap,
                               Inkling2Cache & cache,
                               const Inkling2Snapshot * kv_source,
                               bool skip_global_kv,
                               bool skip_swa_kv,
                               bool skip_draft_kv,
                               PinnedTransfer * transfer) {
    if (!cache.ctx || (!cache.buf && !cache.tree.is_slot_view)) return false;
    if (!snap.ctx || !snap.buf) return false;
    const bool is_2dsd = cache.tree.active;
    if (is_2dsd && cache.tree.n_seq_slots != 1) return false;
    const int expected_layout = is_2dsd ? 1 : 0;
    if (snap.layout_kind != expected_layout) return false;

    const int pos = snap.cur_pos;
    if (pos < 0 || pos > cache.max_ctx) return false;
    if (snap.swa_rows < 0 || snap.swa_rows > cache.swa_cap || snap.swa_rows > pos) return false;

    const bool valid_kv_override =
        kv_source != nullptr &&
        kv_source != &snap &&
        !kv_source->state_only &&
        !kv_source->deferred &&
        kv_source->layout_kind == expected_layout &&
        kv_source->ctx != nullptr &&
        kv_source->buf != nullptr &&
        kv_source->cur_pos >= pos;
    if (snap.state_only && !skip_global_kv && !valid_kv_override) return false;
    const Inkling2Snapshot * global_src = nullptr;
    if (!skip_global_kv && pos > 0) {
        if (kv_source) {
            if (!valid_kv_override) return false;
            global_src = kv_source;
        } else {
            global_src = &snap;
        }
    }

    // Validate all layer/draft bounds before touching device state.
    if (is_2dsd) {
        if ((int) snap.prefix_k.size() != w.n_layer_phys ||
            (int) snap.prefix_v.size() != w.n_layer_phys ||
            (int) snap.prefix_conv.size() != w.n_layer_phys ||
            (int) cache.tree.planes.size() != w.n_layer_phys) {
            return false;
        }
        if (global_src &&
            ((int) global_src->prefix_k.size() != w.n_layer_phys ||
             (int) global_src->prefix_v.size() != w.n_layer_phys)) {
            return false;
        }
        for (int ip_l = 0; ip_l < w.n_layer_phys; ++ip_l) {
            const int P = cache.tree.planes[(size_t) ip_l];
            const bool is_swa = w.layers[(size_t) ip_l].is_swa;
            if (!same_exact_layout(snap.prefix_conv[(size_t) ip_l], cache.tree.prefix_conv[(size_t) ip_l])) {
                return false;
            }
            if (is_swa) {
                if (!skip_swa_kv && snap.swa_rows > 0) {
                    if (!same_row_layout_4d(snap.prefix_k[(size_t) ip_l], cache.tree.prefix_k[(size_t) ip_l], P) ||
                        !same_row_layout_4d(snap.prefix_v[(size_t) ip_l], cache.tree.prefix_v[(size_t) ip_l], P) ||
                        snap.prefix_k[(size_t) ip_l]->ne[1] < snap.swa_rows ||
                        snap.prefix_v[(size_t) ip_l]->ne[1] < snap.swa_rows ||
                        cache.tree.prefix_k[(size_t) ip_l]->ne[1] < cache.swa_cap ||
                        cache.tree.prefix_v[(size_t) ip_l]->ne[1] < cache.swa_cap) {
                        return false;
                    }
                }
            } else if (global_src) {
                if (!same_row_layout_4d(global_src->prefix_k[(size_t) ip_l], cache.tree.prefix_k[(size_t) ip_l], P) ||
                    !same_row_layout_4d(global_src->prefix_v[(size_t) ip_l], cache.tree.prefix_v[(size_t) ip_l], P) ||
                    global_src->prefix_k[(size_t) ip_l]->ne[1] < pos ||
                    global_src->prefix_v[(size_t) ip_l]->ne[1] < pos ||
                    cache.tree.prefix_k[(size_t) ip_l]->ne[1] < pos ||
                    cache.tree.prefix_v[(size_t) ip_l]->ne[1] < pos) {
                    return false;
                }
            }
        }
        if (!skip_draft_kv) {
            if (snap.draft_rows < 0 || snap.draft_rows > cache.tree.draft_cap ||
                snap.draft_pref_start < 0 || snap.draft_pref_start > pos) {
                return false;
            }
            if ((int) snap.draft_k.size() != w.twodsd.n_layer ||
                (int) snap.draft_v.size() != w.twodsd.n_layer ||
                (int) cache.tree.draft_k.size() != w.twodsd.n_layer ||
                (int) cache.tree.draft_v.size() != w.twodsd.n_layer) {
                return false;
            }
            if (snap.draft_rows > 0) {
                for (int d = 0; d < w.twodsd.n_layer; ++d) {
                    if (!same_row_layout_3d(snap.draft_k[(size_t) d], cache.tree.draft_k[(size_t) d]) ||
                        !same_row_layout_3d(snap.draft_v[(size_t) d], cache.tree.draft_v[(size_t) d]) ||
                        snap.draft_k[(size_t) d]->ne[1] < snap.draft_rows ||
                        snap.draft_v[(size_t) d]->ne[1] < snap.draft_rows ||
                        cache.tree.draft_k[(size_t) d]->ne[1] < snap.draft_rows ||
                        cache.tree.draft_v[(size_t) d]->ne[1] < snap.draft_rows) {
                        return false;
                    }
                }
            }
        }
    } else {
        const int n_slots = w.n_layer_eff;
        if ((int) snap.k_cache.size() != n_slots ||
            (int) snap.v_cache.size() != n_slots ||
            (int) snap.conv_state.size() != n_slots) {
            return false;
        }
        if (global_src &&
            ((int) global_src->k_cache.size() != n_slots ||
             (int) global_src->v_cache.size() != n_slots)) {
            return false;
        }
        const int local_rows  = std::min(pos, cache.global_local_cap);
        const int remote_rows = pos - local_rows;
        if (global_src && remote_rows > 0 && (!cache.remote_backend || remote_rows > cache.remote_cap)) {
            return false;
        }
        for (int il = 0; il < n_slots; ++il) {
            if (!same_exact_layout(snap.conv_state[(size_t) il], cache.conv_state[(size_t) il])) {
                return false;
            }
            const bool is_swa = w.layers[(size_t) w.phys_layer_for_slot(il)].is_swa;
            if (is_swa) {
                if (!skip_swa_kv && snap.swa_rows > 0) {
                    if (!same_row_layout_3d(snap.k_cache[(size_t) il], cache.k_cache[(size_t) il]) ||
                        !same_row_layout_3d(snap.v_cache[(size_t) il], cache.v_cache[(size_t) il]) ||
                        snap.k_cache[(size_t) il]->ne[1] < snap.swa_rows ||
                        snap.v_cache[(size_t) il]->ne[1] < snap.swa_rows ||
                        cache.k_cache[(size_t) il]->ne[1] < cache.swa_cap ||
                        cache.v_cache[(size_t) il]->ne[1] < cache.swa_cap) {
                        return false;
                    }
                }
            } else if (global_src) {
                if (!same_row_layout_3d(global_src->k_cache[(size_t) il], cache.k_cache[(size_t) il]) ||
                    !same_row_layout_3d(global_src->v_cache[(size_t) il], cache.v_cache[(size_t) il]) ||
                    global_src->k_cache[(size_t) il]->ne[1] < pos ||
                    global_src->v_cache[(size_t) il]->ne[1] < pos ||
                    cache.k_cache[(size_t) il]->ne[1] < local_rows ||
                    cache.v_cache[(size_t) il]->ne[1] < local_rows) {
                    return false;
                }
                if (remote_rows > 0) {
                    const int gidx = w.slot_to_global_idx[(size_t) il];
                    if (gidx < 0 || gidx >= (int) cache.remote_k.size() || gidx >= (int) cache.remote_v.size() ||
                        !same_row_layout_3d(global_src->k_cache[(size_t) il], cache.remote_k[(size_t) gidx]) ||
                        !same_row_layout_3d(global_src->v_cache[(size_t) il], cache.remote_v[(size_t) gidx]) ||
                        cache.remote_k[(size_t) gidx]->ne[1] < remote_rows ||
                        cache.remote_v[(size_t) gidx]->ne[1] < remote_rows) {
                        return false;
                    }
                }
            }
        }
        if (!skip_draft_kv && w.dspark.loaded && snap.dspark_ctx_pos == pos && pos > 0) {
            const int dl = w.dspark.n_layer;
            if ((int) snap.dspark_k.size() != dl || (int) snap.dspark_v.size() != dl || !snap.last_taps ||
                !cache.last_taps_dev || !same_exact_layout(snap.last_taps, cache.last_taps_dev)) {
                return false;
            }
            for (int d = 0; d < dl; ++d) {
                if (!same_row_layout_3d(snap.dspark_k[(size_t) d], cache.dspark_k[(size_t) d]) ||
                    !same_row_layout_3d(snap.dspark_v[(size_t) d], cache.dspark_v[(size_t) d]) ||
                    snap.dspark_k[(size_t) d]->ne[1] < pos ||
                    snap.dspark_v[(size_t) d]->ne[1] < pos ||
                    cache.dspark_k[(size_t) d]->ne[1] < pos ||
                    cache.dspark_v[(size_t) d]->ne[1] < pos) {
                    return false;
                }
            }
        }
    }

    const bool snap_is_host   = ggml_backend_buffer_is_host(snap.buf);
    const bool global_is_host = global_src ? ggml_backend_buffer_is_host(global_src->buf) : false;
    bool used_xfer = false;
    const bool need_remote = (!is_2dsd && global_src && pos > cache.global_local_cap && cache.remote_backend);

    if (cache.target_backend) ggml_backend_synchronize(cache.target_backend);
    if (need_remote && cache.remote_backend != cache.target_backend) {
        ggml_backend_synchronize(cache.remote_backend);
    }

    {
        std::vector<uint8_t> scratch;
        std::optional<PinnedTransfer::Scope> xfer_opt;
        PinnedTransfer::Scope * xfer = nullptr;
        if (transfer && (snap_is_host || global_is_host)) {
            xfer_opt.emplace(*transfer, cache.target_backend);
            xfer = &(*xfer_opt);
            used_xfer = true;
        }

        if (is_2dsd) {
            for (int ip_l = 0; ip_l < w.n_layer_phys; ++ip_l) {
                const bool is_swa = w.layers[(size_t) ip_l].is_swa;
                if (is_swa) {
                    if (!skip_swa_kv && snap.swa_rows > 0) {
                        copy_swa_h2d(snap.prefix_k[(size_t) ip_l], cache.tree.prefix_k[(size_t) ip_l],
                                     pos, snap.swa_rows, cache.swa_cap,
                                     snap_is_host, snap_is_host ? xfer : nullptr, scratch);
                        copy_swa_h2d(snap.prefix_v[(size_t) ip_l], cache.tree.prefix_v[(size_t) ip_l],
                                     pos, snap.swa_rows, cache.swa_cap,
                                     snap_is_host, snap_is_host ? xfer : nullptr, scratch);
                    }
                } else if (global_src) {
                    copy_rows_h2d_range(global_src->prefix_k[(size_t) ip_l], 0,
                                        cache.tree.prefix_k[(size_t) ip_l], 0, pos,
                                        global_is_host, global_is_host ? xfer : nullptr, scratch);
                    copy_rows_h2d_range(global_src->prefix_v[(size_t) ip_l], 0,
                                        cache.tree.prefix_v[(size_t) ip_l], 0, pos,
                                        global_is_host, global_is_host ? xfer : nullptr, scratch);
                }
                copy_full_tensor_h2d(snap.prefix_conv[(size_t) ip_l], cache.tree.prefix_conv[(size_t) ip_l],
                                     snap_is_host, snap_is_host ? xfer : nullptr);
            }
            if (!skip_draft_kv && snap.draft_rows > 0) {
                for (int d = 0; d < w.twodsd.n_layer; ++d) {
                    copy_rows_h2d_range(snap.draft_k[(size_t) d], 0,
                                        cache.tree.draft_k[(size_t) d], 0, snap.draft_rows,
                                        snap_is_host, snap_is_host ? xfer : nullptr, scratch);
                    copy_rows_h2d_range(snap.draft_v[(size_t) d], 0,
                                        cache.tree.draft_v[(size_t) d], 0, snap.draft_rows,
                                        snap_is_host, snap_is_host ? xfer : nullptr, scratch);
                }
            }
        } else {
            const int n_slots = w.n_layer_eff;
            const int local_rows  = std::min(pos, cache.global_local_cap);
            const int remote_rows = pos - local_rows;
            for (int il = 0; il < n_slots; ++il) {
                const bool is_swa = w.layers[(size_t) w.phys_layer_for_slot(il)].is_swa;
                if (is_swa) {
                    if (!skip_swa_kv && snap.swa_rows > 0) {
                        copy_swa_h2d(snap.k_cache[(size_t) il], cache.k_cache[(size_t) il],
                                     pos, snap.swa_rows, cache.swa_cap,
                                     snap_is_host, snap_is_host ? xfer : nullptr, scratch);
                        copy_swa_h2d(snap.v_cache[(size_t) il], cache.v_cache[(size_t) il],
                                     pos, snap.swa_rows, cache.swa_cap,
                                     snap_is_host, snap_is_host ? xfer : nullptr, scratch);
                    }
                } else if (global_src) {
                    copy_rows_h2d_range(global_src->k_cache[(size_t) il], 0,
                                        cache.k_cache[(size_t) il], 0, local_rows,
                                        global_is_host, global_is_host ? xfer : nullptr, scratch);
                    copy_rows_h2d_range(global_src->v_cache[(size_t) il], 0,
                                        cache.v_cache[(size_t) il], 0, local_rows,
                                        global_is_host, global_is_host ? xfer : nullptr, scratch);
                    if (remote_rows > 0) {
                        const int gidx = w.slot_to_global_idx[(size_t) il];
                        copy_rows_h2d_range(global_src->k_cache[(size_t) il], local_rows,
                                            cache.remote_k[(size_t) gidx], 0, remote_rows,
                                            global_is_host, /*xfer=*/nullptr, scratch);
                        copy_rows_h2d_range(global_src->v_cache[(size_t) il], local_rows,
                                            cache.remote_v[(size_t) gidx], 0, remote_rows,
                                            global_is_host, /*xfer=*/nullptr, scratch);
                    }
                }
                copy_full_tensor_h2d(snap.conv_state[(size_t) il], cache.conv_state[(size_t) il],
                                     snap_is_host, snap_is_host ? xfer : nullptr);
            }
            if (!skip_draft_kv && w.dspark.loaded && snap.dspark_ctx_pos == pos && pos > 0) {
                for (int d = 0; d < w.dspark.n_layer; ++d) {
                    copy_rows_h2d_range(snap.dspark_k[(size_t) d], 0,
                                        cache.dspark_k[(size_t) d], 0, pos,
                                        snap_is_host, snap_is_host ? xfer : nullptr, scratch);
                    copy_rows_h2d_range(snap.dspark_v[(size_t) d], 0,
                                        cache.dspark_v[(size_t) d], 0, pos,
                                        snap_is_host, snap_is_host ? xfer : nullptr, scratch);
                }
                copy_full_tensor_h2d(snap.last_taps, cache.last_taps_dev,
                                     snap_is_host, snap_is_host ? xfer : nullptr);
            }
        }
    }

    if (cache.target_backend && !used_xfer) ggml_backend_synchronize(cache.target_backend);
    if (need_remote && cache.remote_backend != cache.target_backend) {
        ggml_backend_synchronize(cache.remote_backend);
    }

    cache.cur_pos = pos;
    if (is_2dsd) {
        cache.tree.prefix_len = pos;
        cache.tree.tree_synced = true;
        if (!skip_draft_kv) {
            cache.tree.draft_pref_start = snap.draft_pref_start;
        }
        cache.dspark_ctx_pos = pos;
    } else if (!skip_draft_kv) {
        cache.dspark_ctx_pos = (w.dspark.loaded && snap.dspark_ctx_pos == pos) ? pos : 0;
    }
    return true;
}

bool drop_inkling2_snapshot_kv(Inkling2Snapshot & snap,
                               const Inkling2Weights & w) {
    if (!snap.ctx || !snap.buf || snap.state_only || !snap.meta_snap || !snap.logits_snap) {
        return false;
    }
    const bool is_2dsd = (snap.layout_kind == 1);
    const size_t n_tensors = is_2dsd
        ? (snap.prefix_k.size() * 3 + snap.draft_k.size() * 2 + 2)
        : (snap.k_cache.size() * 3 + (snap.dspark_k.empty() ? 0 : snap.dspark_k.size() * 2 + 1) + 2);

    Inkling2Snapshot kept;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (n_tensors + 8) + 4096;
    ip.no_alloc = true;
    kept.ctx = ggml_init(ip);
    if (!kept.ctx) return false;

    std::vector<std::pair<const ggml_tensor *, ggml_tensor *>> copies;
    copies.reserve(n_tensors);
    auto dup_copy = [&](const ggml_tensor * t) -> ggml_tensor * {
        if (!t) return nullptr;
        ggml_tensor * dst = ggml_dup_tensor(kept.ctx, t);
        if (!dst) return nullptr;
        ggml_set_name(dst, t->name);
        copies.emplace_back(t, dst);
        return dst;
    };
    auto placeholder_3d = [&](const ggml_tensor * t) -> ggml_tensor * {
        if (!t) return nullptr;
        ggml_tensor * dst = ggml_new_tensor_3d(kept.ctx, t->type, t->ne[0], 1, t->ne[2]);
        if (!dst) return nullptr;
        ggml_set_name(dst, t->name);
        return dst;
    };
    auto placeholder_4d = [&](const ggml_tensor * t) -> ggml_tensor * {
        if (!t) return nullptr;
        ggml_tensor * dst = ggml_new_tensor_4d(kept.ctx, t->type, t->ne[0], 1, t->ne[2], t->ne[3]);
        if (!dst) return nullptr;
        ggml_set_name(dst, t->name);
        return dst;
    };

    if (is_2dsd) {
        if ((int) snap.prefix_k.size() != w.n_layer_phys ||
            (int) snap.prefix_v.size() != w.n_layer_phys ||
            (int) snap.prefix_conv.size() != w.n_layer_phys ||
            snap.draft_k.size() != snap.draft_v.size()) {
            free_inkling2_snapshot(kept);
            return false;
        }
        kept.prefix_k.assign((size_t) w.n_layer_phys, nullptr);
        kept.prefix_v.assign((size_t) w.n_layer_phys, nullptr);
        kept.prefix_conv.assign((size_t) w.n_layer_phys, nullptr);
        for (int ip_l = 0; ip_l < w.n_layer_phys; ++ip_l) {
            const bool is_swa = w.layers[(size_t) ip_l].is_swa;
            kept.prefix_k[(size_t) ip_l] = is_swa
                ? dup_copy(snap.prefix_k[(size_t) ip_l])
                : placeholder_4d(snap.prefix_k[(size_t) ip_l]);
            kept.prefix_v[(size_t) ip_l] = is_swa
                ? dup_copy(snap.prefix_v[(size_t) ip_l])
                : placeholder_4d(snap.prefix_v[(size_t) ip_l]);
            kept.prefix_conv[(size_t) ip_l] = dup_copy(snap.prefix_conv[(size_t) ip_l]);
            if (!kept.prefix_k[(size_t) ip_l] || !kept.prefix_v[(size_t) ip_l] ||
                !kept.prefix_conv[(size_t) ip_l]) {
                free_inkling2_snapshot(kept);
                return false;
            }
        }
        kept.draft_k.assign(snap.draft_k.size(), nullptr);
        kept.draft_v.assign(snap.draft_v.size(), nullptr);
        for (size_t d = 0; d < snap.draft_k.size(); ++d) {
            kept.draft_k[d] = dup_copy(snap.draft_k[d]);
            kept.draft_v[d] = dup_copy(snap.draft_v[d]);
            if (!kept.draft_k[d] || !kept.draft_v[d]) {
                free_inkling2_snapshot(kept);
                return false;
            }
        }
    } else {
        if ((int) snap.k_cache.size() != w.n_layer_eff ||
            (int) snap.v_cache.size() != w.n_layer_eff ||
            (int) snap.conv_state.size() != w.n_layer_eff ||
            snap.dspark_k.size() != snap.dspark_v.size()) {
            free_inkling2_snapshot(kept);
            return false;
        }
        kept.k_cache.assign((size_t) w.n_layer_eff, nullptr);
        kept.v_cache.assign((size_t) w.n_layer_eff, nullptr);
        kept.conv_state.assign((size_t) w.n_layer_eff, nullptr);
        for (int il = 0; il < w.n_layer_eff; ++il) {
            const bool is_swa = w.layers[(size_t) w.phys_layer_for_slot(il)].is_swa;
            kept.k_cache[(size_t) il] = is_swa
                ? dup_copy(snap.k_cache[(size_t) il])
                : placeholder_3d(snap.k_cache[(size_t) il]);
            kept.v_cache[(size_t) il] = is_swa
                ? dup_copy(snap.v_cache[(size_t) il])
                : placeholder_3d(snap.v_cache[(size_t) il]);
            kept.conv_state[(size_t) il] = dup_copy(snap.conv_state[(size_t) il]);
            if (!kept.k_cache[(size_t) il] || !kept.v_cache[(size_t) il] ||
                !kept.conv_state[(size_t) il]) {
                free_inkling2_snapshot(kept);
                return false;
            }
        }
        if (!snap.dspark_k.empty()) {
            if (!snap.last_taps) { free_inkling2_snapshot(kept); return false; }
            kept.dspark_k.assign(snap.dspark_k.size(), nullptr);
            kept.dspark_v.assign(snap.dspark_v.size(), nullptr);
            for (size_t d = 0; d < snap.dspark_k.size(); ++d) {
                kept.dspark_k[d] = dup_copy(snap.dspark_k[d]);
                kept.dspark_v[d] = dup_copy(snap.dspark_v[d]);
                if (!kept.dspark_k[d] || !kept.dspark_v[d]) {
                    free_inkling2_snapshot(kept);
                    return false;
                }
            }
            kept.last_taps = dup_copy(snap.last_taps);
            if (!kept.last_taps) { free_inkling2_snapshot(kept); return false; }
        }
    }

    kept.logits_snap = dup_copy(snap.logits_snap);
    kept.meta_snap   = ggml_dup_tensor(kept.ctx, snap.meta_snap);
    if (!kept.logits_snap || !kept.meta_snap) {
        free_inkling2_snapshot(kept);
        return false;
    }
    ggml_set_name(kept.meta_snap, snap.meta_snap->name);

    kept.buf = ggml_backend_alloc_ctx_tensors_from_buft(
        kept.ctx, ggml_backend_buffer_get_type(snap.buf));
    if (!kept.buf) {
        free_inkling2_snapshot(kept);
        return false;
    }
    ggml_backend_buffer_clear(kept.buf, 0);

    for (const auto & cp : copies) {
        ggml_backend_tensor_copy(const_cast<ggml_tensor *>(cp.first), cp.second);
    }
    int32_t meta[kInkling2SnapMetaElems] = {};
    ggml_backend_tensor_get(snap.meta_snap, meta, 0, sizeof(meta));
    meta[9] = 1; // state_only = 1
    ggml_backend_tensor_set(kept.meta_snap, meta, 0, sizeof(meta));

    kept.used = snap.used;
    kept.layout_kind = snap.layout_kind;
    kept.cur_pos = snap.cur_pos;
    kept.swa_rows = snap.swa_rows;
    kept.draft_pref_start = snap.draft_pref_start;
    kept.draft_rows = snap.draft_rows;
    kept.dspark_ctx_pos = snap.dspark_ctx_pos;
    kept.last_tok = snap.last_tok;
    kept.logits = snap.logits;
    kept.tokens = snap.tokens;
    kept.has_tokens = snap.has_tokens;
    kept.state_only = true;
    kept.deferred = false;
    kept.live_slot = -1;
    kept.stored_bytes = ggml_backend_buffer_get_size(kept.buf);

    free_inkling2_snapshot(snap);
    std::swap(snap, kept);
    return true;
}

bool adopt_inkling2_snapshot(const Inkling2Weights & w,
                             const Inkling2Cache & ref_cache,
                             ggml_context * ctx,
                             ggml_backend_buffer_t buf,
                             int cur_pos,
                             int32_t last_tok,
                             Inkling2Snapshot & out) {
    if (!ctx || !buf) return false;
    if (!ref_cache.buf && !ref_cache.tree.is_slot_view) return false;
    if (w.n_layer_phys <= 0 || (int) w.layers.size() != w.n_layer_phys) return false;
    if (cur_pos < 0 || cur_pos > ref_cache.max_ctx) return false;
    const bool is_2dsd = ref_cache.tree.active;
    const int expected_layout = is_2dsd ? 1 : 0;

    Inkling2Snapshot tmp;
    if (is_2dsd) {
        if ((int) ref_cache.tree.planes.size() != w.n_layer_phys) return false;
        tmp.prefix_k.assign((size_t) w.n_layer_phys, nullptr);
        tmp.prefix_v.assign((size_t) w.n_layer_phys, nullptr);
        tmp.prefix_conv.assign((size_t) w.n_layer_phys, nullptr);
        tmp.draft_k.assign((size_t) w.twodsd.n_layer, nullptr);
        tmp.draft_v.assign((size_t) w.twodsd.n_layer, nullptr);
    } else {
        tmp.k_cache.assign((size_t) w.n_layer_eff, nullptr);
        tmp.v_cache.assign((size_t) w.n_layer_eff, nullptr);
        tmp.conv_state.assign((size_t) w.n_layer_eff, nullptr);
        if (w.dspark.loaded) {
            tmp.dspark_k.assign((size_t) w.dspark.n_layer, nullptr);
            tmp.dspark_v.assign((size_t) w.dspark.n_layer, nullptr);
        }
    }

    bool ok = true;
    const char * why = nullptr;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t && ok; t = ggml_get_next_tensor(ctx, t)) {
        if (!t->name[0] || !t->buffer || !t->data) { ok = false; why = "invalid tensor"; break; }
        int idx = -1;
        if (std::strcmp(t->name, "snap_meta") == 0) {
            if (tmp.meta_snap) { ok = false; why = "duplicate snap_meta"; break; }
            tmp.meta_snap = t;
        } else if (std::strcmp(t->name, "snap_logits") == 0) {
            if (tmp.logits_snap) { ok = false; why = "duplicate snap_logits"; break; }
            tmp.logits_snap = t;
        } else if (is_2dsd && parse_indexed_name(t->name, "snap_pk_", idx)) {
            if (idx >= w.n_layer_phys || tmp.prefix_k[(size_t) idx]) { ok = false; why = "pk idx/dup"; break; }
            tmp.prefix_k[(size_t) idx] = t;
        } else if (is_2dsd && parse_indexed_name(t->name, "snap_pv_", idx)) {
            if (idx >= w.n_layer_phys || tmp.prefix_v[(size_t) idx]) { ok = false; why = "pv idx/dup"; break; }
            tmp.prefix_v[(size_t) idx] = t;
        } else if (is_2dsd && parse_indexed_name(t->name, "snap_pc_", idx)) {
            if (idx >= w.n_layer_phys || tmp.prefix_conv[(size_t) idx]) { ok = false; why = "pc idx/dup"; break; }
            tmp.prefix_conv[(size_t) idx] = t;
        } else if (is_2dsd && parse_indexed_name(t->name, "snap_dk_", idx)) {
            if (idx >= w.twodsd.n_layer || tmp.draft_k[(size_t) idx]) { ok = false; why = "dk idx/dup"; break; }
            tmp.draft_k[(size_t) idx] = t;
        } else if (is_2dsd && parse_indexed_name(t->name, "snap_dv_", idx)) {
            if (idx >= w.twodsd.n_layer || tmp.draft_v[(size_t) idx]) { ok = false; why = "dv idx/dup"; break; }
            tmp.draft_v[(size_t) idx] = t;
        } else if (!is_2dsd && parse_indexed_name(t->name, "snap_k_", idx)) {
            if (idx >= w.n_layer_eff || tmp.k_cache[(size_t) idx]) { ok = false; why = "k idx/dup"; break; }
            tmp.k_cache[(size_t) idx] = t;
        } else if (!is_2dsd && parse_indexed_name(t->name, "snap_v_", idx)) {
            if (idx >= w.n_layer_eff || tmp.v_cache[(size_t) idx]) { ok = false; why = "v idx/dup"; break; }
            tmp.v_cache[(size_t) idx] = t;
        } else if (!is_2dsd && parse_indexed_name(t->name, "snap_conv_", idx)) {
            if (idx >= w.n_layer_eff || tmp.conv_state[(size_t) idx]) { ok = false; why = "conv idx/dup"; break; }
            tmp.conv_state[(size_t) idx] = t;
        } else if (!is_2dsd && w.dspark.loaded && parse_indexed_name(t->name, "snap_ds_k_", idx)) {
            if (idx >= w.dspark.n_layer || tmp.dspark_k[(size_t) idx]) { ok = false; why = "ds_k idx/dup"; break; }
            tmp.dspark_k[(size_t) idx] = t;
        } else if (!is_2dsd && w.dspark.loaded && parse_indexed_name(t->name, "snap_ds_v_", idx)) {
            if (idx >= w.dspark.n_layer || tmp.dspark_v[(size_t) idx]) { ok = false; why = "ds_v idx/dup"; break; }
            tmp.dspark_v[(size_t) idx] = t;
        } else if (!is_2dsd && w.dspark.loaded && std::strcmp(t->name, "snap_ds_taps") == 0) {
            if (tmp.last_taps) { ok = false; why = "dup ds_taps"; break; }
            tmp.last_taps = t;
        } else {
            ok = false;
            why = "unexpected tensor";
            break;
        }
    }

    int32_t meta[kInkling2SnapMetaElems] = {};
    int swa_rows = 0, draft_pref_start = 0, draft_rows = 0, dspark_ctx_pos = 0, meta_n_vocab = 0;
    bool has_logits = false;
    if (ok) {
        if (!tmp.meta_snap || tmp.meta_snap->type != GGML_TYPE_I32 ||
            tmp.meta_snap->ne[0] != kInkling2SnapMetaElems || tmp.meta_snap->ne[1] != 1 ||
            tmp.meta_snap->ne[2] != 1 || tmp.meta_snap->ne[3] != 1) {
            ok = false;
            why = "invalid snap_meta";
        } else {
            ggml_backend_tensor_get(tmp.meta_snap, meta, 0, sizeof(meta));
            swa_rows         = meta[3];
            draft_pref_start = meta[4];
            draft_rows       = meta[5];
            dspark_ctx_pos   = meta[6];
            has_logits       = (meta[7] == 1);
            meta_n_vocab     = meta[8];
            const int expected_swa = std::min({cur_pos, w.swa_window, ref_cache.swa_cap});
            if (meta[0] != kInkling2SnapMetaVersion) { ok = false; why = "meta version"; }
            else if (meta[1] != expected_layout) { ok = false; why = "layout_kind mismatch"; }
            else if (meta[2] != cur_pos) { ok = false; why = "cur_pos mismatch"; }
            else if (swa_rows != expected_swa) {
                ok = false; why = "invalid swa_rows";
            } else if (is_2dsd && (draft_pref_start < 0 || draft_pref_start > cur_pos ||
                                   draft_rows != cur_pos - draft_pref_start)) {
                ok = false; why = "invalid draft bounds";
            } else if (is_2dsd && (draft_rows > kInkling2MaxDraftSnapRows || draft_rows > ref_cache.tree.draft_cap)) {
                ok = false; why = "draft_rows exceeds cap";
            } else if (!is_2dsd && (draft_pref_start != 0 || draft_rows != 0)) {
                ok = false; why = "unexpected draft bounds in 1D";
            } else if (is_2dsd && dspark_ctx_pos != 0) {
                ok = false; why = "unexpected dspark_ctx_pos in 2DSD";
            } else if (!is_2dsd && (dspark_ctx_pos != 0 && (!w.dspark.loaded || dspark_ctx_pos != cur_pos))) {
                ok = false; why = "invalid dspark_ctx_pos";
            } else if (meta[7] != 0 && meta[7] != 1) {
                ok = false; why = "invalid has_logits";
            } else if (has_logits && (meta_n_vocab <= 0 || (w.n_vocab_unpadded > 0 && meta_n_vocab != w.n_vocab_unpadded))) {
                ok = false; why = "invalid n_vocab";
            } else if (!has_logits && meta_n_vocab != 0) {
                ok = false; why = "unexpected n_vocab";
            } else if (meta[9] != 0) {
                ok = false; why = "cannot adopt state_only snapshot";
            }
        }
    }

    if (ok) {
        const int64_t exp_g = std::max<int64_t>(1, cur_pos);
        const int64_t exp_s = std::max<int64_t>(1, swa_rows);
        if (is_2dsd) {
            for (int ip_l = 0; ip_l < w.n_layer_phys && ok; ++ip_l) {
                const int P = ref_cache.tree.planes[(size_t) ip_l];
                const bool is_swa = w.layers[(size_t) ip_l].is_swa;
                const int64_t exp_rows = is_swa ? exp_s : exp_g;
                const ggml_tensor * pk = tmp.prefix_k[(size_t) ip_l];
                const ggml_tensor * pv = tmp.prefix_v[(size_t) ip_l];
                const ggml_tensor * pc = tmp.prefix_conv[(size_t) ip_l];
                if (!pk || !pv || !pc ||
                    pk->type != ref_cache.kv_type || pv->type != ref_cache.kv_type ||
                    pk->ne[0] != w.head_dim || pk->ne[1] != exp_rows || pk->ne[2] != w.n_head_kv || pk->ne[3] != P ||
                    pv->ne[0] != w.head_dim || pv->ne[1] != exp_rows || pv->ne[2] != w.n_head_kv || pv->ne[3] != P ||
                    pc->type != GGML_TYPE_F32 || pc->ne[0] != w.sconv_kernel - 1 ||
                    pc->ne[1] != w.sconv_channels || pc->ne[2] != P || pc->ne[3] != 1) {
                    ok = false; why = "2DSD prefix tensor mismatch"; break;
                }
            }
            const int64_t exp_d = std::max<int64_t>(1, draft_rows);
            for (int d = 0; d < w.twodsd.n_layer && ok; ++d) {
                const ggml_tensor * dk = tmp.draft_k[(size_t) d];
                const ggml_tensor * dv = tmp.draft_v[(size_t) d];
                if (!dk || !dv ||
                    dk->type != GGML_TYPE_F16 || dv->type != GGML_TYPE_F16 ||
                    dk->ne[0] != w.twodsd.head_dim || dk->ne[1] != exp_d || dk->ne[2] != w.twodsd.n_head_kv || dk->ne[3] != 1 ||
                    dv->ne[0] != w.twodsd.head_dim || dv->ne[1] != exp_d || dv->ne[2] != w.twodsd.n_head_kv || dv->ne[3] != 1) {
                    ok = false; why = "2DSD draft tensor mismatch"; break;
                }
            }
        } else {
            for (int il = 0; il < w.n_layer_eff && ok; ++il) {
                const bool is_swa = w.layers[(size_t) w.phys_layer_for_slot(il)].is_swa;
                const int64_t exp_rows = is_swa ? exp_s : exp_g;
                const ggml_tensor * kc = tmp.k_cache[(size_t) il];
                const ggml_tensor * vc = tmp.v_cache[(size_t) il];
                const ggml_tensor * cs = tmp.conv_state[(size_t) il];
                if (!kc || !vc || !cs ||
                    kc->type != ref_cache.kv_type || vc->type != ref_cache.kv_type ||
                    kc->ne[0] != w.head_dim || kc->ne[1] != exp_rows || kc->ne[2] != w.n_head_kv || kc->ne[3] != 1 ||
                    vc->ne[0] != w.head_dim || vc->ne[1] != exp_rows || vc->ne[2] != w.n_head_kv || vc->ne[3] != 1 ||
                    cs->type != GGML_TYPE_F32 || cs->ne[0] != w.sconv_kernel - 1 ||
                    cs->ne[1] != w.sconv_channels || cs->ne[2] != 1 || cs->ne[3] != 1) {
                    ok = false; why = "1D layer tensor mismatch"; break;
                }
            }
            if (ok && w.dspark.loaded) {
                const int64_t exp_ds = std::max<int64_t>(1, dspark_ctx_pos);
                for (int d = 0; d < w.dspark.n_layer && ok; ++d) {
                    const ggml_tensor * dk = tmp.dspark_k[(size_t) d];
                    const ggml_tensor * dv = tmp.dspark_v[(size_t) d];
                    if (!dk || !dv ||
                        dk->type != GGML_TYPE_F16 || dv->type != GGML_TYPE_F16 ||
                        dk->ne[0] != w.dspark.head_dim || dk->ne[1] != exp_ds || dk->ne[2] != w.dspark.n_head_kv || dk->ne[3] != 1 ||
                        dv->ne[0] != w.dspark.head_dim || dv->ne[1] != exp_ds || dv->ne[2] != w.dspark.n_head_kv || dv->ne[3] != 1) {
                        ok = false; why = "1D dspark tensor mismatch"; break;
                    }
                }
                if (ok && (!tmp.last_taps || tmp.last_taps->type != GGML_TYPE_F32 ||
                           tmp.last_taps->ne[0] != w.n_embd || tmp.last_taps->ne[1] != 4 ||
                           tmp.last_taps->ne[2] != 1 || tmp.last_taps->ne[3] != 1)) {
                    ok = false; why = "1D dspark taps mismatch";
                }
            }
        }
    }

    if (ok && !is_f32_col_vec(tmp.logits_snap, std::max<int64_t>(1, meta_n_vocab))) {
        ok = false;
        why = "snap_logits mismatch";
    }

    if (!ok) {
        std::fprintf(stderr, "[inkling2] snapshot adopt rejected: %s\n", why ? why : "mismatch");
        return false;
    }

    if (has_logits) {
        tmp.logits.resize((size_t) meta_n_vocab);
        ggml_backend_tensor_get(tmp.logits_snap, tmp.logits.data(), 0,
                                (size_t) meta_n_vocab * sizeof(float));
    }

    tmp.used = true;
    tmp.layout_kind = expected_layout;
    tmp.cur_pos = cur_pos;
    tmp.swa_rows = swa_rows;
    tmp.draft_pref_start = draft_pref_start;
    tmp.draft_rows = draft_rows;
    tmp.dspark_ctx_pos = dspark_ctx_pos;
    tmp.last_tok = last_tok;
    tmp.ctx = ctx;
    tmp.buf = buf;
    tmp.has_tokens = false;
    tmp.state_only = false;
    tmp.deferred = false;
    tmp.live_slot = -1;
    tmp.stored_bytes = ggml_backend_buffer_get_size(buf);

    free_inkling2_snapshot(out);
    std::swap(out, tmp);
    return true;
}

} // namespace luce::common
