// Shared Halo split-attention step scope for Qwen3.5 and Muse-Glimmer paged engines.
#pragma once

#include "common/batching/kv_slot_residency.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

namespace luce::common {

inline std::atomic<uint64_t> g_halo_generation{1};
inline std::atomic<uint64_t> g_halo_step_seq{0};

inline void halo_bump_generation() {
    g_halo_generation.fetch_add(1, std::memory_order_relaxed);
}

inline bool halo_probe_drain_ok() {
    ggml_halo_split_attn_desc probe{};
    int32_t probe_failed = 0;
    probe.step_failed = &probe_failed;
    ggml_backend_cuda_set_halo_split_attn(&probe);
    ggml_backend_cuda_set_halo_split_attn(nullptr);
    return probe_failed == 0;
}

inline int infer_halo_n_heads_and_layers(ggml_cgraph * graph,
                                          const std::vector<ggml_tensor *> & full_k,
                                          int n_rows, int n_kv_heads,
                                          std::vector<uint8_t> & layer_present,
                                          int & expected_layers) {
    layer_present.assign(full_k.size(), 0);
    expected_layers = 0;
    if (!graph || full_k.empty()) return 0;
    int n_heads = 0;
    const int n_nodes = ggml_graph_n_nodes(graph);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * n = ggml_graph_node(graph, i);
        if (!n || n->op != GGML_OP_PAGED_ATTN || !n->src[1]) {
            continue;
        }
        for (size_t l = 0; l < full_k.size(); ++l) {
            if (full_k[l] && n->src[1]->data == full_k[l]->data) {
                if (!n->src[0] || n->src[0]->ne[1] != n_rows || n->src[1]->ne[2] != n_kv_heads) {
                    return 0;
                }
                const int node_heads = (int)n->src[0]->ne[2];
                if (n_heads > 0 && node_heads != n_heads) return 0;
                if (!layer_present[l]) { layer_present[l] = 1; ++expected_layers; }
                n_heads = node_heads;
                break;
            }
        }
    }
    return n_heads;
}

struct HaloSplitAttnScope {
    bool armed = false;
    bool failed = false;
    int32_t step_failed = 0;
    int32_t layers_merged = 0;
    int32_t expected_layers = 0;
    uint32_t worker_error = 0;
    std::vector<uint8_t> layer_present;
    std::vector<const void *> layer_k_ptrs;
    std::vector<const uint8_t *> flat_chunk_ptrs;
    std::vector<const void *> flat_dcbox_ptrs;
    std::vector<int32_t> slot_chunk_offsets;
    std::vector<int32_t> slot_chunk_counts;
    std::vector<uint64_t> completed_step;
    HaloStepHeader step_header{};
    ggml_halo_split_attn_desc desc{};

    HaloSplitAttnScope(const KvSlotResidency * kvflash,
                       ggml_cgraph * graph,
                       const std::vector<ggml_tensor *> & full_k,
                       const std::vector<ggml_tensor *> & full_v,
                       int n_slots,
                       const int32_t * row_slots,
                       int n_rows,
                       int active_row_begin,
                       int active_row_end) {
        if (full_k.empty() || full_v.size() != full_k.size()) return;
        const ggml_tensor * k0 = full_k[0];
        if (!k0 || k0->type != GGML_TYPE_Q8_0 || !full_v[0] || full_v[0]->type != GGML_TYPE_Q8_0) return;
        if (active_row_begin < 0 || active_row_end <= active_row_begin || active_row_end > n_rows) return;

        // Collect all evicted mapped cold chunks + DC-Box planes for each unique active slot.
        std::vector<uint8_t> seen((size_t)n_slots, 0);
        slot_chunk_offsets.assign((size_t)n_slots, 0);
        slot_chunk_counts.assign((size_t)n_slots, 0);
        std::vector<const uint8_t *> slot_raw;
        std::vector<const void *> slot_dcbox;
        std::string err;
        for (int r = active_row_begin; r < active_row_end; ++r) {
            const int slot = row_slots[r];
            if (slot < 0 || slot >= n_slots || seen[slot]) continue;
            seen[slot] = 1;
            if (!kvflash->collect_evicted_halo_chunks(slot, slot_raw, slot_dcbox, err) ||
                slot_raw.size() != slot_dcbox.size()) {
                std::fprintf(stderr, "[kvflash] halo collect failed for slot %d: %s\n",
                             slot, err.empty() ? "raw/dcbox count mismatch" : err.c_str());
                failed = true;
                return;
            }
            if (slot_raw.empty()) continue;
            slot_chunk_offsets[slot] = (int32_t)flat_chunk_ptrs.size();
            slot_chunk_counts[slot] = (int32_t)slot_raw.size();
            flat_chunk_ptrs.insert(flat_chunk_ptrs.end(), slot_raw.begin(), slot_raw.end());
            flat_dcbox_ptrs.insert(flat_dcbox_ptrs.end(), slot_dcbox.begin(), slot_dcbox.end());
        }
        if (flat_chunk_ptrs.empty()) return;

        const int n_kv_heads = (int)k0->ne[2];
        const int n_heads = infer_halo_n_heads_and_layers(
            graph, full_k, n_rows, n_kv_heads, layer_present, expected_layers);
        if (n_heads <= 0 || expected_layers <= 0) {
            std::fprintf(stderr, "[kvflash] halo failed: no matching PAGED_ATTN node for n_rows=%d\n", n_rows);
            failed = true;
            return;
        }
        // At most the single unconsumed trailing layer (out_mode=None prefill chunk) may be absent.
        bool prefix_ok = (expected_layers >= (int)full_k.size() - 1);
        for (int l = 0; prefix_ok && l < expected_layers; ++l) {
            if (!layer_present[(size_t)l]) prefix_ok = false;
        }
        if (!prefix_ok) {
            std::fprintf(stderr, "[kvflash] halo failed: unexpected layer coverage %d/%zu\n",
                         expected_layers, full_k.size());
            failed = true;
            return;
        }

        layer_k_ptrs.reserve(full_k.size());
        for (ggml_tensor * kt : full_k) layer_k_ptrs.push_back(kt ? kt->data : nullptr);
        const int n_layers = (int)full_k.size();
        const int total_chunks = (int)flat_chunk_ptrs.size();
        const size_t plane_chunk_bytes = (size_t)kvflash->chunk_tokens() * k0->nb[1];
        const uint64_t step_id = g_halo_step_seq.fetch_add(1, std::memory_order_relaxed) + 1;

        step_header.generation         = g_halo_generation.load(std::memory_order_relaxed);
        step_header.step_id            = step_id;
        step_header.n_layers           = n_layers;
        step_header.n_heads            = n_heads;
        step_header.n_kv_heads         = n_kv_heads;
        step_header.n_rows             = n_rows;
        step_header.active_row_begin   = active_row_begin;
        step_header.active_row_end     = active_row_end;
        step_header.n_slots            = n_slots;
        step_header.total_chunks       = total_chunks;
        step_header.row_cap            = active_row_end - active_row_begin;
        step_header.slot_cap           = n_slots;
        step_header.chunk_cap          = total_chunks;
        step_header.epsilon            = 0.01f;
        step_header.chunk_ptrs         = flat_chunk_ptrs.data();
        step_header.dcbox_chunk_ptrs   = flat_dcbox_ptrs.data();
        step_header.row_slot_ids       = row_slots;
        step_header.slot_chunk_offsets = slot_chunk_offsets.data();
        step_header.slot_chunk_counts  = slot_chunk_counts.data();
        completed_step.assign((size_t)n_layers, 0);
        step_header.completed_step     = completed_step.data();
        step_header.error              = &worker_error;

        desc.n_layers           = n_layers;
        desc.n_kv_heads         = n_kv_heads;
        desc.chunk_tokens       = kvflash->chunk_tokens();
        desc.head_dim           = (int32_t)k0->ne[0];
        desc.plane_chunk_bytes  = plane_chunk_bytes;
        desc.v_chunk_offset     = (size_t)n_layers * (size_t)n_kv_heads * plane_chunk_bytes;
        desc.layer_k_ptrs       = layer_k_ptrs.data();
        desc.row_slot_ids       = row_slots;
        desc.n_rows             = n_rows;
        desc.active_row_begin   = active_row_begin;
        desc.active_row_end     = active_row_end;
        desc.n_slots            = n_slots;
        desc.total_chunks       = total_chunks;
        desc.chunk_ptrs         = flat_chunk_ptrs.data();
        desc.slot_chunk_offsets = slot_chunk_offsets.data();
        desc.slot_chunk_counts  = slot_chunk_counts.data();
        desc.step_id            = step_id;
        desc.step_failed        = &step_failed;
        desc.layers_merged      = &layers_merged;
        desc.dcbox_chunk_ptrs   = flat_dcbox_ptrs.data();
        desc.step               = &step_header;
        // Segmented HIP graphs keep PAGED_ATTN eager while replaying surrounding spans.
        ggml_backend_cuda_set_halo_split_attn(&desc);
        armed = true;
    }

    void finish() {
        if (!armed) return;
        ggml_backend_cuda_set_halo_split_attn(nullptr);
        armed = false;
    }

    ~HaloSplitAttnScope() { finish(); }
};

inline ggml_status compute_with_halo(ggml_backend_t backend, ggml_cgraph * graph,
                                     KvSlotResidency * kvflash,
                                     const std::vector<ggml_tensor *> & full_k,
                                     const std::vector<ggml_tensor *> & full_v,
                                     int n_slots, const std::vector<int32_t> & rows,
                                     int active_row_begin, int active_row_end,
                                     bool * halo_worker_poisoned = nullptr) {
    if (kvflash && kvflash->halo_mapped_requested() && halo_worker_poisoned && *halo_worker_poisoned) {
        return GGML_STATUS_FAILED;
    }
    std::optional<HaloSplitAttnScope> scope;
    if (kvflash && kvflash->halo_mapped_requested() && active_row_begin >= 0 &&
        active_row_end > active_row_begin && active_row_end <= (int)rows.size()) {
        scope.emplace(kvflash, graph, full_k, full_v, n_slots, rows.data(), (int)rows.size(),
                      active_row_begin, active_row_end);
        if (scope->failed) return GGML_STATUS_FAILED;
    }
    const ggml_status st = ggml_backend_graph_compute(backend, graph);
    if (scope && scope->armed) {
        scope->finish();  // Draining the worker can itself report an error.
        if (scope->step_failed || !halo_probe_drain_ok()) {
            if (halo_worker_poisoned) *halo_worker_poisoned = true;
            kvflash->quarantine_external_failure();
            std::fprintf(stderr, "[kvflash] halo worker drain failed; residency quarantined (merged=%d/%d step_failed=%d worker_error=%u)\n",
                         scope->layers_merged, scope->expected_layers,
                         scope->step_failed, scope->worker_error);
            return GGML_STATUS_FAILED;
        }
        int incomplete_layer = -1;
        for (int l = 0; l < scope->desc.n_layers; ++l) {
            if (scope->layer_present[(size_t)l] &&
                scope->completed_step[(size_t)l] != scope->step_header.step_id) {
                incomplete_layer = l;
                break;
            }
        }
        if (st != GGML_STATUS_SUCCESS || scope->step_failed || scope->worker_error ||
            scope->layers_merged != scope->expected_layers || incomplete_layer >= 0) {
            std::fprintf(stderr, "[kvflash] halo failed: st=%d merged=%d/%d step_failed=%d worker_error=%u incomplete_layer=%d\n",
                         (int)st, scope->layers_merged, scope->expected_layers,
                         scope->step_failed, scope->worker_error, incomplete_layer);
            return GGML_STATUS_FAILED;
        }
        static std::atomic_flag logged = ATOMIC_FLAG_INIT;
        if (scope->layers_merged == scope->desc.n_layers && !logged.test_and_set(std::memory_order_relaxed)) {
            std::fprintf(stderr, "[kvflash] halo merged %d layers, %d mapped chunks on hip:%d\n",
                         scope->layers_merged, scope->desc.total_chunks, ggml_backend_cuda_halo_device());
        }
    }
    return st;
}

}  // namespace luce::common
