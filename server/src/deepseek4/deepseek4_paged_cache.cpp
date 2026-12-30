#include "deepseek4_paged_cache.h"

#include "deepseek4_page_layout.h"

#ifndef LUCE_DS4_PLAN_ONLY
#include "deepseek4_internal.h"
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <limits>
#include <memory>

namespace luce::common {
namespace {
bool add_mul(uint64_t & dst, uint64_t a, uint64_t b) {
    if (a && b > std::numeric_limits<uint64_t>::max() / a) return false;
    const uint64_t v = a * b;
    if (dst > std::numeric_limits<uint64_t>::max() - v) return false;
    dst += v;
    return true;
}
}

DeepSeek4LayerGeometry deepseek4_layer_geometry_from_ratio(
        uint32_t ratio, int64_t head_dim, int64_t raw_rows, int64_t indexer_head_dim,
        bool is_kv_source, bool is_index_source) {
    DeepSeek4LayerGeometry g;
    g.ratio = ratio;
    g.head_dim = head_dim;
    g.raw_rows = raw_rows;
    g.is_kv_source = ratio > 0 && is_kv_source;
    g.is_index_source = ratio > 0 && is_index_source;
    g.has_comp = g.is_kv_source;
    if (g.has_comp) {
        // V4's ratio-4 CSA keeps the previous and current windows at double
        // width; every other pooling compressor keeps one window of `ratio`
        // rows; the ratio-1 latent is emitted per token and needs no state.
        if (ratio == 4) {
            g.comp_width = 2 * head_dim;
            g.comp_state_rows = 2 * (int64_t) ratio;
        } else if (ratio >= 2) {
            g.comp_width = head_dim;
            g.comp_state_rows = (int64_t) ratio;
        }
    }
    g.has_index = g.has_comp && g.is_index_source;
    if (g.has_index) {
        g.index_dim = indexer_head_dim;
        if (ratio == 4) {
            // V4 indexer compressor: width 2 * indexer head dim, same double buffer.
            g.index_state_width = 2 * indexer_head_dim;
            g.index_state_rows = 2 * (int64_t) ratio;
        }
    }
    return g;
}

bool plan_deepseek4_paged_pool_blocks(uint32_t max_ctx, uint32_t slots,
                                      uint64_t requested_tokens,
                                      uint32_t & physical_blocks) {
    physical_blocks = 0;
    if (!max_ctx || !slots) return false;
    const uint64_t blocks = requested_tokens
        ? 1 + (requested_tokens - 1) / DS4_PAGE_TOKENS
        : (1 + (uint64_t(max_ctx) - 1) / DS4_PAGE_TOKENS) * slots;
    if (!blocks) return false;
    if (blocks > UINT32_MAX / DS4_PAGE_TOKENS) return false;
    physical_blocks = static_cast<uint32_t>(blocks);
    return true;
}

bool prepare_deepseek4_gathered_lane_rows(
        const int32_t * slots, const int64_t * positions, uint32_t lanes,
        const int32_t * block_tables, uint32_t block_table_stride,
        uint32_t physical_blocks, uint32_t ratio,
        std::vector<DeepSeek4GatheredLaneRows> & out) {
    if (!slots || !positions || !block_tables || !block_table_stride ||
        !physical_blocks || (ratio != 0 && !ds4_compress_ratio_pages(ratio))) {
        return false;
    }
    std::vector<DeepSeek4GatheredLaneRows> prepared(lanes);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        auto & rows = prepared[lane];
        rows.slot = slots[lane];
        if (rows.slot < 0) continue; // Padding must remain entirely passive.
        // Padding lanes do not have a validated position. Keep the default
        // zero so inverse RoPE and compressor bookkeeping cannot inherit an
        // arbitrary positions[] value once callers use constant-width steps.
        rows.position = positions[lane];
        if (rows.position < 0) return false;
        const uint64_t pos = static_cast<uint64_t>(rows.position);
        // The current row is appended in-graph, so retain at most the 127
        // preceding rows that can coexist with it in the 128-row SWA window.
        const uint64_t first_raw = pos >= DS4_PAGE_TOKENS
            ? pos - DS4_PAGE_TOKENS + 1 : 0;
        rows.raw_history.reserve(static_cast<size_t>(pos - first_raw));
        for (uint64_t p = first_raw; p < pos; ++p) {
            rows.raw_history.push_back(
                int64_t(rows.slot) * DS4_PAGE_TOKENS + ds4_raw_ring_row(p));
        }
        rows.raw_history_valid =
            static_cast<uint32_t>(rows.raw_history.size());
        rows.raw_scatter = int64_t(rows.slot) * DS4_PAGE_TOKENS +
                           ds4_raw_ring_row(pos);
        // Validate all active pages even when this layer has no compressor.
        // Bound the position before reserving compressed history.
        const uint64_t current_logical_block = pos / DS4_PAGE_TOKENS;
        if (current_logical_block >= block_table_stride) return false;
        const int32_t * lane_table = block_tables + size_t(lane) * block_table_stride;
        for (uint64_t block = 0; block <= current_logical_block; ++block) {
            if (lane_table[block] < 0 || uint32_t(lane_table[block]) >= physical_blocks) {
                return false;
            }
        }
        if (!ratio) continue;
        const int32_t current_physical = lane_table[current_logical_block];

        // Every completed group before the current token contributes one
        // chronological row.  Looking up each logical page (rather than
        // assuming contiguous physical pages) is the reference behaviour.
        const uint64_t completed = pos / ratio;
        rows.compressed_history.reserve(static_cast<size_t>(completed));
        for (uint64_t group = 0; group < completed; ++group) {
            const uint64_t end_token = group * ratio + ratio - 1;
            const uint64_t logical_block = end_token / DS4_PAGE_TOKENS;
            const int32_t physical = lane_table[logical_block];
            uint64_t row = 0; bool emitted = false;
            if (!ds4_compressed_page_row(end_token, uint32_t(physical), ratio,
                                         row, emitted) || !emitted ||
                row > uint64_t(INT64_MAX)) return false;
            rows.compressed_history.push_back(static_cast<int64_t>(row));
        }
        rows.compressed_history_valid =
            static_cast<uint32_t>(rows.compressed_history.size());
        uint64_t scatter = 0;
        if (!ds4_compressed_page_row(pos, uint32_t(current_physical), ratio, scatter,
                                     rows.compressed_emitted) ||
            scatter > uint64_t(INT64_MAX)) return false;
        if (rows.compressed_emitted) rows.compressed_scatter = int64_t(scatter);
    }
    out = std::move(prepared);
    return true;
}

bool plan_deepseek4_paged_cache(uint32_t head_dim, uint32_t indexer_head_dim,
                                uint32_t slots, uint32_t max_ctx,
                                uint32_t physical_blocks,
                                const std::vector<DeepSeek4LayerGeometry> & layers,
                                DeepSeek4PagedCachePlan & out) {
    DeepSeek4PagedCachePlan p;
    if (!head_dim || !indexer_head_dim || !slots || !max_ctx ||
        !physical_blocks || layers.empty() ||
        physical_blocks > UINT32_MAX / DS4_PAGE_TOKENS) return false;
    p.slots = slots; p.max_ctx = max_ctx; p.physical_blocks = physical_blocks;
    p.max_blocks_per_sequence = 1 + (max_ctx - 1) / DS4_PAGE_TOKENS;
    p.ratios.resize(layers.size());
    p.physical_rows.resize(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        const DeepSeek4LayerGeometry & g = layers[i];
        const uint32_t r = g.ratio;
        p.ratios[i] = r;
        if (r != 0 && !ds4_compress_ratio_pages(r)) return false;
        if (uint64_t(g.head_dim) != head_dim || uint64_t(g.raw_rows) != DS4_PAGE_TOKENS) return false;
        if (!add_mul(p.raw_bytes, uint64_t(head_dim) * DS4_PAGE_TOKENS * 2, slots)) return false;
        if (!g.has_comp) continue;
        uint64_t rows = 0;
        if (!ds4_compressed_page_capacity(physical_blocks, r, rows)) return false;
        p.physical_rows[i] = rows;
        if (!add_mul(p.compressed_bytes, uint64_t(head_dim) * 2, rows)) return false;
        if (g.has_comp_state() &&
            !add_mul(p.state_bytes, uint64_t(g.comp_width) * uint64_t(g.comp_state_rows) * 8, slots)) {
            return false; // KV + score F32
        }
        if (g.has_index) {
            if (uint64_t(g.index_dim) != indexer_head_dim) return false;
            if (!add_mul(p.compressed_bytes, uint64_t(indexer_head_dim) * 2, rows)) return false;
            if (g.has_index_state() &&
                !add_mul(p.state_bytes,
                         uint64_t(g.index_state_width) * uint64_t(g.index_state_rows) * 8, slots)) {
                return false;
            }
        }
    }
    p.total_persistent_bytes = p.raw_bytes;
    if (p.total_persistent_bytes > UINT64_MAX - p.compressed_bytes) return false;
    p.total_persistent_bytes += p.compressed_bytes;
    if (p.total_persistent_bytes > UINT64_MAX - p.state_bytes) return false;
    p.total_persistent_bytes += p.state_bytes;
    out = std::move(p);
    return true;
}

bool plan_deepseek4_paged_cache(uint32_t head_dim, uint32_t indexer_head_dim,
                                uint32_t slots, uint32_t max_ctx,
                                uint32_t physical_blocks,
                                const std::vector<uint32_t> & ratios,
                                DeepSeek4PagedCachePlan & out) {
    std::vector<DeepSeek4LayerGeometry> layers;
    layers.reserve(ratios.size());
    for (uint32_t r : ratios) {
        layers.push_back(deepseek4_layer_geometry_from_ratio(
            r, head_dim, DS4_PAGE_TOKENS, indexer_head_dim,
            /*is_kv_source=*/r > 0, /*is_index_source=*/r == 4));
    }
    return plan_deepseek4_paged_cache(head_dim, indexer_head_dim, slots, max_ctx,
                                      physical_blocks, layers, out);
}

#ifndef LUCE_DS4_PLAN_ONLY
bool create_deepseek4_paged_cache(ggml_backend_t backend,
                                  const DeepSeek4Weights & w, uint32_t slots,
                                  uint32_t max_ctx, uint32_t physical_blocks,
                                  DeepSeek4PagedCache & out) {
    free_deepseek4_paged_cache(out);
    DeepSeek4PagedCachePlan plan;
    const std::vector<DeepSeek4LayerGeometry> geometry = deepseek4_layer_geometries(w);
    if (!backend || w.n_layer <= 0 || geometry.size() != size_t(w.n_layer) ||
        !plan_deepseek4_paged_cache(w.head_dim, w.n_indexer_head_dim, slots,
                                    max_ctx, physical_blocks, geometry, plan)) return false;
    try { out.pool = std::make_unique<PagedKvPool>(physical_blocks, slots, DS4_PAGE_TOKENS); }
    catch (...) { free_deepseek4_paged_cache(out); return false; }
    out.plan = plan;
    out.layers.resize(w.n_layer);
    ggml_init_params ip{ggml_tensor_overhead() * size_t(w.n_layer * 9 + 5) + 4096, nullptr, true};
    out.ctx = ggml_init(ip);
    if (!out.ctx) { free_deepseek4_paged_cache(out); return false; }
    // Readers of a shared compressed cache (V4.1) keep their ratio but own no
    // rows; bind through ds4_comp_cache() to reach the source's tensors.
    for (int il = 0; il < w.n_layer; ++il) {
        auto & l = out.layers[il]; const DeepSeek4LayerGeometry & g = geometry[il];
        l.ratio = g.ratio; l.physical_rows = plan.physical_rows[il];
        l.raw_kv = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F16, w.head_dim, DS4_PAGE_TOKENS, slots);
        if (!g.has_comp) continue;
        l.comp_kv = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F16, w.head_dim, l.physical_rows);
        if (g.has_comp_state()) {
            l.attn_compressor.state_kv = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, g.comp_width, g.comp_state_rows, slots);
            l.attn_compressor.state_score = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, g.comp_width, g.comp_state_rows, slots);
        }
        if (g.has_index) {
            l.index_comp_kv = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F16, g.index_dim, l.physical_rows);
            if (g.has_index_state()) {
                l.indexer_compressor.state_kv = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, g.index_state_width, g.index_state_rows, slots);
                l.indexer_compressor.state_score = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, g.index_state_width, g.index_state_rows, slots);
            }
        }
    }
    uint64_t raw_bytes = 0, compressed_bytes = 0, state_bytes = 0;
    for (const auto & layer : out.layers) {
        raw_bytes += ggml_nbytes(layer.raw_kv);
        for (const auto * tensor : {layer.comp_kv, layer.index_comp_kv}) {
            if (tensor) compressed_bytes += ggml_nbytes(tensor);
        }
        for (const auto * tensor : {layer.attn_compressor.state_kv,
                                   layer.attn_compressor.state_score,
                                   layer.indexer_compressor.state_kv,
                                   layer.indexer_compressor.state_score}) {
            if (tensor) state_bytes += ggml_nbytes(tensor);
        }
    }
    if (raw_bytes != plan.raw_bytes || compressed_bytes != plan.compressed_bytes ||
        state_bytes != plan.state_bytes) {
        std::fprintf(stderr, "[deepseek4] paged cache tensor sizes disagree with allocation plan\n");
        free_deepseek4_paged_cache(out);
        return false;
    }
    out.buf = ggml_backend_alloc_ctx_tensors(out.ctx, backend);
    if (!out.buf) { free_deepseek4_paged_cache(out); return false; }
    ggml_backend_buffer_clear(out.buf, 0);
    out.engram_tokens.assign(slots, {});
    return true;
}

void reset_deepseek4_paged_slot(DeepSeek4PagedCache & c, uint32_t slot) {
    if (!c.buf || slot >= c.plan.slots) return;
    auto clear_slot = [slot](ggml_tensor * tensor) {
        if (!tensor || tensor->ne[2] <= (int64_t) slot) return;
        const size_t bytes = tensor->nb[2];
        ggml_backend_tensor_memset(tensor, 0, (size_t) slot * bytes, bytes);
    };
    // A new sequence starts with no n-gram context.
    if (slot < c.engram_tokens.size()) c.engram_tokens[slot].reset();
    for (DeepSeek4PagedLayerCache & layer : c.layers) {
        clear_slot(layer.attn_compressor.state_kv);
        clear_slot(layer.attn_compressor.state_score);
        clear_slot(layer.indexer_compressor.state_kv);
        clear_slot(layer.indexer_compressor.state_score);
    }
}

namespace {

bool paged_same_rows(const ggml_tensor * a, const ggml_tensor * b) {
    return a && b && a->type == b->type && a->ne[0] == b->ne[0] && a->nb[1] == b->nb[1];
}

ggml_backend_buffer_t paged_tensor_buf(const ggml_tensor * t) {
    return t ? (t->view_src ? t->view_src->buffer : t->buffer) : nullptr;
}

bool paged_can_direct_row_copy(const ggml_tensor * from, const ggml_tensor * to) {
    const ggml_backend_buffer_t sb = paged_tensor_buf(from);
    const ggml_backend_buffer_t db = paged_tensor_buf(to);
    if (!sb || !db || !from->data || !to->data) return false;
    if (from->nb[0] != to->nb[0] || from->nb[1] != ggml_row_size(from->type, from->ne[0])) {
        return false;
    }
    const bool src_host = ggml_backend_buffer_is_host(sb);
    const bool dst_host = ggml_backend_buffer_is_host(db);
    if (src_host && dst_host) return true;
    return !src_host && !dst_host &&
           ggml_backend_buffer_get_type(sb) == ggml_backend_buffer_get_type(db);
}

void paged_direct_copy_rows(const ggml_tensor * from, size_t src_off,
                            ggml_tensor * to, size_t dst_off, int64_t n_rows) {
    const ggml_backend_buffer_t sb = paged_tensor_buf(from);
    const ggml_backend_buffer_t db = paged_tensor_buf(to);
    const size_t bytes = (size_t) n_rows * from->nb[1];
    if (ggml_backend_buffer_is_host(sb) && ggml_backend_buffer_is_host(db)) {
        std::memcpy(static_cast<char *>(to->data) + dst_off,
                    static_cast<const char *>(from->data) + src_off, bytes);
        return;
    }
    ggml_tensor v_src{};
    v_src.type = from->type;
    v_src.buffer = sb;
    v_src.ne[0] = from->ne[0];
    v_src.ne[1] = n_rows;
    v_src.ne[2] = 1;
    v_src.ne[3] = 1;
    v_src.nb[0] = from->nb[0];
    v_src.nb[1] = from->nb[1];
    v_src.nb[2] = bytes;
    v_src.nb[3] = bytes;
    v_src.data = static_cast<char *>(from->data) + src_off;

    ggml_tensor v_dst = v_src;
    v_dst.buffer = db;
    v_dst.data = static_cast<char *>(to->data) + dst_off;
    ggml_backend_tensor_copy(&v_src, &v_dst);
}

bool paged_copy_row_span(const ggml_tensor * from, size_t src_off,
                         ggml_tensor * to, size_t dst_off, int64_t n_rows,
                         std::vector<uint8_t> & host_scratch) {
    if (n_rows <= 0) return true;
    if (!paged_same_rows(from, to)) return false;
    const size_t bytes = size_t(n_rows) * from->nb[1];
    if (src_off > ggml_nbytes(from) || bytes > ggml_nbytes(from) - src_off ||
        dst_off > ggml_nbytes(to) || bytes > ggml_nbytes(to) - dst_off) {
        return false;
    }
    const ggml_backend_buffer_t sb = paged_tensor_buf(from);
    const ggml_backend_buffer_t db = paged_tensor_buf(to);
    if (!sb || !db) return false;
    const bool src_host = ggml_backend_buffer_is_host(sb);
    const bool dst_host = ggml_backend_buffer_is_host(db);
    const bool row_packed = from->nb[1] == ggml_row_size(from->type, from->ne[0]) &&
                            to->nb[1] == ggml_row_size(to->type, to->ne[0]);
    if (paged_can_direct_row_copy(from, to)) {
        paged_direct_copy_rows(from, src_off, to, dst_off, n_rows);
        return true;
    }
    if (src_host && !dst_host && row_packed && from->data) {
        ggml_backend_tensor_set(to, static_cast<const char *>(from->data) + src_off,
                                dst_off, bytes);
        return true;
    }
    if (!src_host && dst_host && row_packed && to->data) {
        ggml_backend_tensor_get(from, static_cast<char *>(to->data) + dst_off,
                                src_off, bytes);
        return true;
    }
    host_scratch.resize(bytes);
    ggml_backend_tensor_get(from, host_scratch.data(), src_off, bytes);
    ggml_backend_tensor_set(to, host_scratch.data(), dst_off, bytes);
    return true;
}

bool paged_plane_compatible(const ggml_tensor * from, const ggml_tensor * to) {
    if (!from && !to) return true;
    return paged_same_rows(from, to) && from->ne[1] == to->ne[1] &&
           ggml_nbytes(from) == to->nb[2];
}

// One whole slot plane of a [width, rows, slots] tensor from a [width, rows] one.
bool paged_copy_plane(const ggml_tensor * from, ggml_tensor * to, uint32_t slot,
                      std::vector<uint8_t> & host_scratch) {
    if (!from && !to) return true;
    if (!paged_plane_compatible(from, to) || to->ne[2] <= (int64_t) slot) return false;
    const size_t bytes = ggml_nbytes(from);
    if (paged_can_direct_row_copy(from, to) && ggml_is_contiguous(from)) {
        paged_direct_copy_rows(from, 0, to, size_t(slot) * to->nb[2], from->ne[1]);
        return true;
    }
    const ggml_backend_buffer_t sb = paged_tensor_buf(from);
    if (sb && ggml_backend_buffer_is_host(sb) && ggml_is_contiguous(from) && from->data) {
        ggml_backend_tensor_set(to, from->data, size_t(slot) * to->nb[2], bytes);
        return true;
    }
    host_scratch.resize(bytes);
    ggml_backend_tensor_get(from, host_scratch.data(), 0, bytes);
    ggml_backend_tensor_set(to, host_scratch.data(), size_t(slot) * to->nb[2], bytes);
    return true;
}

// Completed compression groups [start_group, end_group) moved between linear
// rows and paged rows (to_paged == true: linear src -> paged dst; false:
// paged src -> linear dst). Contiguous physical blocks coalesce into one span.
bool paged_copy_groups(const ggml_tensor * from, ggml_tensor * to,
                       uint32_t ratio, int start_group, int end_group,
                       const int32_t * block_table, uint32_t block_table_len,
                       bool to_paged,
                       std::vector<uint8_t> & host_scratch) {
    if (start_group == end_group) return true;
    if (!block_table || !ds4_compress_ratio_pages(ratio) ||
        start_group < 0 || end_group < start_group ||
        !paged_same_rows(from, to)) {
        return false;
    }
    const ggml_tensor * linear = to_paged ? from : to;
    const ggml_tensor * paged = to_paged ? to : from;
    if (end_group > linear->ne[1]) return false;
    const int per_block = int(DS4_PAGE_TOKENS / ratio);
    for (int g = start_group; g < end_group;) {
        const uint64_t end_token = uint64_t(g) * ratio + ratio - 1;
        const uint64_t logical = end_token / DS4_PAGE_TOKENS;
        if (logical >= block_table_len || block_table[logical] < 0) return false;
        uint64_t row = 0; bool emitted = false;
        if (!ds4_compressed_page_row(end_token, uint32_t(block_table[logical]), ratio, row, emitted) ||
            !emitted || row >= uint64_t(paged->ne[1])) {
            return false;
        }
        int run = std::min(end_group - g, per_block - int((end_token % DS4_PAGE_TOKENS) / ratio));
        uint64_t cur_logical = logical;
        uint32_t cur_phys = uint32_t(block_table[logical]);
        while (g + run < end_group && cur_logical + 1 < block_table_len) {
            if (block_table[cur_logical + 1] < 0) break;
            const uint32_t next_phys = uint32_t(block_table[cur_logical + 1]);
            if (next_phys != cur_phys + 1) break;
            const uint64_t next_end = uint64_t(g + run) * ratio + ratio - 1;
            uint64_t next_row = 0; bool next_emitted = false;
            if (!ds4_compressed_page_row(next_end, next_phys, ratio, next_row, next_emitted) ||
                !next_emitted || next_row != row + uint64_t(run)) {
                break;
            }
            run += std::min(end_group - (g + run), per_block);
            ++cur_logical;
            cur_phys = next_phys;
        }
        if (row + uint64_t(run) > uint64_t(paged->ne[1])) return false;
        const size_t linear_off = size_t(g) * linear->nb[1];
        const size_t paged_off = size_t(row) * paged->nb[1];
        const size_t src_off = to_paged ? linear_off : paged_off;
        const size_t dst_off = to_paged ? paged_off : linear_off;
        if (!paged_copy_row_span(from, src_off, to, dst_off, run, host_scratch)) return false;
        g += run;
    }
    return true;
}

}  // namespace

bool import_deepseek4_paged_slot(const DeepSeek4Cache & src, int n_tokens,
                                 DeepSeek4PagedCache & dst, uint32_t slot,
                                 const int32_t * block_table, uint32_t block_table_len,
                                 std::string & error,
                                 uint32_t skip_blocks) {
    const auto fail = [&](const char * why) { error = why; return false; };
    if (!dst.buf || slot >= dst.plan.slots || n_tokens <= 0 || !block_table ||
        src.layers.size() != dst.layers.size()) return fail("invalid paged import request");
    const uint64_t blocks_needed = (uint64_t(n_tokens) + DS4_PAGE_TOKENS - 1) / DS4_PAGE_TOKENS;
    if (blocks_needed > block_table_len) return fail("paged import exceeds the block table");
    if (skip_blocks > uint64_t(n_tokens) / DS4_PAGE_TOKENS) {
        return fail("paged import skip_blocks exceeds full prefix blocks");
    }
    for (uint64_t b = 0; b < blocks_needed; ++b) {
        if (block_table[b] < 0 || uint32_t(block_table[b]) >= dst.plan.physical_blocks)
            return fail("paged import block is not allocated");
    }
    std::vector<uint8_t> host_scratch;
    for (size_t il = 0; il < dst.layers.size(); ++il) {
        const DeepSeek4LayerCache & s = src.layers[il];
        DeepSeek4PagedLayerCache & d = dst.layers[il];
        // The single-request ring has the paged ring's 128 rows and the same
        // position % 128 indexing, so the whole ring moves as one plane.
        if (!paged_same_rows(s.raw_kv, d.raw_kv) || s.raw_kv->ne[1] != int64_t(DS4_PAGE_TOKENS) ||
            ggml_nbytes(s.raw_kv) != d.raw_kv->nb[2]) return fail("raw ring layouts differ");
        if (!paged_copy_plane(s.raw_kv, d.raw_kv, slot, host_scratch)) {
            return fail("raw ring copy failed");
        }
        // A layer reading another layer's compressed rows (V4.1) owns none.
        if (!d.ratio || !d.comp_kv) continue;
        const int groups = n_tokens / int(d.ratio);
        const int start_group = int(skip_blocks) * int(DS4_PAGE_TOKENS / d.ratio);
        if (s.n_comp != groups) return fail("compressed row count does not match the prefix");
        if (!paged_copy_groups(s.comp_kv, d.comp_kv, d.ratio, start_group, groups,
                               block_table, block_table_len, /*to_paged=*/true, host_scratch)) {
            return fail("compressed row copy failed");
        }
        if (!paged_copy_plane(s.attn_compressor.state_kv, d.attn_compressor.state_kv, slot, host_scratch) ||
            !paged_copy_plane(s.attn_compressor.state_score, d.attn_compressor.state_score, slot, host_scratch)) {
            return fail("compressor state copy failed");
        }
        if (d.index_comp_kv) {
            if (s.n_index_comp != groups) return fail("indexer row count does not match the prefix");
            if (!paged_copy_groups(s.index_comp_kv, d.index_comp_kv, d.ratio, start_group, groups,
                                   block_table, block_table_len, /*to_paged=*/true, host_scratch) ||
                !paged_copy_plane(s.indexer_compressor.state_kv, d.indexer_compressor.state_kv, slot, host_scratch) ||
                !paged_copy_plane(s.indexer_compressor.state_score, d.indexer_compressor.state_score, slot, host_scratch)) {
                return fail("indexer copy failed");
            }
        }
    }
    if (dst.engram_tokens.size() < dst.plan.slots) dst.engram_tokens.resize(dst.plan.slots);
    dst.engram_tokens[slot] = src.engram_tokens;
    return true;
}

bool import_deepseek4_paged_blocks(const DeepSeek4Cache & src,
                                   uint32_t first_block, uint32_t end_block,
                                   DeepSeek4PagedCache & dst,
                                   const int32_t * block_table, uint32_t block_table_len,
                                   std::string & error) {
    const auto fail = [&](const char * why) { error = why; return false; };
    if (!dst.buf || src.layers.size() != dst.layers.size() ||
        first_block > end_block || end_block > block_table_len) {
        return fail("invalid paged block import request");
    }
    if (first_block == end_block) return true;
    if (!block_table) return fail("missing block table for paged block import");
    for (uint32_t b = first_block; b < end_block; ++b) {
        if (block_table[b] < 0 || uint32_t(block_table[b]) >= dst.plan.physical_blocks) {
            return fail("paged block import block is not allocated");
        }
    }
    std::vector<uint8_t> host_scratch;
    for (size_t il = 0; il < dst.layers.size(); ++il) {
        const DeepSeek4LayerCache & s = src.layers[il];
        DeepSeek4PagedLayerCache & d = dst.layers[il];
        if (!d.ratio || !d.comp_kv) continue;
        const uint64_t per_block = DS4_PAGE_TOKENS / d.ratio;
        const uint64_t start_group = uint64_t(first_block) * per_block;
        const uint64_t end_group = uint64_t(end_block) * per_block;
        if (end_group > uint64_t(std::numeric_limits<int>::max())) {
            return fail("paged block import group index overflow");
        }
        if (!paged_copy_groups(s.comp_kv, d.comp_kv, d.ratio,
                               int(start_group), int(end_group),
                               block_table, block_table_len, /*to_paged=*/true, host_scratch)) {
            return fail("paged block import compressed row copy failed");
        }
        if (d.index_comp_kv &&
            !paged_copy_groups(s.index_comp_kv, d.index_comp_kv, d.ratio,
                               int(start_group), int(end_group),
                               block_table, block_table_len, /*to_paged=*/true, host_scratch)) {
            return fail("paged block import indexer row copy failed");
        }
    }
    return true;
}

bool export_deepseek4_paged_blocks_to_staging(const DeepSeek4PagedCache & src,
                                              const int32_t * block_table, uint32_t block_table_len,
                                              uint32_t first_block, uint32_t end_block,
                                              DeepSeek4Cache & dst,
                                              std::string & error) {
    const auto fail = [&](const char * why) { error = why; return false; };
    if (!src.buf || src.layers.size() != dst.layers.size() ||
        first_block > end_block || end_block > block_table_len) {
        return fail("invalid paged block export request");
    }
    if (first_block == end_block) return true;
    if (!block_table) return fail("missing block table for paged block export");
    for (uint32_t b = first_block; b < end_block; ++b) {
        if (block_table[b] < 0 || uint32_t(block_table[b]) >= src.plan.physical_blocks) {
            return fail("paged block export block is not allocated");
        }
    }
    std::vector<uint8_t> host_scratch;
    for (size_t il = 0; il < src.layers.size(); ++il) {
        const DeepSeek4PagedLayerCache & s = src.layers[il];
        DeepSeek4LayerCache & d = dst.layers[il];
        if (!s.ratio || !s.comp_kv) continue;
        const uint64_t per_block = DS4_PAGE_TOKENS / s.ratio;
        const uint64_t start_group = uint64_t(first_block) * per_block;
        const uint64_t end_group = uint64_t(end_block) * per_block;
        if (end_group > uint64_t(std::numeric_limits<int>::max())) {
            return fail("paged block export group index overflow");
        }
        if (!paged_copy_groups(s.comp_kv, d.comp_kv, s.ratio,
                               int(start_group), int(end_group),
                               block_table, block_table_len, /*to_paged=*/false, host_scratch)) {
            return fail("paged block export compressed row copy failed");
        }
        if (first_block == 0) {
            d.n_comp = std::max(d.n_comp, int(end_group));
        }
        if (s.index_comp_kv) {
            if (!paged_copy_groups(s.index_comp_kv, d.index_comp_kv, s.ratio,
                                   int(start_group), int(end_group),
                                   block_table, block_table_len, /*to_paged=*/false, host_scratch)) {
                return fail("paged block export indexer row copy failed");
            }
            if (first_block == 0) {
                d.n_index_comp = std::max(d.n_index_comp, int(end_group));
            }
        }
    }
    return true;
}

bool restore_deepseek4_paged_slot(const DeepSeek4Snapshot & snap,
                                  const DeepSeek4Snapshot * rows_from,
                                  DeepSeek4PagedCache & dst, uint32_t slot,
                                  const int32_t * block_table, uint32_t block_table_len,
                                  uint32_t shared_prefix_blocks,
                                  std::string & error) {
    const auto fail = [&](const char * why) { error = why; return false; };
    if (!dst.buf || slot >= dst.plan.slots || !snap.ctx || !snap.buf ||
        snap.cur_pos < 0 || uint32_t(snap.cur_pos) > dst.plan.max_ctx ||
        snap.layers.size() != dst.layers.size()) {
        return fail("invalid paged snapshot restore request");
    }
    const uint64_t blocks_needed = snap.cur_pos > 0
        ? (uint64_t(snap.cur_pos) + DS4_PAGE_TOKENS - 1) / DS4_PAGE_TOKENS : 0;
    if (blocks_needed > block_table_len) {
        return fail("paged snapshot restore exceeds the block table");
    }
    if (shared_prefix_blocks > uint32_t(snap.cur_pos) / DS4_PAGE_TOKENS) {
        return fail("shared_prefix_blocks exceeds full snapshot blocks");
    }
    if (blocks_needed > 0 && !block_table) {
        return fail("missing block table for paged snapshot restore");
    }
    for (uint64_t b = 0; b < blocks_needed; ++b) {
        if (block_table[b] < 0 || uint32_t(block_table[b]) >= dst.plan.physical_blocks) {
            return fail("paged snapshot restore block is not allocated");
        }
    }
    const DeepSeek4Snapshot * row_src = &snap;
    if (snap.state_only) {
        if (!rows_from || rows_from == &snap || !rows_from->ctx || !rows_from->buf ||
            rows_from->state_only || rows_from->cur_pos < snap.cur_pos ||
            rows_from->layers.size() != snap.layers.size()) {
            return fail("state-only snapshot without valid row donor");
        }
        row_src = rows_from;
    }

    // Validate all layers before mutating the paged slot.
    for (size_t il = 0; il < dst.layers.size(); ++il) {
        const auto & s = snap.layers[il];
        const auto & r = row_src->layers[il];
        const auto & d = dst.layers[il];
        if (!paged_plane_compatible(s.raw_kv, d.raw_kv) ||
            !s.raw_kv || s.raw_kv->ne[1] != int64_t(DS4_PAGE_TOKENS)) {
            return fail("paged snapshot restore raw ring layout mismatch");
        }
        if (!d.ratio || !d.comp_kv) {
            if (s.comp_kv || s.n_comp != 0 || s.index_comp_kv || s.n_index_comp != 0) {
                return fail("paged snapshot restore reader layer mismatch");
            }
            continue;
        }
        const uint64_t per_block = DS4_PAGE_TOKENS / d.ratio;
        const uint64_t start_group = uint64_t(shared_prefix_blocks) * per_block;
        const int expected_n_comp = int(uint64_t(snap.cur_pos) / d.ratio);
        if (s.n_comp != expected_n_comp || start_group > uint64_t(s.n_comp) ||
            !r.comp_kv || r.n_comp < s.n_comp || r.comp_kv->ne[1] < s.n_comp ||
            !paged_same_rows(r.comp_kv, d.comp_kv)) {
            return fail("paged snapshot restore compressed rows mismatch");
        }
        if (!paged_plane_compatible(s.attn_compressor.state_kv, d.attn_compressor.state_kv) ||
            !paged_plane_compatible(s.attn_compressor.state_score, d.attn_compressor.state_score)) {
            return fail("paged snapshot restore compressor state mismatch");
        }
        if (d.index_comp_kv) {
            const int expected_n_index_comp = int(uint64_t(snap.cur_pos) / d.ratio);
            if (s.n_index_comp != expected_n_index_comp || start_group > uint64_t(s.n_index_comp) ||
                !r.index_comp_kv || r.n_index_comp < s.n_index_comp ||
                r.index_comp_kv->ne[1] < s.n_index_comp ||
                !paged_same_rows(r.index_comp_kv, d.index_comp_kv) ||
                !paged_plane_compatible(s.indexer_compressor.state_kv, d.indexer_compressor.state_kv) ||
                !paged_plane_compatible(s.indexer_compressor.state_score, d.indexer_compressor.state_score)) {
                return fail("paged snapshot restore indexer mismatch");
            }
        } else if (s.index_comp_kv || s.n_index_comp != 0) {
            return fail("paged snapshot restore unexpected indexer rows");
        }
    }

    std::vector<uint8_t> host_scratch;
    for (size_t il = 0; il < dst.layers.size(); ++il) {
        const auto & s = snap.layers[il];
        const auto & r = row_src->layers[il];
        auto & d = dst.layers[il];
        if (!paged_copy_plane(s.raw_kv, d.raw_kv, slot, host_scratch)) {
            return fail("paged snapshot restore raw ring copy failed");
        }
        if (!d.ratio || !d.comp_kv) continue;
        const int start_group = int(uint64_t(shared_prefix_blocks) * (DS4_PAGE_TOKENS / d.ratio));
        if (!paged_copy_groups(r.comp_kv, d.comp_kv, d.ratio, start_group, s.n_comp,
                               block_table, block_table_len, /*to_paged=*/true, host_scratch)) {
            return fail("paged snapshot restore compressed row copy failed");
        }
        if (!paged_copy_plane(s.attn_compressor.state_kv, d.attn_compressor.state_kv, slot, host_scratch) ||
            !paged_copy_plane(s.attn_compressor.state_score, d.attn_compressor.state_score, slot, host_scratch)) {
            return fail("paged snapshot restore compressor state copy failed");
        }
        if (d.index_comp_kv) {
            if (!paged_copy_groups(r.index_comp_kv, d.index_comp_kv, d.ratio, start_group, s.n_index_comp,
                                   block_table, block_table_len, /*to_paged=*/true, host_scratch) ||
                !paged_copy_plane(s.indexer_compressor.state_kv, d.indexer_compressor.state_kv, slot, host_scratch) ||
                !paged_copy_plane(s.indexer_compressor.state_score, d.indexer_compressor.state_score, slot, host_scratch)) {
                return fail("paged snapshot restore indexer copy failed");
            }
        }
    }
    if (dst.engram_tokens.size() < dst.plan.slots) dst.engram_tokens.resize(dst.plan.slots);
    dst.engram_tokens[slot] = snap.engram_tokens;
    return true;
}

void free_deepseek4_paged_cache(DeepSeek4PagedCache & c) {
    deepseek4_release_paged_gathered_runtime(c);
    if (c.buf) { ggml_backend_buffer_free(c.buf); c.buf = nullptr; }
    if (c.ctx) { ggml_free(c.ctx); c.ctx = nullptr; }
    c.pool.reset(); c.layers.clear(); c.plan = {};
}
#endif
} // namespace luce::common
