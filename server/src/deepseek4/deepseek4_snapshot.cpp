// DeepSeek V4 KV snapshots: declare / fill / restore / bind / validate.
// See deepseek4_snapshot.h for the contract.

#include "deepseek4_snapshot.h"

#include "deepseek4_page_layout.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace luce::common {

const char * const kDeepSeek4SnapHcName     = "ds4_hc_state_snap";
const char * const kDeepSeek4SnapMetaName   = "ds4_snap_meta";
const char * const kDeepSeek4SnapLogitsName = "ds4_snap_last_logits";
const char * const kDeepSeek4SnapFeatName   = "ds4_snap_spec_feat";

namespace {

// Per-layer tensor name formats, in DeepSeek4Snapshot::LayerSnap order.
enum LayerTensor {
    kRawKv = 0, kCompKv, kIndexKv, kAttnStateKv, kAttnStateScore,
    kIdxStateKv, kIdxStateScore, kLayerTensorCount
};
const char * const kLayerTensorFmt[kLayerTensorCount] = {
    "ds4_snap_raw_kv_%d",
    "ds4_snap_comp_kv_%d",
    "ds4_snap_index_kv_%d",
    "ds4_snap_attn_cs_kv_%d",
    "ds4_snap_attn_cs_score_%d",
    "ds4_snap_idx_cs_kv_%d",
    "ds4_snap_idx_cs_score_%d",
};

ggml_tensor * find_named(ggml_context * ctx, const std::string & name) {
    if (!ctx || name.empty() || name.size() >= (size_t) GGML_MAX_NAME) return nullptr;
    return ggml_get_tensor(ctx, name.c_str());
}

ggml_tensor * new_named(ggml_context * ctx, ggml_tensor * t, const std::string & name) {
    if (!t) return nullptr;
    if (name.size() >= (size_t) GGML_MAX_NAME) return nullptr;
    ggml_set_name(t, name.c_str());
    return t;
}

// Same type/shape as `src` (full-capacity tensors: raw ring, states, HC).
ggml_tensor * declare_like(ggml_context * ctx, const ggml_tensor * src, const std::string & name) {
    if (!ctx || !src) return nullptr;
    return new_named(ctx, ggml_dup_tensor(ctx, const_cast<ggml_tensor *>(src)), name);
}

// Right-sized row prefix of a 2-D tensor. GGML tensors cannot have an empty
// physical dimension, so an empty logical prefix keeps one allocated row and
// copies zero bytes.
ggml_tensor * declare_rows(ggml_context * ctx, const ggml_tensor * src, int live_rows,
                           const std::string & name) {
    if (!ctx || !src || ggml_n_dims(src) > 2 || live_rows < 0 || live_rows > src->ne[1]) {
        return nullptr;
    }
    return new_named(ctx, ggml_new_tensor_2d(ctx, src->type, src->ne[0],
                                             std::max(1, live_rows)), name);
}

size_t prefix_bytes(const ggml_tensor * t, int rows) {
    if (!t || rows <= 0) return 0;
    return (size_t) rows * t->nb[1];
}

ggml_backend_buffer_t snap_tensor_buf(const ggml_tensor * t) {
    return t ? (t->view_src ? t->view_src->buffer : t->buffer) : nullptr;
}

bool snap_is_host_tensor(const ggml_tensor * t) {
    const ggml_backend_buffer_t buf = snap_tensor_buf(t);
    return buf && ggml_backend_buffer_is_host(buf) && t->data != nullptr;
}

int snap_delta_base_rows(const ggml_tensor * base_t, int base_n,
                         const ggml_tensor * dst, int n_rows) {
    if (!base_t || !dst || base_n <= 0 || n_rows <= 0) return 0;
    if (base_t->type != dst->type || base_t->ne[0] != dst->ne[0] ||
        base_t->nb[1] != dst->nb[1]) {
        return 0;
    }
    if (!snap_is_host_tensor(base_t) || !snap_is_host_tensor(dst)) return 0;
    return std::min({base_n, n_rows, (int) base_t->ne[1]});
}

bool copy_prefix_from_backend(const ggml_tensor * src, ggml_tensor * dst, int rows, ggml_backend_t be = nullptr) {
    if (!src || !dst || rows < 0) return false;
    const size_t bytes = prefix_bytes(src, rows);
    if (bytes > ggml_nbytes(src) || bytes > ggml_nbytes(dst)) return false;
    if (bytes > 0) {
        if (be) ggml_backend_tensor_get_async(be, src, dst->data, 0, bytes);
        else    ggml_backend_tensor_get(src, dst->data, 0, bytes);
    }
    return true;
}

bool copy_prefix_delta_from_backend(const ggml_tensor * src,
                                    const ggml_tensor * base_t, int base_n,
                                    ggml_tensor * dst, int rows,
                                    ggml_backend_t be = nullptr) {
    if (!src || !dst || rows < 0) return false;
    const size_t total_bytes = prefix_bytes(src, rows);
    if (total_bytes > ggml_nbytes(src) || total_bytes > ggml_nbytes(dst)) return false;
    if (total_bytes == 0) return true;
    const int base_rows = snap_delta_base_rows(base_t, base_n, dst, rows);
    if (base_rows <= 0) {
        return copy_prefix_from_backend(src, dst, rows, be);
    }
    const size_t base_bytes = prefix_bytes(dst, base_rows);
    if (base_bytes > ggml_nbytes(base_t) || base_bytes > total_bytes) {
        return copy_prefix_from_backend(src, dst, rows, be);
    }
    std::memcpy(dst->data, base_t->data, base_bytes);
    const size_t tail_bytes = total_bytes - base_bytes;
    if (tail_bytes > 0) {
        char * dst_ptr = static_cast<char *>(dst->data) + base_bytes;
        if (be) ggml_backend_tensor_get_async(be, src, dst_ptr, base_bytes, tail_bytes);
        else    ggml_backend_tensor_get(src, dst_ptr, base_bytes, tail_bytes);
    }
    return true;
}

bool copy_range_to_backend(const ggml_tensor * src, ggml_tensor * dst, int start_row, int end_row, ggml_backend_t be = nullptr) {
    if (!src || !dst || start_row < 0 || end_row < start_row) return false;
    if (start_row == end_row) return true;
    const size_t src_off = (size_t) start_row * src->nb[1];
    const size_t dst_off = (size_t) start_row * dst->nb[1];
    const size_t bytes   = (size_t) (end_row - start_row) * dst->nb[1];
    if (src->nb[1] != dst->nb[1] || src_off + bytes > ggml_nbytes(src) || dst_off + bytes > ggml_nbytes(dst)) {
        return false;
    }
    if (bytes > 0) {
        const char * src_ptr = (const char *) src->data + src_off;
        if (be) ggml_backend_tensor_set_async(be, dst, src_ptr, dst_off, bytes);
        else    ggml_backend_tensor_set(dst, src_ptr, dst_off, bytes);
    }
    return true;
}

bool copy_from_backend(const ggml_tensor * src, ggml_tensor * dst, ggml_backend_t be = nullptr) {
    if (!src || !dst || ggml_nbytes(src) != ggml_nbytes(dst)) return false;
    const size_t bytes = ggml_nbytes(src);
    if (be) ggml_backend_tensor_get_async(be, src, dst->data, 0, bytes);
    else    ggml_backend_tensor_get(src, dst->data, 0, bytes);
    return true;
}

bool copy_to_backend(const ggml_tensor * src, ggml_tensor * dst, ggml_backend_t be = nullptr) {
    if (!src || !dst || ggml_nbytes(src) != ggml_nbytes(dst)) return false;
    const size_t bytes = ggml_nbytes(src);
    if (be) ggml_backend_tensor_set_async(be, dst, src->data, 0, bytes);
    else    ggml_backend_tensor_set(dst, src->data, 0, bytes);
    return true;
}

// Optional pair copy: both null is fine, one null is not.
bool copy_opt_from_backend(const ggml_tensor * src, ggml_tensor * dst, ggml_backend_t be = nullptr) {
    if (!src && !dst) return true;
    return copy_from_backend(src, dst, be);
}
bool copy_opt_to_backend(const ggml_tensor * src, ggml_tensor * dst, ggml_backend_t be = nullptr) {
    if (!src && !dst) return true;
    return copy_to_backend(src, dst, be);
}

bool tensors_compatible(const ggml_tensor * a, const ggml_tensor * b) {
    if (!!a != !!b) return false;
    if (!a) return true;
    if (a->type != b->type || ggml_n_dims(a) != ggml_n_dims(b)) return false;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (a->ne[i] != b->ne[i]) return false;
    }
    return true;
}

// A right-sized zero/one-row tensor reports one logical GGML dimension while
// its full-capacity cache tensor reports two, so compare the physical row
// layout instead of ggml_n_dims().
bool prefix_tensors_compatible(const ggml_tensor * snap, const ggml_tensor * cache, int live_rows) {
    if (!!snap != !!cache) return false;
    if (!snap) return live_rows == 0;
    if (live_rows < 0 || cache->ne[1] <= 0 || snap->type != cache->type ||
        snap->ne[0] != cache->ne[0] || live_rows > cache->ne[1]) {
        return false;
    }
    for (int i = 2; i < GGML_MAX_DIMS; ++i) {
        if (snap->ne[i] != cache->ne[i]) return false;
    }
    return snap->ne[1] == std::max(1, live_rows);
}

// Shape predicates used by validate(): a 2-D tensor with exact width/rows.
bool is_2d(const ggml_tensor * t, ggml_type type, int64_t ne0, int64_t ne1) {
    return t && t->type == type && t->ne[0] == ne0 && t->ne[1] == ne1 &&
           t->ne[2] == 1 && t->ne[3] == 1;
}

bool layer_snapshot_shape_ok(const DeepSeek4LayerGeometry & g,
                             const DeepSeek4Snapshot::LayerSnap & L,
                             int cur_pos,
                             int64_t comp_capacity,   // <= 0: skip capacity checks
                             std::string * why) {
    auto fail = [&](const char * what) { if (why) *why = what; return false; };
    if (L.n_comp < 0 || L.n_index_comp < 0) return fail("negative row count");
    if (!is_2d(L.raw_kv, GGML_TYPE_F16, g.head_dim, g.raw_rows)) return fail("raw window shape");
    // Readers of a shared compressed cache (V4.1) and stateless ratio-1
    // sources carry fewer tensors; the geometry says which.
    if ((!!L.comp_kv) != g.has_comp) return fail("compressed rows presence");
    if ((!!L.attn_compressor.state_kv) != g.has_comp_state() ||
        (!!L.attn_compressor.state_score) != g.has_comp_state()) {
        return fail("attention compressor state presence");
    }
    if ((!!L.index_comp_kv) != g.has_index) return fail("indexer rows presence");
    if ((!!L.indexer_compressor.state_kv) != g.has_index_state() ||
        (!!L.indexer_compressor.state_score) != g.has_index_state()) {
        return fail("indexer compressor state presence");
    }
    if (!g.has_comp && L.n_comp != 0) return fail("compressed rows without capacity");
    if (!g.has_index && L.n_index_comp != 0) return fail("indexer rows without capacity");
    const int expected_n_comp =
        (g.has_comp && g.ratio > 0) ? int(uint64_t(cur_pos) / g.ratio) : 0;
    const int expected_n_index_comp =
        (g.has_index && g.ratio > 0) ? int(uint64_t(cur_pos) / g.ratio) : 0;
    if (g.has_comp) {
        if (L.n_comp != expected_n_comp) return fail("compressed row count mismatch");
        if (!is_2d(L.comp_kv, GGML_TYPE_F16, g.head_dim, std::max(1, L.n_comp))) {
            return fail("compressed rows shape");
        }
        if (g.has_comp_state() &&
            (!is_2d(L.attn_compressor.state_kv, GGML_TYPE_F32, g.comp_width, g.comp_state_rows) ||
             !is_2d(L.attn_compressor.state_score, GGML_TYPE_F32, g.comp_width, g.comp_state_rows))) {
            return fail("attention compressor state shape");
        }
        if (comp_capacity > 0 && L.n_comp > comp_capacity) return fail("compressed rows exceed capacity");
    }
    if (g.has_index) {
        if (L.n_index_comp != expected_n_index_comp) return fail("indexer row count mismatch");
        if (!is_2d(L.index_comp_kv, GGML_TYPE_F16, g.index_dim, std::max(1, L.n_index_comp))) {
            return fail("indexer rows shape");
        }
        if (g.has_index_state() &&
            (!is_2d(L.indexer_compressor.state_kv, GGML_TYPE_F32, g.index_state_width, g.index_state_rows) ||
             !is_2d(L.indexer_compressor.state_score, GGML_TYPE_F32, g.index_state_width, g.index_state_rows))) {
            return fail("indexer compressor state shape");
        }
        if (comp_capacity > 0 && L.n_index_comp > comp_capacity) return fail("indexer rows exceed capacity");
    }
    return true;
}

}  // namespace

std::string deepseek4_snapshot_tensor_name(const char * prefix, const char * base) {
    std::string name = prefix ? prefix : "";
    name += base;
    return name;
}

std::string deepseek4_snapshot_layer_tensor_name(const char * prefix, const char * fmt, int layer) {
    char buf[GGML_MAX_NAME];
    std::snprintf(buf, sizeof(buf), fmt, layer);
    return deepseek4_snapshot_tensor_name(prefix, buf);
}

size_t deepseek4_snapshot_tensor_count(int n_layer, bool with_aux) {
    return 1 + (size_t) std::max(0, n_layer) * kLayerTensorCount + (with_aux ? 3 : 0);
}

namespace {

// The aux tensors are sized from the aux lengths; the meta records the
// logical lengths. Variable lengths go in ne[1]: the ondisk layout
// fingerprint normalizes that dimension, so every snapshot shares one layout.
bool declare_aux_payload(ggml_context * ctx, const char * name_prefix,
                         const DeepSeek4SnapshotAux & aux, DeepSeek4Snapshot & out) {
    if (aux.n_logits > (size_t) std::numeric_limits<int>::max() ||
        aux.n_spec_feat > (size_t) std::numeric_limits<int>::max() ||
        (aux.n_logits > 0 && !aux.logits) || (aux.n_spec_feat > 0 && !aux.spec_feat)) {
        return false;
    }
    out.last_logits_snap = new_named(ctx,
        ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) std::max<size_t>(1, aux.n_logits)),
        deepseek4_snapshot_tensor_name(name_prefix, kDeepSeek4SnapLogitsName));
    out.spec_feat_snap = new_named(ctx,
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, (int64_t) std::max<size_t>(1, aux.n_spec_feat)),
        deepseek4_snapshot_tensor_name(name_prefix, kDeepSeek4SnapFeatName));
    return out.last_logits_snap && out.spec_feat_snap;
}

}  // namespace

bool deepseek4_snapshot_declare(ggml_context * ctx,
                                const DeepSeek4Cache & cache,
                                const char * name_prefix,
                                const DeepSeek4SnapshotAux * aux,
                                DeepSeek4Snapshot & out) {
    if (!ctx || !cache.ctx || !cache.buf || !cache.hc_state ||
        cache.layers.size() != (size_t) cache.n_layer || cache.cur_pos < 0 ||
        cache.cur_pos > cache.max_ctx) {
        return false;
    }
    for (const auto & layer : cache.layers) {
        if (layer.n_comp < 0 || layer.n_index_comp < 0 ||
            (layer.comp_kv && layer.n_comp > layer.comp_kv->ne[1]) ||
            (!layer.comp_kv && layer.n_comp != 0) ||
            (layer.index_comp_kv && layer.n_index_comp > layer.index_comp_kv->ne[1]) ||
            (!layer.index_comp_kv && layer.n_index_comp != 0)) {
            return false;
        }
    }

    out.layers.assign((size_t) cache.n_layer, {});
    out.meta_snap = out.last_logits_snap = out.spec_feat_snap = nullptr;
    out.hc_state_snap = declare_like(
        ctx, cache.hc_state, deepseek4_snapshot_tensor_name(name_prefix, kDeepSeek4SnapHcName));
    if (!out.hc_state_snap) return false;

    auto lname = [&](int which, int il) {
        return deepseek4_snapshot_layer_tensor_name(name_prefix, kLayerTensorFmt[which], il);
    };
    for (int il = 0; il < cache.n_layer; ++il) {
        const auto & src = cache.layers[(size_t) il];
        auto & dst = out.layers[(size_t) il];
        dst.n_comp = src.n_comp;
        dst.n_index_comp = src.n_index_comp;
        dst.raw_kv = declare_like(ctx, src.raw_kv, lname(kRawKv, il));
        dst.comp_kv = src.comp_kv
            ? declare_rows(ctx, src.comp_kv, src.n_comp, lname(kCompKv, il)) : nullptr;
        dst.index_comp_kv = src.index_comp_kv
            ? declare_rows(ctx, src.index_comp_kv, src.n_index_comp, lname(kIndexKv, il)) : nullptr;
        dst.attn_compressor.state_kv =
            declare_like(ctx, src.attn_compressor.state_kv, lname(kAttnStateKv, il));
        dst.attn_compressor.state_score =
            declare_like(ctx, src.attn_compressor.state_score, lname(kAttnStateScore, il));
        dst.indexer_compressor.state_kv =
            declare_like(ctx, src.indexer_compressor.state_kv, lname(kIdxStateKv, il));
        dst.indexer_compressor.state_score =
            declare_like(ctx, src.indexer_compressor.state_score, lname(kIdxStateScore, il));
        if (!dst.raw_kv ||
            (src.comp_kv && !dst.comp_kv) ||
            (src.index_comp_kv && !dst.index_comp_kv) ||
            (src.attn_compressor.state_kv && !dst.attn_compressor.state_kv) ||
            (src.attn_compressor.state_score && !dst.attn_compressor.state_score) ||
            (src.indexer_compressor.state_kv && !dst.indexer_compressor.state_kv) ||
            (src.indexer_compressor.state_score && !dst.indexer_compressor.state_score)) {
            return false;
        }
    }

    if (aux) {
        out.meta_snap = new_named(ctx,
            ggml_new_tensor_1d(ctx, GGML_TYPE_I32,
                               kDeepSeek4SnapMetaBase + 2 * (int64_t) cache.n_layer +
                               kDeepSeek4SnapMetaTail),
            deepseek4_snapshot_tensor_name(name_prefix, kDeepSeek4SnapMetaName));
        if (!out.meta_snap || !declare_aux_payload(ctx, name_prefix, *aux, out)) return false;
    }
    return true;
}

bool deepseek4_snapshot_declare_at(ggml_context * ctx,
                                   const DeepSeek4Cache & cache,
                                   int tokens,
                                   const std::vector<uint32_t> & compress_ratios,
                                   int layer_begin, int layer_end,
                                   const char * name_prefix,
                                   const DeepSeek4SnapshotAux * aux,
                                   DeepSeek4Snapshot & out) {
    if (tokens < 0) return false;
    // Shallow copy: it shares the live tensors and only changes the logical
    // row counts that deepseek4_snapshot_declare() sizes the prefix by.
    DeepSeek4Cache at = cache;
    at.cur_pos = std::min(tokens, cache.max_ctx);
    const int end = std::min(layer_end, (int) at.layers.size());
    for (int il = std::max(0, layer_begin); il < end; ++il) {
        auto & layer = at.layers[(size_t) il];
        const int64_t ratio = (size_t) il < compress_ratios.size()
            ? compress_ratios[(size_t) il] : 0;
        layer.n_comp = layer.comp_kv && ratio > 0
            ? (int) std::min<int64_t>(at.cur_pos / ratio, layer.comp_kv->ne[1]) : 0;
        layer.n_index_comp = layer.index_comp_kv && ratio > 0
            ? (int) std::min<int64_t>(at.cur_pos / ratio, layer.index_comp_kv->ne[1]) : 0;
    }
    return deepseek4_snapshot_declare(ctx, at, name_prefix, aux, out);
}

namespace {

bool write_snapshot_aux(DeepSeek4Snapshot & out,
                        const DeepSeek4SnapshotAux * aux,
                        int n_layer, int cur_pos,
                        const DeepSeek4EngramTokens & engram_tokens) {
    if (!out.meta_snap) return true;
    if (!out.last_logits_snap || !out.spec_feat_snap) return false;
    const size_t n_logits = aux ? aux->n_logits : 0;
    const size_t n_feat = aux ? aux->n_spec_feat : 0;
    if ((int64_t) std::max<size_t>(1, n_logits) != ggml_nelements(out.last_logits_snap) ||
        (int64_t) std::max<size_t>(1, n_feat) != ggml_nelements(out.spec_feat_snap)) {
        return false;  // declared with a different aux
    }
    std::vector<int32_t> meta((size_t) (kDeepSeek4SnapMetaBase + 2 * n_layer +
                                        kDeepSeek4SnapMetaTail), 0);
    meta[0] = kDeepSeek4SnapMetaVersion;
    meta[1] = n_layer;
    meta[2] = (int32_t) n_logits;
    meta[3] = (int32_t) n_feat;
    meta[4] = cur_pos;
    for (int il = 0; il < n_layer; ++il) {
        meta[(size_t) (kDeepSeek4SnapMetaBase + 2 * il)]     = out.layers[(size_t) il].n_comp;
        meta[(size_t) (kDeepSeek4SnapMetaBase + 2 * il + 1)] = out.layers[(size_t) il].n_index_comp;
    }
    for (int j = 0; j < kDeepSeek4SnapMetaTail; ++j) {
        meta[(size_t) (kDeepSeek4SnapMetaBase + 2 * n_layer + j)] =
            engram_tokens.at(cur_pos - 1 - j);
    }
    ggml_backend_tensor_set(out.meta_snap, meta.data(), 0, meta.size() * sizeof(int32_t));
    if (n_logits > 0) {
        ggml_backend_tensor_set(out.last_logits_snap, aux->logits, 0, n_logits * sizeof(float));
    } else {
        const float zero = 0.0f;
        ggml_backend_tensor_set(out.last_logits_snap, &zero, 0, sizeof(zero));
    }
    if (n_feat > 0) {
        ggml_backend_tensor_set(out.spec_feat_snap, aux->spec_feat, 0, n_feat * sizeof(float));
    } else {
        const float zero = 0.0f;
        ggml_backend_tensor_set(out.spec_feat_snap, &zero, 0, sizeof(zero));
    }
    return true;
}

bool declare_paged_snapshot(ggml_context * ctx,
                            const DeepSeek4Weights & w,
                            int tokens,
                            const DeepSeek4SnapshotAux * aux,
                            bool state_only,
                            DeepSeek4Snapshot & out) {
    if (!ctx || w.n_layer <= 0 || tokens < 0 ||
        w.compress_ratios.size() != (size_t) w.n_layer) {
        return false;
    }
    out = DeepSeek4Snapshot{};
    out.layers.assign((size_t) w.n_layer, {});
    out.hc_state_snap = new_named(
        ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, deepseek4_hc_state_elements(w)),
        deepseek4_snapshot_tensor_name(nullptr, kDeepSeek4SnapHcName));
    if (!out.hc_state_snap) return false;
    auto lname = [](int which, int il) {
        return deepseek4_snapshot_layer_tensor_name(nullptr, kLayerTensorFmt[which], il);
    };
    for (int il = 0; il < w.n_layer; ++il) {
        const DeepSeek4LayerGeometry g = deepseek4_layer_geometry(w, il);
        auto & dst = out.layers[(size_t) il];
        dst.n_comp = (g.has_comp && g.ratio > 0) ? (tokens / (int) g.ratio) : 0;
        dst.n_index_comp = (g.has_index && g.ratio > 0) ? (tokens / (int) g.ratio) : 0;
        dst.raw_kv = new_named(
            ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, g.head_dim, g.raw_rows),
            lname(kRawKv, il));
        if (!dst.raw_kv) return false;
        if (g.has_comp) {
            const int64_t comp_rows = state_only ? 1 : (int64_t) std::max(1, dst.n_comp);
            dst.comp_kv = new_named(
                ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, g.head_dim, comp_rows),
                lname(kCompKv, il));
            if (!dst.comp_kv) return false;
        }
        if (g.has_index) {
            const int64_t idx_rows = state_only ? 1 : (int64_t) std::max(1, dst.n_index_comp);
            dst.index_comp_kv = new_named(
                ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, g.index_dim, idx_rows),
                lname(kIndexKv, il));
            if (!dst.index_comp_kv) return false;
        }
        if (g.has_comp_state()) {
            dst.attn_compressor.state_kv = new_named(
                ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.comp_width, g.comp_state_rows),
                lname(kAttnStateKv, il));
            dst.attn_compressor.state_score = new_named(
                ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.comp_width, g.comp_state_rows),
                lname(kAttnStateScore, il));
            if (!dst.attn_compressor.state_kv || !dst.attn_compressor.state_score) return false;
        }
        if (g.has_index_state()) {
            dst.indexer_compressor.state_kv = new_named(
                ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.index_state_width, g.index_state_rows),
                lname(kIdxStateKv, il));
            dst.indexer_compressor.state_score = new_named(
                ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.index_state_width, g.index_state_rows),
                lname(kIdxStateScore, il));
            if (!dst.indexer_compressor.state_kv || !dst.indexer_compressor.state_score) return false;
        }
    }
    if (aux) {
        out.meta_snap = new_named(ctx,
            ggml_new_tensor_1d(ctx, GGML_TYPE_I32,
                               kDeepSeek4SnapMetaBase + 2 * (int64_t) w.n_layer +
                               kDeepSeek4SnapMetaTail),
            deepseek4_snapshot_tensor_name(nullptr, kDeepSeek4SnapMetaName));
        if (!out.meta_snap || !declare_aux_payload(ctx, nullptr, *aux, out)) return false;
    }
    return true;
}

bool copy_paged_plane_to_snap(const ggml_tensor * src, uint32_t slot,
                              ggml_tensor * dst,
                              std::vector<uint8_t> & host_scratch) {
    if (!src && !dst) return true;
    if (!src || !dst || src->type != dst->type || src->ne[0] != dst->ne[0] ||
        src->ne[1] != dst->ne[1] || src->ne[2] <= (int64_t) slot ||
        src->nb[2] != ggml_nbytes(dst)) {
        return false;
    }
    const size_t bytes = src->nb[2];
    const size_t src_off = (size_t) slot * bytes;
    if (snap_is_host_tensor(dst)) {
        ggml_backend_tensor_get(src, dst->data, src_off, bytes);
        return true;
    }
    host_scratch.resize(bytes);
    ggml_backend_tensor_get(src, host_scratch.data(), src_off, bytes);
    ggml_backend_tensor_set(dst, host_scratch.data(), 0, bytes);
    return true;
}

bool copy_paged_groups_to_snap(const ggml_tensor * src,
                               const int32_t * block_table, uint32_t block_table_len,
                               uint32_t ratio, int n_rows,
                               const ggml_tensor * base_t, int base_n,
                               ggml_tensor * dst,
                               std::vector<uint8_t> & host_scratch) {
    if (n_rows == 0) return true;
    if (!src || !dst || n_rows < 0 || !ds4_compress_ratio_pages(ratio) ||
        src->type != dst->type || src->ne[0] != dst->ne[0] ||
        src->nb[1] != dst->nb[1] || n_rows > dst->ne[1]) {
        return false;
    }
    const int base_rows = snap_delta_base_rows(base_t, base_n, dst, n_rows);
    if (base_rows > 0) {
        const size_t base_bytes = prefix_bytes(dst, base_rows);
        if (base_bytes <= ggml_nbytes(base_t) && base_bytes <= ggml_nbytes(dst)) {
            std::memcpy(dst->data, base_t->data, base_bytes);
        } else {
            return copy_paged_groups_to_snap(src, block_table, block_table_len,
                                             ratio, n_rows, nullptr, 0, dst, host_scratch);
        }
    }
    if (base_rows == n_rows) return true;
    if (!block_table) return false;
    const bool dst_host = snap_is_host_tensor(dst);
    const int per_block = int(DS4_PAGE_TOKENS / ratio);
    for (int g = base_rows; g < n_rows;) {
        const uint64_t end_token = uint64_t(g) * ratio + ratio - 1;
        const uint64_t logical = end_token / DS4_PAGE_TOKENS;
        if (logical >= block_table_len || block_table[logical] < 0) return false;
        uint64_t row = 0; bool emitted = false;
        if (!ds4_compressed_page_row(end_token, uint32_t(block_table[logical]), ratio, row, emitted) ||
            !emitted || row >= uint64_t(src->ne[1])) {
            return false;
        }
        int run = std::min(n_rows - g, per_block - int((end_token % DS4_PAGE_TOKENS) / ratio));
        uint64_t cur_logical = logical;
        uint32_t cur_phys = uint32_t(block_table[logical]);
        while (g + run < n_rows && cur_logical + 1 < block_table_len) {
            if (block_table[cur_logical + 1] < 0) break;
            const uint32_t next_phys = uint32_t(block_table[cur_logical + 1]);
            if (next_phys != cur_phys + 1) break;
            const uint64_t next_end = uint64_t(g + run) * ratio + ratio - 1;
            uint64_t next_row = 0; bool next_emitted = false;
            if (!ds4_compressed_page_row(next_end, next_phys, ratio, next_row, next_emitted) ||
                !next_emitted || next_row != row + uint64_t(run)) {
                break;
            }
            run += std::min(n_rows - (g + run), per_block);
            ++cur_logical;
            cur_phys = next_phys;
        }
        if (row + uint64_t(run) > uint64_t(src->ne[1])) return false;
        const size_t src_off = size_t(row) * src->nb[1];
        const size_t dst_off = size_t(g) * dst->nb[1];
        const size_t bytes = size_t(run) * dst->nb[1];
        if (dst_host) {
            ggml_backend_tensor_get(src, static_cast<char *>(dst->data) + dst_off, src_off, bytes);
        } else {
            host_scratch.resize(bytes);
            ggml_backend_tensor_get(src, host_scratch.data(), src_off, bytes);
            ggml_backend_tensor_set(dst, host_scratch.data(), dst_off, bytes);
        }
        g += run;
    }
    return true;
}

}  // namespace

bool deepseek4_snapshot_fill(const DeepSeek4Cache & cache,
                             const DeepSeek4SnapshotAux * aux,
                             DeepSeek4Snapshot & out,
                             ggml_backend_t cache_backend,
                             bool sync_backend,
                             const DeepSeek4Snapshot * base_snap) {
    if (!cache.ctx || !cache.hc_state || out.layers.size() != cache.layers.size() ||
        !out.hc_state_snap || !out.hc_state_snap->data) {
        return false;
    }
    const bool use_base = base_snap != nullptr && !base_snap->state_only &&
        base_snap->ctx && base_snap->buf && base_snap->cur_pos > 0 &&
        base_snap->cur_pos <= cache.cur_pos &&
        base_snap->layers.size() == cache.layers.size();
    if (!copy_from_backend(cache.hc_state, out.hc_state_snap, cache_backend)) return false;
    for (size_t il = 0; il < cache.layers.size(); ++il) {
        const auto & src = cache.layers[il];
        auto & dst = out.layers[il];
        dst.n_comp = src.n_comp;
        dst.n_index_comp = src.n_index_comp;
        const ggml_tensor * base_comp = use_base ? base_snap->layers[il].comp_kv : nullptr;
        const int base_n_comp = use_base ? base_snap->layers[il].n_comp : 0;
        const ggml_tensor * base_idx = use_base ? base_snap->layers[il].index_comp_kv : nullptr;
        const int base_n_idx = use_base ? base_snap->layers[il].n_index_comp : 0;
        if (!copy_from_backend(src.raw_kv, dst.raw_kv, cache_backend) ||
            (src.comp_kv && !copy_prefix_delta_from_backend(src.comp_kv, base_comp, base_n_comp, dst.comp_kv, src.n_comp, cache_backend)) ||
            (src.index_comp_kv &&
             !copy_prefix_delta_from_backend(src.index_comp_kv, base_idx, base_n_idx, dst.index_comp_kv, src.n_index_comp, cache_backend)) ||
            !copy_opt_from_backend(src.attn_compressor.state_kv, dst.attn_compressor.state_kv, cache_backend) ||
            !copy_opt_from_backend(src.attn_compressor.state_score, dst.attn_compressor.state_score, cache_backend) ||
            !copy_opt_from_backend(src.indexer_compressor.state_kv, dst.indexer_compressor.state_kv, cache_backend) ||
            !copy_opt_from_backend(src.indexer_compressor.state_score, dst.indexer_compressor.state_score, cache_backend)) {
            if (cache_backend) ggml_backend_synchronize(cache_backend);
            return false;
        }
    }
    if (sync_backend && cache_backend) ggml_backend_synchronize(cache_backend);

    if (!write_snapshot_aux(out, aux, cache.n_layer, cache.cur_pos, cache.engram_tokens)) {
        return false;
    }
    out.cur_pos = cache.cur_pos;
    out.engram_tokens = cache.engram_tokens;
    return true;
}

bool deepseek4_snapshot_save(const DeepSeek4Cache & cache,
                             ggml_backend_t snapshot_backend,
                             DeepSeek4Snapshot & out,
                             const DeepSeek4SnapshotAux * aux,
                             ggml_backend_t cache_backend,
                             const DeepSeek4Snapshot * base_snap) {
    free_deepseek4_snapshot(out);
    if (!snapshot_backend) return false;

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() *
                  (deepseek4_snapshot_tensor_count(cache.n_layer, aux != nullptr) + 4) + 4096;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;

    if (!deepseek4_snapshot_declare(ctx, cache, nullptr, aux, out)) {
        ggml_free(ctx);
        out = DeepSeek4Snapshot{};
        return false;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, snapshot_backend);
    if (!buf) {
        ggml_free(ctx);
        out = DeepSeek4Snapshot{};
        return false;
    }
    // Placeholder rows (empty logical prefixes) are zeroed so serialized
    // bytes are deterministic.
    ggml_backend_buffer_clear(buf, 0);
    out.ctx = ctx;
    out.buf = buf;
    out.owns_storage = true;
    if (!deepseek4_snapshot_fill(cache, aux, out, cache_backend, /*sync_backend=*/true, base_snap)) {
        free_deepseek4_snapshot(out);
        return false;
    }
    return true;
}

bool deepseek4_snapshot_save_paged(const DeepSeek4Weights & w,
                                   const DeepSeek4PagedCache & src,
                                   uint32_t slot,
                                   const int32_t * block_table, uint32_t block_table_len,
                                   int tokens,
                                   ggml_backend_t snapshot_backend,
                                   DeepSeek4Snapshot & out,
                                   const DeepSeek4SnapshotAux * aux,
                                   const DeepSeek4Snapshot * base_snap) {
    if (!snapshot_backend || !src.buf || slot >= src.plan.slots ||
        tokens < 0 || uint32_t(tokens) > src.plan.max_ctx ||
        w.n_layer <= 0 || src.layers.size() != (size_t) w.n_layer) {
        return false;
    }
    const uint64_t blocks_needed = tokens > 0
        ? (uint64_t(tokens) + DS4_PAGE_TOKENS - 1) / DS4_PAGE_TOKENS : 0;
    if (blocks_needed > block_table_len || (blocks_needed > 0 && !block_table)) {
        return false;
    }
    for (uint64_t b = 0; b < blocks_needed; ++b) {
        if (block_table[b] < 0 || uint32_t(block_table[b]) >= src.plan.physical_blocks) {
            return false;
        }
    }

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() *
                  (deepseek4_snapshot_tensor_count(w.n_layer, aux != nullptr) + 4) + 4096;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;
    DeepSeek4Snapshot tmp;
    if (!declare_paged_snapshot(ctx, w, tokens, aux, /*state_only=*/false, tmp)) {
        ggml_free(ctx);
        return false;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, snapshot_backend);
    if (!buf) {
        ggml_free(ctx);
        return false;
    }
    tmp.ctx = ctx;
    tmp.buf = buf;
    tmp.owns_storage = true;
    // Zeroes hc_state_snap and any placeholder rows for deterministic serialization.
    ggml_backend_buffer_clear(tmp.buf, 0);

    const bool use_base = base_snap != nullptr && !base_snap->state_only &&
        base_snap->ctx && base_snap->buf && base_snap->cur_pos > 0 &&
        base_snap->cur_pos <= tokens &&
        base_snap->layers.size() == (size_t) w.n_layer;

    std::vector<uint8_t> host_scratch;
    for (int il = 0; il < w.n_layer; ++il) {
        const auto & s = src.layers[(size_t) il];
        auto & d = tmp.layers[(size_t) il];
        if (!copy_paged_plane_to_snap(s.raw_kv, slot, d.raw_kv, host_scratch)) {
            free_deepseek4_snapshot(tmp);
            return false;
        }
        if (d.comp_kv) {
            const ggml_tensor * base_comp = use_base ? base_snap->layers[(size_t) il].comp_kv : nullptr;
            const int base_n_comp = use_base ? base_snap->layers[(size_t) il].n_comp : 0;
            if (!s.ratio || !copy_paged_groups_to_snap(s.comp_kv, block_table, block_table_len,
                                                        s.ratio, d.n_comp, base_comp, base_n_comp,
                                                        d.comp_kv, host_scratch)) {
                free_deepseek4_snapshot(tmp);
                return false;
            }
        }
        if (d.index_comp_kv) {
            const ggml_tensor * base_idx = use_base ? base_snap->layers[(size_t) il].index_comp_kv : nullptr;
            const int base_n_idx = use_base ? base_snap->layers[(size_t) il].n_index_comp : 0;
            if (!s.ratio || !copy_paged_groups_to_snap(s.index_comp_kv, block_table, block_table_len,
                                                        s.ratio, d.n_index_comp, base_idx, base_n_idx,
                                                        d.index_comp_kv, host_scratch)) {
                free_deepseek4_snapshot(tmp);
                return false;
            }
        }
        if (!copy_paged_plane_to_snap(s.attn_compressor.state_kv, slot, d.attn_compressor.state_kv, host_scratch) ||
            !copy_paged_plane_to_snap(s.attn_compressor.state_score, slot, d.attn_compressor.state_score, host_scratch) ||
            !copy_paged_plane_to_snap(s.indexer_compressor.state_kv, slot, d.indexer_compressor.state_kv, host_scratch) ||
            !copy_paged_plane_to_snap(s.indexer_compressor.state_score, slot, d.indexer_compressor.state_score, host_scratch)) {
            free_deepseek4_snapshot(tmp);
            return false;
        }
    }

    tmp.cur_pos = tokens;
    tmp.engram_tokens = slot < src.engram_tokens.size()
        ? src.engram_tokens[slot] : DeepSeek4EngramTokens{};
    if (!write_snapshot_aux(tmp, aux, w.n_layer, tokens, tmp.engram_tokens)) {
        free_deepseek4_snapshot(tmp);
        return false;
    }
    free_deepseek4_snapshot(out);
    out = std::move(tmp);
    return true;
}

size_t deepseek4_paged_snapshot_bytes_estimate(const DeepSeek4Weights & w,
                                               const DeepSeek4PagedCache & paged,
                                               int tokens,
                                               const DeepSeek4SnapshotAux * aux,
                                               bool state_only) {
    if (tokens < 0 || w.n_layer <= 0 || w.compress_ratios.size() != (size_t) w.n_layer) {
        return 0;
    }
    const int clamped_tokens = paged.plan.max_ctx > 0
        ? std::min(tokens, (int) paged.plan.max_ctx) : tokens;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() *
                  (deepseek4_snapshot_tensor_count(w.n_layer, aux != nullptr) + 4) + 4096;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return 0;
    DeepSeek4Snapshot layout;
    size_t bytes = 0;
    if (declare_paged_snapshot(ctx, w, clamped_tokens, aux, state_only, layout)) {
        bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(
            ctx, ggml_backend_cpu_buffer_type());
    }
    ggml_free(ctx);
    return bytes;
}

bool deepseek4_snapshot_drop_rows(DeepSeek4Snapshot & snap) {
    if (!snap.ctx || !snap.buf || !snap.owns_storage || snap.state_only ||
        !snap.hc_state_snap) {
        return false;
    }
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() *
                  (deepseek4_snapshot_tensor_count((int) snap.layers.size(),
                                                   snap.meta_snap != nullptr) + 4) + 4096;
    ip.no_alloc = true;
    DeepSeek4Snapshot kept;
    kept.ctx = ggml_init(ip);
    if (!kept.ctx) return false;
    // The same tensors under the same names, the row tensors down to their
    // one placeholder row: a ggml buffer cannot give back part of itself.
    std::vector<std::pair<const ggml_tensor *, ggml_tensor *>> copies;
    const auto like = [&](const ggml_tensor * t) -> ggml_tensor * {
        if (!t) return nullptr;
        ggml_tensor * out = declare_like(kept.ctx, t, t->name);
        copies.emplace_back(t, out);
        return out;
    };
    const auto rows = [&](const ggml_tensor * t) -> ggml_tensor * {
        return t ? declare_rows(kept.ctx, t, 0, t->name) : nullptr;
    };
    kept.hc_state_snap = like(snap.hc_state_snap);
    kept.layers.assign(snap.layers.size(), {});
    for (size_t il = 0; il < snap.layers.size(); ++il) {
        const auto & src = snap.layers[il];
        auto & dst = kept.layers[il];
        dst.n_comp = src.n_comp;
        dst.n_index_comp = src.n_index_comp;
        dst.raw_kv = like(src.raw_kv);
        dst.comp_kv = rows(src.comp_kv);
        dst.index_comp_kv = rows(src.index_comp_kv);
        dst.attn_compressor.state_kv = like(src.attn_compressor.state_kv);
        dst.attn_compressor.state_score = like(src.attn_compressor.state_score);
        dst.indexer_compressor.state_kv = like(src.indexer_compressor.state_kv);
        dst.indexer_compressor.state_score = like(src.indexer_compressor.state_score);
    }
    kept.meta_snap = like(snap.meta_snap);
    kept.last_logits_snap = like(snap.last_logits_snap);
    kept.spec_feat_snap = like(snap.spec_feat_snap);
    for (const auto & copy : copies) {
        if (!copy.second) {
            ggml_free(kept.ctx);
            return false;
        }
    }
    kept.buf = ggml_backend_alloc_ctx_tensors_from_buft(
        kept.ctx, ggml_backend_buffer_get_type(snap.buf));
    if (!kept.buf) {
        ggml_free(kept.ctx);
        return false;
    }
    for (const auto & copy : copies) {
        ggml_backend_tensor_copy(const_cast<ggml_tensor *>(copy.first), copy.second);
    }
    kept.cur_pos = snap.cur_pos;
    kept.engram_tokens = snap.engram_tokens;
    kept.owns_storage = true;
    kept.state_only = true;
    free_deepseek4_snapshot(snap);
    snap = std::move(kept);
    return true;
}

bool deepseek4_snapshot_restore(const DeepSeek4Snapshot & snap,
                                DeepSeek4Cache & cache,
                                const DeepSeek4Snapshot * rows_from,
                                ggml_backend_t cache_backend,
                                int skip_prefix_tokens,
                                const std::vector<uint32_t> * compress_ratios,
                                bool sync_backend) {
    if (snap.state_only) {
        if (!rows_from || rows_from == &snap || !rows_from->ctx || rows_from->state_only ||
            rows_from->cur_pos < snap.cur_pos ||
            rows_from->layers.size() != snap.layers.size()) {
            std::fprintf(stderr,
                         "[deepseek4] snapshot restore: state-only snapshot without rows\n");
            return false;
        }
    } else {
        rows_from = nullptr;
    }
    // Where the compressed and index rows of layer `il` come from.
    const auto rows_of = [&](size_t il) -> const DeepSeek4Snapshot::LayerSnap & {
        return rows_from ? rows_from->layers[il] : snap.layers[il];
    };
    if (!snap.ctx || !cache.ctx || !cache.buf || !snap.hc_state_snap ||
        snap.layers.size() != cache.layers.size() || snap.cur_pos < 0 ||
        snap.cur_pos > cache.max_ctx) {
        std::fprintf(stderr,
                     "[deepseek4] snapshot restore: invalid header "
                     "(snap_ctx=%d cache_ctx=%d snap_layers=%zu "
                     "cache_layers=%zu pos=%d max_ctx=%d)\n",
                     snap.ctx != nullptr, cache.ctx != nullptr,
                     snap.layers.size(), cache.layers.size(),
                     snap.cur_pos, cache.max_ctx);
        return false;
    }
    if (!tensors_compatible(snap.hc_state_snap, cache.hc_state)) {
        std::fprintf(stderr, "[deepseek4] snapshot restore: incompatible HC state\n");
        return false;
    }

    // Validate the complete layout before changing the live cache. Compressed
    // tensors are deliberately right-sized to their logical row counts;
    // inactive capacity rows are not part of the snapshot contract.
    for (size_t il = 0; il < cache.layers.size(); ++il) {
        const auto & src = snap.layers[il];
        const auto & dst = cache.layers[il];
        const bool raw_ok = tensors_compatible(src.raw_kv, dst.raw_kv);
        // A donor holds at least the rows of the shorter prompt.
        const auto & rows = rows_of(il);
        const bool comp_ok = rows.n_comp >= src.n_comp &&
            prefix_tensors_compatible(rows.comp_kv, dst.comp_kv, rows.n_comp);
        const bool index_ok = rows.n_index_comp >= src.n_index_comp &&
            prefix_tensors_compatible(rows.index_comp_kv, dst.index_comp_kv, rows.n_index_comp);
        const bool attn_kv_ok = tensors_compatible(src.attn_compressor.state_kv, dst.attn_compressor.state_kv);
        const bool attn_score_ok = tensors_compatible(src.attn_compressor.state_score, dst.attn_compressor.state_score);
        const bool index_kv_ok = tensors_compatible(src.indexer_compressor.state_kv, dst.indexer_compressor.state_kv);
        const bool index_score_ok = tensors_compatible(src.indexer_compressor.state_score, dst.indexer_compressor.state_score);
        if (!raw_ok || !comp_ok || !index_ok || !attn_kv_ok ||
            !attn_score_ok || !index_kv_ok || !index_score_ok) {
            std::fprintf(stderr,
                         "[deepseek4] snapshot restore: incompatible layer %zu "
                         "(raw=%d comp=%d[%d/%lld/%lld] "
                         "index=%d[%d/%lld/%lld] states=%d/%d/%d/%d)\n",
                         il, raw_ok, comp_ok, src.n_comp,
                         (long long) (src.comp_kv ? src.comp_kv->ne[1] : 0),
                         (long long) (dst.comp_kv ? dst.comp_kv->ne[1] : 0),
                         index_ok, src.n_index_comp,
                         (long long) (src.index_comp_kv ? src.index_comp_kv->ne[1] : 0),
                         (long long) (dst.index_comp_kv ? dst.index_comp_kv->ne[1] : 0),
                         attn_kv_ok, attn_score_ok, index_kv_ok, index_score_ok);
            return false;
        }
    }

    if (!copy_to_backend(snap.hc_state_snap, cache.hc_state, cache_backend)) {
        std::fprintf(stderr, "[deepseek4] snapshot restore: HC copy failed\n");
        return false;
    }
    const int eff_skip = (compress_ratios && skip_prefix_tokens > 0)
        ? std::min(skip_prefix_tokens, snap.cur_pos) : 0;

    for (size_t il = 0; il < cache.layers.size(); ++il) {
        const auto & src = snap.layers[il];
        const auto & rows = rows_of(il);
        auto & dst = cache.layers[il];
        int skip_comp = 0;
        int skip_idx  = 0;
        if (eff_skip > 0 && il < compress_ratios->size()) {
            const uint32_t ratio = (*compress_ratios)[il];
            if (ratio > 0 && rows.comp_kv) {
                skip_comp = std::min({src.n_comp, dst.n_comp, eff_skip / (int) ratio});
                if (skip_comp < 0) skip_comp = 0;
            }
            if (ratio > 0 && rows.index_comp_kv) {
                skip_idx = std::min({src.n_index_comp, dst.n_index_comp, eff_skip / (int) ratio});
                if (skip_idx < 0) skip_idx = 0;
            }
        }
        if (!copy_to_backend(src.raw_kv, dst.raw_kv, cache_backend) ||
            (rows.comp_kv && !copy_range_to_backend(rows.comp_kv, dst.comp_kv, skip_comp, src.n_comp, cache_backend)) ||
            (rows.index_comp_kv &&
             !copy_range_to_backend(rows.index_comp_kv, dst.index_comp_kv, skip_idx, src.n_index_comp, cache_backend)) ||
            !copy_opt_to_backend(src.attn_compressor.state_kv, dst.attn_compressor.state_kv, cache_backend) ||
            !copy_opt_to_backend(src.attn_compressor.state_score, dst.attn_compressor.state_score, cache_backend) ||
            !copy_opt_to_backend(src.indexer_compressor.state_kv, dst.indexer_compressor.state_kv, cache_backend) ||
            !copy_opt_to_backend(src.indexer_compressor.state_score, dst.indexer_compressor.state_score, cache_backend)) {
            if (cache_backend) ggml_backend_synchronize(cache_backend);
            std::fprintf(stderr, "[deepseek4] snapshot restore: layer %zu copy failed\n", il);
            return false;
        }
        dst.n_comp = src.n_comp;
        dst.n_index_comp = src.n_index_comp;
    }
    if (sync_backend && cache_backend) ggml_backend_synchronize(cache_backend);
    cache.cur_pos = snap.cur_pos;
    cache.engram_tokens = snap.engram_tokens;
    return true;
}

void free_deepseek4_snapshot(DeepSeek4Snapshot & s) {
    if (s.owns_storage) {
        if (s.buf) ggml_backend_buffer_free(s.buf);
        if (s.ctx) ggml_free(s.ctx);
    }
    s = DeepSeek4Snapshot{};
}

bool deepseek4_snapshot_bind(ggml_context * ctx,
                             ggml_backend_buffer_t buf,
                             const char * name_prefix,
                             bool take_ownership,
                             DeepSeek4Snapshot & out,
                             DeepSeek4SnapshotBindInfo * info) {
    free_deepseek4_snapshot(out);
    if (!ctx || !buf) return false;

    // Bound the meta length before allocating from it: a corrupt file must
    // not drive the read size.
    constexpr int64_t kMaxLayers = 4096;
    constexpr int64_t kMaxMetaLen = kDeepSeek4SnapMetaBase + 2 * kMaxLayers + kDeepSeek4SnapMetaTail;
    ggml_tensor * meta = find_named(ctx, deepseek4_snapshot_tensor_name(name_prefix, kDeepSeek4SnapMetaName));
    if (!meta || meta->type != GGML_TYPE_I32 || ggml_n_dims(meta) != 1 ||
        meta->ne[0] < kDeepSeek4SnapMetaBase || meta->ne[0] > kMaxMetaLen || !meta->data) {
        return false;
    }
    std::vector<int32_t> m((size_t) meta->ne[0], 0);
    ggml_backend_tensor_get(meta, m.data(), 0, m.size() * sizeof(int32_t));
    if (m[0] != kDeepSeek4SnapMetaVersion) return false;
    const int n_layer = m[1], n_vocab = m[2], n_spec_feat = m[3], cur_pos = m[4];
    if (n_layer <= 0 || n_layer > kMaxLayers || n_vocab < 0 || n_spec_feat < 0 || cur_pos < 0 ||
        meta->ne[0] != (int64_t) (kDeepSeek4SnapMetaBase + 2 * n_layer + kDeepSeek4SnapMetaTail)) {
        return false;
    }

    DeepSeek4Snapshot tmp;
    tmp.meta_snap = meta;
    tmp.hc_state_snap = find_named(ctx, deepseek4_snapshot_tensor_name(name_prefix, kDeepSeek4SnapHcName));
    tmp.last_logits_snap = find_named(ctx, deepseek4_snapshot_tensor_name(name_prefix, kDeepSeek4SnapLogitsName));
    tmp.spec_feat_snap = find_named(ctx, deepseek4_snapshot_tensor_name(name_prefix, kDeepSeek4SnapFeatName));
    if (!tmp.hc_state_snap || !tmp.last_logits_snap || !tmp.spec_feat_snap ||
        tmp.last_logits_snap->type != GGML_TYPE_F32 || tmp.spec_feat_snap->type != GGML_TYPE_F32 ||
        ggml_nelements(tmp.last_logits_snap) != (int64_t) std::max(1, n_vocab) ||
        ggml_nelements(tmp.spec_feat_snap) != (int64_t) std::max(1, n_spec_feat)) {
        return false;
    }

    tmp.layers.resize((size_t) n_layer);
    for (int il = 0; il < n_layer; ++il) {
        auto & L = tmp.layers[(size_t) il];
        auto lookup = [&](int which) {
            return find_named(ctx, deepseek4_snapshot_layer_tensor_name(name_prefix, kLayerTensorFmt[which], il));
        };
        L.raw_kv = lookup(kRawKv);
        L.comp_kv = lookup(kCompKv);
        L.index_comp_kv = lookup(kIndexKv);
        L.attn_compressor.state_kv = lookup(kAttnStateKv);
        L.attn_compressor.state_score = lookup(kAttnStateScore);
        L.indexer_compressor.state_kv = lookup(kIdxStateKv);
        L.indexer_compressor.state_score = lookup(kIdxStateScore);
        L.n_comp = m[(size_t) (kDeepSeek4SnapMetaBase + 2 * il)];
        L.n_index_comp = m[(size_t) (kDeepSeek4SnapMetaBase + 2 * il + 1)];
        if (!L.raw_kv || L.n_comp < 0 || L.n_index_comp < 0 ||
            (!L.comp_kv && L.n_comp != 0) || (!L.index_comp_kv && L.n_index_comp != 0) ||
            (L.comp_kv && L.comp_kv->ne[1] != std::max(1, L.n_comp)) ||
            (L.index_comp_kv && L.index_comp_kv->ne[1] != std::max(1, L.n_index_comp))) {
            return false;
        }
    }
    // Every tensor must be backed by host memory (CPU snapshot buffer).
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (!t->data) return false;
    }

    for (int j = 0; j < kDeepSeek4SnapMetaTail; ++j) {
        const int32_t token = m[(size_t) (kDeepSeek4SnapMetaBase + 2 * n_layer + j)];
        // -1 = not recorded; anything else outside the vocabulary is corrupt.
        if (token < -1 || (n_vocab > 0 && token >= n_vocab)) return false;
        if (token >= 0 && cur_pos - 1 - j >= 0) tmp.engram_tokens.put(cur_pos - 1 - j, token);
    }

    out = tmp;
    out.cur_pos = cur_pos;
    out.ctx = ctx;
    out.buf = buf;
    out.owns_storage = take_ownership;
    if (info) {
        info->n_layer = n_layer;
        info->n_vocab = n_vocab;
        info->n_spec_feat = n_spec_feat;
        info->cur_pos = cur_pos;
    }
    return true;
}

bool deepseek4_snapshot_validate(const DeepSeek4Weights & w,
                                 int max_ctx,
                                 const DeepSeek4Snapshot & snap,
                                 std::string * why,
                                 int layer_begin,
                                 int layer_end) {
    auto fail = [&](const std::string & what) { if (why) *why = what; return false; };
    if (w.n_layer <= 0 || w.compress_ratios.size() != (size_t) w.n_layer) {
        return fail("weights not loaded");
    }
    if (snap.layers.size() != (size_t) w.n_layer) return fail("layer count mismatch");
    if (snap.cur_pos < 0 || (max_ctx > 0 && snap.cur_pos > max_ctx)) return fail("position out of range");
    if (!snap.hc_state_snap || snap.hc_state_snap->type != GGML_TYPE_F32 ||
        ggml_nelements(snap.hc_state_snap) != deepseek4_hc_state_elements(w)) {
        return fail("HC state shape");
    }
    // The logits sidecar is either empty (one placeholder element, e.g. the
    // layer-split shards, which keep logits at the adapter level) or a full
    // vocabulary row. Callers that need logits check the meta's n_vocab.
    if (snap.last_logits_snap &&
        (snap.last_logits_snap->type != GGML_TYPE_F32 ||
         (ggml_nelements(snap.last_logits_snap) != 1 &&
          ggml_nelements(snap.last_logits_snap) != (int64_t) w.n_vocab))) {
        return fail("logits shape");
    }
    if (snap.spec_feat_snap &&
        (snap.spec_feat_snap->type != GGML_TYPE_F32 || snap.spec_feat_snap->ne[0] != 1)) {
        return fail("feature window shape");
    }
    const int lb = std::max(0, layer_begin);
    const int le = (layer_end < 0 || layer_end > w.n_layer) ? w.n_layer : layer_end;
    for (int il = 0; il < w.n_layer; ++il) {
        const DeepSeek4LayerGeometry g = deepseek4_layer_geometry(w, il);
        const bool in_shard = (il >= lb && il < le);
        std::string layer_why;
        if (!layer_snapshot_shape_ok(g, snap.layers[(size_t) il],
                                     in_shard ? snap.cur_pos : 0,
                                     max_ctx > 0 ? g.comp_capacity(max_ctx) : 0, &layer_why)) {
            return fail("layer " + std::to_string(il) + ": " + layer_why);
        }
    }
    return true;
}

}  // namespace luce::common
