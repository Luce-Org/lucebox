// GGUF loader for Muse Glimmer 1.5 30B (text backbone).
//
// Tensor layout (llama.cpp muse-glimmer.cpp conventions):
//   token_embd.weight                 [hidden, vocab]
//   output_norm.weight                [hidden]
//   output.weight                     [hidden, vocab] (untied lm_head)
//
//   blk.<i>.attn_norm.weight          [hidden]   (weight+1 folded at conversion)
//   blk.<i>.post_attention_norm.weight [hidden]
//   blk.<i>.attn_q.weight             [hidden, q_dim]
//   blk.<i>.attn_k.weight             [hidden, kv_dim]
//   blk.<i>.attn_v.weight             [hidden, kv_dim]
//   blk.<i>.attn_output.weight        [q_dim, hidden]
//   blk.<i>.attn_gate.weight          [hidden, q_dim]  (attn output gate)
//   blk.<i>.attn_q_norm.weight        [head_dim] (qk_scale folded)
//   blk.<i>.attn_k_norm.weight        [head_dim] (identity)
//   blk.<i>.ffn_norm.weight           [hidden]
//   blk.<i>.post_ffw_norm.weight      [hidden]
//   blk.<i>.ffn_gate.weight           [hidden, ffn]
//   blk.<i>.ffn_up.weight             [hidden, ffn]
//   blk.<i>.ffn_down.weight           [ffn, hidden]
//
// We mmap the GGUF file and copy each tensor's bytes to the backend buffer.

#include "muse_glimmer_model.h"
#include "common/backend_precision.h"
#include "common/gguf_inspect.h"
#include "common/gguf_mmap.h"
#include "internal.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace luce::common {

namespace {

bool copy_tensor_from_file(gguf_context * gctx, const char * name,
                           const void * mmap_base, size_t data_offset,
                           ggml_tensor * dst) {
    int idx = gguf_find_tensor(gctx, name);
    if (idx < 0) {
        std::fprintf(stderr, "[muse-glimmer] missing tensor: %s\n", name);
        return false;
    }
    const size_t off = gguf_get_tensor_offset(gctx, idx);
    const uint8_t * src = (const uint8_t *)mmap_base + data_offset + off;
    const ggml_type src_type = gguf_get_tensor_type(gctx, idx);
    const ggml_type dst_type = dst->type;
    const int64_t n = ggml_nelements(dst);
    // The source tensor must hold exactly the destination's elements in its
    // own type; a metadata/dimension mismatch would read past the source.
    if (gguf_get_tensor_size(gctx, idx) != (size_t)ggml_row_size(src_type, n)) {
        std::fprintf(stderr, "[muse-glimmer] tensor size mismatch: %s\n", name);
        return false;
    }

    if (src_type == dst_type) {
        ggml_backend_tensor_set(dst, src, 0, ggml_nbytes(dst));
        return true;
    }

    if (src_type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
        std::vector<float> tmp_f32((size_t)n);
        std::vector<ggml_fp16_t> tmp_f16((size_t)n);
        ggml_bf16_to_fp32_row((const ggml_bf16_t *)src, tmp_f32.data(), n);
        ggml_fp32_to_fp16_row(tmp_f32.data(), tmp_f16.data(), n);
        ggml_backend_tensor_set(dst, tmp_f16.data(), 0, ggml_nbytes(dst));
        return true;
    }

    if (src_type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F32) {
        std::vector<float> tmp_f32((size_t)n);
        ggml_bf16_to_fp32_row((const ggml_bf16_t *)src, tmp_f32.data(), n);
        ggml_backend_tensor_set(dst, tmp_f32.data(), 0, ggml_nbytes(dst));
        return true;
    }

    if (src_type == GGML_TYPE_F32 && dst_type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> tmp_bf16((size_t)n);
        ggml_fp32_to_bf16_row((const float *)src, tmp_bf16.data(), n);
        ggml_backend_tensor_set(dst, tmp_bf16.data(), 0, ggml_nbytes(dst));
        return true;
    }

    std::fprintf(stderr,
                 "[muse-glimmer] unsupported tensor conversion for %s: %s -> %s\n",
                 name, ggml_type_name(src_type), ggml_type_name(dst_type));
    return false;
}

[[maybe_unused]] uint32_t get_u32(gguf_context * g, const char * key, uint32_t def) {
    int k = gguf_find_key(g, key);
    if (k < 0) return def;
    return gguf_get_val_u32(g, k);
}

[[maybe_unused]] float get_f32(gguf_context * g, const char * key, float def) {
    int k = gguf_find_key(g, key);
    if (k < 0) return def;
    return gguf_get_val_f32(g, k);
}

} // namespace

bool load_muse_glimmer_model(const std::string & path,
                             ggml_backend_t backend,
                             MuseGlimmerWeights & out) {
    out.backend = backend;
    const BackendPrecisionPolicy precision = select_drafter_precision_policy(backend);
    // Activations are always F32 in this backend; compute_type only selects
    // the K/V cache precision. F16 matches llama.cpp's default KV cache and
    // avoids BF16 attention drift across 52 layers.
    out.compute_type = GGML_TYPE_F16;
    (void)precision;

    gguf_init_params iparams{ /*no_alloc=*/ false, /*ctx=*/ nullptr };
    gguf_context * gctx = gguf_init_from_file(path.c_str(), iparams);
    if (!gctx) {
        set_last_error("gguf_init_from_file failed: " + path);
        return false;
    }

    // Metadata keys: try the arch-prefixed forms used by the GGUF export.
    auto u32 = [&](std::initializer_list<const char *> keys, uint32_t def) {
        for (const char * k : keys) {
            int idx = gguf_find_key(gctx, k);
            if (idx >= 0) return gguf_get_val_u32(gctx, idx);
        }
        return def;
    };
    auto f32 = [&](std::initializer_list<const char *> keys, float def) {
        for (const char * k : keys) {
            int idx = gguf_find_key(gctx, k);
            if (idx >= 0) return gguf_get_val_f32(gctx, idx);
        }
        return def;
    };

    out.n_embd    = (int)u32({"muse_glimmer.embedding_length",
                              "muse-glimmer.embedding_length"}, 6656);
    out.n_ff      = (int)u32({"muse_glimmer.feed_forward_length",
                              "muse-glimmer.feed_forward_length"}, 19968);
    out.n_head    = (int)u32({"muse_glimmer.attention.head_count",
                              "muse-glimmer.attention.head_count"}, 32);
    out.n_head_kv = (int)u32({"muse_glimmer.attention.head_count_kv",
                              "muse-glimmer.attention.head_count_kv"}, 2);
    out.n_layer   = (int)u32({"muse_glimmer.block_count",
                              "muse-glimmer.block_count"}, 52);
    out.n_ctx_max = (int)u32({"muse_glimmer.context_length",
                              "muse-glimmer.context_length"}, 1048576);
    out.head_dim  = (int)u32({"muse_glimmer.attention.key_length",
                              "muse-glimmer.attention.key_length"}, 128);
    out.swa_window = (int)u32({"muse_glimmer.attention.sliding_window",
                               "muse-glimmer.attention.sliding_window"}, 2048);
    out.rope_theta = f32({"muse_glimmer.rope.freq_base",
                          "muse-glimmer.rope.freq_base"}, 500000.0f);
    out.softcap    = f32({"muse_glimmer.final_logit_softcapping",
                          "muse-glimmer.final_logit_softcapping"}, 20.0f);
    out.logit_scale = f32({"muse_glimmer.logit_scale",
                           "muse-glimmer.logit_scale"}, 0.19611613513818404f);
    int n_vocab_kv = (int)u32({"muse_glimmer.vocab_size",
                               "muse-glimmer.vocab_size"}, 0);
    out.n_vocab = n_vocab_kv > 0 ? n_vocab_kv : 202048;
    out.eos_id = (int)u32({"tokenizer.ggml.eos_token_id"}, 200001);
    out.eot_id = (int)u32({"tokenizer.ggml.eot_token_id"}, 200008);

    // Weight type follows the file (per-tensor types support mixed quants like Q4_K_M).
    auto tensor_type_from_gguf = [&](const char * name, ggml_type fallback) -> ggml_type {
        const int64_t tidx = gguf_find_tensor(gctx, name);
        return tidx >= 0 ? gguf_get_tensor_type(gctx, tidx) : fallback;
    };
    ggml_type wtype = tensor_type_from_gguf("blk.0.attn_q.weight", GGML_TYPE_BF16);
    out.weight_type = wtype;
    bool saw_mixed_quant = false;
    auto weight_type_for = [&](const char * name) -> ggml_type {
        const ggml_type t = tensor_type_from_gguf(name, wtype);
        if (t != wtype) saw_mixed_quant = true;
        return t;
    };

    // Resolve Muse Glimmer vision special token ids from the GGUF vocabulary.
    out.image_pad_id = -1;
    out.image_start_id = -1;
    out.image_end_id = -1;
    {
        const int64_t tok_key = gguf_find_key(gctx, "tokenizer.ggml.tokens");
        if (tok_key >= 0 && gguf_get_kv_type(gctx, tok_key) == GGUF_TYPE_ARRAY &&
            gguf_get_arr_type(gctx, tok_key) == GGUF_TYPE_STRING) {
            const int64_t n_tok = gguf_get_arr_n(gctx, tok_key);
            for (int64_t i = 0; i < n_tok; ++i) {
                const char * s = gguf_get_arr_str(gctx, tok_key, i);
                if (!s) continue;
                if (std::strcmp(s, "<|patch|>") == 0) out.image_pad_id = (int) i;
                else if (std::strcmp(s, "<|image_start|>") == 0) out.image_start_id = (int) i;
                else if (std::strcmp(s, "<|image_end|>") == 0) out.image_end_id = (int) i;
            }
        }
    }

    const int n_layer = out.n_layer;
    const int n_tensors_per_layer = 14;
    const int total_tensors = 3 + n_layer * n_tensors_per_layer;

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * total_tensors + 16 * 1024;
    ip.no_alloc = true;
    out.ctx = ggml_init(ip);

    const int n_embd = out.n_embd;
    const int n_ff   = out.n_ff;
    const int q_dim  = out.n_head * out.head_dim;
    const int kv_dim = out.n_head_kv * out.head_dim;

    out.out_norm = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, n_embd);
    out.output   = ggml_new_tensor_2d(out.ctx, weight_type_for("output.weight"), n_embd, out.n_vocab);
    ggml_set_name(out.out_norm, "output_norm.weight");
    ggml_set_name(out.output,   "output.weight");

    out.layers.resize(n_layer);
    char tnm[128];
    for (int il = 0; il < n_layer; ++il) {
        auto & L = out.layers[il];
        L.attn_norm      = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, n_embd);
        L.attn_post_norm = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, n_embd);
        std::snprintf(tnm, sizeof(tnm), "blk.%d.attn_q.weight", il);
        L.wq        = ggml_new_tensor_2d(out.ctx, weight_type_for(tnm), n_embd, q_dim);
        // Keep wqkv_gate adjacent to wq in the weight buffer: the graph runs
        // the Q||gate pair as one stacked GEMM when the backend allows it
        // (ggml_backend_cuda_row_stack_inexact).
        std::snprintf(tnm, sizeof(tnm), "blk.%d.attn_gate.weight", il);
        L.wqkv_gate = ggml_new_tensor_2d(out.ctx, weight_type_for(tnm), n_embd, q_dim);
        std::snprintf(tnm, sizeof(tnm), "blk.%d.attn_k.weight", il);
        L.wk        = ggml_new_tensor_2d(out.ctx, weight_type_for(tnm), n_embd, kv_dim);
        std::snprintf(tnm, sizeof(tnm), "blk.%d.attn_v.weight", il);
        L.wv        = ggml_new_tensor_2d(out.ctx, weight_type_for(tnm), n_embd, kv_dim);
        std::snprintf(tnm, sizeof(tnm), "blk.%d.attn_output.weight", il);
        L.wo        = ggml_new_tensor_2d(out.ctx, weight_type_for(tnm), q_dim, n_embd);
        L.q_norm    = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, out.head_dim);
        L.k_norm    = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, out.head_dim);
        L.ffn_norm      = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, n_embd);
        L.ffn_post_norm = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, n_embd);
        std::snprintf(tnm, sizeof(tnm), "blk.%d.ffn_gate.weight", il);
        L.ffn_gate = ggml_new_tensor_2d(out.ctx, weight_type_for(tnm), n_embd, n_ff);
        std::snprintf(tnm, sizeof(tnm), "blk.%d.ffn_up.weight", il);
        L.ffn_up   = ggml_new_tensor_2d(out.ctx, weight_type_for(tnm), n_embd, n_ff);
        std::snprintf(tnm, sizeof(tnm), "blk.%d.ffn_down.weight", il);
        L.ffn_down = ggml_new_tensor_2d(out.ctx, weight_type_for(tnm), n_ff, n_embd);
        // Hybrid SWA: full attention every swa_pattern-th layer (il%4==3).
        L.is_swa = (il % out.swa_pattern) != (out.swa_pattern - 1);
    }
    std::fprintf(stderr, "[muse-glimmer] detected weight type: %s%s (output=%s, img_pad=%d)\n",
                 ggml_type_name(wtype), saw_mixed_quant ? " (mixed-quant)" : "",
                 ggml_type_name(out.output->type), out.image_pad_id);

    out.buf = ggml_backend_alloc_ctx_tensors(out.ctx, backend);
    if (!out.buf) {
        set_last_error("ggml_backend_alloc_ctx_tensors failed for Muse Glimmer");
        gguf_free(gctx);
        ggml_free(out.ctx);
        out.ctx = nullptr;
        return false;
    }

    const size_t data_off = gguf_get_data_offset(gctx);
    GgufMmap mmap;
    std::string mmap_err;
    if (!mmap.open(path, mmap_err)) {
        set_last_error(mmap_err);
        gguf_free(gctx);
        ggml_backend_buffer_free(out.buf);
        ggml_free(out.ctx);
        out.buf = nullptr;
        out.ctx = nullptr;
        return false;
    }
    const void * mm        = mmap.data();
    const size_t file_size = mmap.size();

    const size_t data_avail = data_off <= file_size ? file_size - data_off : 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(gctx); ++i) {
        const size_t off = gguf_get_tensor_offset(gctx, i);
        const size_t sz  = gguf_get_tensor_size(gctx, i);
        if (data_off > file_size || off > data_avail || sz > data_avail - off) {
            set_last_error(std::string("Muse Glimmer GGUF is truncated or corrupt: tensor '")
                + gguf_get_tensor_name(gctx, i) + "'");
            gguf_free(gctx);
            ggml_backend_buffer_free(out.buf);
            ggml_free(out.ctx);
            out.buf = nullptr;
            out.ctx = nullptr;
            return false;
        }
    }

    bool ok = true;
    ok &= copy_tensor_from_file(gctx, "output_norm.weight", mm, data_off, out.out_norm);
    ok &= copy_tensor_from_file(gctx, "output.weight", mm, data_off, out.output);

    char nm[128];
    for (int il = 0; il < n_layer; ++il) {
        const auto & L = out.layers[il];
        std::snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight",      il); ok &= copy_tensor_from_file(gctx, nm, mm, data_off, L.attn_norm);
        std::snprintf(nm, sizeof(nm), "blk.%d.post_attention_norm.weight", il); ok &= copy_tensor_from_file(gctx, nm, mm, data_off, L.attn_post_norm);
        std::snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight",         il); ok &= copy_tensor_from_file(gctx, nm, mm, data_off, L.wq);
        std::snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight",         il); ok &= copy_tensor_from_file(gctx, nm, mm, data_off, L.wk);
        std::snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight",         il); ok &= copy_tensor_from_file(gctx, nm, mm, data_off, L.wv);
        std::snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight",    il); ok &= copy_tensor_from_file(gctx, nm, mm, data_off, L.wo);
        std::snprintf(nm, sizeof(nm), "blk.%d.attn_gate.weight",      il); ok &= copy_tensor_from_file(gctx, nm, mm, data_off, L.wqkv_gate);
        std::snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight",    il); ok &= copy_tensor_from_file(gctx, nm, mm, data_off, L.q_norm);
        std::snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight",    il); ok &= copy_tensor_from_file(gctx, nm, mm, data_off, L.k_norm);
        std::snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight",       il); ok &= copy_tensor_from_file(gctx, nm, mm, data_off, L.ffn_norm);
        std::snprintf(nm, sizeof(nm), "blk.%d.post_ffw_norm.weight",  il); ok &= copy_tensor_from_file(gctx, nm, mm, data_off, L.ffn_post_norm);
        std::snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight",       il); ok &= copy_tensor_from_file(gctx, nm, mm, data_off, L.ffn_gate);
        std::snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight",         il); ok &= copy_tensor_from_file(gctx, nm, mm, data_off, L.ffn_up);
        std::snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight",       il); ok &= copy_tensor_from_file(gctx, nm, mm, data_off, L.ffn_down);
    }
    // CPU embedder: token_embd stays in the mmap (get_rows lacks q4_K).
    {
        int64_t tidx = gguf_find_tensor(gctx, "token_embd.weight");
        if (tidx < 0) {
            set_last_error("Muse Glimmer GGUF: token_embd.weight missing");
            gguf_free(gctx);
            ggml_backend_buffer_free(out.buf);
            ggml_free(out.ctx);
            out.buf = nullptr;
            out.ctx = nullptr;
            return false;
        }
        const size_t toff = gguf_get_tensor_offset(gctx, tidx);
        const size_t tsz  = gguf_get_tensor_size(gctx, tidx);
        out.embedder.tok_embd_bytes = (const uint8_t *)mm + data_off + toff;
        out.embedder.tok_embd_type  = gguf_get_tensor_type(gctx, tidx);
        out.embedder.n_embd    = n_embd;
        out.embedder.n_vocab   = out.n_vocab;
        out.embedder.row_bytes = tsz / (size_t)out.n_vocab;
        out.embed_mmap = std::move(mmap);
    }
    gguf_free(gctx);

    if (!ok) {
        set_last_error("one or more Muse Glimmer tensors failed to load");
        ggml_backend_buffer_free(out.buf);
        ggml_free(out.ctx);
        out.buf = nullptr;
        out.ctx = nullptr;
        return false;
    }
    // Zero-copy row-stack aliases over adjacent weight pairs (Qwen3.8-27B
    // glue fusions): wq|wqkv_gate and ffn_gate|ffn_up. An alias is created
    // only when the two tensors share type/row width/row count and sit back
    // to back in the weight buffer with no padding between them.
    {
        ggml_init_params sip{};
        sip.mem_size = (size_t)(n_layer * 4 + 8) * ggml_tensor_overhead();
        sip.no_alloc = true;
        out.stack_ctx = ggml_init(sip);
        const ggml_backend_buffer_type_t buft =
            ggml_backend_buffer_get_type(out.buf);
        auto make_stack = [&](ggml_tensor * first, ggml_tensor * second,
                              const char * name) -> ggml_tensor * {
            if (!out.stack_ctx || !first || !second) return nullptr;
            if (first->type != second->type || first->ne[0] != second->ne[0]) return nullptr;
            if (!ggml_is_contiguous(first) || !ggml_is_contiguous(second)) return nullptr;
            const char * f = (const char *) first->data;
            const char * s = (const char *) second->data;
            if (!f || !s || s != f + ggml_nbytes(first)) return nullptr;
            ggml_tensor * st = ggml_new_tensor_2d(
                out.stack_ctx, first->type, first->ne[0],
                first->ne[1] + second->ne[1]);
            if (ggml_backend_buft_get_alloc_size(buft, st) != ggml_nbytes(st)) return nullptr;
            ggml_set_name(st, name);
            if (ggml_backend_tensor_alloc(out.buf, st, (void *) f) != GGML_STATUS_SUCCESS) {
                return nullptr;
            }
            return st;
        };
        int n_gate_up = 0, n_qg = 0, n_kv = 0, n_qgkv = 0;
        for (int il = 0; il < n_layer; il++) {
            auto & L = out.layers[il];
            char nm[96];
            std::snprintf(nm, sizeof(nm), "blk.%d.wq_gate.stacked", il);
            L.wq_gate = make_stack(L.wq, L.wqkv_gate, nm);
            n_qg += L.wq_gate != nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.wkv.stacked", il);
            L.wkv = make_stack(L.wk, L.wv, nm);
            n_kv += L.wkv != nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.wq_gate_kv.stacked", il);
            L.wq_gate_kv = (L.wq_gate && L.wkv) ? make_stack(L.wq_gate, L.wkv, nm) : nullptr;
            n_qgkv += L.wq_gate_kv != nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_up.stacked", il);
            L.ffn_gate_up = make_stack(L.ffn_gate, L.ffn_up, nm);
            n_gate_up += L.ffn_gate_up != nullptr;
        }
        if (n_qg > 0 || n_kv > 0 || n_qgkv > 0 || n_gate_up > 0) {
            std::fprintf(stderr, "[muse-glimmer] weight stacks: Q||gate %d/%d, K|V %d/%d, Q||gate|K|V %d/%d, gate|up %d/%d\n",
                         n_qg, n_layer, n_kv, n_layer, n_qgkv, n_layer, n_gate_up, n_layer);
        }
        if (n_qg == 0 && n_kv == 0 && n_qgkv == 0 && n_gate_up == 0 && out.stack_ctx) {
            ggml_free(out.stack_ctx);
            out.stack_ctx = nullptr;
        }
    }
    return true;
}

void free_muse_glimmer_model(MuseGlimmerWeights & w) {
    if (w.stack_ctx) { ggml_free(w.stack_ctx); w.stack_ctx = nullptr; }
    if (w.buf) { ggml_backend_buffer_free(w.buf); w.buf = nullptr; }
    if (w.ctx) { ggml_free(w.ctx); w.ctx = nullptr; }
    // Release the CPU-embedding mmap and its pointers into it.
    w.embedder = CpuEmbedder{};
    w.embed_mmap = GgufMmap{};
    w.layers.clear();
    w.tok_embd = w.out_norm = w.output = nullptr;
    w.backend = nullptr;
}

} // namespace luce::common