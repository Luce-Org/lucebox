// Native GGUF loader for Inkling 2 / Inkling 2 Mini (`inkling2_loop`, `inkling2`)
// plus native safetensors loader for its bundled DSpark speculator (`mtp.safetensors`).

#include "inkling2_internal.h"

#include "common/cuda_graph_overrides.h"
#include "common/gguf_kv.h"
#include "common/gguf_mmap.h"
#include "common/parallel_upload.h"
#include "common/tensor_file_reader.h"

#include "ggml-alloc.h"
#include "gguf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace luce::common {
namespace {

size_t align_up_size(size_t x, size_t a) {
    if (a == 0) return x;
    const size_t r = x % a;
    return r == 0 ? x : x + (a - r);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<bool> get_bool_array(const gguf_context * g, const std::string & key) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY) return {};
    if (gguf_get_arr_type(g, id) != GGUF_TYPE_BOOL) return {};
    const size_t n = gguf_get_arr_n(g, id);
    const auto * raw = static_cast<const int8_t *>(gguf_get_arr_data(g, id));
    std::vector<bool> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = (raw[i] != 0);
    return out;
}

// Compute packed row-concatenation of contiguous 2D tensors sharing identical ne[0] and type.
struct ConcatSpec {
    ggml_tensor * dst = nullptr;
    std::vector<ggml_tensor *> srcs;
};

} // namespace

void free_inkling2_weights(Inkling2Weights & w, bool keep_plan) {
    w.lora.reset();
    if (w.twodsd.buf) { ggml_backend_buffer_free(w.twodsd.buf); w.twodsd.buf = nullptr; }
    if (w.twodsd.ctx) { ggml_free(w.twodsd.ctx); w.twodsd.ctx = nullptr; }
    w.twodsd.layers.clear();
    w.twodsd.loaded = false;
    w.draft_mode = Inkling2DraftMode::None;

    if (w.dspark.buf) { ggml_backend_buffer_free(w.dspark.buf); w.dspark.buf = nullptr; }
    if (w.expert_buf)  { ggml_backend_buffer_free(w.expert_buf); w.expert_buf = nullptr; }
    if (w.derived_buf) { ggml_backend_buffer_free(w.derived_buf); w.derived_buf = nullptr; }
    if (w.buf)         { ggml_backend_buffer_free(w.buf); w.buf = nullptr; }
    w.expert_backend = nullptr;

    auto clear_ctx_ptrs = [](ggml_context * ctx) {
        if (!ctx) return;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = nullptr;
            t->data   = nullptr;
        }
    };

    if (keep_plan && w.dspark_kept_plan.valid && w.dspark.ctx != nullptr &&
        w.dspark.ctx == w.dspark_kept_plan.ctx_ptr) {
        clear_ctx_ptrs(w.dspark.ctx);
        w.dspark.loaded = false;
    } else {
        w.dspark_kept_plan = {};
        if (w.dspark.ctx) { ggml_free(w.dspark.ctx); w.dspark.ctx = nullptr; }
        w.dspark.layers.clear();
        w.dspark.loaded = false;
    }

    if (keep_plan && w.kept_plan.valid && w.ctx != nullptr && w.ctx == w.kept_plan.ctx_ptr &&
        w.derived_ctx != nullptr && w.derived_ctx == w.kept_plan.derived_ctx_ptr) {
        clear_ctx_ptrs(w.ctx);
        clear_ctx_ptrs(w.derived_ctx);
        if (w.expert_ctx != nullptr && w.expert_ctx == w.kept_plan.expert_ctx_ptr) {
            clear_ctx_ptrs(w.expert_ctx);
        } else if (w.expert_ctx) {
            ggml_free(w.expert_ctx);
            w.expert_ctx = nullptr;
        }
        w.embedder.tok_embd_bytes = w.embedder.tok_embd_owned.empty() ? nullptr : w.embedder.tok_embd_owned.data();
        return;
    }

    w.kept_plan = {};
    if (w.expert_ctx)  { ggml_free(w.expert_ctx); w.expert_ctx = nullptr; }
    if (w.derived_ctx) { ggml_free(w.derived_ctx); w.derived_ctx = nullptr; }
    if (w.ctx)         { ggml_free(w.ctx); w.ctx = nullptr; }

    w.layers.clear();
    w.loop_layers.clear();
    w.schedule.clear();
    w.global_slots.clear();
    w.slot_to_global_idx.clear();
    w.split_exp = 0;
    w.output_tail = nullptr;
    w.output_tail_rows = 0;
    w.model_path.clear();
    w.model_file_id = {};
    w.output_file_offset = 0;
    w.output_file_size = 0;
    if (!keep_plan) {
        w.embedder.tok_embd_owned.clear();
        w.embedder.tok_embd_bytes = nullptr;
        w.embedder.tok_embd_source_id = {};
        w.embedder.tok_embd_source_offset = 0;
    } else {
        w.embedder.tok_embd_bytes = w.embedder.tok_embd_owned.empty() ? nullptr : w.embedder.tok_embd_owned.data();
    }
}

template <typename Entry>
static ggml_backend_buffer_t alloc_and_bind_entries(
        ggml_backend_t backend, int device_id, size_t alloc_size,
        const std::vector<Entry> & entries, std::string & error, const char * label) {
    ggml_backend_buffer_t buf = alloc_backend_buffer_with_kfd_retry(backend, alloc_size, device_id);
    if (!buf) {
        error = std::string("inkling2_loader: failed to allocate ") + label;
        return nullptr;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    char * base = static_cast<char *>(ggml_backend_buffer_get_base(buf));
    for (const auto & e : entries) {
        if (ggml_backend_tensor_alloc(buf, e.tensor, base + e.buffer_offset) != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buf);
            error = std::string("inkling2_loader: failed to bind tensor in ") + label;
            return nullptr;
        }
    }
    return buf;
}

template <typename Entry>
static ggml_backend_buffer_t alloc_and_bind_ctx(
        ggml_context * ctx, ggml_backend_t backend, ggml_backend_buffer_type_t buft,
        int device_id, bool is_meta, std::vector<Entry> & entries, size_t & out_alloc_size,
        std::string & error, const char * label) {
    out_alloc_size = 0;
    if (is_meta) {
        ggml_backend_buffer_t buf = alloc_ctx_tensors_with_kfd_retry(ctx, backend);
        if (!buf) error = std::string("inkling2_loader: failed to allocate ") + label;
        return buf;
    }
    const size_t align = ggml_backend_buft_get_alignment(buft);
    if (entries.empty()) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            Entry e{};
            e.tensor = t;
            entries.push_back(std::move(e));
        }
    }
    for (auto & e : entries) {
        out_alloc_size = align_up_size(out_alloc_size, align);
        e.buffer_offset = out_alloc_size;
        out_alloc_size += ggml_backend_buft_get_alloc_size(buft, e.tensor);
    }
    return alloc_and_bind_entries(backend, device_id, out_alloc_size, entries, error, label);
}

static void clear_inkling2_expert_split(Inkling2Weights & out) {
    out.expert_backend = nullptr;
    out.split_exp = 0;
    out.output_tail = nullptr;
    out.output_tail_rows = 0;
    for (auto & L : out.layers) {
        L.exp_gate_up_tail = nullptr;
        L.exp_down_tail = nullptr;
    }
}

static void log_inkling2_dual_gpu_ready(const Inkling2Weights & out) {
    if (!out.expert_buf) return;
    std::fprintf(stderr,
        "[inkling2] dual-GPU split ready: split_exp=%d/%d (target=%.0f%%, expert=%.0f%%) lm_head_tail=%lld expert_buf=%.2f GiB\n",
        out.split_exp, out.n_expert,
        100.0 * out.split_exp / out.n_expert,
        100.0 * (out.n_expert - out.split_exp) / out.n_expert,
        (long long) out.output_tail_rows,
        (double) ggml_backend_buffer_get_size(out.expert_buf) / 1073741824.0);
}

static bool reset_dspark_state(Inkling2Weights & weights) {
    auto & ds = weights.dspark;
    weights.dspark_kept_plan = {};
    if (ds.buf) { ggml_backend_buffer_free(ds.buf); ds.buf = nullptr; }
    if (ds.ctx) { ggml_free(ds.ctx); ds.ctx = nullptr; }
    ds.layers.clear();
    ds.loaded = false;
    if (weights.draft_mode == Inkling2DraftMode::BundledMtp) {
        weights.draft_mode = Inkling2DraftMode::None;
    }
    return false;
}

static bool upload_inkling2_derived_extras(
        const std::vector<Inkling2KeptDeferredConcat> & deferred_concats,
        const std::vector<Inkling2KeptQ8Blob> & q8_blobs,
        ggml_tensor * split_hot_lut,
        const std::vector<int32_t> & split_hot_lut_data) {
    std::vector<UploadPiece> extra_pieces;
    std::vector<std::vector<uint8_t>> deferred_blobs;
    extra_pieces.reserve(deferred_concats.size() + q8_blobs.size() + 1);
    for (const auto & dc : deferred_concats) {
        std::vector<uint8_t> tmp(dc.nb);
        ggml_backend_tensor_get(dc.src, tmp.data(), 0, dc.nb);
        deferred_blobs.push_back(std::move(tmp));
        extra_pieces.push_back(UploadPiece{dc.dst, deferred_blobs.back().data(), dc.dst_off, dc.nb});
    }
    for (const auto & qb : q8_blobs) {
        append_upload_pieces(extra_pieces, qb.dst, qb.data.data(), qb.data.size());
    }
    if (split_hot_lut && !split_hot_lut_data.empty()) {
        extra_pieces.push_back(UploadPiece{
            split_hot_lut,
            reinterpret_cast<const uint8_t *>(split_hot_lut_data.data()),
            0,
            split_hot_lut_data.size() * sizeof(int32_t)
        });
    }
    if (extra_pieces.empty()) return true;
    bool ok = true;
    upload_pieces(extra_pieces, 0, &ok);
    return ok;
}

bool load_inkling2_gguf(const std::string & path,
                        ggml_backend_t target_backend,
                        ggml_backend_t expert_backend,
                        Inkling2Weights & out,
                        std::string & error) {
    if (out.buf || out.derived_buf || out.expert_buf) {
        free_inkling2_weights(out, /*keep_plan=*/false);
    }

    ggml_backend_buffer_type_t target_buft = ggml_backend_get_default_buffer_type(target_backend);
    const int target_dev = ggml_backend_is_cuda(target_backend) ? ggml_backend_cuda_get_device_id(target_backend) : -1;
    const bool target_buft_is_meta = ggml_backend_buft_is_meta(target_buft);

    ggml_backend_buffer_type_t expert_buft = expert_backend ? ggml_backend_get_default_buffer_type(expert_backend) : nullptr;
    const int expert_dev = (expert_backend && ggml_backend_is_cuda(expert_backend))
        ? ggml_backend_cuda_get_device_id(expert_backend) : -1;
    const bool expert_buft_is_meta = expert_buft && ggml_backend_buft_is_meta(expert_buft);

    const bool f32_ctrl = (std::getenv("LUCE_INKLING2_F32_CTRL") != nullptr &&
                           std::atoi(std::getenv("LUCE_INKLING2_F32_CTRL")) != 0);
    int split_pct = 0;
    if (expert_backend) {
        split_pct = 75;
        if (const char * env_pct = std::getenv("LUCE_INKLING2_SPLIT_PCT")) {
            const int v = std::atoi(env_pct);
            if (v >= 0 && v <= 100) split_pct = v;
        }
    }

    auto resolve_split_exp = [&](int n_expert) {
        if (!expert_backend || n_expert <= 0) return 0;
        int v = (n_expert * split_pct) / 100;
        if (const char * env = std::getenv("LUCE_INKLING2_SPLIT_EXP")) {
            const int parsed = std::atoi(env);
            if (parsed >= 0 && parsed <= n_expert) v = parsed;
        }
        return v;
    };
    const int req_split_exp = resolve_split_exp(out.n_expert);

    // ── 0. Fast zero-reparse reinstate when Inkling2KeptPlan & FileIdentity match ─
    if (out.kept_plan.valid && out.ctx != nullptr && out.ctx == out.kept_plan.ctx_ptr &&
        out.derived_ctx != nullptr && out.derived_ctx == out.kept_plan.derived_ctx_ptr &&
        !target_buft_is_meta) {
        const auto & kp = out.kept_plan;
        FileIdentity file_id{};
        if (kp.model_path == path &&
            kp.target_device == target_dev &&
            kp.target_buft == target_buft &&
            kp.expert_device == expert_dev &&
            kp.expert_buft == expert_buft &&
            kp.split_pct == split_pct &&
            kp.split_exp == req_split_exp &&
            kp.f32_ctrl == f32_ctrl &&
            query_file_identity(path, file_id) &&
            file_id == kp.file_id) {
            auto fail_fast = [&](const std::string & msg) {
                if (!msg.empty()) error = msg;
                free_inkling2_weights(out, /*keep_plan=*/false);
                return false;
            };

            const bool use_mmap_fallback = pread_disabled();
            out.model_path = path;
            out.model_file_id = file_id;

            out.buf = alloc_and_bind_entries(target_backend, target_dev, kp.buf_allocation_size,
                                             kp.trunk_spans, error, "model weight buffer");
            if (!out.buf) return fail_fast("");

            out.derived_buf = alloc_and_bind_entries(target_backend, target_dev, kp.derived_allocation_size,
                                                     kp.derived_allocs, error, "derived fused weights buffer");
            if (!out.derived_buf) return fail_fast("");

            std::vector<TensorFileSpan> spans;
            spans.reserve(kp.trunk_spans.size() + kp.derived_file_spans.size() + kp.expert_spans.size() + 1);
            for (const auto & sp : kp.trunk_spans) {
                spans.push_back(TensorFileSpan{sp.tensor, sp.tensor_offset, sp.file_offset, sp.file_size});
            }
            for (const auto & ds : kp.derived_file_spans) {
                spans.push_back(TensorFileSpan{ds.tensor, ds.tensor_offset, ds.file_offset, ds.file_size});
            }

            const bool tok_embd_reusable =
                kp.tok_embd_size > 0 &&
                out.embedder.tok_embd_owned.size() == kp.tok_embd_size &&
                out.embedder.tok_embd_source_id == file_id &&
                out.embedder.tok_embd_source_offset == kp.tok_embd_offset;
            if (!tok_embd_reusable && kp.tok_embd_size > 0) {
                out.embedder.tok_embd_owned.resize(kp.tok_embd_size);
                spans.push_back(TensorFileSpan{
                    nullptr, 0, kp.tok_embd_offset, kp.tok_embd_size, out.embedder.tok_embd_owned.data()
                });
            }

            // Dual-GPU expert replica (with single-GPU fallback if expert_buf OOMs).
            if (expert_backend && kp.has_expert_ctx && out.expert_ctx != nullptr &&
                out.expert_ctx == kp.expert_ctx_ptr && !expert_buft_is_meta) {
                std::string expert_err;
                out.expert_buf = alloc_and_bind_entries(expert_backend, expert_dev, kp.expert_allocation_size,
                                                        kp.expert_spans, expert_err, "expert replica buffer");
                if (!out.expert_buf) {
                    std::fprintf(stderr, "[inkling2] warning: failed to allocate expert_backend replica; falling back to single-GPU\n");
                    clear_inkling2_expert_split(out);
                } else {
                    out.expert_backend = expert_backend;
                    out.split_pct = kp.split_pct;
                    out.split_exp = kp.saved_split_exp;
                    out.target_has_all_experts = true;
                    out.output_tail = kp.saved_output_tail;
                    out.output_tail_rows = kp.saved_output_tail_rows;
                    for (size_t i = 0; i < out.layers.size(); ++i) {
                        if (i < kp.saved_exp_gate_up_tail.size()) out.layers[i].exp_gate_up_tail = kp.saved_exp_gate_up_tail[i];
                        if (i < kp.saved_exp_down_tail.size())    out.layers[i].exp_down_tail    = kp.saved_exp_down_tail[i];
                    }
                    for (const auto & es : kp.expert_spans) {
                        spans.push_back(TensorFileSpan{es.tensor, es.tensor_offset, es.file_offset, es.file_size});
                    }
                }
            } else {
                clear_inkling2_expert_split(out);
            }

            GgufMmap fallback_mm;
            const void * fallback_ptr = nullptr;
            size_t fallback_len = 0;
            if (use_mmap_fallback) {
                if (!fallback_mm.open(path, error)) return fail_fast("");
                if (fallback_mm.identity() != file_id) {
                    return fail_fast("inkling2_loader: GGUF changed on disk during reinstate: " + path);
                }
                fallback_ptr = fallback_mm.data();
                fallback_len = fallback_mm.size();
            }

            if (!load_tensor_spans(path, fallback_ptr, fallback_len, spans, &error, &file_id)) {
                return fail_fast("");
            }

            if (!tok_embd_reusable && kp.tok_embd_size > 0 && out.tok_embd) {
                out.embedder.tok_embd_bytes         = out.embedder.tok_embd_owned.data();
                out.embedder.tok_embd_type          = out.tok_embd->type;
                out.embedder.n_embd                 = out.tok_embd->ne[0];
                out.embedder.n_vocab                = out.tok_embd->ne[1];
                out.embedder.row_bytes              = ggml_row_size(out.tok_embd->type, out.tok_embd->ne[0]);
                out.embedder.tok_embd_source_id     = file_id;
                out.embedder.tok_embd_source_offset = kp.tok_embd_offset;
            } else if (kp.tok_embd_size > 0) {
                out.embedder.tok_embd_bytes = out.embedder.tok_embd_owned.data();
            }

            if (!upload_inkling2_derived_extras(
                    kp.deferred_concats, kp.q8_blobs, out.split_hot_lut, kp.split_hot_lut_data)) {
                return fail_fast("inkling2_loader: derived/Q8 upload failed on reinstate");
            }

            log_inkling2_dual_gpu_ready(out);
            return true;
        }
    }

    free_inkling2_weights(out, /*keep_plan=*/false);
    out.expert_backend = expert_backend;
    out.model_path = path;

    ggml_context * meta = nullptr;
    struct gguf_init_params params = { /*.no_alloc=*/ true, /*.ctx=*/ &meta };
    gguf_context * g = gguf_init_from_file(path.c_str(), params);
    if (!g || !meta) {
        if (g) gguf_free(g);
        error = "inkling2_loader: failed to open GGUF: " + path;
        return false;
    }

    const int64_t arch_k = gguf_find_key(g, "general.architecture");
    const std::string arch = (arch_k >= 0) ? gguf_get_val_str(g, arch_k) : "";
    if (arch != "inkling2_loop" && arch != "inkling2") {
        gguf_free(g);
        ggml_free(meta);
        error = "inkling2_loader: unexpected architecture '" + arch + "'";
        return false;
    }
    out.is_loop = (arch == "inkling2_loop");
    auto kv = [&](const char * suffix) { return arch + "." + suffix; };

    out.n_layer_phys     = (int) get_u32_or(g, kv("block_count"), 24);
    out.n_embd           = (int) get_u32_or(g, kv("embedding_length"), 2304);
    out.n_head           = (int) get_u32_or(g, kv("attention.head_count"), 24);
    out.n_head_kv        = (int) get_u32_or(g, kv("attention.head_count_kv"), 8);
    out.head_dim         = (int) get_u32_or(g, kv("attention.key_length"), 128);
    out.n_ff_exp         = (int) get_u32_or(g, kv("expert_feed_forward_length"),
                                            get_u32_or(g, kv("feed_forward_length"), 1152));
    out.n_expert         = (int) get_u32_or(g, kv("expert_count"), 128);
    out.n_expert_used    = (int) get_u32_or(g, kv("expert_used_count"), 8);
    out.n_vocab_padded   = (int) get_u32_or(g, kv("vocab_size"), 201024);
    out.n_vocab_unpadded = (int) get_u32_or(g, kv("vocab_size_unpadded"), out.n_vocab_padded);
    out.swa_window       = (int) get_u32_or(g, kv("attention.sliding_window"), 1024);
    out.d_rel            = (int) get_u32_or(g, kv("attention.relative_length"), 16);
    out.rel_extent       = (int) get_u32_or(g, kv("attention.relative_extent"), 1024);
    out.sconv_kernel     = (int) get_u32_or(g, kv("shortconv.l_cache"), 4);
    out.attn_res_block   = (int) get_u32_or(g, kv("attn_res.block_size"), 6);
    out.log_scale_floor  = (int) get_u32_or(g, kv("attention.log_scale_floor"), 8192);
    out.log_scale_alpha  = get_f32_or(g, kv("attention.log_scale_alpha"), 0.1f);
    out.rms_eps          = get_f32_or(g, kv("attention.layer_norm_rms_epsilon"), 1e-6f);
    out.qk_clip          = get_f32_or(g, kv("attention.qk_clip"), 22.62741661f);
    out.rel_clip         = get_f32_or(g, kv("attention.relative_clip"), 8.0f);
    out.situ_beta        = get_f32_or(g, kv("activation.situ_beta"), 4.0f);
    out.situ_linear_beta = get_f32_or(g, kv("activation.situ_linear_beta"), 25.0f);
    out.route_scale      = get_f32_or(g, kv("expert_weights_scale"), 8.0f);
    out.logit_softcap    = get_f32_or(g, kv("final_logit_softcapping"), 30.0f);
    out.context_length   = (int) get_u32_or(g, kv("context_length"), 262144);
    out.eos_id           = (int32_t) get_u32_or(g, "tokenizer.ggml.eos_token_id", 200006);
    out.eos_chat_id      = (int32_t) get_u32_or(g, "tokenizer.ggml.eot_token_id", (uint32_t) out.eos_id);
    out.sconv_channels   = 2 * out.n_head_kv * out.head_dim + 2 * out.n_embd;

    if (out.is_loop) {
        out.core_start = (int) get_u32_or(g, kv("loop.start"), 6);
        out.core_end   = (int) get_u32_or(g, kv("loop.end"), 18);
        out.n_passes   = (int) get_u32_or(g, kv("loop.count"), 3);
        out.gate_rank  = (int) get_u32_or(g, kv("loop.gate_rank"), 64);
        out.n_layer_eff = out.n_layer_phys + (out.n_passes - 1) * (out.core_end - out.core_start);
    } else {
        out.core_start = 0;
        out.core_end   = 0;
        out.n_passes   = 1;
        out.gate_rank  = 0;
        out.n_layer_eff = out.n_layer_phys;
    }

    const std::vector<bool> swa_pat = get_bool_array(g, kv("attention.sliding_window_pattern"));
    if ((int) swa_pat.size() != out.n_layer_phys) {
        gguf_free(g);
        ggml_free(meta);
        error = "inkling2_loader: missing or invalid attention.sliding_window_pattern";
        return false;
    }

    // Build visit execution schedule & global slot table
    out.schedule.clear();
    out.schedule.reserve(out.n_layer_eff);
    int visit_idx = 0;
    if (out.is_loop) {
        for (int il = 0; il < out.core_start; ++il) {
            out.schedule.push_back({visit_idx++, il, il, 0, false});
        }
        for (int pass = 0; pass < out.n_passes; ++pass) {
            for (int ip = out.core_start; ip < out.core_end; ++ip) {
                const int il = (pass == 0) ? ip : (out.n_layer_phys + (pass - 1) * (out.core_end - out.core_start) + (ip - out.core_start));
                out.schedule.push_back({visit_idx++, il, ip, pass, true});
            }
        }
        for (int il = out.core_end; il < out.n_layer_phys; ++il) {
            out.schedule.push_back({visit_idx++, il, il, 0, false});
        }
    } else {
        for (int il = 0; il < out.n_layer_phys; ++il) {
            out.schedule.push_back({visit_idx++, il, il, 0, false});
        }
    }

    out.slot_to_global_idx.assign(out.n_layer_eff, -1);
    out.global_slots.clear();
    for (int il = 0; il < out.n_layer_eff; ++il) {
        const int ip = out.phys_layer_for_slot(il);
        if (!swa_pat[ip]) {
            out.slot_to_global_idx[il] = (int) out.global_slots.size();
            out.global_slots.push_back(il);
        }
    }

    // Allocate all raw GGUF tensors on target_backend (fits easily in 32 GB R9700: ~17.6 GB for IQ4_NL!)
    out.ctx = meta;
    const size_t data_offset = gguf_get_data_offset(g);
    const int64_t n_tensors = gguf_get_n_tensors(g);
    std::vector<Inkling2KeptSpan> trunk_kept_spans;
    size_t buf_alloc_size = 0;
    if (!target_buft_is_meta) {
        trunk_kept_spans.reserve((size_t) n_tensors);
        for (int64_t i = 0; i < n_tensors; ++i) {
            ggml_tensor * t = ggml_get_tensor(out.ctx, gguf_get_tensor_name(g, i));
            if (!t) continue;
            trunk_kept_spans.push_back(Inkling2KeptSpan{
                t, 0, data_offset + gguf_get_tensor_offset(g, i), ggml_nbytes(t), 0});
        }
    }
    out.buf = alloc_and_bind_ctx(out.ctx, target_backend, target_buft, target_dev, target_buft_is_meta,
                                 trunk_kept_spans, buf_alloc_size, error, "model weight buffer");
    if (!out.buf) {
        gguf_free(g);
        free_inkling2_weights(out, /*keep_plan=*/false);
        return false;
    }

    // Memory-map GGUF and upload tensors cleanly
    GgufMmap mm;
    if (!mm.open(path, error)) {
        gguf_free(g);
        free_inkling2_weights(out, /*keep_plan=*/false);
        return false;
    }
    const uint8_t * mm_bytes = static_cast<const uint8_t *>(mm.data());
    out.model_file_id = mm.identity();

    std::vector<TensorFileSpan> spans;
    spans.reserve((size_t) n_tensors * 2 + 16);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * tname = gguf_get_tensor_name(g, i);
        ggml_tensor * t = ggml_get_tensor(out.ctx, tname);
        if (!t) continue;
        const size_t off = data_offset + gguf_get_tensor_offset(g, i);
        const size_t nb  = ggml_nbytes(t);
        spans.push_back(TensorFileSpan{t, 0, off, nb});
    }

    auto req = [&](const std::string & name) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(out.ctx, name.c_str());
        if (!t) error = "inkling2_loader: missing required tensor " + name;
        return t;
    };
    auto opt = [&](const std::string & name) -> ggml_tensor * {
        return ggml_get_tensor(out.ctx, name.c_str());
    };

    out.tok_embd         = req("token_embd.weight");
    out.tok_norm         = req("token_embd_norm.weight");
    out.output           = req("output.weight");
    out.output_norm      = req("output_norm.weight");
    out.output_res_query = req("output_res_query.weight");
    if (!error.empty()) { gguf_free(g); free_inkling2_weights(out); return false; }

    // Stage CPU embedder copy into the same single-pass load_tensor_spans call.
    uint64_t tok_embd_file_off = 0;
    size_t   tok_embd_file_sz  = 0;
    {
        const int64_t tid = gguf_find_tensor(g, "token_embd.weight");
        if (tid >= 0) {
            const size_t off = data_offset + gguf_get_tensor_offset(g, tid);
            const size_t nb  = ggml_nbytes(out.tok_embd);
            tok_embd_file_off = off;
            tok_embd_file_sz  = nb;
            out.embedder.tok_embd_owned.resize(nb);
            spans.push_back(TensorFileSpan{nullptr, 0, off, nb, out.embedder.tok_embd_owned.data()});
            out.embedder.tok_embd_bytes         = out.embedder.tok_embd_owned.data();
            out.embedder.tok_embd_type          = out.tok_embd->type;
            out.embedder.n_embd                 = out.tok_embd->ne[0];
            out.embedder.n_vocab                = out.tok_embd->ne[1];
            out.embedder.row_bytes              = ggml_row_size(out.tok_embd->type, out.tok_embd->ne[0]);
            out.embedder.tok_embd_source_id     = mm.identity();
            out.embedder.tok_embd_source_offset = off;
        }
    }
    {
        const int64_t tid_out = gguf_find_tensor(g, "output.weight");
        if (tid_out >= 0) {
            out.output_file_offset = data_offset + gguf_get_tensor_offset(g, tid_out);
            out.output_file_size   = ggml_nbytes(out.output);
        }
    }

    out.layers.resize(out.n_layer_phys);
    for (int i = 0; i < out.n_layer_phys; ++i) {
        auto & L = out.layers[i];
        L.is_swa = swa_pat[i];
        auto bn = [&](const char * s) { return "blk." + std::to_string(i) + "." + s; };

        L.wq             = req(bn("attn_q.weight"));
        L.wk             = req(bn("attn_k.weight"));
        L.wv             = req(bn("attn_v.weight"));
        L.wo             = req(bn("attn_output.weight"));
        L.wqkv_gate      = req(bn("attn_gate.weight"));
        L.attn_q_clip    = req(bn("attn_q_clip.weight"));
        L.attn_sink_proj = req(bn("attn_sink_proj.weight"));
        L.attn_rel       = req(bn("attn_rel.weight"));
        L.attn_rel_bias  = req(bn("attn_rel_bias.weight"));
        L.attn_rel_clip  = req(bn("attn_rel_clip.weight"));
        L.attn_k_conv    = req(bn("attn_k_conv.weight"));
        L.attn_v_conv    = req(bn("attn_v_conv.weight"));
        L.attn_post_conv = req(bn("attn_post_conv.weight"));
        L.ffn_post_conv  = req(bn("ffn_post_conv.weight"));
        if (L.is_swa) {
            L.attn_norm = req(bn("attn_norm.weight"));
        } else {
            L.attn_q_inp_norm  = req(bn("attn_q_inp_norm.weight"));
            L.attn_k_inp_norm  = req(bn("attn_k_inp_norm.weight"));
            L.attn_v_inp_norm  = req(bn("attn_v_inp_norm.weight"));
            L.attn_k_conv_proj = req(bn("attn_k_conv_proj.weight"));
            L.attn_v_conv_proj = req(bn("attn_v_conv_proj.weight"));
        }
        if (i > 0) L.attn_res_query = req(bn("attn_res_query.weight"));
        L.ffn_res_query    = req(bn("ffn_res_query.weight"));
        L.ffn_norm         = req(bn("ffn_norm.weight"));
        L.ffn_gate_inp     = req(bn("ffn_gate_inp.weight"));
        L.ffn_exp_probs_b  = opt(bn("exp_probs_b.bias"));
        L.ffn_gate_up_exps = req(bn("ffn_gate_up_exps.weight"));
        L.ffn_down_exps    = req(bn("ffn_down_exps.weight"));
        if (!error.empty()) { gguf_free(g); free_inkling2_weights(out); return false; }
    }

    if (out.is_loop) {
        const int n_core = out.core_end - out.core_start;
        out.loop_layers.resize(n_core);
        static const char * kCtrlNames[4] = {"q", "k", "v", "ffn"};
        for (int c_i = 0; c_i < n_core; ++c_i) {
            const int il = out.core_start + c_i;
            auto & LL = out.loop_layers[c_i];
            LL.msg_query = req("blk." + std::to_string(il) + ".loop_msg_query.weight");
            for (int c = 0; c < 4; ++c) {
                const std::string p = "blk." + std::to_string(il) + ".loop_" + kCtrlNames[c] + "_ctrl_";
                LL.ctrl_down[c]   = req(p + "down.weight");
                LL.ctrl_gain[c]   = req(p + "gain.weight");
                LL.ctrl_forget[c] = req(p + "forget.weight");
            }
            if (!error.empty()) { gguf_free(g); free_inkling2_weights(out); return false; }
        }
    }

    // ─── Load-time weight fusions on target_backend ─────────────────────
    // Concatenate projections sharing the exact same input vector so each layer
    // runs 1 fused Q8_0 GEMV/GEMM instead of 4-6 tiny launches!
    // Also merge ctrl_gain | ctrl_forget -> ctrl_gf [gate_rank, 2*n_embd],
    // and stack global attn_{q,k,v}_inp_norm -> [n_embd, 3].
    struct Q8CopySourceSpan {
        ggml_tensor * src         = nullptr;
        uint64_t      file_offset = 0;
        size_t        file_size   = 0;
        int64_t       n_cols      = 0;
        int64_t       n_rows      = 0;
        size_t        dst_off     = 0;
        size_t        q8_bytes    = 0;
    };
    struct Q8CopySpec {
        ggml_tensor * dst = nullptr;
        std::vector<ggml_tensor *> srcs;
        std::vector<Q8CopySourceSpan> src_spans;
        size_t total_q8_bytes = 0;
    };
    std::vector<Q8CopySpec> q8_copies;
    std::vector<Inkling2KeptDeferredConcat> deferred_concats;
    std::vector<Inkling2KeptAlloc> derived_allocs;
    std::vector<Inkling2KeptSpan> derived_file_spans;
    size_t derived_alloc_size = 0;
    {
        const size_t n_derived = (size_t) out.n_layer_phys * 6 + out.loop_layers.size() * 12 + 8;
        struct ggml_init_params dgp = { n_derived * ggml_tensor_overhead() + 4096, nullptr, true };
        out.derived_ctx = ggml_init(dgp);
        std::vector<ConcatSpec> concats;

        for (int i = 0; i < out.n_layer_phys; ++i) {
            auto & L = out.layers[i];
            // Check all Q/Gate/R/Sink share identical type (Q8_0 in official GGUFs)
            if (L.wq->type == L.wqkv_gate->type && L.wq->type == L.attn_rel->type && L.wq->type == L.attn_sink_proj->type) {
                const int64_t rows_qgrs = L.wq->ne[1] + L.wqkv_gate->ne[1] + L.attn_rel->ne[1] + L.attn_sink_proj->ne[1];
                L.wqgrs = ggml_new_tensor_2d(out.derived_ctx, L.wq->type, L.wq->ne[0], rows_qgrs);
                concats.push_back({L.wqgrs, {L.wq, L.wqkv_gate, L.attn_rel, L.attn_sink_proj}});

                if (L.is_swa && L.wk->type == L.wq->type && L.wv->type == L.wq->type) {
                    const int64_t rows_all = rows_qgrs + L.wk->ne[1] + L.wv->ne[1];
                    L.wqkvgrs = ggml_new_tensor_2d(out.derived_ctx, L.wq->type, L.wq->ne[0], rows_all);
                    concats.push_back({L.wqkvgrs, {L.wq, L.wqkv_gate, L.attn_rel, L.attn_sink_proj, L.wk, L.wv}});
                }
            }
            if (!L.is_swa) {
                L.attn_qkv_norm = ggml_new_tensor_2d(out.derived_ctx, GGML_TYPE_F32, out.n_embd, 3);
                concats.push_back({L.attn_qkv_norm, {L.attn_q_inp_norm, L.attn_k_inp_norm, L.attn_v_inp_norm}});
                if (L.wk->type == L.attn_k_conv_proj->type) {
                    L.wk_dyn = ggml_new_tensor_2d(out.derived_ctx, L.wk->type, L.wk->ne[0], L.wk->ne[1] + L.attn_k_conv_proj->ne[1]);
                    concats.push_back({L.wk_dyn, {L.wk, L.attn_k_conv_proj}});
                }
                if (L.wv->type == L.attn_v_conv_proj->type) {
                    L.wv_dyn = ggml_new_tensor_2d(out.derived_ctx, L.wv->type, L.wv->ne[0], L.wv->ne[1] + L.attn_v_conv_proj->ne[1]);
                    concats.push_back({L.wv_dyn, {L.wv, L.attn_v_conv_proj}});
                }
            }
            if (!f32_ctrl && L.ffn_gate_inp && L.ffn_gate_inp->type == GGML_TYPE_F32 && (out.n_embd % 32) == 0) {
                L.ffn_gate_inp_q8 = ggml_new_tensor_2d(out.derived_ctx, GGML_TYPE_Q8_0, out.n_embd, out.n_expert);
                q8_copies.push_back({L.ffn_gate_inp_q8, {L.ffn_gate_inp}, {}, 0});
            }
        }
        for (auto & LL : out.loop_layers) {
            for (int c = 0; c < 4; ++c) {
                if (f32_ctrl) {
                    LL.ctrl_down_f16[c] = LL.ctrl_down[c];
                    LL.ctrl_gf[c] = ggml_new_tensor_2d(out.derived_ctx, GGML_TYPE_F32, out.gate_rank, 2 * out.n_embd);
                    concats.push_back({LL.ctrl_gf[c], {LL.ctrl_gain[c], LL.ctrl_forget[c]}});
                } else {
                    // Q8_0 loop controllers: 30 MiB total (fits 2x inside R9700's 64 MB MALL!) AND hits
                    // blazing luce_mmq_twin_rows32 (8-15 us) instead of slow F16 mul_mat_f (87 us) on T=8 verify!
                    LL.ctrl_down_f16[c] = ggml_new_tensor_2d(out.derived_ctx, GGML_TYPE_Q8_0, 2 * out.n_embd, out.gate_rank);
                    LL.ctrl_gf[c]       = ggml_new_tensor_2d(out.derived_ctx, GGML_TYPE_Q8_0, out.gate_rank, 2 * out.n_embd);
                    q8_copies.push_back({LL.ctrl_down_f16[c], {LL.ctrl_down[c]}, {}, 0});
                    q8_copies.push_back({LL.ctrl_gf[c], {LL.ctrl_gain[c], LL.ctrl_forget[c]}, {}, 0});
                }
            }
            // 3-way stacked Q/K/V loop controllers for single-launch 3D batched GEMV/MMQ!
            if (f32_ctrl) {
                LL.ctrl_down_qkv = ggml_new_tensor_3d(out.derived_ctx, GGML_TYPE_F32, 2 * out.n_embd, out.gate_rank, 3);
                LL.ctrl_gf_qkv   = ggml_new_tensor_3d(out.derived_ctx, GGML_TYPE_F32, out.gate_rank, 2 * out.n_embd, 3);
                concats.push_back({LL.ctrl_down_qkv, {LL.ctrl_down[0], LL.ctrl_down[1], LL.ctrl_down[2]}});
                concats.push_back({LL.ctrl_gf_qkv, {LL.ctrl_gain[0], LL.ctrl_forget[0], LL.ctrl_gain[1], LL.ctrl_forget[1], LL.ctrl_gain[2], LL.ctrl_forget[2]}});
            } else {
                LL.ctrl_down_qkv = ggml_new_tensor_3d(out.derived_ctx, GGML_TYPE_Q8_0, 2 * out.n_embd, out.gate_rank, 3);
                LL.ctrl_gf_qkv   = ggml_new_tensor_3d(out.derived_ctx, GGML_TYPE_Q8_0, out.gate_rank, 2 * out.n_embd, 3);
                q8_copies.push_back({LL.ctrl_down_qkv, {LL.ctrl_down[0], LL.ctrl_down[1], LL.ctrl_down[2]}, {}, 0});
                q8_copies.push_back({LL.ctrl_gf_qkv, {LL.ctrl_gain[0], LL.ctrl_forget[0], LL.ctrl_gain[1], LL.ctrl_forget[1], LL.ctrl_gain[2], LL.ctrl_forget[2]}, {}, 0});
            }
        }
        if (expert_backend) {
            out.split_hot_lut = ggml_new_tensor_2d(out.derived_ctx, GGML_TYPE_I32, 1, out.n_expert);
        }

        out.derived_buf = alloc_and_bind_ctx(out.derived_ctx, target_backend, target_buft, target_dev,
                                             target_buft_is_meta, derived_allocs, derived_alloc_size,
                                             error, "derived fused weights buffer");
        if (!out.derived_buf) {
            gguf_free(g);
            free_inkling2_weights(out, /*keep_plan=*/false);
            return false;
        }

        // Append file-backed fused tensors to the single load_tensor_spans pass.
        for (const auto & cs : concats) {
            size_t dst_off = 0;
            for (ggml_tensor * s : cs.srcs) {
                const int64_t tid = gguf_find_tensor(g, s->name);
                const size_t nb = ggml_nbytes(s);
                if (tid >= 0) {
                    const uint64_t foff = data_offset + gguf_get_tensor_offset(g, tid);
                    spans.push_back(TensorFileSpan{cs.dst, dst_off, foff, nb});
                    derived_file_spans.push_back(Inkling2KeptSpan{cs.dst, dst_off, foff, nb, 0});
                } else {
                    deferred_concats.push_back({cs.dst, s, dst_off, nb});
                }
                dst_off += nb;
            }
        }
        // Resolve file offsets for q8_copies sources so quantization can overlap trunk upload.
        for (auto & qc : q8_copies) {
            size_t dst_off = 0;
            qc.src_spans.reserve(qc.srcs.size());
            for (ggml_tensor * s : qc.srcs) {
                const int64_t n_cols = s->ne[0];
                const int64_t n_rows = ggml_nrows(s);
                const size_t nb = (size_t)n_rows * ggml_row_size(GGML_TYPE_Q8_0, n_cols);
                const int64_t tid = gguf_find_tensor(g, s->name);
                const uint64_t foff = tid >= 0 ? (data_offset + gguf_get_tensor_offset(g, tid)) : 0;
                const size_t fsize = (size_t)n_cols * (size_t)n_rows * sizeof(float);
                qc.src_spans.push_back(Q8CopySourceSpan{s, foff, fsize, n_cols, n_rows, dst_off, nb});
                dst_off += nb;
            }
            qc.total_q8_bytes = dst_off;
        }
    }

    // ─── Dual-GPU R9700 + Strix Halo Split Placement ────────────────────
    // Replicate experts onto expert_backend (Strix Halo, 96 GiB GTT):
    //   - T=1 decode & small verify batches run 100% on R9700 (zero PCIe hops!)
    //   - Default 75% R9700 (split_exp=96/128) / 25% Strix Halo balances the ~3:1
    //     GDDR6 (640 GB/s) vs LPDDR5X (210-256 GB/s) bandwidth ratio on large verify batches.
    //   - Keep 100% of LM_HEAD on R9700 (lm_head_tail=0) so slow hip:1 never
    //     stalls final logits projection or adds extra scheduler splits/PCIe logits copy.
    std::vector<int32_t> split_hot_lut_data;
    std::vector<Inkling2KeptSpan> expert_kept_spans;
    size_t expert_alloc_size = 0;
    int cold_req_split_exp = 0;
    if (expert_backend) {
        out.split_pct = split_pct;
        const int split_exp = resolve_split_exp(out.n_expert);
        cold_req_split_exp = split_exp;
        out.split_exp = split_exp;
        out.target_has_all_experts = true;

        split_hot_lut_data.assign(out.n_expert, -1);
        for (int e = 0; e < split_exp; ++e) split_hot_lut_data[e] = e;

        // Keep 100% of LM_HEAD on target GPU so expert_backend never stalls final logits.
        out.output_tail = nullptr;
        out.output_tail_rows = 0;

        const size_t n_exp_t = (size_t) out.n_layer_phys * 3 + 4;
        struct ggml_init_params egp = { n_exp_t * ggml_tensor_overhead() + 4096, nullptr, true };
        out.expert_ctx = ggml_init(egp);

        expert_kept_spans.reserve(n_exp_t);
        for (int i = 0; i < out.n_layer_phys; ++i) {
            auto & L = out.layers[i];
            L.exp_gate_up_tail = ggml_new_tensor_3d(
                out.expert_ctx, L.ffn_gate_up_exps->type,
                L.ffn_gate_up_exps->ne[0], L.ffn_gate_up_exps->ne[1], L.ffn_gate_up_exps->ne[2]);
            L.exp_down_tail = ggml_new_tensor_3d(
                out.expert_ctx, L.ffn_down_exps->type,
                L.ffn_down_exps->ne[0], L.ffn_down_exps->ne[1], L.ffn_down_exps->ne[2]);
            const int64_t tid_gu = gguf_find_tensor(g, L.ffn_gate_up_exps->name);
            const int64_t tid_dn = gguf_find_tensor(g, L.ffn_down_exps->name);
            expert_kept_spans.push_back(Inkling2KeptSpan{
                L.exp_gate_up_tail, 0, data_offset + gguf_get_tensor_offset(g, tid_gu),
                ggml_nbytes(L.exp_gate_up_tail), 0});
            expert_kept_spans.push_back(Inkling2KeptSpan{
                L.exp_down_tail, 0, data_offset + gguf_get_tensor_offset(g, tid_dn),
                ggml_nbytes(L.exp_down_tail), 0});

            // Mirror each global bias once per physical layer. The same
            // file spans and tensor names survive a kept-plan reinstate.
            auto * bias = L.attn_rel_bias;
            if (!L.is_swa && out.d_rel == 16 && bias->type == GGML_TYPE_F32 &&
                    bias->ne[0] == 16 && bias->ne[1] == out.rel_extent && ggml_is_contiguous(bias)) {
                const int64_t tid = gguf_find_tensor(g, bias->name);
                GGML_ASSERT(tid >= 0);
                auto * replica = ggml_dup_tensor(out.expert_ctx, bias);
                ggml_set_name(replica, bias->name);
                expert_kept_spans.push_back(Inkling2KeptSpan{
                    replica, 0, data_offset + gguf_get_tensor_offset(g, tid), ggml_nbytes(replica), 0});
            }
        }

        std::string expert_err;
        out.expert_buf = alloc_and_bind_ctx(out.expert_ctx, expert_backend, expert_buft, expert_dev,
                                            expert_buft_is_meta, expert_kept_spans, expert_alloc_size,
                                            expert_err, "expert replica buffer");
        if (!out.expert_buf) {
            std::fprintf(stderr, "[inkling2] warning: failed to allocate expert_backend replica; falling back to single-GPU\n");
            if (out.expert_ctx) { ggml_free(out.expert_ctx); out.expert_ctx = nullptr; }
            expert_kept_spans.clear();
            expert_alloc_size = 0;
            clear_inkling2_expert_split(out);
        } else {
            for (const auto & es : expert_kept_spans) {
                spans.push_back(TensorFileSpan{es.tensor, es.tensor_offset, es.file_offset, es.file_size});
            }
        }
    }

    // Check whether all q8_copies sources are file-backed so quantization overlaps trunk upload.
    bool all_q8_file_backed = !q8_copies.empty();
    for (const auto & qc : q8_copies) {
        for (const auto & ss : qc.src_spans) {
            if (ss.file_offset == 0) {
                all_q8_file_backed = false;
                break;
            }
        }
        if (!all_q8_file_backed) break;
    }

    const FileIdentity mm_id = mm.identity();
    std::vector<Inkling2KeptQ8Blob> q8_blobs(q8_copies.size());
    std::atomic<bool> q8_thread_ok{true};
    auto quantize_q8_copies = [&](bool allow_tensor_get) {
        ReadOnlyFile rf;
        const bool rf_ok = !allow_tensor_get && rf.open(path, /*direct=*/false) && rf.identity() == mm_id;
        const int n_workers = std::clamp((int) std::thread::hardware_concurrency(), 1, 16);
        std::atomic<size_t> next_idx{0};
        PinnedUploadPipeline::instance().run_workers(n_workers, [&](int) {
            std::vector<float> tmp_f32;
            for (size_t qi; (qi = next_idx.fetch_add(1, std::memory_order_relaxed)) < q8_copies.size();) {
                const auto & qc = q8_copies[qi];
                auto & blob = q8_blobs[qi];
                blob.dst = qc.dst;
                blob.data.resize(qc.total_q8_bytes);
                for (const auto & ss : qc.src_spans) {
                    const size_t n_el = (size_t)ss.n_cols * (size_t)ss.n_rows;
                    tmp_f32.resize(n_el);
                    if (rf_ok && rf.read_at(ss.file_offset, tmp_f32.data(), ss.file_size)) {
                        // read from page cache without mmap faults
                    } else if (ss.file_offset > 0 && ss.file_offset + ss.file_size <= mm.size()) {
                        std::memcpy(tmp_f32.data(), mm_bytes + ss.file_offset, ss.file_size);
                    } else if (allow_tensor_get) {
                        ggml_backend_tensor_get(ss.src, tmp_f32.data(), 0, ss.file_size);
                    } else {
                        q8_thread_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                    ggml_quantize_chunk(GGML_TYPE_Q8_0, tmp_f32.data(),
                                        blob.data.data() + ss.dst_off,
                                        0, ss.n_rows, ss.n_cols, nullptr);
                }
            }
        });
    };

    std::thread q8_thread;
    if (all_q8_file_backed) {
        q8_thread = std::thread([&]() { quantize_q8_copies(/*allow_tensor_get=*/false); });
    }

    // Load trunk, CPU token_embd, fused concats, and dual-GPU expert replica
    // in one coalesced pass across all destination devices.
    const bool spans_ok = load_tensor_spans(path, mm.data(), mm.size(), spans, &error, &mm_id);
    if (q8_thread.joinable()) q8_thread.join();
    if (!spans_ok) {
        gguf_free(g);
        free_inkling2_weights(out, /*keep_plan=*/false);
        return false;
    }

    if (!q8_copies.empty() && (!all_q8_file_backed || !q8_thread_ok.load(std::memory_order_relaxed))) {
        quantize_q8_copies(/*allow_tensor_get=*/true);
    }

    if (!upload_inkling2_derived_extras(deferred_concats, q8_blobs, out.split_hot_lut, split_hot_lut_data)) {
        gguf_free(g);
        free_inkling2_weights(out, /*keep_plan=*/false);
        error = "inkling2_loader: failed to upload derived/Q8 tensors";
        return false;
    }

    log_inkling2_dual_gpu_ready(out);

    // Record Inkling2KeptPlan for zero-reparse fast reinstate.
    out.kept_plan = {};
    if (!target_buft_is_meta && mm_id.valid && out.ctx && out.buf && out.derived_ctx && out.derived_buf &&
        !ggml_backend_buffer_is_cuda_split(out.buf)) {
        auto & kp = out.kept_plan;
        kp.valid                   = true;
        kp.model_path              = path;
        kp.target_device           = target_dev;
        kp.expert_device           = expert_dev;
        kp.target_buft             = target_buft;
        kp.expert_buft             = expert_buft;
        kp.split_pct               = split_pct;
        kp.split_exp               = cold_req_split_exp;
        kp.f32_ctrl                = f32_ctrl;
        kp.file_id                 = mm_id;
        kp.ctx_ptr                 = out.ctx;
        kp.derived_ctx_ptr         = out.derived_ctx;
        kp.buf_allocation_size     = buf_alloc_size;
        kp.derived_allocation_size = derived_alloc_size;
        kp.trunk_spans             = std::move(trunk_kept_spans);
        kp.derived_file_spans      = std::move(derived_file_spans);
        kp.derived_allocs          = std::move(derived_allocs);
        kp.deferred_concats        = std::move(deferred_concats);
        kp.q8_blobs                = std::move(q8_blobs);
        kp.split_hot_lut_data      = std::move(split_hot_lut_data);
        kp.tok_embd_offset         = tok_embd_file_off;
        kp.tok_embd_size           = tok_embd_file_sz;
        if (out.expert_ctx && out.expert_buf && !expert_buft_is_meta) {
            kp.has_expert_ctx         = true;
            kp.expert_ctx_ptr         = out.expert_ctx;
            kp.expert_allocation_size = expert_alloc_size;
            kp.saved_split_exp        = out.split_exp;
            kp.saved_output_tail_rows = out.output_tail_rows;
            kp.saved_output_tail      = out.output_tail;
            kp.saved_exp_gate_up_tail.reserve(out.layers.size());
            kp.saved_exp_down_tail.reserve(out.layers.size());
            for (const auto & L : out.layers) {
                kp.saved_exp_gate_up_tail.push_back(L.exp_gate_up_tail);
                kp.saved_exp_down_tail.push_back(L.exp_down_tail);
            }
            kp.expert_spans = std::move(expert_kept_spans);
        }
    }

    gguf_free(g);
    std::fprintf(stderr,
        "[inkling2] loaded %s: phys=%d eff=%d (core=[%d,%d)x%d) embd=%d heads=%d/%d exp=%d(top-%d) vocab=%d/%d buf=%.2f GiB derived=%.2f GiB\n",
        arch.c_str(), out.n_layer_phys, out.n_layer_eff, out.core_start, out.core_end, out.n_passes,
        out.n_embd, out.n_head, out.n_head_kv, out.n_expert, out.n_expert_used,
        out.n_vocab_unpadded, out.n_vocab_padded,
        (double) ggml_backend_buffer_get_size(out.buf) / 1073741824.0,
        (double) ggml_backend_buffer_get_size(out.derived_buf) / 1073741824.0);
    return true;
}

namespace {

template <typename Fn>
void parallel_chunks(size_t total, size_t grain, Fn && fn) {
    const int n_threads = std::clamp((int) std::thread::hardware_concurrency(), 1, 16);
    if (total < grain * 2 || n_threads <= 1) {
        fn((size_t) 0, total);
        return;
    }
    std::atomic<size_t> next{0};
    PinnedUploadPipeline::instance().run_workers(n_threads, [&](int) {
        for (size_t i0; (i0 = next.fetch_add(grain, std::memory_order_relaxed)) < total;) {
            fn(i0, std::min(total, i0 + grain));
        }
    });
}

struct SafetensorsReader {
    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        size_t off = 0;
        size_t len = 0;
    };

    GgufMmap mm;
    const uint8_t * base = nullptr;
    size_t data_bytes = 0;
    std::string tag;
    std::unordered_map<std::string, Entry> entries;

    bool open(const std::string & path, const char * err_tag, std::string & error) {
        tag = err_tag;
        if (!mm.open(path, error) || mm.size() < 16) {
            if (error.empty()) error = tag + ": failed to mmap " + path;
            return false;
        }
        const uint8_t * mm_bytes = static_cast<const uint8_t *>(mm.data());
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, mm_bytes, sizeof(hdr_len));
        if (hdr_len > mm.size() - 8) {
            error = tag + ": corrupt safetensors header in " + path;
            return false;
        }
        nlohmann::json hdr;
        try {
            const char * hdr_begin = reinterpret_cast<const char *>(mm_bytes + 8);
            hdr = nlohmann::json::parse(hdr_begin, hdr_begin + hdr_len);
        } catch (const std::exception & e) {
            error = tag + ": header JSON parse failed: " + e.what();
            return false;
        }
        if (!hdr.is_object()) {
            error = tag + ": safetensors header is not a JSON object in " + path;
            return false;
        }
        base = mm_bytes + 8 + hdr_len;
        data_bytes = mm.size() - (size_t) (8 + hdr_len);
        try {
            for (auto & it : hdr.items()) {
                if (it.key() == "__metadata__") continue;
                const auto & val = it.value();
                if (!val.is_object() || !val.contains("dtype") || !val.contains("shape") || !val.contains("data_offsets")) {
                    error = tag + ": malformed tensor entry " + it.key();
                    return false;
                }
                Entry e;
                e.dtype = val.at("dtype").get<std::string>();
                e.shape = val.at("shape").get<std::vector<int64_t>>();
                auto offs = val.at("data_offsets").get<std::vector<size_t>>();
                if (offs.size() != 2 || offs[1] < offs[0] || offs[1] > data_bytes) {
                    error = tag + ": out-of-bounds data_offsets for " + it.key();
                    return false;
                }
                e.off = offs[0];
                e.len = offs[1] - offs[0];
                entries[it.key()] = std::move(e);
            }
        } catch (const std::exception & ex) {
            error = tag + ": header entry parse failed: " + ex.what();
            return false;
        }
        return true;
    }

    bool get_f32(const std::string & name, std::vector<float> & out_vec, size_t expected_elems, std::string & error) const {
        auto it = entries.find(name);
        if (it == entries.end()) {
            error = tag + ": missing tensor " + name;
            return false;
        }
        const auto & e = it->second;
        size_t elem_bytes = 0;
        if (e.dtype == "BF16" || e.dtype == "F16") elem_bytes = 2;
        else if (e.dtype == "F32") elem_bytes = 4;
        else {
            error = tag + ": unsupported dtype " + e.dtype + " for " + name;
            return false;
        }
        size_t n = 1;
        for (int64_t d : e.shape) {
            if (d < 0 || (d > 0 && n > (SIZE_MAX / elem_bytes) / (size_t) d)) {
                error = tag + ": invalid shape for " + name;
                return false;
            }
            n *= (size_t) d;
        }
        if (n != expected_elems) {
            error = tag + ": shape mismatch for " + name +
                    " (got " + std::to_string(n) + " elements, expected " + std::to_string(expected_elems) + ")";
            return false;
        }
        const size_t need_bytes = n * elem_bytes;
        if (need_bytes > e.len || e.off > data_bytes || need_bytes > data_bytes - e.off) {
            error = tag + ": truncated tensor data for " + name;
            return false;
        }
        out_vec.resize(n);
        if (e.dtype == "BF16") {
            const auto * src = reinterpret_cast<const uint16_t *>(base + e.off);
            for (size_t i = 0; i < n; ++i) out_vec[i] = bf16_to_f32(src[i]);
        } else if (e.dtype == "F32") {
            std::memcpy(out_vec.data(), base + e.off, need_bytes);
        } else {
            const auto * src = reinterpret_cast<const ggml_fp16_t *>(base + e.off);
            for (size_t i = 0; i < n; ++i) out_vec[i] = ggml_fp16_to_fp32(src[i]);
        }
        return true;
    }
};

void upload_f16_vec(ggml_tensor * dst, const std::vector<float> & src) {
    std::vector<ggml_fp16_t> v16(src.size());
    for (size_t i = 0; i < src.size(); ++i) v16[i] = ggml_fp32_to_fp16(src[i]);
    ggml_backend_tensor_set(dst, v16.data(), 0, v16.size() * sizeof(ggml_fp16_t));
}

void upload_q8_0(ggml_tensor * dst, const std::vector<float> & src, int64_t n_cols, int64_t n_rows, size_t dst_off) {
    const size_t nb = (size_t) n_rows * ggml_row_size(GGML_TYPE_Q8_0, n_cols);
    std::vector<uint8_t> q8(nb);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, src.data(), q8.data(), 0, n_rows, n_cols, nullptr);
    ggml_backend_tensor_set(dst, q8.data(), dst_off, nb);
}

bool requantize_lm_head_q4_0(const Inkling2Weights & weights,
                             ggml_tensor * dst_q4,
                             int H,
                             int V,
                             std::vector<uint8_t> * kept_out,
                             std::string & error) {
    if (!dst_q4 || !weights.output) return true;
    const ggml_type src_t = weights.output->type;
    const size_t src_row  = ggml_row_size(src_t, H);
    const size_t q4_row   = ggml_row_size(GGML_TYPE_Q4_0, H);
    const size_t src_bytes = (size_t) V * src_row;
    std::vector<uint8_t> src_raw(src_bytes);
    bool read_from_host = false;
    if (!weights.model_path.empty() &&
        weights.output_file_size == ggml_nbytes(weights.output) &&
        weights.output_file_size >= src_bytes &&
        weights.model_file_id.valid) {
        ReadOnlyFile rf;
        if (rf.open(weights.model_path, /*direct=*/false) &&
            rf.identity() == weights.model_file_id &&
            rf.read_at(weights.output_file_offset, src_raw.data(), src_bytes)) {
            read_from_host = true;
        }
    }
    if (!read_from_host) {
        ggml_backend_tensor_get(weights.output, src_raw.data(), 0, src_bytes);
    }

    std::vector<uint8_t> local_q4;
    const size_t dst_bytes = (size_t) V * q4_row;
    uint8_t * dst_ptr = nullptr;
    if (kept_out) {
        if (kept_out->size() != dst_bytes) kept_out->resize(dst_bytes);
        dst_ptr = kept_out->data();
    } else {
        local_q4.resize(dst_bytes);
        dst_ptr = local_q4.data();
    }

    const auto * traits_src = ggml_get_type_traits(src_t);
    parallel_chunks((size_t) V, 256, [&](size_t v0, size_t v1) {
        std::vector<float> row_f32((size_t) H);
        for (size_t v = v0; v < v1; ++v) {
            if (src_t == GGML_TYPE_F32) {
                std::memcpy(row_f32.data(), src_raw.data() + v * src_row, (size_t) H * sizeof(float));
            } else {
                traits_src->to_float(src_raw.data() + v * src_row, row_f32.data(), H);
            }
            ggml_quantize_chunk(GGML_TYPE_Q4_0, row_f32.data(),
                                dst_ptr + v * q4_row, 0, 1, H, nullptr);
        }
    });
    std::vector<UploadPiece> q4_pieces;
    append_upload_pieces(q4_pieces, dst_q4, dst_ptr, dst_bytes);
    bool q4_ok = true;
    upload_pieces(q4_pieces, 0, &q4_ok);
    if (!q4_ok) {
        error = "inkling2: GPU upload of lm_head_q4 failed";
        return false;
    }
    return true;
}

} // namespace

// ─── Native Safetensors Loader for Inkling 2 Mini DSpark (`mtp.safetensors`) ──
bool load_inkling2_dspark_safetensors(const std::string & path,
                                      ggml_backend_t backend,
                                      Inkling2Weights & weights,
                                      std::string & error) {
    auto & ds = weights.dspark;
    if (ds.buf) { ggml_backend_buffer_free(ds.buf); ds.buf = nullptr; }
    ds.loaded = false;

    ggml_backend_buffer_type_t target_buft = ggml_backend_get_default_buffer_type(backend);
    const int target_dev = ggml_backend_is_cuda(backend) ? ggml_backend_cuda_get_device_id(backend) : -1;
    const bool target_buft_is_meta = ggml_backend_buft_is_meta(target_buft);
    const bool use_q4_head = weights.output && weights.output->type == GGML_TYPE_Q8_0;

    // ── 0. Fast zero-reparse reinstate when Inkling2DSparkKeptPlan matches ───
    if (weights.dspark_kept_plan.valid && ds.ctx != nullptr &&
        ds.ctx == weights.dspark_kept_plan.ctx_ptr && !target_buft_is_meta) {
        const auto & dp = weights.dspark_kept_plan;
        FileIdentity ds_file_id{};
        if (dp.dspark_path == path &&
            dp.target_device == target_dev &&
            dp.target_buft == target_buft &&
            dp.use_q4_head == use_q4_head &&
            weights.model_file_id.valid &&
            dp.target_identity == weights.model_file_id &&
            query_file_identity(path, ds_file_id) &&
            ds_file_id == dp.file_id) {
            ds.buf = alloc_and_bind_entries(backend, target_dev, dp.allocation_size, dp.tensors,
                                            error, "draft weight buffer");
            if (!ds.buf) return reset_dspark_state(weights);
            std::vector<UploadPiece> pieces;
            pieces.reserve(dp.tensors.size() * 2);
            for (const auto & tp : dp.tensors) {
                append_upload_pieces(pieces, tp.tensor, tp.data.data(), tp.data.size());
            }
            bool ok = true;
            try {
                upload_pieces(pieces, 0, &ok);
            } catch (const std::exception & e) {
                error = std::string("inkling2_dspark: reinstate upload failed: ") + e.what();
                ok = false;
            } catch (...) {
                error = "inkling2_dspark: reinstate upload failed";
                ok = false;
            }
            if (!ok) {
                if (error.empty()) error = "inkling2_dspark: reinstate GPU upload failed";
                return reset_dspark_state(weights);
            }
            ds.loaded = true;
            weights.draft_mode = Inkling2DraftMode::BundledMtp;
            std::fprintf(stderr,
                "[inkling2] DSpark reinstated from kept plan (%s): total=%.1f MiB\n",
                path.c_str(), (double) ggml_backend_buffer_get_size(ds.buf) / 1048576.0);
            return true;
        }
    }

    reset_dspark_state(weights);

    SafetensorsReader st;
    if (!st.open(path, "inkling2_dspark", error)) return false;
    const FileIdentity ds_id = st.mm.identity();
    auto get_f32 = [&](const std::string & name, std::vector<float> & out_vec, size_t expected_elems) {
        return st.get_f32(name, out_vec, expected_elems, error);
    };

    ds.n_layer     = 3;
    ds.n_embd      = weights.n_embd;
    ds.n_head      = weights.n_head;
    ds.n_head_kv   = weights.n_head_kv;
    ds.head_dim    = weights.head_dim;
    ds.n_ff        = 9216;
    ds.block_size  = 8;
    ds.markov_rank = 256;
    ds.swa_window  = weights.swa_window;
    ds.rope_theta  = 1000000.0f;
    ds.rms_eps     = weights.rms_eps;
    ds.target_layer_ids = {5, 23, 41, weights.n_layer_eff};

    const int H = ds.n_embd;
    const int R = ds.markov_rank;
    const int V = weights.n_vocab_padded;
    const int q_sz  = ds.n_head * ds.head_dim;
    const int kv_sz = ds.n_head_kv * ds.head_dim;

    const size_t n_tensors = (size_t) ds.n_layer * 11 + 16;
    struct ggml_init_params gp = { n_tensors * ggml_tensor_overhead() + 4096, nullptr, true };
    ds.ctx = ggml_init(gp);

    for (int r = 0; r < 4; ++r) {
        ds.fuse_alpha[r] = ggml_new_tensor_1d(ds.ctx, GGML_TYPE_F32, 4);
    }
    ds.mask_embed = ggml_new_tensor_1d(ds.ctx, GGML_TYPE_F32, H);
    ds.norm       = ggml_new_tensor_1d(ds.ctx, GGML_TYPE_F32, H);

    // Quantize DSpark 3-layer linear weights to Q8_0 (hits fast RDNA4 luce_mmq_twin_rows32).
    const ggml_type ds_lin_type = GGML_TYPE_Q8_0;
    std::vector<Inkling2DSparkKeptTensor> kept_tensors;
    std::unordered_map<const ggml_tensor *, size_t> kept_index;
    auto keep_tensor_data = [&](ggml_tensor * t) -> std::vector<uint8_t> * {
        auto it = kept_index.find(t);
        if (it == kept_index.end()) return nullptr;
        auto & vec = kept_tensors[it->second].data;
        if (vec.empty()) vec.resize(ggml_nbytes(t));
        return &vec;
    };

    // Stage converted DSpark host payloads into kept_tensors and flush in
    // bounded batches (~64 MiB cap) so every H2D copy streams through PinnedUploadPipeline.
    std::vector<std::vector<uint8_t>> host_blobs;
    std::vector<UploadPiece> dspark_pieces;
    size_t staged_bytes = 0;
    bool dspark_upload_failed = false;
    auto flush_dspark = [&]() -> bool {
        if (dspark_pieces.empty()) return !dspark_upload_failed;
        bool ok = true;
        try {
            upload_pieces(dspark_pieces, 0, &ok);
        } catch (const std::exception & e) {
            error = std::string("inkling2_dspark: weight upload failed: ") + e.what();
            ok = false;
        } catch (...) {
            error = "inkling2_dspark: weight upload failed";
            ok = false;
        }
        dspark_pieces.clear();
        host_blobs.clear();
        staged_bytes = 0;
        if (!ok) {
            dspark_upload_failed = true;
            if (error.empty()) error = "inkling2_dspark: GPU weight upload failed";
        }
        return !dspark_upload_failed;
    };
    auto stage_bytes = [&](ggml_tensor * dst, size_t dst_off, const void * src, size_t nb) {
        if (auto * kv = keep_tensor_data(dst)) {
            std::memcpy(kv->data() + dst_off, src, nb);
            dspark_pieces.push_back(UploadPiece{dst, kv->data() + dst_off, dst_off, nb});
        } else {
            std::vector<uint8_t> blob(nb);
            std::memcpy(blob.data(), src, nb);
            host_blobs.push_back(std::move(blob));
            dspark_pieces.push_back(UploadPiece{dst, host_blobs.back().data(), dst_off, nb});
        }
        staged_bytes += nb;
    };
    // Parallel CPU conversion for large linear/embedding matrices (Q8_0 or F16).
    auto stage_lin = [&](ggml_tensor * dst, const std::vector<float> & src, int64_t n_cols, int64_t n_rows, size_t dst_off) {
        const bool is_q8 = (dst->type == GGML_TYPE_Q8_0);
        const size_t rs = is_q8 ? ggml_row_size(GGML_TYPE_Q8_0, n_cols) : 0;
        const size_t nb = is_q8 ? (size_t) n_rows * rs : src.size() * sizeof(ggml_fp16_t);
        uint8_t * dst_ptr = nullptr;
        if (auto * kv = keep_tensor_data(dst)) {
            dst_ptr = kv->data() + dst_off;
        } else {
            host_blobs.emplace_back(nb);
            dst_ptr = host_blobs.back().data();
        }
        if (is_q8) {
            parallel_chunks((size_t) n_rows, 128, [&](size_t r0, size_t r1) {
                ggml_quantize_chunk(GGML_TYPE_Q8_0, src.data() + r0 * (size_t) n_cols,
                                    dst_ptr + r0 * rs, 0, (int64_t) (r1 - r0), n_cols, nullptr);
            });
            const size_t start_idx = dspark_pieces.size();
            append_upload_pieces(dspark_pieces, dst, dst_ptr, nb);
            if (dst_off != 0) {
                for (size_t k = start_idx; k < dspark_pieces.size(); ++k) {
                    dspark_pieces[k].offset += dst_off;
                }
            }
        } else {
            auto * out16 = reinterpret_cast<ggml_fp16_t *>(dst_ptr);
            parallel_chunks(src.size(), 65536, [&](size_t i0, size_t i1) {
                for (size_t i = i0; i < i1; ++i) out16[i] = ggml_fp32_to_fp16(src[i]);
            });
            dspark_pieces.push_back(UploadPiece{dst, dst_ptr, dst_off, nb});
        }
        staged_bytes += nb;
        if (staged_bytes >= ((size_t) 64 << 20)) flush_dspark();
    };

    ds.layers.resize(ds.n_layer);
    for (int i = 0; i < ds.n_layer; ++i) {
        auto & L = ds.layers[i];
        L.is_local    = (i == 0 || i == 2); // local_layer_ids = [0, 2]
        L.dflare_norm = ggml_new_tensor_1d(ds.ctx, GGML_TYPE_F32, H);
        L.inp_norm    = ggml_new_tensor_1d(ds.ctx, GGML_TYPE_F32, H);
        L.post_norm   = ggml_new_tensor_1d(ds.ctx, GGML_TYPE_F32, H);
        L.q_norm      = ggml_new_tensor_1d(ds.ctx, GGML_TYPE_F32, ds.head_dim);
        L.k_norm      = ggml_new_tensor_1d(ds.ctx, GGML_TYPE_F32, ds.head_dim);
        L.k_norm_ctx  = ggml_new_tensor_1d(ds.ctx, GGML_TYPE_F32, ds.head_dim);
        L.wqkv        = ggml_new_tensor_2d(ds.ctx, ds_lin_type, H, q_sz + 2 * kv_sz);
        L.wkv_ctx     = ggml_new_tensor_2d(ds.ctx, ds_lin_type, H, 2 * kv_sz);
        L.wo          = ggml_new_tensor_2d(ds.ctx, ds_lin_type, q_sz, H);
        L.w_gate_up   = ggml_new_tensor_2d(ds.ctx, ds_lin_type, H, 2 * ds.n_ff);
        L.w_down      = ggml_new_tensor_2d(ds.ctx, ds_lin_type, ds.n_ff, H);
    }

    ds.markov_dflare_norm = ggml_new_tensor_1d(ds.ctx, GGML_TYPE_F32, H);
    ds.markov_w1          = ggml_new_tensor_2d(ds.ctx, GGML_TYPE_F16, R, V);
    ds.rnn_proj_ctx       = ggml_new_tensor_2d(ds.ctx, ds_lin_type, 2 * H, 3 * R);
    ds.rnn_proj_step      = ggml_new_tensor_2d(ds.ctx, GGML_TYPE_F16, 2 * R, 3 * R);
    ds.rnn_bias           = ggml_new_tensor_1d(ds.ctx, GGML_TYPE_F32, 3 * R);
    // Q8_0 fold_weight (54 MiB -> fits 100% inside R9700's 64 MB Infinity Cache across all 7 Markov steps!)
    ds.fold_weight        = ggml_new_tensor_2d(ds.ctx, GGML_TYPE_Q8_0, R, V);
    ds.fold_bias          = ggml_new_tensor_1d(ds.ctx, GGML_TYPE_F32, V);
    if (use_q4_head) {
        ds.lm_head_q4 = ggml_new_tensor_2d(ds.ctx, GGML_TYPE_Q4_0, H, V);
    }

    size_t ds_alloc_size = 0;
    ds.buf = alloc_and_bind_ctx(ds.ctx, backend, target_buft, target_dev, target_buft_is_meta,
                                kept_tensors, ds_alloc_size, error, "draft weight buffer");
    if (!ds.buf) return reset_dspark_state(weights);
    for (size_t i = 0; i < kept_tensors.size(); ++i) kept_index[kept_tensors[i].tensor] = i;

    auto cleanup_fail = [&]() -> bool { return reset_dspark_state(weights); };

    std::vector<float> tmp, tmp2, tmp3;
    // 1. fuse_weight [4, 4] -> softmax per row -> fuse_alpha[0..3]
    if (!get_f32("fuse_weight", tmp, 16)) return cleanup_fail();
    for (int r = 0; r < 4; ++r) {
        float mx = tmp[r * 4];
        for (int c = 1; c < 4; ++c) mx = std::max(mx, tmp[r * 4 + c]);
        float sm = 0.0f;
        float row[4];
        for (int c = 0; c < 4; ++c) { row[c] = std::exp(tmp[r * 4 + c] - mx); sm += row[c]; }
        for (int c = 0; c < 4; ++c) row[c] /= sm;
        stage_bytes(ds.fuse_alpha[r], 0, row, sizeof(row));
    }

    if (!get_f32("mask_embed", tmp, (size_t) H)) return cleanup_fail();
    stage_bytes(ds.mask_embed, 0, tmp.data(), tmp.size() * sizeof(float));
    if (!get_f32("norm.weight", tmp, (size_t) H)) return cleanup_fail();
    stage_bytes(ds.norm, 0, tmp.data(), tmp.size() * sizeof(float));

    for (int i = 0; i < ds.n_layer; ++i) {
        auto & L = ds.layers[i];
        const std::string p = "layers." + std::to_string(i) + ".";
        auto load_f32 = [&](const std::string & k, ggml_tensor * dst) {
            if (!get_f32(p + k, tmp, (size_t) ggml_nelements(dst))) return false;
            stage_bytes(dst, 0, tmp.data(), tmp.size() * sizeof(float));
            return true;
        };
        if (!load_f32("dflare_norm.weight", L.dflare_norm)) return cleanup_fail();
        if (!load_f32("input_layernorm.weight", L.inp_norm)) return cleanup_fail();
        if (!load_f32("post_attention_layernorm.weight", L.post_norm)) return cleanup_fail();
        if (!load_f32("self_attn.q_norm.weight", L.q_norm)) return cleanup_fail();
        if (!load_f32("self_attn.k_norm.weight", L.k_norm)) return cleanup_fail();
        if (!load_f32("self_attn.k_norm_ctx.weight", L.k_norm_ctx)) return cleanup_fail();

        // Stack q_proj | k_proj | v_proj -> wqkv
        if (!get_f32(p + "self_attn.q_proj.weight", tmp, (size_t) q_sz * H) ||
            !get_f32(p + "self_attn.k_proj.weight", tmp2, (size_t) kv_sz * H) ||
            !get_f32(p + "self_attn.v_proj.weight", tmp3, (size_t) kv_sz * H)) return cleanup_fail();
        const size_t rs_h = ggml_row_size(ds_lin_type, H);
        stage_lin(L.wqkv, tmp,  H, q_sz,  0);
        stage_lin(L.wqkv, tmp2, H, kv_sz, (size_t) q_sz * rs_h);
        stage_lin(L.wqkv, tmp3, H, kv_sz, (size_t) (q_sz + kv_sz) * rs_h);

        // Stack k_proj_ctx | v_proj_ctx -> wkv_ctx
        if (!get_f32(p + "self_attn.k_proj_ctx.weight", tmp, (size_t) kv_sz * H) ||
            !get_f32(p + "self_attn.v_proj_ctx.weight", tmp2, (size_t) kv_sz * H)) return cleanup_fail();
        stage_lin(L.wkv_ctx, tmp,  H, kv_sz, 0);
        stage_lin(L.wkv_ctx, tmp2, H, kv_sz, (size_t) kv_sz * rs_h);

        if (!get_f32(p + "self_attn.o_proj.weight", tmp, (size_t) H * q_sz)) return cleanup_fail();
        stage_lin(L.wo, tmp, q_sz, H, 0);

        // Stack gate_proj | up_proj -> w_gate_up
        if (!get_f32(p + "mlp.gate_proj.weight", tmp, (size_t) ds.n_ff * H) ||
            !get_f32(p + "mlp.up_proj.weight", tmp2, (size_t) ds.n_ff * H)) return cleanup_fail();
        stage_lin(L.w_gate_up, tmp,  H, ds.n_ff, 0);
        stage_lin(L.w_gate_up, tmp2, H, ds.n_ff, (size_t) ds.n_ff * rs_h);

        if (!get_f32(p + "mlp.down_proj.weight", tmp, (size_t) H * ds.n_ff)) return cleanup_fail();
        stage_lin(L.w_down, tmp, ds.n_ff, H, 0);
    }

    // Markov head weights
    if (!get_f32("markov_head.dflare_norm.weight", tmp, (size_t) H)) return cleanup_fail();
    stage_bytes(ds.markov_dflare_norm, 0, tmp.data(), tmp.size() * sizeof(float));

    if (!get_f32("markov_head.markov_w1.weight", tmp, (size_t) V * R)) return cleanup_fail();
    stage_lin(ds.markov_w1, tmp, R, V, 0);

    if (!get_f32("markov_head.rnn_proj.bias", tmp, (size_t) 3 * R)) return cleanup_fail();
    stage_bytes(ds.rnn_bias, 0, tmp.data(), tmp.size() * sizeof(float));

    // Split rnn_proj.weight [3*R, 2*R + 2*H] into step [: 2*R] and ctx [2*R :]
    if (!get_f32("markov_head.rnn_proj.weight", tmp, (size_t) 3 * R * (2 * R + 2 * H))) return cleanup_fail();
    {
        const int in_total = 2 * R + 2 * H;
        std::vector<float> step_w((size_t) 3 * R * (2 * R));
        std::vector<float> ctx_w((size_t) 3 * R * (2 * H));
        for (int row = 0; row < 3 * R; ++row) {
            const float * src_row = tmp.data() + (size_t) row * in_total;
            std::memcpy(step_w.data() + (size_t) row * (2 * R), src_row, (size_t) (2 * R) * sizeof(float));
            std::memcpy(ctx_w.data()  + (size_t) row * (2 * H), src_row + 2 * R, (size_t) (2 * H) * sizeof(float));
        }
        stage_lin(ds.rnn_proj_step, step_w, 2 * R, 3 * R, 0);
        stage_lin(ds.rnn_proj_ctx, ctx_w, 2 * H, 3 * R, 0);
    }

    if (!flush_dspark()) return cleanup_fail();

    // Pre-fold lm_head @ hidden_out.weight and lm_head @ hidden_out.bias on GPU (<5 ms!)
    std::vector<float> ho_w, ho_b;
    if (!get_f32("markov_head.hidden_out.weight", ho_w, (size_t) H * R) ||
        !get_f32("markov_head.hidden_out.bias",   ho_b, (size_t) H)) return cleanup_fail();
    {
        // PyTorch hidden_out.weight is [H, R] row-major; transpose to [R, H] so each column is length H
        std::vector<float> ho_wt((size_t) R * H);
        for (int h = 0; h < H; ++h) {
            for (int r = 0; r < R; ++r) {
                ho_wt[(size_t) r * H + h] = ho_w[(size_t) h * R + r];
            }
        }
        const size_t fold_lora_extra =
            (size_t) lora_extra_graph_nodes_for(weights.lora.get(), weights.output) * 2;
        const size_t fold_cap = 64 + fold_lora_extra;
        struct ggml_init_params fgp = {
            fold_cap * ggml_tensor_overhead() + ggml_graph_overhead_custom(fold_cap, false) + 4096,
            nullptr, true
        };
        ggml_context * fctx = ggml_init(fgp);
        ggml_tensor * t_wt = ggml_new_tensor_2d(fctx, GGML_TYPE_F32, H, R);
        ggml_tensor * t_b  = ggml_new_tensor_1d(fctx, GGML_TYPE_F32, H);
        ggml_tensor * prod_w = lora_mul_mat(fctx, weights.lora.get(), weights.output, t_wt); // [V, R] F32
        ggml_tensor * prod_w_t = ggml_cont(fctx, ggml_transpose(fctx, prod_w)); // [R, V] F32
        ggml_tensor * cp_w = ggml_cpy(fctx, prod_w_t, ds.fold_weight);   // [R, V] Q8_0 (or F16)
        ggml_tensor * prod_b = lora_mul_mat(fctx, weights.lora.get(), weights.output, t_b);  // [V] F32
        ggml_tensor * cp_b = ggml_cpy(fctx, prod_b, ds.fold_bias);       // [V] F32

        ggml_cgraph * gf = ggml_new_graph_custom(fctx, fold_cap, false);
        ggml_build_forward_expand(gf, cp_w);
        ggml_build_forward_expand(gf, cp_b);

        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!ggml_gallocr_alloc_graph(ga, gf)) {
            ggml_gallocr_free(ga);
            ggml_free(fctx);
            error = "inkling2_dspark: failed to allocate GPU fold graph";
            return cleanup_fail();
        }
        ggml_backend_tensor_set(t_wt, ho_wt.data(), 0, ho_wt.size() * sizeof(float));
        ggml_backend_tensor_set(t_b,  ho_b.data(),  0, ho_b.size()  * sizeof(float));
        ggml_status fold_status = GGML_STATUS_SUCCESS;
        {
            ScopedCudaGraphOverrides no_graph(/*disable_graphs=*/true);
            fold_status = ggml_backend_graph_compute(backend, gf);
        }
        ggml_backend_synchronize(backend);
        ggml_gallocr_free(ga);
        ggml_free(fctx);
        if (fold_status != GGML_STATUS_SUCCESS) {
            error = "inkling2_dspark: GPU fold graph compute failed";
            return cleanup_fail();
        }
        if (auto * fw = keep_tensor_data(ds.fold_weight)) {
            ggml_backend_tensor_get(ds.fold_weight, fw->data(), 0, fw->size());
        }
        if (auto * fb = keep_tensor_data(ds.fold_bias)) {
            ggml_backend_tensor_get(ds.fold_bias, fb->data(), 0, fb->size());
        }
    }

    // Quantize a fast Q4_0 draft-only LM-head copy on CPU (2x faster DSpark base_logits;
    // target verification still uses exact Q8_0 weights.output!).
    if (!requantize_lm_head_q4_0(weights, ds.lm_head_q4, H, V, keep_tensor_data(ds.lm_head_q4), error)) {
        return cleanup_fail();
    }

    if (!target_buft_is_meta && ds_id.valid && weights.model_file_id.valid &&
        ds.ctx && ds.buf && !ggml_backend_buffer_is_cuda_split(ds.buf)) {
        auto & dp = weights.dspark_kept_plan;
        dp.valid           = true;
        dp.dspark_path     = path;
        dp.target_device   = target_dev;
        dp.target_buft     = target_buft;
        dp.file_id         = ds_id;
        dp.target_identity = weights.model_file_id;
        dp.use_q4_head     = use_q4_head;
        dp.ctx_ptr         = ds.ctx;
        dp.allocation_size = ds_alloc_size;
        dp.tensors         = std::move(kept_tensors);
    }

    ds.loaded = true;
    weights.draft_mode = Inkling2DraftMode::BundledMtp;
    std::fprintf(stderr,
        "[inkling2] DSpark loaded from %s: 3 layers + rnn_hidden Markov (rank=%d, block=%d, folded lm_head=%.1f MiB, total=%.1f MiB)\n",
        path.c_str(), R, ds.block_size,
        (double) ggml_nbytes(ds.fold_weight) / 1048576.0,
        (double) ggml_backend_buffer_get_size(ds.buf) / 1048576.0);
    return true;
}

// ─── Direct Uncompressed PyTorch ZIP `.pt` Reader for `mask_embedding.pt` ──
bool load_inkling2_mask_embedding_pt(const std::string & pt_path,
                                     int n_embd,
                                     std::vector<float> & out,
                                     std::string & error) {
    GgufMmap mm;
    if (!mm.open(pt_path, error) || mm.size() < 30) {
        if (error.empty()) error = "inkling2_2dsd: failed to open " + pt_path;
        return false;
    }
    const uint8_t * bytes = static_cast<const uint8_t *>(mm.data());
    const size_t total = mm.size();

    auto rd16 = [&](size_t off) -> uint16_t {
        uint16_t v = 0;
        std::memcpy(&v, bytes + off, sizeof(v));
        return v;
    };
    auto rd32 = [&](size_t off) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, bytes + off, sizeof(v));
        return v;
    };

    // Parse ZIP entries for `*/data.pkl` and `*/data/0`.
    // Prefer the Central Directory (EOCD 0x06054b50 -> CD 0x02014b50 -> LFH 0x04034b50)
    // because PyTorch `torch.save` sets ZIP data-descriptor flag (0x0008), leaving sizes 0
    // in local file headers and storing authoritative sizes in the Central Directory.
    std::string pkl_text;
    const uint8_t * data_ptr = nullptr;
    size_t data_len = 0;

    auto record_entry = [&](const std::string & name, uint16_t method, size_t payload_off, size_t sz) {
        if (method != 0 || payload_off > total || sz > total - payload_off) return;
        if (name.size() >= 8 && name.compare(name.size() - 8, 8, "data.pkl") == 0) {
            pkl_text.assign(reinterpret_cast<const char *>(bytes + payload_off), sz);
        } else if (name.size() >= 6 && name.compare(name.size() - 6, 6, "data/0") == 0) {
            data_ptr = bytes + payload_off;
            data_len = sz;
        }
    };

    bool parsed_cd = false;
    const size_t min_eocd = (total > 65557) ? (total - 65557) : 0;
    for (size_t e = (total >= 22) ? (total - 22) : 0; total >= 22; --e) {
        if (rd32(e) == 0x06054b50u) {
            const uint16_t n_entries = rd16(e + 10);
            const uint32_t cd_size   = rd32(e + 12);
            const uint32_t cd_off    = rd32(e + 16);
            if ((size_t) cd_off <= total && (size_t) cd_size <= total - cd_off) {
                size_t p = cd_off;
                const size_t cd_end = (size_t) cd_off + cd_size;
                for (uint16_t idx = 0; idx < n_entries && p + 46 <= cd_end; ++idx) {
                    if (rd32(p) != 0x02014b50u) break;
                    const uint16_t method     = rd16(p + 10);
                    const uint32_t comp_size  = rd32(p + 20);
                    const uint16_t name_len   = rd16(p + 28);
                    const uint16_t extra_len  = rd16(p + 30);
                    const uint16_t comm_len   = rd16(p + 32);
                    const uint32_t lfh_off    = rd32(p + 42);
                    if (p + 46 + name_len + extra_len + comm_len > cd_end) break;
                    const std::string name(reinterpret_cast<const char *>(bytes + p + 46), name_len);
                    if ((size_t) lfh_off + 30 <= total && rd32(lfh_off) == 0x04034b50u) {
                        const uint16_t l_name  = rd16(lfh_off + 26);
                        const uint16_t l_extra = rd16(lfh_off + 28);
                        const size_t payload_off = (size_t) lfh_off + 30 + l_name + l_extra;
                        record_entry(name, method, payload_off, comp_size);
                    }
                    p += 46 + name_len + extra_len + comm_len;
                }
                parsed_cd = true;
            }
            break;
        }
        if (e == min_eocd) break;
    }

    if (!parsed_cd) {
        size_t pos = 0;
        while (pos + 30 <= total && rd32(pos) == 0x04034b50u) {
            const uint16_t flags     = rd16(pos + 6);
            const uint16_t method    = rd16(pos + 8);
            const uint32_t comp_size = rd32(pos + 18);
            const uint16_t name_len  = rd16(pos + 26);
            const uint16_t extra_len = rd16(pos + 28);
            const size_t name_off = pos + 30;
            const size_t payload_off = name_off + name_len + extra_len;
            if (payload_off > total || comp_size > total - payload_off) {
                error = "inkling2_2dsd: truncated ZIP entry in " + pt_path;
                return false;
            }
            const std::string name(reinterpret_cast<const char *>(bytes + name_off), name_len);
            record_entry(name, method, payload_off, comp_size);
            pos = payload_off + comp_size;
            if ((flags & 0x08u) != 0 && pos + 16 <= total && rd32(pos) == 0x08074b50u) {
                pos += 16;
            }
        }
    }

    if (!data_ptr) {
        error = "inkling2_2dsd: could not locate uncompressed data/0 entry in " + pt_path;
        return false;
    }

    const bool is_bf16 = pkl_text.find("BFloat16Storage") != std::string::npos;
    const bool is_f16  = pkl_text.find("HalfStorage") != std::string::npos;
    const bool is_f32  = pkl_text.find("FloatStorage") != std::string::npos;

    out.resize((size_t) n_embd);
    if ((is_bf16 || (!is_f16 && !is_f32)) && data_len == (size_t) n_embd * 2) {
        const auto * src = reinterpret_cast<const uint16_t *>(data_ptr);
        for (int i = 0; i < n_embd; ++i) out[i] = bf16_to_f32(src[i]);
        return true;
    }
    if (is_f16 && data_len == (size_t) n_embd * 2) {
        const auto * src = reinterpret_cast<const ggml_fp16_t *>(data_ptr);
        for (int i = 0; i < n_embd; ++i) out[i] = ggml_fp16_to_fp32(src[i]);
        return true;
    }
    if (is_f32 && data_len == (size_t) n_embd * 4) {
        std::memcpy(out.data(), data_ptr, data_len);
        return true;
    }

    error = "inkling2_2dsd: unexpected mask_embedding.pt size (" + std::to_string(data_len) +
            " bytes for n_embd=" + std::to_string(n_embd) + ") in " + pt_path;
    return false;
}

bool is_inkling2_2dsd_drafter_path(const std::string & path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(path);
    fs::path cfg_path;
    if (fs::is_directory(p, ec)) {
        cfg_path = p / "config.json";
    } else if (fs::is_regular_file(p, ec)) {
        cfg_path = p.parent_path() / "config.json";
    } else {
        return false;
    }
    if (!fs::is_regular_file(cfg_path, ec)) return false;
    std::ifstream ifs(cfg_path);
    if (!ifs) return false;
    try {
        nlohmann::json j = nlohmann::json::parse(ifs);
        return j.contains("loopedtf_drafter") && j["loopedtf_drafter"].is_object();
    } catch (...) {
        return false;
    }
}

// ─── Native Loader for 2DSD Loop-Context DFlash + Vanilla DSpark Drafter ──
bool load_inkling2_2dsd_drafter(const std::string & path,
                                ggml_backend_t backend,
                                Inkling2Weights & weights,
                                std::string & error) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path dir = fs::is_directory(path, ec) ? fs::path(path) : fs::path(path).parent_path();
    fs::path cfg_path = dir / "config.json";
    fs::path st_path  = fs::is_directory(path, ec) ? (dir / "model.safetensors") : fs::path(path);
    fs::path pt_path  = dir / "mask_embedding.pt";

    if (!fs::is_regular_file(cfg_path, ec)) {
        error = "inkling2_2dsd: missing config.json in " + dir.string();
        return false;
    }
    if (!fs::is_regular_file(st_path, ec)) {
        error = "inkling2_2dsd: missing model.safetensors at " + st_path.string();
        return false;
    }

    nlohmann::json cfg;
    try {
        std::ifstream ifs(cfg_path);
        cfg = nlohmann::json::parse(ifs);
    } catch (const std::exception & e) {
        error = std::string("inkling2_2dsd: failed to parse config.json: ") + e.what();
        return false;
    }

    if (!cfg.contains("loopedtf_drafter") || !cfg["loopedtf_drafter"].is_object()) {
        error = "inkling2_2dsd: config.json missing loopedtf_drafter metadata";
        return false;
    }
    const auto & ltf = cfg["loopedtf_drafter"];
    if (ltf.value("input_format", "") != "loop-context") {
        error = "inkling2_2dsd: unsupported input_format (expected 'loop-context')";
        return false;
    }
    if (!ltf.contains("dspark") || !ltf["dspark"].is_object()) {
        error = "inkling2_2dsd: config.json missing loopedtf_drafter.dspark";
        return false;
    }
    const auto & ds_cfg = ltf["dspark"];
    if (ds_cfg.value("markov_head_type", "") != "vanilla") {
        error = "inkling2_2dsd: only vanilla DSpark Markov head is supported in v1";
        return false;
    }

    auto & td = weights.twodsd;
    if (td.buf) { ggml_backend_buffer_free(td.buf); td.buf = nullptr; }
    if (td.ctx) { ggml_free(td.ctx); td.ctx = nullptr; }
    td.layers.clear();
    td.loaded = false;

    td.n_layer      = cfg.value("num_hidden_layers", 5);
    td.n_embd       = cfg.value("hidden_size", weights.n_embd);
    td.n_head       = cfg.value("num_attention_heads", 24);
    td.n_head_kv    = cfg.value("num_key_value_heads", 8);
    td.head_dim     = cfg.value("head_dim", 128);
    td.n_ff         = cfg.value("intermediate_size", 9216);
    td.block_size   = cfg.value("block_size", 8);
    td.vocab_size   = cfg.value("vocab_size", weights.n_vocab_unpadded);
    td.rope_theta   = cfg.value("rope_theta", 1000000.0f);
    td.rms_eps      = cfg.value("rms_norm_eps", 1e-6f);
    td.markov_rank  = ds_cfg.value("markov_rank", 256);
    td.target_loops = ltf.value("target_loops", weights.n_passes);
    td.feature_layers = ltf.value("feature_layers_per_loop", std::vector<int>{2, 7, 12, 17, 22});

    if (td.n_embd != weights.n_embd) {
        error = "inkling2_2dsd: drafter hidden_size mismatch with target";
        return false;
    }
    if (td.target_loops != weights.n_passes) {
        error = "inkling2_2dsd: drafter target_loops (" + std::to_string(td.target_loops) +
                ") != target n_passes (" + std::to_string(weights.n_passes) + ")";
        return false;
    }
    if (td.vocab_size != weights.n_vocab_unpadded || td.block_size != 8 || td.markov_rank != 256) {
        error = "inkling2_2dsd: unsupported vocab_size/block_size/markov_rank";
        return false;
    }
    if (td.feature_layers.size() != 5) {
        error = "inkling2_2dsd: expected 5 feature_layers_per_loop";
        return false;
    }

    // Load learned mask_embedding from sibling `mask_embedding.pt` (or safetensors fallback)
    std::vector<float> mask_vec;
    bool have_mask_pt = false;
    if (fs::is_regular_file(pt_path, ec)) {
        if (!load_inkling2_mask_embedding_pt(pt_path.string(), td.n_embd, mask_vec, error)) {
            return false;
        }
        have_mask_pt = true;
    }

    // Memory-map & parse model.safetensors
    SafetensorsReader st;
    if (!st.open(st_path.string(), "inkling2_2dsd", error)) return false;
    auto get_f32 = [&](const std::string & name, std::vector<float> & out_vec, size_t expected_elems) {
        return st.get_f32(name, out_vec, expected_elems, error);
    };

    if (!have_mask_pt) {
        if (!get_f32("mask_embedding", mask_vec, (size_t) td.n_embd) &&
            !get_f32("mask_embed", mask_vec, (size_t) td.n_embd)) {
            error = "inkling2_2dsd: missing mask_embedding.pt (and no mask_embedding tensor in safetensors)";
            return false;
        }
    }

    const int H     = td.n_embd;
    const int F     = (int) td.feature_layers.size() * H; // 5 * 2304 = 11520
    const int R     = td.markov_rank;
    const int V     = td.vocab_size;
    const int q_sz  = td.n_head * td.head_dim;
    const int kv_sz = td.n_head_kv * td.head_dim;

    const ggml_type lin_type = GGML_TYPE_Q8_0;

    const size_t n_tensors = (size_t) td.n_layer * 8 + 16;
    struct ggml_init_params gp = { n_tensors * ggml_tensor_overhead() + 4096, nullptr, true };
    td.ctx = ggml_init(gp);

    td.fc          = ggml_new_tensor_2d(td.ctx, lin_type, F, H);
    td.hidden_norm = ggml_new_tensor_1d(td.ctx, GGML_TYPE_F32, H);
    td.norm        = ggml_new_tensor_1d(td.ctx, GGML_TYPE_F32, H);
    td.mask_embed  = ggml_new_tensor_1d(td.ctx, GGML_TYPE_F32, H);

    td.layers.resize(td.n_layer);
    for (int i = 0; i < td.n_layer; ++i) {
        auto & L = td.layers[i];
        L.inp_norm  = ggml_new_tensor_1d(td.ctx, GGML_TYPE_F32, H);
        L.post_norm = ggml_new_tensor_1d(td.ctx, GGML_TYPE_F32, H);
        L.q_norm    = ggml_new_tensor_1d(td.ctx, GGML_TYPE_F32, td.head_dim);
        L.k_norm    = ggml_new_tensor_1d(td.ctx, GGML_TYPE_F32, td.head_dim);
        L.wqkv      = ggml_new_tensor_2d(td.ctx, lin_type, H, q_sz + 2 * kv_sz);
        L.wo        = ggml_new_tensor_2d(td.ctx, lin_type, q_sz, H);
        L.w_gate_up = ggml_new_tensor_2d(td.ctx, lin_type, H, 2 * td.n_ff);
        L.w_down    = ggml_new_tensor_2d(td.ctx, lin_type, td.n_ff, H);
    }

    td.markov_w1 = ggml_new_tensor_2d(td.ctx, GGML_TYPE_F16, R, V);
    td.markov_w2 = ggml_new_tensor_2d(td.ctx, lin_type, R, V);
    td.conf_w    = ggml_new_tensor_1d(td.ctx, GGML_TYPE_F32, H + R);
    td.conf_b    = ggml_new_tensor_1d(td.ctx, GGML_TYPE_F32, 1);

    if (weights.output && weights.output->type != GGML_TYPE_Q4_0 &&
        (weights.output->type == GGML_TYPE_F32 || ggml_get_type_traits(weights.output->type)->to_float != nullptr)) {
        td.lm_head_q4 = ggml_new_tensor_2d(td.ctx, GGML_TYPE_Q4_0, H, V);
    }

    td.buf = ggml_backend_alloc_ctx_tensors(td.ctx, backend);
    if (!td.buf) {
        error = "inkling2_2dsd: failed to allocate 2DSD drafter weight buffer";
        ggml_free(td.ctx); td.ctx = nullptr;
        td.layers.clear();
        return false;
    }

    auto cleanup_fail = [&]() -> bool {
        if (td.buf) { ggml_backend_buffer_free(td.buf); td.buf = nullptr; }
        if (td.ctx) { ggml_free(td.ctx); td.ctx = nullptr; }
        td.layers.clear();
        td.loaded = false;
        return false;
    };

    std::vector<float> tmp, tmp2, tmp3;
    if (!get_f32("fc.weight", tmp, (size_t) H * F)) return cleanup_fail();
    upload_q8_0(td.fc, tmp, F, H, 0);
    if (!get_f32("hidden_norm.weight", tmp, (size_t) H)) return cleanup_fail();
    ggml_backend_tensor_set(td.hidden_norm, tmp.data(), 0, tmp.size() * sizeof(float));
    if (!get_f32("norm.weight", tmp, (size_t) H)) return cleanup_fail();
    ggml_backend_tensor_set(td.norm, tmp.data(), 0, tmp.size() * sizeof(float));
    ggml_backend_tensor_set(td.mask_embed, mask_vec.data(), 0, mask_vec.size() * sizeof(float));

    const size_t rs_h = ggml_row_size(lin_type, H);
    for (int i = 0; i < td.n_layer; ++i) {
        auto & L = td.layers[i];
        const std::string p = "layers." + std::to_string(i) + ".";
        auto load_f32 = [&](const std::string & k, ggml_tensor * dst) {
            if (!get_f32(p + k, tmp, (size_t) ggml_nelements(dst))) return false;
            ggml_backend_tensor_set(dst, tmp.data(), 0, tmp.size() * sizeof(float));
            return true;
        };
        if (!load_f32("input_layernorm.weight", L.inp_norm)) return cleanup_fail();
        if (!load_f32("post_attention_layernorm.weight", L.post_norm)) return cleanup_fail();
        if (!load_f32("self_attn.q_norm.weight", L.q_norm)) return cleanup_fail();
        if (!load_f32("self_attn.k_norm.weight", L.k_norm)) return cleanup_fail();

        if (!get_f32(p + "self_attn.q_proj.weight", tmp, (size_t) q_sz * H) ||
            !get_f32(p + "self_attn.k_proj.weight", tmp2, (size_t) kv_sz * H) ||
            !get_f32(p + "self_attn.v_proj.weight", tmp3, (size_t) kv_sz * H)) return cleanup_fail();
        upload_q8_0(L.wqkv, tmp,  H, q_sz,  0);
        upload_q8_0(L.wqkv, tmp2, H, kv_sz, (size_t) q_sz * rs_h);
        upload_q8_0(L.wqkv, tmp3, H, kv_sz, (size_t) (q_sz + kv_sz) * rs_h);

        if (!get_f32(p + "self_attn.o_proj.weight", tmp, (size_t) H * q_sz)) return cleanup_fail();
        upload_q8_0(L.wo, tmp, q_sz, H, 0);

        if (!get_f32(p + "mlp.gate_proj.weight", tmp, (size_t) td.n_ff * H) ||
            !get_f32(p + "mlp.up_proj.weight", tmp2, (size_t) td.n_ff * H)) return cleanup_fail();
        upload_q8_0(L.w_gate_up, tmp,  H, td.n_ff, 0);
        upload_q8_0(L.w_gate_up, tmp2, H, td.n_ff, (size_t) td.n_ff * rs_h);

        if (!get_f32(p + "mlp.down_proj.weight", tmp, (size_t) H * td.n_ff)) return cleanup_fail();
        upload_q8_0(L.w_down, tmp, td.n_ff, H, 0);
    }

    // Vanilla DSpark Markov head + confidence head
    if (!get_f32("markov_head.markov_w1.weight", tmp, (size_t) V * R)) return cleanup_fail();
    upload_f16_vec(td.markov_w1, tmp);
    if (!get_f32("markov_head.markov_w2.weight", tmp, (size_t) V * R)) return cleanup_fail();
    upload_q8_0(td.markov_w2, tmp, R, V, 0);

    if (!get_f32("confidence_head.proj.weight", tmp, (size_t) (H + R))) return cleanup_fail();
    ggml_backend_tensor_set(td.conf_w, tmp.data(), 0, tmp.size() * sizeof(float));
    if (!get_f32("confidence_head.proj.bias", tmp, 1)) return cleanup_fail();
    ggml_backend_tensor_set(td.conf_b, tmp.data(), 0, sizeof(float));

    // Quantize fast Q4_0 unpadded draft-only LM-head copy (first V=200058 rows of weights.output)
    if (!requantize_lm_head_q4_0(weights, td.lm_head_q4, H, V, nullptr, error)) {
        return cleanup_fail();
    }

    td.loaded = true;
    weights.draft_mode = Inkling2DraftMode::TwoDSD;
    std::fprintf(stderr,
        "[inkling2] 2DSD drafter loaded from %s: %d layers + vanilla Markov(rank=%d) + confidence head (block=%d, total=%.1f MiB)\n",
        dir.c_str(), td.n_layer, R, td.block_size,
        (double) ggml_backend_buffer_get_size(td.buf) / 1048576.0);
    return true;
}

std::unordered_map<std::string, const ggml_tensor *> build_inkling2_lora_target_map(
        const Inkling2Weights & w) {
    std::unordered_map<std::string, const ggml_tensor *> map;
    if (w.output) {
        map.emplace("output.weight", w.output);
    }
    char name[128];
    auto add_layer_tensor = [&](int il, const char * suffix, const ggml_tensor * t) {
        if (!t) return;
        std::snprintf(name, sizeof(name), "blk.%d.%s", il, suffix);
        map.emplace(name, t);
    };
    for (int i = 0; i < (int) w.layers.size(); ++i) {
        const Inkling2Layer & L = w.layers[(size_t) i];
        add_layer_tensor(i, "attn_q.weight",          L.wq);
        add_layer_tensor(i, "attn_k.weight",          L.wk);
        add_layer_tensor(i, "attn_v.weight",          L.wv);
        add_layer_tensor(i, "attn_output.weight",     L.wo);
        add_layer_tensor(i, "attn_gate.weight",       L.wqkv_gate);
        add_layer_tensor(i, "attn_sink_proj.weight",  L.attn_sink_proj);
        add_layer_tensor(i, "attn_rel.weight",        L.attn_rel);
        if (!L.is_swa) {
            add_layer_tensor(i, "attn_k_conv_proj.weight", L.attn_k_conv_proj);
            add_layer_tensor(i, "attn_v_conv_proj.weight", L.attn_v_conv_proj);
        }
        add_layer_tensor(i, "ffn_gate_inp.weight",     L.ffn_gate_inp);
        add_layer_tensor(i, "ffn_gate_up_exps.weight", L.ffn_gate_up_exps);
        add_layer_tensor(i, "ffn_down_exps.weight",    L.ffn_down_exps);
    }
    if (w.is_loop) {
        static constexpr const char * kCtrlNames[4] = {"q", "k", "v", "ffn"};
        for (int idx = 0; idx < (int) w.loop_layers.size(); ++idx) {
            const int il = w.core_start + idx;
            const Inkling2LoopLayer & loop = w.loop_layers[(size_t) idx];
            for (int c = 0; c < 4; ++c) {
                char suf[64];
                std::snprintf(suf, sizeof(suf), "loop_%s_ctrl_down.weight", kCtrlNames[c]);
                add_layer_tensor(il, suf, loop.ctrl_down[c]);
                std::snprintf(suf, sizeof(suf), "loop_%s_ctrl_gain.weight", kCtrlNames[c]);
                add_layer_tensor(il, suf, loop.ctrl_gain[c]);
                std::snprintf(suf, sizeof(suf), "loop_%s_ctrl_forget.weight", kCtrlNames[c]);
                add_layer_tensor(il, suf, loop.ctrl_forget[c]);
            }
        }
    }
    return map;
}

} // namespace luce::common
