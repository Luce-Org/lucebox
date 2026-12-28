// Loads Gemma4 from a GGUF file. Mirrors laguna_target_loader.cpp pattern
// but for the gemma4 iSWA + MoE arch.
//
// Tensor naming follows gguf-py MODEL_ARCH.GEMMA4:
//   token_embd.weight, output_norm.weight, output.weight
//   blk.<i>.attn_norm.weight, attn_q.weight, attn_k.weight, attn_v.weight,
//   attn_output.weight, attn_q_norm.weight, attn_k_norm.weight,
//   attn_post_norm.weight, ffn_norm.weight, ffn_gate.weight, ffn_up.weight,
//   ffn_down.weight, ffn_post_norm.weight
//   MoE: ffn_gate_inp.weight, ffn_gate_inp_shexp.weight,
//   ffn_gate_exps.weight, ffn_up_exps.weight, ffn_down_exps.weight, etc.

#include "gemma4_internal.h"
#include "common/lora.h"
#include "internal.h"
#include "luce.h"
#include "common/tensor_file_reader.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace luce::common {

namespace {

struct Gemma4Mmap {
    void *  addr = nullptr;
    size_t  len  = 0;
#if defined(_WIN32)
    HANDLE  hFile = INVALID_HANDLE_VALUE;
    HANDLE  hMap  = nullptr;
#else
    int     fd   = -1;
#endif

    bool open_ro(const std::string & path, std::string & err) {
#if defined(_WIN32)
        hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) {
            err = "CreateFileA: " + path + ": error " + std::to_string(GetLastError());
            return false;
        }
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(hFile, &sz)) {
            err = "GetFileSizeEx: error " + std::to_string(GetLastError());
            return false;
        }
        len = (size_t)sz.QuadPart;
        hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) {
            err = "CreateFileMappingA: error " + std::to_string(GetLastError());
            return false;
        }
        addr = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        if (!addr) {
            err = "MapViewOfFile: error " + std::to_string(GetLastError());
            return false;
        }
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "open: " + path + " " + strerror(errno); return false; }
        struct stat st;
        if (fstat(fd, &st) < 0) { err = "fstat"; ::close(fd); fd = -1; return false; }
        len = (size_t)st.st_size;
        addr = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (addr == MAP_FAILED) { err = "mmap"; addr = nullptr; ::close(fd); fd = -1; return false; }
#endif
        return true;
    }
    void close_map() {
#if defined(_WIN32)
        if (addr) { UnmapViewOfFile(addr); addr = nullptr; }
        if (hMap) { CloseHandle(hMap); hMap = nullptr; }
        if (hFile != INVALID_HANDLE_VALUE) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
#else
        if (addr) { ::munmap(addr, len); addr = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
    }
};

uint32_t get_u32_or(gguf_context * g, const char * key, uint32_t def) {
    int64_t id = gguf_find_key(g, key);
    if (id < 0) return def;
    // Handle array type: return first element
    if (gguf_get_kv_type(g, id) == GGUF_TYPE_ARRAY) {
        if (gguf_get_arr_n(g, id) == 0) return def;
        return ((const uint32_t *)gguf_get_arr_data(g, id))[0];
    }
    return gguf_get_val_u32(g, id);
}

float get_f32_or(gguf_context * g, const char * key, float def) {
    int64_t id = gguf_find_key(g, key);
    if (id < 0) return def;
    if (gguf_get_kv_type(g, id) == GGUF_TYPE_ARRAY) {
        if (gguf_get_arr_n(g, id) == 0) return def;
        return ((const float *)gguf_get_arr_data(g, id))[0];
    }
    return gguf_get_val_f32(g, id);
}

// Read a u32 array key into a vector (empty if not found or not an array).
std::vector<uint32_t> get_u32_arr(gguf_context * g, const char * key) {
    int64_t id = gguf_find_key(g, key);
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY) return {};
    const size_t n = gguf_get_arr_n(g, id);
    const uint32_t * data = (const uint32_t *)gguf_get_arr_data(g, id);
    return std::vector<uint32_t>(data, data + n);
}

ggml_tensor * find_tensor(ggml_context * ctx, const char * name) {
    return ggml_get_tensor(ctx, name);
}

static size_t align_up_size(size_t x, size_t a) {
    if (a == 0) return x;
    const size_t r = x % a;
    return r == 0 ? x : x + (a - r);
}

static bool parse_block_tensor_name(const char * name, int & layer_id) {
    const char prefix[] = "blk.";
    const size_t prefix_len = sizeof(prefix) - 1;
    if (std::strncmp(name, prefix, prefix_len) != 0) return false;
    const char * p = name + prefix_len;
    if (*p < '0' || *p > '9') return false;
    char * end = nullptr;
    const long v = std::strtol(p, &end, 10);
    if (!end || *end != '.' || v < 0 || v > INT32_MAX) return false;
    layer_id = (int)v;
    return true;
}

static bool should_load_gemma4_tensor(const char * name,
                                      const TargetLoadPlan & plan) {
    if (std::strcmp(name, "token_embd.weight") == 0) return plan.load_output;
    if (std::strcmp(name, "output_norm.weight") == 0 ||
        std::strcmp(name, "output.weight") == 0) {
        return plan.load_output;
    }
    if (std::strcmp(name, "rope_freqs.weight") == 0) return true;
    if (std::strcmp(name, "per_layer_tok_embd.weight") == 0 ||
        std::strcmp(name, "per_layer_model_proj.weight") == 0 ||
        std::strcmp(name, "per_layer_proj_norm.weight") == 0) {
        return true;
    }
    int layer_id = -1;
    if (parse_block_tensor_name(name, layer_id)) {
        return layer_id >= plan.layer_begin && layer_id < plan.layer_end;
    }
    return false;
}

struct Gemma4TensorAlloc {
    ggml_tensor * tensor = nullptr;
    size_t file_offset = 0;
    size_t file_size = 0;
    size_t buffer_offset = 0;
};

}  // namespace

std::vector<int32_t> gemma4_end_tokens(gguf_context * gguf) {
    std::vector<int32_t> ids{(int32_t)get_u32_or(gguf, "tokenizer.ggml.eos_token_id", 1)};
    const uint32_t miss = 0xFFFFFFFFu;
    const uint32_t eot = get_u32_or(gguf, "tokenizer.ggml.eot_token_id", miss);
    if (eot != miss) ids.push_back((int32_t)eot);

    const int64_t tokens = gguf_find_key(gguf, "tokenizer.ggml.tokens");
    if (tokens < 0 || gguf_get_kv_type(gguf, tokens) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(gguf, tokens) != GGUF_TYPE_STRING) return ids;
    const size_t n = gguf_get_arr_n(gguf, tokens);
    for (size_t i = 0; i < n; ++i) {
        const std::string_view text = gguf_get_arr_str(gguf, tokens, i);
        if (text == "<eos>" || text == "<turn|>" || text == "<|tool_response>") {
            ids.push_back((int32_t)i);
        }
    }
    return ids;
}

bool load_gemma4_gguf(const std::string & path,
                       ggml_backend_t backend,
                       Gemma4Weights & out) {
    TargetLoadPlan plan;
    return load_gemma4_gguf_partial(path, backend, plan, out);
}

bool load_gemma4_gguf_partial(const std::string & path,
                               ggml_backend_t backend,
                               const TargetLoadPlan & plan_in,
                               Gemma4Weights & out) {
    ggml_context * meta_ctx = nullptr;
    gguf_init_params gip{};
    gip.no_alloc = true;
    gip.ctx      = &meta_ctx;
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gip);
    if (!gctx) { set_last_error("gguf_init failed: " + path); return false; }

    // Validate arch
    {
        int64_t aid = gguf_find_key(gctx, "general.architecture");
        if (aid < 0) { set_last_error("missing general.architecture"); gguf_free(gctx); return false; }
        const char * arch = gguf_get_val_str(gctx, aid);
        if (std::string(arch) != "gemma4") {
            set_last_error(std::string("unexpected arch: ") + arch + " (expected gemma4)");
            gguf_free(gctx); return false;
        }
    }

    // Read hparams
    const uint32_t n_layer       = get_u32_or(gctx, "gemma4.block_count", 0);
    const uint32_t n_embd        = get_u32_or(gctx, "gemma4.embedding_length", 0);
    const uint32_t n_ff          = get_u32_or(gctx, "gemma4.feed_forward_length", 0);
    const uint32_t n_ff_exp      = get_u32_or(gctx, "gemma4.expert_feed_forward_length", 0);
    const uint32_t n_head        = get_u32_or(gctx, "gemma4.attention.head_count", 0);
    const uint32_t n_head_kv     = get_u32_or(gctx, "gemma4.attention.head_count_kv", 0);
    const uint32_t head_dim_full = get_u32_or(gctx, "gemma4.attention.key_length", 128);
    const uint32_t head_dim_swa  = get_u32_or(gctx, "gemma4.attention.key_length_swa", head_dim_full);
    const uint32_t n_expert      = get_u32_or(gctx, "gemma4.expert_count", 0);
    const uint32_t n_expert_used = get_u32_or(gctx, "gemma4.expert_used_count", 0);
    const uint32_t n_dense_lead  = get_u32_or(gctx, "gemma4.leading_dense_block_count", 0);
    const uint32_t sliding_win   = get_u32_or(gctx, "gemma4.attention.sliding_window", 0);
    const uint32_t shared_kv     = get_u32_or(gctx, "gemma4.attention.shared_kv_layers", 0);
    const uint32_t n_embd_pl     = get_u32_or(gctx, "gemma4.embedding_length_per_layer_input", 0);

    // Per-layer head_count_kv (may be array or scalar)
    std::vector<uint32_t> head_kv_arr = get_u32_arr(gctx, "gemma4.attention.head_count_kv");

    // Get vocab size from token_embd tensor shape (not always in metadata)
    uint32_t n_vocab = get_u32_or(gctx, "gemma4.vocab_size", 0);
    if (n_vocab == 0) {
        ggml_tensor * tok_embd = find_tensor(meta_ctx, "token_embd.weight");
        if (tok_embd) n_vocab = (uint32_t)tok_embd->ne[1];
    }

    const float rope_base_full   = get_f32_or(gctx, "gemma4.rope.freq_base", 1000000.0f);
    const float rope_base_swa    = get_f32_or(gctx, "gemma4.rope.freq_base_swa", 10000.0f);
    const float norm_eps         = get_f32_or(gctx, "gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    const float logit_softcap    = get_f32_or(gctx, "gemma4.final_logit_softcapping", 0.0f);

    if (n_layer == 0 || n_embd == 0 || n_head == 0 || n_head_kv == 0 || n_vocab == 0) {
        set_last_error("gemma4: missing essential hparams");
        gguf_free(gctx); return false;
    }

    // Populate metadata
    out.ctx     = meta_ctx;
    out.backend = backend;
    out.n_layer            = (int)n_layer;
    out.n_head             = (int)n_head;
    out.n_head_kv          = (int)n_head_kv;
    out.head_dim           = (int)head_dim_swa;   // SWA head_dim (smaller)
    out.head_dim_full      = (int)head_dim_full;  // full-attn head_dim (larger)
    out.n_embd             = (int)n_embd;
    out.n_ff               = (int)n_ff;
    out.n_ff_exp           = (int)n_ff_exp;
    out.n_ff_shexp         = (int)n_ff;  // shared expert same size as dense FFN
    out.n_expert           = (int)n_expert;
    out.n_expert_used      = (int)n_expert_used;
    out.n_layer_dense_lead = (int)n_dense_lead;
    out.n_embd_per_layer   = (int)n_embd_pl;
    out.n_vocab            = (int)n_vocab;
    out.sliding_window     = (int)sliding_win;
    out.rope_freq_base_full = rope_base_full;
    out.rope_freq_base_swa  = rope_base_swa;
    out.final_logit_softcap = logit_softcap;
    out.norm_eps            = norm_eps;

    // Per-layer n_head_kv from array (or fill scalar)
    out.n_head_kv_per_layer.resize(n_layer);
    if (!head_kv_arr.empty()) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            out.n_head_kv_per_layer[il] = (int)(il < head_kv_arr.size() ? head_kv_arr[il] : head_kv_arr.back());
        }
    } else {
        for (uint32_t il = 0; il < n_layer; ++il) {
            out.n_head_kv_per_layer[il] = (int)n_head_kv;
        }
    }

    // KV sharing: last shared_kv layers reuse earlier KV
    out.kv_sharing_start = (int)(n_layer - shared_kv);
    out.has_kv.resize(n_layer);
    for (uint32_t il = 0; il < n_layer; ++il) {
        out.has_kv[il] = (int)il < out.kv_sharing_start;
    }

    // SWA pattern from GGUF (array of bools indicating SWA layers)
    out.swa_layers.resize(n_layer, false);
    {
        int64_t pat_id = gguf_find_key(gctx, "gemma4.attention.sliding_window_pattern");
        if (pat_id >= 0 && gguf_get_kv_type(gctx, pat_id) == GGUF_TYPE_ARRAY) {
            const size_t n = gguf_get_arr_n(gctx, pat_id);
            if (n > 0) {
                const auto arr_type = gguf_get_arr_type(gctx, pat_id);
                const void * data = gguf_get_arr_data(gctx, pat_id);
                for (uint32_t il = 0; il < n_layer; ++il) {
                    size_t idx = il % n;  // cycle if pattern shorter than n_layer
                    if (arr_type == GGUF_TYPE_BOOL || arr_type == GGUF_TYPE_UINT8) {
                        out.swa_layers[il] = ((const uint8_t *)data)[idx] != 0;
                    } else if (arr_type == GGUF_TYPE_INT32 || arr_type == GGUF_TYPE_UINT32) {
                        out.swa_layers[il] = ((const uint32_t *)data)[idx] != 0;
                    }
                }
            }
        } else {
            // Fallback: infer from per-layer head_kv (small kv = full, large kv = swa)
            // or use default pattern (alternating 5:1)
            if (!head_kv_arr.empty() && head_kv_arr.size() >= n_layer) {
                uint32_t max_kv = *std::max_element(head_kv_arr.begin(), head_kv_arr.end());
                for (uint32_t il = 0; il < n_layer; ++il) {
                    // Layers with max n_head_kv are SWA, smaller are full-attn
                    out.swa_layers[il] = (head_kv_arr[il] == max_kv);
                }
            } else {
                // Default: every 6th layer is full, rest SWA (5:1 pattern)
                for (uint32_t il = 0; il < n_layer; ++il) {
                    out.swa_layers[il] = ((il % 6) != 5);
                }
            }
        }
    }

    // Tokenizer
    const uint32_t miss = 0xFFFFFFFFu;
    out.bos_id      = (int32_t)get_u32_or(gctx, "tokenizer.ggml.bos_token_id", miss);
    if (out.bos_id == (int32_t)miss) out.bos_id = 2;
    out.end_tokens = gemma4_end_tokens(gctx);

    std::printf("[gemma4-loader] n_layer=%u n_embd=%u head_dim_swa=%u head_dim_full=%u n_head=%u n_head_kv=%u\n",
                n_layer, n_embd, head_dim_swa, head_dim_full, n_head, n_head_kv);
    std::printf("[gemma4-loader] n_expert=%u used=%u dense_lead=%u sliding_window=%u\n",
                n_expert, n_expert_used, n_dense_lead, sliding_win);
    std::printf("[gemma4-loader] kv_sharing_start=%d per_layer_embd=%u logit_softcap=%g\n",
                out.kv_sharing_start, n_embd_pl, logit_softcap);
    std::fflush(stdout);

    TargetLoadPlan plan = plan_in;
    if (plan.layer_begin < 0) plan.layer_begin = 0;
    if (plan.layer_end < 0) plan.layer_end = (int)n_layer;
    if (plan.layer_begin > plan.layer_end ||
        plan.layer_end > (int)n_layer) {
        char e[160];
        std::snprintf(e, sizeof(e),
            "gemma4: invalid layer range [%d,%d) for n_layer=%u",
            plan.layer_begin, plan.layer_end, n_layer);
        set_last_error(e);
        gguf_free(gctx); return false;
    }

    // ── Map tensors ────────────────────────────────────────────────────
    // Mmap the GGUF; tok_embd stays on CPU (CpuEmbedder reads it directly).
    Gemma4Mmap mmap;
    {
        std::string err;
        if (!mmap.open_ro(path, err)) {
            set_last_error("gemma4 mmap: " + err);
            gguf_free(gctx); return false;
        }
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    std::vector<Gemma4TensorAlloc> allocs;
    size_t alloc_total = 0;
    const size_t data_offset = gguf_get_data_offset(gctx);
    const int n_tensors = gguf_get_n_tensors(gctx);
    for (int i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t = ggml_get_tensor(meta_ctx, name);
        if (!t || !should_load_gemma4_tensor(name, plan)) continue;
        alloc_total = align_up_size(alloc_total, alignment);
        Gemma4TensorAlloc a;
        a.tensor = t;
        a.file_offset = data_offset + gguf_get_tensor_offset(gctx, i);
        a.file_size = gguf_get_tensor_size(gctx, i);
        a.buffer_offset = alloc_total;
        alloc_total += ggml_backend_buft_get_alloc_size(buft, t);
        allocs.push_back(a);
    }
    if (allocs.empty()) {
        set_last_error("gemma4: load plan selected no tensors");
        mmap.close_map();
        gguf_free(gctx); return false;
    }

    out.buf = ggml_backend_alloc_buffer(backend, alloc_total);
    if (!out.buf) {
        set_last_error("gemma4: backend alloc failed");
        mmap.close_map();
        gguf_free(gctx); return false;
    }
    ggml_backend_buffer_set_usage(out.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    char * base = (char *)ggml_backend_buffer_get_base(out.buf);
    for (const Gemma4TensorAlloc & a : allocs) {
        if (ggml_backend_tensor_alloc(out.buf, a.tensor,
                                      base + a.buffer_offset) != GGML_STATUS_SUCCESS) {
            set_last_error("gemma4: tensor alloc failed");
            mmap.close_map();
            gguf_free(gctx); return false;
        }
    }

    // Copy tensor data from mmap to backend; track tok_embd for CPU embedder
    size_t tok_embd_off = 0, tok_embd_sz = 0;
    ggml_type tok_embd_type = GGML_TYPE_COUNT;
    std::vector<TensorFileSpan> spans;
    for (int i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t = ggml_get_tensor(meta_ctx, name);
        if (!t) continue;
        const size_t offset = data_offset + gguf_get_tensor_offset(gctx, i);
        const size_t sz = gguf_get_tensor_size(gctx, i);
        if (std::strcmp(name, "token_embd.weight") == 0) {
            tok_embd_off = offset;
            tok_embd_sz = sz;
            tok_embd_type = gguf_get_tensor_type(gctx, i);
        }
        if (should_load_gemma4_tensor(name, plan)) spans.push_back({t, 0, offset, sz});
    }
    {
        std::string read_err;
        if (!load_tensor_spans(path, mmap.addr, mmap.len, spans, &read_err)) {
            set_last_error("gemma4: " + read_err);
            mmap.close_map();
            free_gemma4_weights(out);
            gguf_free(gctx); return false;
        }
    }

    // Set up CPU embedder (keeps mmap alive); reset first so reloads never leak
    // a previous mapping or file descriptor.
    out.embedder.reset();
    out.embedder.mmap_addr      = mmap.addr;
    out.embedder.mmap_len       = mmap.len;
#if defined(_WIN32)
    out.embedder.mmap_hfile     = mmap.hFile;
    out.embedder.mmap_hmap      = mmap.hMap;
#else
    out.embedder.mmap_fd        = mmap.fd;
#endif
    out.embedder.tok_embd_bytes = (const uint8_t *)mmap.addr + tok_embd_off;
    out.embedder.tok_embd_type  = tok_embd_type;
    out.embedder.n_embd         = n_embd;
    out.embedder.n_vocab        = (int64_t)n_vocab;
    out.embedder.row_bytes      = tok_embd_sz / (size_t)n_vocab;
    // Release mmap ownership to embedder (it will unmap on destruction)
    mmap.addr = nullptr;
#if defined(_WIN32)
    mmap.hFile = INVALID_HANDLE_VALUE;
    mmap.hMap  = nullptr;
#else
    mmap.fd   = -1;
#endif

    // ── Assign tensors to struct ───────────────────────────────────────
    out.tok_embd = find_tensor(meta_ctx, "token_embd.weight");
    out.out_norm = find_tensor(meta_ctx, "output_norm.weight");
    // Gemma4 uses tied embeddings: lm_head = token_embd
    out.output   = find_tensor(meta_ctx, "output.weight");
    if (!out.output) out.output = out.tok_embd;
    // Global rope_freqs (not per-layer in this model variant)
    out.rope_freqs_global = find_tensor(meta_ctx, "rope_freqs.weight");
    out.per_layer_tok_embd   = find_tensor(meta_ctx, "per_layer_tok_embd.weight");
    out.per_layer_model_proj = find_tensor(meta_ctx, "per_layer_model_proj.weight");
    out.per_layer_proj_norm  = find_tensor(meta_ctx, "per_layer_proj_norm.weight");

    out.layers.resize(n_layer);
    char buf[256];
    for (uint32_t il = 0; il < n_layer; ++il) {
        auto & L = out.layers[il];

        auto get = [&](const char * suffix) -> ggml_tensor * {
            std::snprintf(buf, sizeof(buf), "blk.%u.%s", il, suffix);
            return find_tensor(meta_ctx, buf);
        };

        L.attn_norm       = get("attn_norm.weight");
        L.wq              = get("attn_q.weight");
        L.wk              = get("attn_k.weight");
        L.wv              = get("attn_v.weight");
        L.wo              = get("attn_output.weight");
        L.q_norm          = get("attn_q_norm.weight");
        L.k_norm          = get("attn_k_norm.weight");
        L.attn_post_norm  = get("post_attention_norm.weight");
        L.rope_freqs      = get("rope_freqs.weight");

        L.ffn_norm        = get("ffn_norm.weight");
        L.ffn_gate        = get("ffn_gate.weight");
        L.ffn_up          = get("ffn_up.weight");
        L.ffn_down        = get("ffn_down.weight");
        L.ffn_post_norm   = get("post_ffw_norm.weight");

        // MoE tensors (only present for MoE models)
        L.ffn_norm_moe     = get("ffn_norm_moe.weight");
        L.ffn_gate_inp     = get("ffn_gate_inp.weight");
        L.ffn_gate_inp_s   = get("ffn_gate_inp.scale");
        L.ffn_gate_up_exps = get("ffn_gate_up_exps.weight");
        L.ffn_down_exps    = get("ffn_down_exps.weight");
        L.ffn_down_exps_s  = get("ffn_down_exps.scale");
        L.ffn_gate_shexp   = get("ffn_gate_shexp.weight");
        L.ffn_up_shexp     = get("ffn_up_shexp.weight");
        L.ffn_down_shexp   = get("ffn_down_shexp.weight");
        L.ffn_pre_norm_2   = get("pre_ffw_norm_2.weight");
        L.ffn_post_norm_1  = get("post_ffw_norm_1.weight");
        L.ffn_post_norm_2  = get("post_ffw_norm_2.weight");

        // Per-layer embedding
        L.per_layer_inp_gate  = get("per_layer_inp_gate.weight");
        L.per_layer_proj      = get("per_layer_proj.weight");
        L.per_layer_post_norm = get("per_layer_post_norm.weight");

        L.out_scale = get("layer_output_scale.weight");
    }

    std::printf("[gemma4-loader] loaded %zu/%d tensors, vocab=%d layers=[%d,%d) output=%d\n",
                allocs.size(), n_tensors, (int)n_vocab,
                plan.layer_begin, plan.layer_end, plan.load_output ? 1 : 0);
    std::fflush(stdout);

    gguf_free(gctx);
    return true;
}

void free_gemma4_weights(Gemma4Weights & w) {
    w.lora.reset();
    w.embedder.reset();
    if (w.buf) { ggml_backend_buffer_free(w.buf); w.buf = nullptr; }
    if (w.ctx) { ggml_free(w.ctx); w.ctx = nullptr; }
    w.layers.clear();
}

std::unordered_map<std::string, const ggml_tensor *> build_gemma4_lora_target_map(
    const Gemma4Weights & w,
    int layer_begin,
    int layer_end,
    bool include_output) {
    std::unordered_map<std::string, const ggml_tensor *> map;
    if (include_output && w.output) {
        map.emplace("output.weight", w.output);
    }
    const int n_layers = (int)w.layers.size();
    const int lo = std::max(0, layer_begin);
    const int hi = (layer_end < 0) ? n_layers : std::min(layer_end, n_layers);
    const bool has_per_layer =
        (w.per_layer_tok_embd != nullptr && w.per_layer_model_proj != nullptr &&
         w.per_layer_proj_norm != nullptr && w.n_embd_per_layer > 0);
    bool shard_uses_per_layer = false;
    if (has_per_layer) {
        for (int il = lo; il < hi; ++il) {
            const Gemma4Layer & L = w.layers[(size_t)il];
            if (L.per_layer_inp_gate && L.per_layer_proj) {
                shard_uses_per_layer = true;
                break;
            }
        }
    }
    if (shard_uses_per_layer) {
        map.emplace("per_layer_model_proj.weight", w.per_layer_model_proj);
    }
    char name[128];
    auto add_layer_tensor = [&](int il, const char * suffix, const ggml_tensor * t) {
        if (!t) return;
        std::snprintf(name, sizeof(name), "blk.%d.%s", il, suffix);
        map.emplace(name, t);
    };
    for (int il = lo; il < hi; ++il) {
        const Gemma4Layer & L = w.layers[(size_t)il];
        add_layer_tensor(il, "attn_q.weight",             L.wq);
        if (gemma4_has_kv(w, il)) {
            add_layer_tensor(il, "attn_k.weight",         L.wk);
            add_layer_tensor(il, "attn_v.weight",         L.wv);
        }
        add_layer_tensor(il, "attn_output.weight",        L.wo);
        add_layer_tensor(il, "ffn_gate.weight",           L.ffn_gate);
        add_layer_tensor(il, "ffn_up.weight",             L.ffn_up);
        add_layer_tensor(il, "ffn_down.weight",           L.ffn_down);
        if (il >= w.n_layer_dense_lead && w.n_expert > 0 && L.ffn_gate_inp) {
            add_layer_tensor(il, "ffn_gate_inp.weight",     L.ffn_gate_inp);
            add_layer_tensor(il, "ffn_gate_up_exps.weight", L.ffn_gate_up_exps);
            add_layer_tensor(il, "ffn_down_exps.weight",    L.ffn_down_exps);
        }
        if (has_per_layer && L.per_layer_inp_gate && L.per_layer_proj) {
            add_layer_tensor(il, "per_layer_inp_gate.weight", L.per_layer_inp_gate);
            add_layer_tensor(il, "per_layer_proj.weight",     L.per_layer_proj);
        }
    }
    return map;
}

// ── Cache ──────────────────────────────────────────────────────────────

bool create_gemma4_cache(ggml_backend_t backend, const Gemma4Weights & w,
                          int max_ctx, Gemma4Cache & out, int ctx_alloc) {
    return create_gemma4_cache_partial(
        backend, w, max_ctx, /*layer_begin=*/0, /*layer_end=*/w.n_layer, out,
        ctx_alloc);
}

bool create_gemma4_cache_partial(ggml_backend_t backend,
                                  const Gemma4Weights & w,
                                  int max_ctx,
                                  int layer_begin,
                                  int layer_end,
                                  Gemma4Cache & out,
                                  int ctx_alloc) {
    if (layer_begin < 0) layer_begin = 0;
    if (layer_end < 0) layer_end = w.n_layer;
    if (layer_begin > layer_end || layer_end > w.n_layer) return false;

    int last_kv_layer_check = -1;
    for (int il = 0; il < w.n_layer; ++il) {
        if (w.has_kv[il]) {
            last_kv_layer_check = il;
            continue;
        }
        if (il >= layer_begin && il < layer_end &&
            (last_kv_layer_check < layer_begin || last_kv_layer_check >= layer_end)) {
            char e[192];
            std::snprintf(e, sizeof(e),
                "gemma4 layer split crosses KV-sharing boundary: layer %d reuses layer %d outside shard [%d,%d)",
                il, last_kv_layer_check, layer_begin, layer_end);
            set_last_error(e);
            return false;
        }
    }

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (size_t)(w.n_layer * 2 + 4) + 4096;
    ip.no_alloc = true;
    out.ctx = ggml_init(ip);
    if (!out.ctx) return false;

    out.k.resize(w.n_layer, nullptr);
    out.v.resize(w.n_layer, nullptr);
    out.kv_source.resize(w.n_layer);

    // SWA layers use a ring buffer of size min(sliding_window, max_ctx).
    const int swa_size = (w.sliding_window > 0 && w.sliding_window < max_ctx)
                             ? w.sliding_window : max_ctx;

    // kvflash: FULL-attention layers at pool capacity; SWA ring buffers are
    // already bounded and stay at swa_size.
    const int full_phys = (ctx_alloc > 0 && ctx_alloc < max_ctx) ? ctx_alloc : max_ctx;

    // Determine KV source for each layer
    int last_kv_layer = -1;
    for (int il = 0; il < w.n_layer; ++il) {
        if (w.has_kv[il]) {
            const bool owned_layer = il >= layer_begin && il < layer_end;
            const int D  = gemma4_head_dim(w, il);
            const int Hk = gemma4_n_head_kv(w, il);
            const bool is_swa = gemma4_is_swa_layer(w, il);
            const int cache_len = is_swa ? swa_size : full_phys;
            if (owned_layer) {
                out.k[il] = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F16, D, cache_len, Hk);
                out.v[il] = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F16, D, cache_len, Hk);
            }
            out.kv_source[il] = il;
            last_kv_layer = il;
        } else {
            // Reuse the most recent KV layer
            out.kv_source[il] = last_kv_layer >= 0 ? last_kv_layer : 0;
        }
    }

    out.buf = ggml_backend_alloc_ctx_tensors(out.ctx, backend);
    if (!out.buf) {
        ggml_free(out.ctx); out.ctx = nullptr;
        return false;
    }

    // Zero-init KV: the FA views span the 256-padded tail beyond the written
    // positions (mask gates it to -inf), so reads there must dequantise to
    // finite values — F16 garbage can be NaN/Inf and NaN + (-inf) = NaN.
    ggml_backend_buffer_clear(out.buf, 0);

    out.cur_pos = 0;
    out.max_ctx = max_ctx;
    out.n_layer = w.n_layer;
    out.swa_size = swa_size;
    return true;
}

void free_gemma4_cache(Gemma4Cache & c) {
    if (c.feat_buf) { ggml_backend_buffer_free(c.feat_buf); c.feat_buf = nullptr; }
    if (c.feat_ctx) { ggml_free(c.feat_ctx); c.feat_ctx = nullptr; }
    c.target_feat = nullptr;
    c.target_feat_cap = 0;
    c.n_capture_layers = 0;
    c.capture_layer_ids.clear();
    if (c.buf) { ggml_backend_buffer_free(c.buf); c.buf = nullptr; }
    if (c.ctx) { ggml_free(c.ctx); c.ctx = nullptr; }
    c.k.clear(); c.v.clear(); c.kv_source.clear();
    c.cur_pos = 0;
}

void free_gemma4_target_feat(Gemma4Cache & c) {
    if (c.feat_buf) { ggml_backend_buffer_free(c.feat_buf); c.feat_buf = nullptr; }
    if (c.feat_ctx) { ggml_free(c.feat_ctx); c.feat_ctx = nullptr; }
    c.target_feat = nullptr;
    c.target_feat_cap = 0;
    c.n_capture_layers = 0;
    c.capture_layer_ids.clear();
}

bool create_gemma4_target_feat(ggml_backend_t backend, Gemma4Cache & cache,
                                int n_capture_layers, int hidden_size, int cap) {
    if (n_capture_layers <= 0 || hidden_size <= 0 || cap <= 0) return false;

    // Free existing feat allocation
    if (cache.feat_buf) { ggml_backend_buffer_free(cache.feat_buf); cache.feat_buf = nullptr; }
    if (cache.feat_ctx) { ggml_free(cache.feat_ctx); cache.feat_ctx = nullptr; }

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 4 + 4096;
    ip.no_alloc = true;
    cache.feat_ctx = ggml_init(ip);
    if (!cache.feat_ctx) return false;

    const int fc_in = n_capture_layers * hidden_size;
    cache.target_feat = ggml_new_tensor_2d(cache.feat_ctx, GGML_TYPE_BF16, fc_in, cap);
    ggml_set_name(cache.target_feat, "gemma4_target_feat");

    cache.feat_buf = ggml_backend_alloc_ctx_tensors(cache.feat_ctx, backend);
    if (!cache.feat_buf) {
        ggml_free(cache.feat_ctx); cache.feat_ctx = nullptr;
        cache.target_feat = nullptr;
        return false;
    }

    cache.target_feat_cap = cap;
    cache.n_capture_layers = n_capture_layers;

    // Compute capture layer IDs using floating-point linspace with rounding.
    // This matches the training config (e.g., gemma4: [1,12,23,35,46,57]).
    cache.capture_layer_ids.resize(n_capture_layers);
    const int n_layer = cache.n_layer;
    for (int k = 0; k < n_capture_layers; k++) {
        cache.capture_layer_ids[k] = (int)std::round(
            1.0 + k * (double)(n_layer - 4) / (n_capture_layers - 1));
    }

    return true;
}

void free_gemma4_snapshot(Gemma4Snapshot & s) {
    if (s.buf) { ggml_backend_buffer_free(s.buf); s.buf = nullptr; }
    if (s.ctx) { ggml_free(s.ctx); s.ctx = nullptr; }
    s.k_snap.clear(); s.v_snap.clear();
    s.feat_snap = nullptr;
    s.feat_cap  = 0;
    s.cur_pos   = 0;
    s.last_tok  = -1;
}

}  // namespace luce::common
