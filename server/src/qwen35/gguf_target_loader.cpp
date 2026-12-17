// Loads Qwen3.5-27B qwen35 hybrid from a GGUF file on disk into a ggml
// context on the CUDA backend.
//
// The file is expected to use arch "qwen35" (NOT plain "qwen3"). See
// unsloth/Qwen3.5-27B-GGUF or ddh0/Qwen3.5-GGUF for reference.
//
// Tensor naming convention (from real inspection of ddh0's Qwen3.5-27B-4.71.gguf):
//
//   Top-level:
//     token_embd.weight              [hidden, vocab]
//     output_norm.weight             [hidden]                  F32
//     output.weight                  [hidden, vocab]           Q6_K (lm_head)
//
//   Per layer blk.<i> (full-attention layers, i.e. i % 4 == 3):
//     attn_norm.weight               [hidden]                  F32
//     post_attention_norm.weight     [hidden]                  F32
//     attn_q.weight                  [hidden, 2*q_dim]         Q4_K   (Q || gate packed)
//     attn_k.weight                  [hidden, kv_dim]          Q8_0
//     attn_v.weight                  [hidden, kv_dim]          Q8_0
//     attn_output.weight             [q_dim,  hidden]          Q5_K
//     attn_q_norm.weight             [head_dim]                F32
//     attn_k_norm.weight             [head_dim]                F32
//     ffn_gate.weight                [hidden, intermediate]    IQ4_XS
//     ffn_up.weight                  [hidden, intermediate]    IQ4_XS
//     ffn_down.weight                [intermediate, hidden]    IQ4_XS
//
//   Per layer blk.<i> (Gated DeltaNet layers, i.e. i % 4 != 3):
//     attn_norm.weight               [hidden]                  F32
//     post_attention_norm.weight     [hidden]                  F32
//     attn_qkv.weight                [hidden, 10240]           Q5_K   (q/k/v/beta fused)
//     attn_gate.weight               [hidden, inner=6144]      Q5_K   (z projection)
//     ssm_conv1d.weight              [inner, 4]                F32
//     ssm_a                          [dt_rank=48]              F32
//     ssm_alpha.weight               [dt_rank, hidden]         F32
//     ssm_beta.weight                [dt_rank, hidden]         F32
//     ssm_dt.bias                    [dt_rank]                 F32
//     ssm_norm.weight                [state=128]               F32
//     ssm_out.weight                 [inner, hidden]           Q5_K
//     ffn_gate/up/down              (same as full-attn)
//
// This loader reads the file via ggml's built-in GGUF API, which returns a
// ggml_context pre-populated with tensors. We then wire that context onto
// the CUDA backend (via ggml_backend_alloc_ctx_tensors) and copy each
// tensor's bytes from the mmap'd file.

#include "internal.h"
#include "qwen35_image_prompt.h"
#include "common/derived_scalars.h"
#include "common/gguf_inspect.h"
#include "common/lora.h"
#include "common/layer_split_utils.h"
#include "common/gguf_mmap.h"
#include "common/parallel_upload.h"
#include "common/tensor_file_reader.h"
#include "common/gguf_bounds.h"
#include "glue_fusions.h"

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace luce::common {

// CpuEmbedder destructor + reset() + embed()
void CpuEmbedder::reset() {
#if defined(_WIN32)
    if (mmap_addr)                          UnmapViewOfFile(mmap_addr);
    if (mmap_hmap)                          CloseHandle(mmap_hmap);
    if (mmap_hfile != INVALID_HANDLE_VALUE) CloseHandle(mmap_hfile);
    mmap_hfile = INVALID_HANDLE_VALUE;
    mmap_hmap  = nullptr;
#else
    if (mmap_addr) ::munmap(mmap_addr, mmap_len);
    if (mmap_fd >= 0) ::close(mmap_fd);
    mmap_fd = -1;
#endif
    mmap_addr = nullptr;
    mmap_len  = 0;
    tok_embd_bytes = nullptr;
    tok_embd_type  = GGML_TYPE_COUNT;
    n_embd    = 0;
    n_vocab   = 0;
    row_bytes = 0;
    tok_embd_owned.clear();
    tok_embd_source_id = {};
    tok_embd_source_offset = 0;
}

CpuEmbedder::~CpuEmbedder() {
    reset();
}

bool CpuEmbedder::embed(const int32_t * ids, int n, float * out_f32) const {
    if (!tok_embd_bytes || tok_embd_type == GGML_TYPE_COUNT) return false;
    const ggml_type_traits * tr = ggml_get_type_traits(tok_embd_type);
    if (!tr || !tr->to_float) return false;
    for (int i = 0; i < n; i++) {
        int32_t id = ids[i];
        if (id < 0 || id >= n_vocab) return false;
        const uint8_t * row = tok_embd_bytes + (size_t)id * row_bytes;
        tr->to_float(row, out_f32 + (size_t)i * n_embd, n_embd);
    }
    return true;
}

namespace {

// Required uint32 metadata key → bound check. Aborts load on mismatch.
bool expect_u32(const gguf_context * g, const char * key, uint32_t expected, std::string & err) {
    int64_t id = gguf_find_key(g, key);
    if (id < 0) { err = std::string("missing gguf key: ") + key; return false; }
    uint32_t v = gguf_get_val_u32(g, id);
    if (v != expected) {
        char b[256];
        std::snprintf(b, sizeof(b), "gguf key %s=%u expected %u", key, v, expected);
        err = b;
        return false;
    }
    return true;
}

int32_t get_i32_or(const gguf_context * g, const char * key, int32_t fallback) {
    int64_t id = gguf_find_key(g, key);
    if (id < 0) return fallback;
    return gguf_get_val_i32(g, id);
}

// Id of the vocabulary entry spelled exactly `text`, or -1. Searched from the
// end, where the added special tokens live.
static int32_t find_token_id(const gguf_context * g, const char * text) {
    const int64_t key = gguf_find_key(g, "tokenizer.ggml.tokens");
    if (key < 0 || gguf_get_kv_type(g, key) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(g, key) != GGUF_TYPE_STRING) return -1;
    for (size_t i = gguf_get_arr_n(g, key); i-- > 0;) {
        if (std::strcmp(gguf_get_arr_str(g, key, i), text) == 0) return (int32_t) i;
    }
    return -1;
}

uint32_t get_u32_or(const gguf_context * g, const char * key, uint32_t fallback) {
    int64_t id = gguf_find_key(g, key);
    if (id < 0) return fallback;
    return gguf_get_val_u32(g, id);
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
    long v = std::strtol(p, &end, 10);
    if (!end || *end != '.' || v < 0 || v > INT32_MAX) return false;
    layer_id = (int)v;
    return true;
}

static bool is_expert_tensor_name(const char * name) {
    // Expert tensor names: blk.N.ffn_gate_exps.weight, blk.N.ffn_up_exps.weight,
    // blk.N.ffn_down_exps.weight, blk.N.ffn_gate_up_exps.weight
    const char * dot = std::strrchr(name, '.');
    if (!dot) return false;
    // Check suffix before ".weight"
    const char * second_dot = dot - 1;
    while (second_dot > name && *second_dot != '.') --second_dot;
    if (second_dot <= name) return false;
    size_t len = (size_t)(dot - second_dot - 1);
    const char * base = second_dot + 1;
    return (len == 13 && std::strncmp(base, "ffn_gate_exps", 13) == 0) ||
           (len == 11 && std::strncmp(base, "ffn_up_exps", 11) == 0) ||
           (len == 13 && std::strncmp(base, "ffn_down_exps", 13) == 0) ||
           (len == 16 && std::strncmp(base, "ffn_gate_up_exps", 16) == 0);
}

static bool should_load_target_tensor(const char * name,
                                      int layer_begin,
                                      int layer_end,
                                      bool load_output,
                                      bool load_lm_head,
                                      bool skip_expert_tensors = false) {
    if (std::strcmp(name, "token_embd.weight") == 0) return false;
    if (std::strcmp(name, "output_norm.weight") == 0) return load_output;
    if (std::strcmp(name, "output.weight") == 0) return load_output && load_lm_head;
    int layer_id = -1;
    if (parse_block_tensor_name(name, layer_id)) {
        if (layer_id < layer_begin || layer_id >= layer_end) return false;
        if (skip_expert_tensors && is_expert_tensor_name(name)) return false;
        return true;
    }
    return false;
}

static bool validate_embedded_nextn_blocks(const gguf_context * gctx,
                                           uint32_t target_layer_count,
                                           uint32_t block_count,
                                           std::string & err) {
    if (target_layer_count == block_count) return true;

    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    for (uint32_t il = target_layer_count; il < block_count; ++il) {
        const std::string prefix = "blk." + std::to_string(il) + ".nextn.";
        bool found_nextn_tensor = false;
        for (int64_t tid = 0; tid < n_tensors; ++tid) {
            const char * name = gguf_get_tensor_name(gctx, tid);
            if (name && std::strncmp(name, prefix.c_str(), prefix.size()) == 0) {
                found_nextn_tensor = true;
                break;
            }
        }
        if (!found_nextn_tensor) {
            char buf[256];
            std::snprintf(
                buf, sizeof(buf),
                "GGUF declares embedded NextN block %u but has no tensor with prefix '%s'",
                il, prefix.c_str());
            err = buf;
            return false;
        }
    }
    return true;
}

struct TargetTensorAlloc {
    ggml_tensor * tensor = nullptr;
    size_t file_offset = 0;
    size_t file_size = 0;
    size_t buffer_offset = 0;
};

float get_f32_or(const gguf_context * g, const char * key, float fallback) {
    int64_t id = gguf_find_key(g, key);
    if (id < 0) return fallback;
    return gguf_get_val_f32(g, id);
}

int read_target_layer_scales(const gguf_context * gctx,
                             const uint8_t * file_bytes,
                             size_t file_len,
                             size_t data_start,
                             TargetWeights & out) {
    if (!gctx || !file_bytes || file_len == 0) return 0;

    auto read_scale = [&](int il, const char * base) -> float {
        char sname[128];
        // Try "base.scale" first (LibertAI), then "base.weight.scale" (heretic).
        std::snprintf(sname, sizeof(sname), "blk.%d.%s.scale", il, base);
        int64_t stid = gguf_find_tensor(gctx, sname);
        if (stid < 0) {
            std::snprintf(sname, sizeof(sname), "blk.%d.%s.weight.scale", il, base);
            stid = gguf_find_tensor(gctx, sname);
        }
        if (stid < 0) return 1.0f;
        const size_t srel = gguf_get_tensor_offset(gctx, stid);
        if (!gguf_tensor_in_file(data_start, srel, sizeof(float), file_len)) return 1.0f;
        float val;
        std::memcpy(&val, file_bytes + data_start + srel, sizeof(float));
        return val;
    };

    int n_scales = 0;
    for (int il = 0; il < out.n_layer; il++) {
        TargetLayer & L = out.layers[(size_t)il];
        L.w_gate_s     = read_scale(il, "ffn_gate");
        L.w_up_s       = read_scale(il, "ffn_up");
        L.w_down_s     = read_scale(il, "ffn_down");
        L.wq_s         = read_scale(il, "attn_q");
        L.wk_s         = read_scale(il, "attn_k");
        L.wv_s         = read_scale(il, "attn_v");
        L.wo_s         = read_scale(il, "attn_output");
        L.wqkv_s       = read_scale(il, "attn_qkv");
        L.wqkv_gate_s  = read_scale(il, "attn_gate");
        L.ssm_beta_s   = read_scale(il, "ssm_beta");
        L.ssm_alpha_s  = read_scale(il, "ssm_alpha");
        L.ssm_out_s    = read_scale(il, "ssm_out");
        L.ffn_gate_inp_s       = read_scale(il, "ffn_gate_inp");
        L.ffn_gate_exps_s      = read_scale(il, "ffn_gate_exps");
        L.ffn_up_exps_s        = read_scale(il, "ffn_up_exps");
        L.ffn_down_exps_s      = read_scale(il, "ffn_down_exps");
        L.ffn_gate_up_exps_s   = read_scale(il, "ffn_gate_up_exps");
        L.ffn_gate_inp_shexp_s = read_scale(il, "ffn_gate_inp_shexp");
        L.ffn_gate_shexp_s     = read_scale(il, "ffn_gate_shexp");
        L.ffn_up_shexp_s       = read_scale(il, "ffn_up_shexp");
        L.ffn_down_shexp_s     = read_scale(il, "ffn_down_shexp");

        auto count_s = [&](float s) { if (s != 1.0f) n_scales++; };
        count_s(L.w_gate_s);   count_s(L.w_up_s);   count_s(L.w_down_s);
        count_s(L.wq_s);      count_s(L.wk_s);      count_s(L.wv_s);
        count_s(L.wo_s);      count_s(L.wqkv_s);    count_s(L.wqkv_gate_s);
        count_s(L.ssm_beta_s); count_s(L.ssm_alpha_s); count_s(L.ssm_out_s);
        count_s(L.ffn_gate_inp_s); count_s(L.ffn_gate_exps_s);
        count_s(L.ffn_up_exps_s); count_s(L.ffn_down_exps_s);
        count_s(L.ffn_gate_up_exps_s); count_s(L.ffn_gate_inp_shexp_s);
        count_s(L.ffn_gate_shexp_s); count_s(L.ffn_up_shexp_s);
        count_s(L.ffn_down_shexp_s);
    }

    return n_scales;
}

bool verify_target_derived_scalars(const TargetWeights & out, std::string & err) {
    // Structural defense: derive head_dim / n_head / n_head_kv from weight
    // tensor shapes and assert against GGUF-declared metadata.
    // Uses the first full-attention layer; deltanet layers don't carry wq/wk.
    // wq packs Q+gate: ne[1] = n_head * n_embd_head_k * 2.
    // wk: ne[1] = n_head_kv * n_embd_head_k.  wq: ne[0] = n_embd.
    const int fa_il = out.full_attention_interval - 1;
    if (fa_il < 0 || fa_il >= out.n_layer) {
        return true;
    }
    const TargetLayer & fa = out.layers[(size_t)fa_il];
    if (!fa.wq || !fa.wk) {
        return true;
    }
    const int64_t exp_q_dim  = (int64_t)out.n_head    * out.n_embd_head_k * 2;
    const int64_t exp_kv_dim = (int64_t)out.n_head_kv * out.n_embd_head_k;
    const int64_t exp_n_embd = (int64_t)out.n_embd;
    char tag[16];
    std::snprintf(tag, sizeof(tag), "blk.%d", fa_il);
    return luce::common::verify_derived_scalars(
        fa.wq->ne[1], fa.wk->ne[1], fa.wq->ne[0],
        exp_q_dim, exp_kv_dim, exp_n_embd,
        tag, err);
}
} // namespace

std::vector<int> derive_capture_layer_ids(int n_layer, int n_capture) {
    if (n_capture <= 0) return {};
    const int step = n_capture > 1 ? std::max(0, (n_layer - 2) / (n_capture - 1)) : 0;
    std::vector<int> ids((size_t)n_capture);
    for (int k = 0; k < n_capture; k++) ids[(size_t)k] = 1 + k * step;
    return ids;
}

bool resolve_drafter_capture_layers(const DraftWeights & dw, TargetWeights & w,
                                    std::string & err) {
    const int n = dw.n_target_layers;
    if (n == 0) return true;   // the drafter does not say: keep the target's
    if (n < 0) {
        err = "drafter target-layer count " + std::to_string(n) + " is invalid";
        return false;
    }
    if (!dw.capture_layer_ids.empty() && (int)dw.capture_layer_ids.size() != n) {
        err = "drafter target_layer_ids has " +
              std::to_string(dw.capture_layer_ids.size()) +
              " entries but its fc reads " + std::to_string(n) + " layers";
        return false;
    }
    std::vector<int> ids = dw.capture_layer_ids.empty()
        ? derive_capture_layer_ids(w.n_layer, n)
        : dw.capture_layer_ids;
    for (size_t k = 0; k < ids.size(); k++) {
        if (ids[k] < 0 || ids[k] >= w.n_layer) {
            err = "drafter target layer " + std::to_string(ids[k]) +
                  " is outside the " + std::to_string(w.n_layer) + "-layer target";
            return false;
        }
        if (k > 0 && ids[k] <= ids[k - 1]) {
            err = "drafter target layers are not increasing (" +
                  std::to_string(n) + " layers in a " +
                  std::to_string(w.n_layer) + "-layer target)";
            return false;
        }
    }
    w.n_capture_layers = n;
    w.capture_layer_ids = std::move(ids);
    return true;
}

bool load_target_gguf(const std::string & path,
                      ggml_backend_t       backend,
                      TargetWeights &      out) {
    TargetLoadPlan plan;
    return load_target_gguf_partial(path, backend, plan, out);
}

bool load_target_gguf_partial(const std::string & path,
                              ggml_backend_t       backend,
                              const TargetLoadPlan & plan_in,
                              TargetWeights &      out) {

    // ── 1. Parse metadata + create a ggml_context holding tensor descriptors ─
    ggml_context * meta_ctx = nullptr;
    gguf_init_params gip{};
    gip.no_alloc = true;
    gip.ctx      = &meta_ctx;
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gip);
    if (!gctx) {
        set_last_error("gguf_init_from_file failed: " + path);
        return false;
    }

    // Validate arch + the dimensions we hardcode everywhere.
    std::string arch_str;
    bool is_moe = false;
    {
        int64_t arch_id = gguf_find_key(gctx, "general.architecture");
        if (arch_id < 0) {
            set_last_error("missing general.architecture");
            gguf_free(gctx);
            return false;
        }
        const char * arch = gguf_get_val_str(gctx, arch_id);
        arch_str = arch ? arch : "";
        is_moe = arch_str == "qwen35moe";
        if (arch_str != "qwen35" && arch_str != "qwen35moe") {
            set_last_error(std::string("unexpected arch: ") + arch_str +
                           " (expected qwen35 or qwen35moe)");
            gguf_free(gctx);
            return false;
        }
    }

    std::string err;
    auto key = [&](const char * suffix) {
        return arch_str + "." + suffix;
    };

    const uint32_t n_embd  = get_u32_or(gctx, key("embedding_length").c_str(), 0);
    const uint32_t n_ff    = get_u32_or(gctx, key("feed_forward_length").c_str(), 0);
    const uint32_t block_count = get_u32_or(gctx, key("block_count").c_str(), 0);
    const uint32_t nextn_predict_layers =
        get_u32_or(gctx, key("nextn_predict_layers").c_str(), 0);
    uint32_t n_layer = 0;
    if (!derive_effective_target_layer_count(
            arch_str, block_count, nextn_predict_layers, n_layer, err)) {
        set_last_error("invalid target layer metadata: " + err);
        ggml_free(meta_ctx);
        gguf_free(gctx);
        return false;
    }
    if (!validate_embedded_nextn_blocks(gctx, n_layer, block_count, err)) {
        set_last_error(err);
        ggml_free(meta_ctx);
        gguf_free(gctx);
        return false;
    }
    if (nextn_predict_layers > 0) {
        std::fprintf(
            stderr,
            "[loader] ignoring %u embedded NextN/MTP block%s: "
            "target_layers=%u total_blocks=%u\n",
            nextn_predict_layers,
            nextn_predict_layers == 1 ? "" : "s",
            n_layer, block_count);
    }
    const uint32_t n_head  = get_u32_or(gctx, key("attention.head_count").c_str(), 0);
    const uint32_t n_headkv= get_u32_or(gctx, key("attention.head_count_kv").c_str(), 0);
    const uint32_t kl      = get_u32_or(gctx, key("attention.key_length").c_str(), 0);
    const uint32_t vl      = get_u32_or(gctx, key("attention.value_length").c_str(), 0);
    const uint32_t fai     = get_u32_or(gctx, key("full_attention_interval").c_str(), 0);
    const uint32_t ssm_conv  = get_u32_or(gctx, key("ssm.conv_kernel").c_str(), 0);
    const uint32_t ssm_inner = get_u32_or(gctx, key("ssm.inner_size").c_str(), 0);
    const uint32_t ssm_state = get_u32_or(gctx, key("ssm.state_size").c_str(), 0);
    const uint32_t ssm_dt    = get_u32_or(gctx, key("ssm.time_step_rank").c_str(), 0);
    const uint32_t ssm_grp   = get_u32_or(gctx, key("ssm.group_count").c_str(), 0);
    const uint32_t n_ff_exp   = is_moe ? get_u32_or(gctx, key("expert_feed_forward_length").c_str(), 0) : 0;
    const uint32_t n_ff_shexp = is_moe ? get_u32_or(gctx, key("expert_shared_feed_forward_length").c_str(), 0) : 0;
    const uint32_t n_expert   = is_moe ? get_u32_or(gctx, key("expert_count").c_str(), 0) : 0;
    const uint32_t n_expert_used = is_moe ? get_u32_or(gctx, key("expert_used_count").c_str(), 0) : 0;
    const uint32_t expert_gating_func =
        is_moe ? get_u32_or(gctx, key("expert_gating_func").c_str(), 1) : 1;
    const float expert_weights_scale =
        is_moe ? get_f32_or(gctx, key("expert_weights_scale").c_str(), 1.0f) : 1.0f;

    const bool invalid_common =
        n_embd == 0 || n_layer == 0 || n_head == 0 || n_headkv == 0 ||
        kl == 0 || vl == 0 || fai == 0 ||
        ssm_conv == 0 || ssm_inner == 0 || ssm_state == 0 ||
        ssm_dt == 0 || ssm_grp == 0 || ssm_inner % ssm_dt != 0;
    const bool invalid_dense = !is_moe && n_ff == 0;
    const bool invalid_moe = is_moe && (n_ff_exp == 0 || n_ff_shexp == 0 ||
                                        n_expert == 0 || n_expert_used == 0);

    if (invalid_common || invalid_dense || invalid_moe) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "invalid %s hparams: n_embd=%u n_layer=%u block_count=%u "
            "nextn=%u n_head=%u n_head_kv=%u "
            "kl=%u vl=%u n_ff=%u n_ff_exp=%u n_ff_shexp=%u n_expert=%u used=%u "
            "fai=%u ssm{conv=%u inner=%u state=%u dt=%u grp=%u}",
            arch_str.c_str(), n_embd, n_layer, block_count,
            nextn_predict_layers, n_head, n_headkv, kl, vl, n_ff,
            n_ff_exp, n_ff_shexp, n_expert, n_expert_used,
            fai, ssm_conv, ssm_inner, ssm_state, ssm_dt, ssm_grp);
            set_last_error(buf);
            gguf_free(gctx);
            return false;
    }

    // Structural invariants required by the graph builder.
    if (kl != vl) {
        set_last_error("key_length != value_length not supported");
        gguf_free(gctx); return false;
    }
    if (n_layer % fai != 0) {
        char buf[128];
        std::snprintf(
            buf, sizeof(buf),
            "target_layer_count=%u not divisible by full_attention_interval=%u "
            "(block_count=%u nextn_predict_layers=%u)",
            n_layer, fai, block_count, nextn_predict_layers);
        set_last_error(buf);
        gguf_free(gctx); return false;
    }

    // rope dimension_sections (array of 4 uint32)
    int rope_sections[4] = {0, 0, 0, 0};
    {
        std::string rope_sections_key = key("rope.dimension_sections");
        int64_t rid = gguf_find_key(gctx, rope_sections_key.c_str());
        if (rid < 0) {
            set_last_error("missing rope.dimension_sections");
            gguf_free(gctx); return false;
        }
        size_t n = gguf_get_arr_n(gctx, rid);
        if (n < 4) {
            set_last_error("qwen35.rope.dimension_sections has < 4 entries");
            gguf_free(gctx); return false;
        }
        const int32_t * arr = (const int32_t *)gguf_get_arr_data(gctx, rid);
        for (int k = 0; k < 4; k++) rope_sections[k] = arr[k];
    }

    // Validate rope_sections against head_dim. n_rot = 2 * sum(sections) is
    // the number of dims rotated by ggml_rope_multi; it must be even, > 0,
    // and ≤ head_dim, otherwise rope reads/writes out of bounds.
    {
        long sum = 0;
        for (int k = 0; k < 4; k++) {
            if (rope_sections[k] < 0) {
                char buf[160];
                std::snprintf(buf, sizeof(buf),
                    "rope_sections[%d]=%d is negative", k, rope_sections[k]);
                set_last_error(buf);
                gguf_free(gctx); return false;
            }
            sum += rope_sections[k];
        }
        const long n_rot = 2 * sum;
        if (n_rot <= 0 || n_rot > (long)kl) {
            char buf[200];
            std::snprintf(buf, sizeof(buf),
                "rope_sections {%d,%d,%d,%d} → n_rot=%ld invalid for head_dim=%u",
                rope_sections[0], rope_sections[1], rope_sections[2], rope_sections[3],
                n_rot, kl);
            set_last_error(buf);
            gguf_free(gctx); return false;
        }
    }

    TargetLoadPlan plan = plan_in;
    if (plan.layer_begin < 0) plan.layer_begin = 0;
    if (plan.layer_end < 0) plan.layer_end = (int)n_layer;
    if (plan.layer_begin > plan.layer_end ||
        plan.layer_end > (int)n_layer) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
            "invalid target load layer range [%d,%d) for n_layer=%u",
            plan.layer_begin, plan.layer_end, n_layer);
        set_last_error(buf);
        gguf_free(gctx);
        return false;
    }

    out.ctx     = meta_ctx;
    out.backend = backend;
    out.n_layer = (int)n_layer;
    out.n_embd  = (int)n_embd;
    out.n_ff    = (int)(n_ff ? n_ff : (n_ff_shexp ? n_ff_shexp : n_ff_exp));
    out.n_ff_exp = (int)n_ff_exp;
    out.n_ff_shexp = (int)n_ff_shexp;
    out.n_expert = (int)n_expert;
    out.n_expert_used = (int)n_expert_used;
    out.n_head  = (int)n_head;
    out.n_head_kv = (int)n_headkv;
    out.n_embd_head_k = (int)kl;
    out.n_embd_head_v = (int)vl;
    out.full_attention_interval = (int)fai;
    for (int k = 0; k < 4; k++) out.rope_sections[k] = rope_sections[k];
    out.ssm_d_conv = (int)ssm_conv;
    out.ssm_d_inner= (int)ssm_inner;
    out.ssm_d_state= (int)ssm_state;
    out.ssm_dt_rank= (int)ssm_dt;
    out.ssm_n_group= (int)ssm_grp;
    out.rope_dimension_count = (int)get_u32_or(gctx, key("rope.dimension_count").c_str(), 64);
    out.rope_theta = get_f32_or(gctx, key("rope.freq_base").c_str(), 10000000.0f);
    out.rms_eps = get_f32_or(gctx, key("attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    out.expert_gating_func = (int)expert_gating_func;
    out.expert_weights_scale = expert_weights_scale;
    out.is_moe = is_moe;

    // EOS token ids from GGUF tokenizer metadata (stored as UINT32 by the
    // GGUF spec; we use the u32 helper and cast). UINT32_MAX is the
    // missing-key sentinel and maps to int32_t -1, which the runtime EOS
    // check rejects via the `>= 0` guard.
    {
        const uint32_t kEosKeyMissing = 0xFFFFFFFFu;
        const uint32_t raw_eos      = get_u32_or(gctx, "tokenizer.ggml.eos_token_id", kEosKeyMissing);
        const uint32_t raw_eos_chat = get_u32_or(gctx, "tokenizer.ggml.eot_token_id", kEosKeyMissing);
        out.eos_id      = (raw_eos      == kEosKeyMissing) ? -1 : (int32_t)raw_eos;
        out.eos_chat_id = (raw_eos_chat == kEosKeyMissing) ? -1 : (int32_t)raw_eos_chat;
        std::printf("[loader] eos_id=%d eos_chat_id=%d\n", out.eos_id, out.eos_chat_id);
    }
    out.image_pad_id = find_token_id(gctx, QWEN35_IMAGE_PAD_TOKEN);
    out.im_start_id  = find_token_id(gctx, "<|im_start|>");
    out.assistant_id = find_token_id(gctx, "assistant");
    out.newline_id   = find_token_id(gctx, "\xC4\x8A");   // byte-level BPE "\n"
    out.user_id      = find_token_id(gctx, "user");
    out.system_id    = find_token_id(gctx, "system");
    out.im_end_id    = find_token_id(gctx, "<|im_end|>");
    out.tool_response_id = find_token_id(gctx, "<tool_response>");

    // Capture layer IDs: evenly spaced through the target layers. A drafter
    // with its own layers replaces them after it loads.
    out.capture_layer_ids = derive_capture_layer_ids((int)n_layer, out.n_capture_layers);

    out.layers.assign((size_t)n_layer, TargetLayer{});

    // ── 2. Wire our layer pointers to tensors inside meta_ctx ─────────
    auto g = [&](const char * name) -> ggml_tensor * {
        return ggml_get_tensor(meta_ctx, name);
    };
    out.tok_embd = g("token_embd.weight");
    out.out_norm = g("output_norm.weight");
    out.output   = plan.load_lm_head ? g("output.weight") : nullptr;
    // Tied-embedding exports omit output.weight; that is only fatal when the
    // load plan needs the lm_head (the PFlash drafter never computes logits).
    if (!out.tok_embd || !out.out_norm || (!out.output && plan.load_output && plan.load_lm_head)) {
        set_last_error("missing top-level tensors (token_embd/output_norm/output)");
        gguf_free(gctx);
        return false;
    }
    out.n_vocab = (int)out.tok_embd->ne[1];

    for (int il = 0; il < (int)n_layer; il++) {
        char name[128];
        auto fnd = [&](const char * suffix) -> ggml_tensor * {
            std::snprintf(name, sizeof(name), "blk.%d.%s", il, suffix);
            return ggml_get_tensor(meta_ctx, name);
        };
        TargetLayer & L = out.layers[il];

        // Always-present tensors
        L.attn_norm      = fnd("attn_norm.weight");
        L.attn_post_norm = fnd("post_attention_norm.weight");
        if (!L.attn_norm || !L.attn_post_norm) {
            char b[128];
            std::snprintf(b, sizeof(b), "layer %d: missing shared norm tensor", il);
            set_last_error(b);
            gguf_free(gctx);
            return false;
        }
        if (is_moe) {
            L.ffn_gate_inp       = fnd("ffn_gate_inp.weight");
            L.ffn_gate_exps      = fnd("ffn_gate_exps.weight");
            L.ffn_up_exps        = fnd("ffn_up_exps.weight");
            L.ffn_down_exps      = fnd("ffn_down_exps.weight");
            L.ffn_gate_up_exps   = fnd("ffn_gate_up_exps.weight");
            L.ffn_gate_inp_shexp = fnd("ffn_gate_inp_shexp.weight");
            L.ffn_gate_shexp     = fnd("ffn_gate_shexp.weight");
            L.ffn_up_shexp       = fnd("ffn_up_shexp.weight");
            L.ffn_down_shexp     = fnd("ffn_down_shexp.weight");
        } else {
            L.w_gate = fnd("ffn_gate.weight");
            L.w_up   = fnd("ffn_up.weight");
            L.w_down = fnd("ffn_down.weight");
            if (!L.w_gate || !L.w_up || !L.w_down) {
                char b[128];
                std::snprintf(b, sizeof(b), "layer %d: missing dense FFN tensor", il);
                set_last_error(b);
                gguf_free(gctx);
                return false;
            }
        }

        // Full-attention tensors (only on layers where (il+1)%fai == 0,
        // i.e. il%4 == 3 for fai=4). May be null on deltanet layers.
        L.wq     = fnd("attn_q.weight");
        L.wk     = fnd("attn_k.weight");
        L.wv     = fnd("attn_v.weight");
        L.wo     = fnd("attn_output.weight");
        L.q_norm = fnd("attn_q_norm.weight");
        L.k_norm = fnd("attn_k_norm.weight");

        // Gated DeltaNet tensors (null on full-attention layers)
        L.wqkv         = fnd("attn_qkv.weight");
        L.wqkv_gate    = fnd("attn_gate.weight");
        L.ssm_conv1d   = fnd("ssm_conv1d.weight");
        L.ssm_beta     = fnd("ssm_beta.weight");
        L.ssm_alpha    = fnd("ssm_alpha.weight");
        L.ssm_a        = fnd("ssm_a");
        L.ssm_dt_bias  = fnd("ssm_dt.bias");
        L.ssm_norm     = fnd("ssm_norm.weight");
        L.ssm_out      = fnd("ssm_out.weight");

        // NVFP4 per-tensor weight scales are read after the mmap is loaded (below).

        // Sanity: each layer must be EITHER full-attn OR deltanet, not both, not neither.
        const bool has_attn = L.wq && L.wk && L.wv && L.wo && L.q_norm && L.k_norm;
        const bool has_ssm  = L.wqkv && L.wqkv_gate && L.ssm_conv1d && L.ssm_out;
        const bool is_full_attn_layer = (((il + 1) % out.full_attention_interval) == 0);
        if (is_full_attn_layer && !has_attn) {
            char b[128];
            std::snprintf(b, sizeof(b), "layer %d expected full-attn, missing tensors", il);
            set_last_error(b);
            gguf_free(gctx);
            return false;
        }
        if (!is_full_attn_layer && !has_ssm) {
            char b[128];
            std::snprintf(b, sizeof(b), "layer %d expected deltanet, missing tensors", il);
            set_last_error(b);
            gguf_free(gctx);
            return false;
        }
        if (is_moe) {
            const bool has_routed =
                L.ffn_gate_inp && L.ffn_down_exps &&
                (L.ffn_gate_up_exps || (L.ffn_gate_exps && L.ffn_up_exps));
            const bool has_shared_core =
                L.ffn_gate_shexp && L.ffn_up_shexp && L.ffn_down_shexp;
            const bool has_shared_partial =
                (L.ffn_gate_shexp || L.ffn_up_shexp || L.ffn_down_shexp) && !has_shared_core;
            if (!has_routed || has_shared_partial) {
                char b[160];
                std::snprintf(b, sizeof(b), "layer %d expected moe FFN tensors", il);
                set_last_error(b);
                gguf_free(gctx);
                return false;
            }
        }
    }

    // 3. Allocate CUDA buffer only for the selected target tensors.
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    std::vector<TargetTensorAlloc> allocs;
    size_t alloc_total = 0;
    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    for (int64_t tid = 0; tid < n_tensors; tid++) {
        const char * tname = gguf_get_tensor_name(gctx, tid);
        ggml_tensor * t = ggml_get_tensor(meta_ctx, tname);
        if (!t || !should_load_target_tensor(tname, plan.layer_begin, plan.layer_end, plan.load_output, plan.load_lm_head, plan.skip_expert_tensors)) {
            continue;
        }
        TargetTensorAlloc a;
        a.tensor = t;
        a.file_offset = gguf_get_data_offset(gctx) + gguf_get_tensor_offset(gctx, tid);
        a.file_size = gguf_get_tensor_size(gctx, tid);
        allocs.push_back(a);
    }

    // Stacked projections: place each (first, second) pair back to back in the
    // weight buffer so one alias tensor spanning both rows serves a single
    // GEMV. Only for the plain single-buffer path (the TP meta allocator
    // places tensors itself) and only when the pair shares type/ne0 and the
    // first tensor's byte size keeps the second one aligned.
    const bool can_stack = !plan.metadata_only && !ggml_backend_buft_is_meta(buft) &&
                           std::getenv("LUCE_QWEN35_NO_STACK") == nullptr;
    // gate|up stack (glue_fusions.h): also place ffn_gate|ffn_up
    // back to back and alias them as one stacked weight.
    const bool gate_up_stack = luce::qwen35::glue::gate_up_stack_on() && can_stack;
    if (can_stack) {
        auto find_alloc = [&](const std::string & name) -> int {
            for (size_t i = 0; i < allocs.size(); i++) {
                if (name == allocs[i].tensor->name) return (int)i;
            }
            return -1;
        };
        // (first, second) suffix pairs; the alias tensor stacks first's rows
        // then second's, so they are emitted in that order whichever member
        // the file lists first.
        static const char * const kPairs[][2] = {
            { ".attn_gate.weight", ".attn_qkv.weight"  },
            { ".ssm_beta.weight",  ".ssm_alpha.weight" },
            { ".ffn_gate.weight",  ".ffn_up.weight"    },   // gate|up stack only
        };
        const size_t n_pairs = gate_up_stack ? 3 : 2;
        std::vector<TargetTensorAlloc> ordered;
        ordered.reserve(allocs.size());
        std::vector<bool> taken(allocs.size(), false);
        for (size_t i = 0; i < allocs.size(); i++) {
            if (taken[i]) continue;
            const std::string name = allocs[i].tensor->name;
            int first = -1, second = -1;
            if (name.rfind("blk.", 0) == 0) {
                for (size_t pi = 0; pi < n_pairs; ++pi) {
                    const auto & pr = kPairs[pi];
                    for (int m = 0; m < 2; m++) {
                        // Exact-suffix match only: a suffix-superset name
                        // (e.g. ".attn_qkv.weight.scale") must not trigger
                        // the pair path, or the tensor would be dropped from
                        // the ordering below.
                        const size_t slen = std::strlen(pr[m]);
                        if (name.size() <= slen ||
                            name.compare(name.size() - slen, slen, pr[m]) != 0) {
                            continue;
                        }
                        const std::string prefix = name.substr(0, name.size() - slen);
                        first  = find_alloc(prefix + pr[0]);
                        second = find_alloc(prefix + pr[1]);
                        break;
                    }
                    if (first >= 0 || second >= 0) break;
                }
            }
            if (first >= 0 && second >= 0 && !taken[(size_t)first] && !taken[(size_t)second] &&
                ((size_t)first == i || (size_t)second == i)) {
                taken[(size_t)first] = taken[(size_t)second] = true;
                ordered.push_back(allocs[(size_t)first]);
                ordered.push_back(allocs[(size_t)second]);
                continue;
            }
            taken[i] = true;
            ordered.push_back(allocs[i]);
        }
        allocs.swap(ordered);
    }
    for (TargetTensorAlloc & a : allocs) {
        alloc_total = align_up_size(alloc_total, alignment);
        a.buffer_offset = alloc_total;
        alloc_total += ggml_backend_buft_get_alloc_size(buft, a.tensor);
    }

    // The generic meta buffer allocator must see all tensors together so it
    // can allocate each device from its actual slices. The legacy loader's
    // monolithic backing buffer would reserve alloc_total on every rank.
    if (!plan.metadata_only && ggml_backend_buft_is_meta(buft)) {
        ggml_init_params tip{};
        tip.mem_size = (allocs.size() + 32) * ggml_tensor_overhead();
        tip.mem_buffer = nullptr;
        tip.no_alloc = true;
        ggml_context * tp_ctx = ggml_init(tip);
        if (!tp_ctx) {
            set_last_error("target TP allocation context init failed");
            gguf_free(gctx);
            return false;
        }

        for (TargetTensorAlloc & a : allocs) {
            ggml_tensor * clone = ggml_dup_tensor(tp_ctx, a.tensor);
            ggml_set_name(clone, a.tensor->name);
            a.tensor = clone;
        }

        auto remap = [&](ggml_tensor *& tensor) {
            if (tensor) tensor = ggml_get_tensor(tp_ctx, tensor->name);
        };
        remap(out.out_norm);
        remap(out.output);
        for (TargetLayer & layer : out.layers) {
            remap(layer.attn_norm);
            remap(layer.attn_post_norm);
            remap(layer.ffn_norm);
            remap(layer.w_gate);
            remap(layer.w_up);
            remap(layer.w_down);
            remap(layer.wq);
            remap(layer.wk);
            remap(layer.wv);
            remap(layer.wo);
            remap(layer.q_norm);
            remap(layer.k_norm);
            remap(layer.wqkv);
            remap(layer.wqkv_gate);
            remap(layer.ssm_conv1d);
            remap(layer.ssm_beta);
            remap(layer.ssm_alpha);
            remap(layer.ssm_a);
            remap(layer.ssm_dt_bias);
            remap(layer.ssm_norm);
            remap(layer.ssm_out);
            remap(layer.ffn_gate_inp);
            remap(layer.ffn_gate_exps);
            remap(layer.ffn_up_exps);
            remap(layer.ffn_down_exps);
            remap(layer.ffn_gate_up_exps);
            remap(layer.ffn_gate_inp_shexp);
            remap(layer.ffn_gate_shexp);
            remap(layer.ffn_up_shexp);
            remap(layer.ffn_down_shexp);
        }

        ggml_free(meta_ctx);
        meta_ctx = tp_ctx;
        out.ctx = tp_ctx;
        out.tok_embd = nullptr;
    }

    auto release_out_buffer = [&]() {
        if (out.buf) {
            ggml_backend_buffer_free(out.buf);
            out.buf = nullptr;
        }
    };
    if (plan.metadata_only) {
        out.buf = nullptr;
    } else if (allocs.empty()) {
        set_last_error("target load plan selected no GPU tensors");
        gguf_free(gctx);
        return false;
    } else if (ggml_backend_buft_is_meta(buft)) {
        out.buf = ggml_backend_alloc_ctx_tensors(out.ctx, backend);
        if (!out.buf) {
            set_last_error("ggml_backend_alloc_ctx_tensors failed (target TP)");
            gguf_free(gctx);
            return false;
        }
        ggml_backend_buffer_set_usage(out.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    } else {
        out.buf = ggml_backend_alloc_buffer(backend, alloc_total);
        if (!out.buf) {
            set_last_error("ggml_backend_alloc_ctx_tensors failed (target)");
            gguf_free(gctx);
            return false;
        }
        ggml_backend_buffer_set_usage(out.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        char * base = (char *)ggml_backend_buffer_get_base(out.buf);
        for (const TargetTensorAlloc & a : allocs) {
            if (ggml_backend_tensor_alloc(out.buf, a.tensor, base + a.buffer_offset) != GGML_STATUS_SUCCESS) {
                set_last_error("ggml_backend_tensor_alloc failed (target)");
                release_out_buffer();
                gguf_free(gctx);
                return false;
            }
        }
        if (can_stack) {
            // Alias tensors over adjacent pairs. They read the same bytes as
            // the two source tensors (no copy, no extra VRAM).
            ggml_init_params sip{};
            sip.mem_size   = ((gate_up_stack ? 3 : 2) * n_layer + 8) * ggml_tensor_overhead();
            sip.mem_buffer = nullptr;
            sip.no_alloc   = true;
            out.stack_ctx = ggml_init(sip);
            int n_stacked = 0;
            int n_gate_up = 0;
            auto make_stack = [&](ggml_tensor * first, ggml_tensor * second,
                                  const char * name) -> ggml_tensor * {
                if (!first || !second || !out.stack_ctx) return nullptr;
                if (first->type != second->type || first->ne[0] != second->ne[0]) return nullptr;
                if (!ggml_is_contiguous(first) || !ggml_is_contiguous(second)) return nullptr;
                const char * f = (const char *)first->data;
                const char * sd = (const char *)second->data;
                if (!f || !sd || sd != f + ggml_nbytes(first)) return nullptr;
                ggml_tensor * st = ggml_new_tensor_2d(out.stack_ctx, first->type,
                                                      first->ne[0], first->ne[1] + second->ne[1]);
                // The alias must not need padding the backend would want to
                // clear past its end (that would scribble on the next tensor).
                if (ggml_backend_buft_get_alloc_size(buft, st) != ggml_nbytes(st)) return nullptr;
                ggml_set_name(st, name);
                if (ggml_backend_tensor_alloc(out.buf, st, first->data) != GGML_STATUS_SUCCESS) {
                    return nullptr;
                }
                n_stacked++;
                return st;
            };
            for (int il = 0; il < (int)n_layer; il++) {
                TargetLayer & L = out.layers[il];
                char nm[96];
                std::snprintf(nm, sizeof(nm), "blk.%d.attn_gate_qkv.stacked", il);
                L.wqkv_z = make_stack(L.wqkv_gate, L.wqkv, nm);
                std::snprintf(nm, sizeof(nm), "blk.%d.ssm_beta_alpha.stacked", il);
                L.ssm_ba = make_stack(L.ssm_beta, L.ssm_alpha, nm);
                // build_swiglu_ffn splits the stack at w_gate's row count,
                // so the two halves must have the same rows.
                if (gate_up_stack && L.w_gate && L.w_up && L.w_gate->ne[1] == L.w_up->ne[1]) {
                    std::snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_up.stacked", il);
                    L.ffn_gate_up = make_stack(L.w_gate, L.w_up, nm);
                    n_gate_up += L.ffn_gate_up != nullptr;
                }
            }
            if (n_stacked > 0) {
                std::fprintf(stderr, "[loader] stacked %d projection pairs (zero-copy aliases)\n", n_stacked);
            }
            if (gate_up_stack) {
                std::fprintf(stderr, "[loader] gate|up stack: %d of %d layers have a "
                             "stacked ffn_gate|ffn_up\n", n_gate_up, (int) n_layer);
            }
        }
    }

    const size_t data_start = gguf_get_data_offset(gctx);

    if (plan.metadata_only) {
#if !defined(_WIN32)
        struct stat st {};
        if (::stat(path.c_str(), &st) != 0 || st.st_size < 0) {
            set_last_error(std::string("stat failed for metadata-only target load: ") + std::strerror(errno));
            gguf_free(gctx);
            return false;
        }
        const size_t file_len = (size_t)st.st_size;
#endif
        for (int64_t tid = 0; tid < n_tensors; tid++) {
            const char * tname = gguf_get_tensor_name(gctx, tid);
            ggml_tensor * t = ggml_get_tensor(meta_ctx, tname);
            if (!t) continue;
            const size_t off = data_start + gguf_get_tensor_offset(gctx, tid);
            const size_t sz  = gguf_get_tensor_size(gctx, tid);
            if (off < data_start || off + sz < off
#if !defined(_WIN32)
                || off + sz > file_len
#endif
            ) {
                set_last_error(std::string("tensor '") + tname + "' has invalid file range");
                gguf_free(gctx);
                return false;
            }
        }
        GgufMmap mm;
        if (!mm.open(path, err)) {
            set_last_error(err);
            gguf_free(gctx);
            return false;
        }
        const int n_scales = read_target_layer_scales(
            gctx, static_cast<const uint8_t *>(mm.data()), mm.size(), data_start, out);
        if (n_scales > 0) {
            std::printf("[loader] read %d NVFP4 per-tensor scale2 values (metadata-only)\n", n_scales);
        }
        if (!verify_target_derived_scalars(out, err)) {
            set_last_error(err);
            gguf_free(gctx);
            return false;
        }
        gguf_free(gctx);
        std::printf("[loader] target metadata-only load: layers=[%d,%d) output=%d tensors=%zu\n",
                    plan.layer_begin, plan.layer_end, (int)plan.load_output, allocs.size());
        return true;
    }

    // ── 4. mmap the file and copy tensor bytes to CUDA ────────────────
    //
    // SKIP uploading token_embd.weight — it stays on CPU for embedding
    // lookup (CUDA get_rows doesn't support k-quants). Its bytes are copied
    // into owned host memory below (step 5), so the mmap is released when this
    // local goes out of scope.
    GgufMmap mm;
    if (!mm.open(path, err)) {
        set_last_error(err);
        release_out_buffer();
        gguf_free(gctx);
        return false;
    }
    const uint8_t * mm_addr = (const uint8_t *)mm.data();
    const size_t    mm_len  = mm.size();

    std::vector<TensorFileSpan> spans;
    std::unordered_map<const ggml_tensor *, std::pair<size_t, size_t>> tensor_file_ranges;
    size_t total = 0;
    size_t tok_embd_off = 0, tok_embd_sz = 0;
    ggml_type tok_embd_type = GGML_TYPE_COUNT;
    for (int64_t tid = 0; tid < n_tensors; tid++) {
        const char * tname = gguf_get_tensor_name(gctx, tid);
        const size_t rel_off = gguf_get_tensor_offset(gctx, tid);
        const size_t off = data_start + rel_off;
        const size_t sz  = gguf_get_tensor_size(gctx, tid);
        if (!gguf_tensor_in_file(data_start, rel_off, sz, mm_len)) {
            set_last_error(gguf_bounds_error("target GGUF", tname,
                ggml_type_name(gguf_get_tensor_type(gctx, tid)),
                data_start, rel_off, sz, mm_len));
            release_out_buffer();
            gguf_free(gctx);
            return false;
        }
        if (std::string(tname) == "token_embd.weight") {
            // Remember offset + size for the CPU embedder; don't upload to GPU.
            tok_embd_off  = off;
            tok_embd_sz   = sz;
            tok_embd_type = gguf_get_tensor_type(gctx, tid);
            continue;
        }
        ggml_tensor * t = ggml_get_tensor(meta_ctx, tname);
        if (!t) continue;
        if (!should_load_target_tensor(tname, plan.layer_begin, plan.layer_end, plan.load_output, plan.load_lm_head, plan.skip_expert_tensors)) {
            continue;
        }
        spans.push_back({t, 0, off, sz});
        tensor_file_ranges[t] = {off, sz};
        total += sz;
    }
    // Overlap cold token_embd.weight read (~521 MiB CPU-only) with GPU weight
    // upload via a host_dst span; on reinstate from the same file identity +
    // offset, reuse the already-owned host copy with zero disk I/O. New reads
    // stage into a local buffer so a failed load never corrupts an existing
    // embedder or invalidates its published pointer.
    const bool tok_embd_reusable =
        tok_embd_off != 0 && tok_embd_type != GGML_TYPE_COUNT && tok_embd_sz > 0 &&
        out.embedder.tok_embd_owned.size() == tok_embd_sz &&
        out.embedder.tok_embd_source_id == mm.identity() &&
        out.embedder.tok_embd_source_offset == tok_embd_off;
    std::vector<uint8_t> staged_tok_embd;
    bool tok_embd_staged = false;
    if (!tok_embd_reusable && tok_embd_off != 0 && tok_embd_type != GGML_TYPE_COUNT &&
        tok_embd_sz > 0 && out.n_vocab > 0) {
        staged_tok_embd.resize(tok_embd_sz);
        tok_embd_staged = true;
        spans.push_back(TensorFileSpan{nullptr, 0, tok_embd_off, tok_embd_sz, staged_tok_embd.data()});
    }
    {
        std::string read_err;
        const FileIdentity mm_id = mm.identity();
        if (!load_tensor_spans(path, mm_addr, mm_len, spans, &read_err, &mm_id)) {
            set_last_error(read_err);
            release_out_buffer();
            if (out.ctx) {
                ggml_free(out.ctx);
                out.ctx = nullptr;
            }
            gguf_free(gctx);
            return false;
        }
    }

    // ── 4b. Read NVFP4 per-tensor weight scales (optional; 1.0 for non-NVFP4).
    //
    // Scale tensors are F32 shape [1] — a single float per matmul weight.
    // We read the value from mmap into host-side floats so the graph builder
    // can use ggml_scale() (compile-time scalar, zero kernel launches) instead
    // of ggml_mul() with a [1]-shaped GPU tensor. The ggml_mul approach adds
    // 768 kernel launches per forward pass and causes catastrophic overhead
    // (~1000ms vs ~30ms) in batched DDTree verify mode.
    //
    // LibertAI convention: "blk.N.ffn_gate.scale"
    // Heretic convention: "blk.N.ffn_gate.weight.scale"
    {
        const int n_scales = read_target_layer_scales(
            gctx, mm_addr, mm_len, data_start, out);
        if (n_scales > 0) {
            std::printf("[loader] read %d NVFP4 per-tensor scale2 values (host-side, using ggml_scale)\n", n_scales);
        }
    }

    gguf_free(gctx);

    if (!verify_target_derived_scalars(out, err)) {
        set_last_error(err);
        release_out_buffer();
        return false;
    }

    // ── Fused raw-gate GDN parameters: per DeltaNet layer one f32 [2*H]
    //    tensor holding [dt_bias | A] so the kernel can apply
    //    sigmoid/softplus itself (src[9] of the GDN op). Skipped for
    //    metadata-only / meta (TP) loads.
    if (!plan.metadata_only && !ggml_backend_buft_is_meta(buft)) {
        int n_gate = 0;
        for (int il = 0; il < (int)n_layer; il++) {
            const TargetLayer & L = out.layers[il];
            if (L.ssm_dt_bias && L.ssm_a && L.ssm_dt_bias->data && L.ssm_a->data &&
                L.ssm_dt_bias->type == GGML_TYPE_F32 && L.ssm_a->type == GGML_TYPE_F32 &&
                ggml_nelements(L.ssm_dt_bias) == ggml_nelements(L.ssm_a)) {
                n_gate++;
            }
        }
        if (n_gate > 0) {
            ggml_init_params gip{};
            gip.mem_size   = (n_gate + 2) * ggml_tensor_overhead();
            gip.mem_buffer = nullptr;
            gip.no_alloc   = true;
            out.gate_ctx = ggml_init(gip);
            if (out.gate_ctx) {
                for (int il = 0; il < (int)n_layer; il++) {
                    TargetLayer & L = out.layers[il];
                    if (!(L.ssm_dt_bias && L.ssm_a && L.ssm_dt_bias->data && L.ssm_a->data &&
                          L.ssm_dt_bias->type == GGML_TYPE_F32 && L.ssm_a->type == GGML_TYPE_F32 &&
                          ggml_nelements(L.ssm_dt_bias) == ggml_nelements(L.ssm_a))) {
                        continue;
                    }
                    const int64_t h = ggml_nelements(L.ssm_a);
                    L.ssm_gate_ba = ggml_new_tensor_1d(out.gate_ctx, GGML_TYPE_F32, 2*h);
                    char nm[96];
                    std::snprintf(nm, sizeof(nm), "blk.%d.ssm_gate_ba", il);
                    ggml_set_name(L.ssm_gate_ba, nm);
                }
                out.gate_buf = ggml_backend_alloc_ctx_tensors(out.gate_ctx, backend);
                if (out.gate_buf) {
                    ggml_backend_buffer_set_usage(out.gate_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    size_t total_floats = 0;
                    for (int il = 0; il < (int)n_layer; il++) {
                        if (out.layers[il].ssm_gate_ba) {
                            total_floats += (size_t)2 * (size_t)ggml_nelements(out.layers[il].ssm_a);
                        }
                    }
                    std::vector<float> host_ba(total_floats);
                    std::vector<UploadPiece> gate_pieces;
                    gate_pieces.reserve((size_t)n_gate);
                    size_t pos = 0;
                    auto read_f32 = [&](ggml_tensor * t, float * dst, size_t count) {
                        const size_t bytes = count * sizeof(float);
                        auto it = tensor_file_ranges.find(t);
                        if (it != tensor_file_ranges.end() && it->second.second >= bytes &&
                            it->second.first + bytes <= mm_len) {
                            std::memcpy(dst, mm_addr + it->second.first, bytes);
                        } else {
                            ggml_backend_tensor_get(t, dst, 0, bytes);
                        }
                    };
                    for (int il = 0; il < (int)n_layer; il++) {
                        TargetLayer & L = out.layers[il];
                        if (!L.ssm_gate_ba) continue;
                        const size_t h = (size_t)ggml_nelements(L.ssm_a);
                        read_f32(L.ssm_dt_bias, host_ba.data() + pos, h);
                        read_f32(L.ssm_a, host_ba.data() + pos + h, h);
                        gate_pieces.push_back(UploadPiece{
                            L.ssm_gate_ba,
                            reinterpret_cast<const uint8_t *>(host_ba.data() + pos),
                            0,
                            2 * h * sizeof(float),
                        });
                        pos += 2 * h;
                    }
                    bool gate_ok = true;
                    upload_pieces(gate_pieces, 0, &gate_ok);
                    if (!gate_ok) {
                        for (int il = 0; il < (int)n_layer; il++) out.layers[il].ssm_gate_ba = nullptr;
                        ggml_backend_buffer_free(out.gate_buf);
                        out.gate_buf = nullptr;
                        ggml_free(out.gate_ctx);
                        out.gate_ctx = nullptr;
                    }
                } else {
                    for (int il = 0; il < (int)n_layer; il++) out.layers[il].ssm_gate_ba = nullptr;
                    ggml_free(out.gate_ctx);
                    out.gate_ctx = nullptr;
                }
            }
        }
    }

    if (tok_embd_off == 0 || tok_embd_type == GGML_TYPE_COUNT) {
        set_last_error("token_embd.weight not found or invalid type");
        release_out_buffer();
        return false;
    }

    // ── 5. Copy token_embd bytes to owned host memory so we do not keep the
    //       entire GGUF mmap resident just for CPU embedding lookup.
    if (out.n_vocab <= 0) {
        set_last_error("invalid n_vocab in GGUF metadata (token embedder cannot be sized)");
        release_out_buffer();
        return false;
    }
    if (!tok_embd_reusable) {
        if (tok_embd_staged) {
            out.embedder.tok_embd_owned = std::move(staged_tok_embd);
        } else {
            out.embedder.tok_embd_owned.resize(tok_embd_sz);
            std::memcpy(out.embedder.tok_embd_owned.data(), mm_addr + tok_embd_off, tok_embd_sz);
        }
        out.embedder.tok_embd_source_id     = mm.identity();
        out.embedder.tok_embd_source_offset = tok_embd_off;
    }
    out.embedder.tok_embd_bytes = out.embedder.tok_embd_owned.data();
    out.embedder.tok_embd_type  = tok_embd_type;
    out.embedder.n_embd         = out.n_embd;
    out.embedder.n_vocab        = out.n_vocab;
    out.embedder.row_bytes      = tok_embd_sz / (size_t)out.n_vocab;

    // Stash the total for callers that want to print it
    char summary[192];
    std::snprintf(summary, sizeof(summary),
        "target loaded: layers [%d,%d) output=%d, %zu tensors on GPU %.2f GiB, tok_embd %.0f MiB CPU-only (%s)",
        plan.layer_begin, plan.layer_end, (int)plan.load_output, allocs.size(),
        total / (1024.0 * 1024.0 * 1024.0),
        tok_embd_sz / (1024.0 * 1024.0), ggml_type_name(tok_embd_type));
    set_last_error(summary);

    return true;
}

void free_target_weights(TargetWeights & w) {
    if (w.buf) { ggml_backend_buffer_free(w.buf); w.buf = nullptr; }
    if (w.ctx) { ggml_free(w.ctx);                w.ctx = nullptr; }
    if (w.stack_ctx) { ggml_free(w.stack_ctx);    w.stack_ctx = nullptr; }
    if (w.gate_buf)  { ggml_backend_buffer_free(w.gate_buf); w.gate_buf = nullptr; }
    if (w.gate_ctx)  { ggml_free(w.gate_ctx);     w.gate_ctx = nullptr; }
    // Keep embedder.tok_embd_owned intact across park/unpark so reinstate can
    // reuse it without disk I/O; CpuEmbedder::~CpuEmbedder() frees it on destruction.
    w.moe_hybrid.reset();
    w.lora.reset();
    w.layers.clear();
    w.tok_embd = nullptr;
    w.out_norm = nullptr;
    w.output   = nullptr;
}

std::unordered_map<std::string, const ggml_tensor *> build_qwen35_lora_target_map(
    const TargetWeights & w,
    int layer_begin,
    int layer_end,
    bool include_output) {
    std::unordered_map<std::string, const ggml_tensor *> map;
    if (include_output && w.output) {
        map.emplace("output.weight", w.output);
    }
    char name[128];
    auto add_layer_tensor = [&](int il, const char * suffix, const ggml_tensor * t) {
        if (!t) return;
        std::snprintf(name, sizeof(name), "blk.%d.%s", il, suffix);
        map.emplace(name, t);
    };
    const int n_layers = (int)w.layers.size();
    const int lo = std::max(0, layer_begin);
    const int hi = (layer_end < 0) ? n_layers : std::min(layer_end, n_layers);
    for (int il = lo; il < hi; ++il) {
        const TargetLayer & L = w.layers[(size_t)il];
        const bool is_attn =
            (w.full_attention_interval > 0) && (((il + 1) % w.full_attention_interval) == 0);
        const bool is_moe_layer = w.is_moe && (il >= w.n_layer_dense_lead);
        if (is_attn) {
            // Full attention
            add_layer_tensor(il, "attn_q.weight",      L.wq);
            add_layer_tensor(il, "attn_k.weight",      L.wk);
            add_layer_tensor(il, "attn_v.weight",      L.wv);
            add_layer_tensor(il, "attn_output.weight", L.wo);
        } else {
            // Gated DeltaNet
            add_layer_tensor(il, "attn_qkv.weight",    L.wqkv);
            add_layer_tensor(il, "attn_gate.weight",   L.wqkv_gate);
            add_layer_tensor(il, "ssm_beta.weight",    L.ssm_beta);
            add_layer_tensor(il, "ssm_alpha.weight",   L.ssm_alpha);
            add_layer_tensor(il, "ssm_out.weight",     L.ssm_out);
        }
        if (!is_moe_layer) {
            // Dense FFN
            add_layer_tensor(il, "ffn_gate.weight",    L.w_gate);
            add_layer_tensor(il, "ffn_up.weight",      L.w_up);
            add_layer_tensor(il, "ffn_down.weight",    L.w_down);
        } else if (!w.moe_hybrid) {
            // All-hot MoE 2D + 3D projections (qwen35moe_ffn.cpp). When hybrid hot/cold
            // split is active, FFN runs in moe_hybrid_ffn_eval.cpp, so leave those
            // out to fail fast instead of silently dropping adapters targeting them.
            add_layer_tensor(il, "ffn_gate_inp.weight",       L.ffn_gate_inp);
            if (L.ffn_gate_up_exps) {
                add_layer_tensor(il, "ffn_gate_up_exps.weight", L.ffn_gate_up_exps);
            } else {
                add_layer_tensor(il, "ffn_gate_exps.weight",    L.ffn_gate_exps);
                add_layer_tensor(il, "ffn_up_exps.weight",      L.ffn_up_exps);
            }
            add_layer_tensor(il, "ffn_down_exps.weight",      L.ffn_down_exps);
            if (L.ffn_up_shexp && L.ffn_gate_shexp && L.ffn_down_shexp) {
                add_layer_tensor(il, "ffn_gate_shexp.weight",     L.ffn_gate_shexp);
                add_layer_tensor(il, "ffn_up_shexp.weight",       L.ffn_up_shexp);
                add_layer_tensor(il, "ffn_down_shexp.weight",     L.ffn_down_shexp);
                add_layer_tensor(il, "ffn_gate_inp_shexp.weight", L.ffn_gate_inp_shexp);
            }
        }
    }
    return map;
}

} // namespace luce::common
