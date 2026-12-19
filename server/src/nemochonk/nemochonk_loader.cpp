// NemoChonk multi-shard GGUF loader.
#include "nemochonk_loader.h"

#include "common/gguf_bounds.h"
#include "common/gguf_mmap.h"
#include "common/gpu_runtime_compat.h"
#include "common/parallel_upload.h"
#include "nemochonk_graph.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_set>
#include <utility>

namespace luce::common {

namespace {

constexpr const char * kArch = "nemochonk";

// Free memory a device must keep after every persistent allocation: room for
// the graph compute buffers allocated at the first request, and on an APU for
// the driver, so no allocation spills past the carve into shared (SVM) memory.
bool nemochonk_device_integrated(int device) {
    cudaDeviceProp prop{};
    return cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.integrated;
}

size_t nemochonk_device_headroom_bytes(int device) {
    return nemochonk_device_integrated(device) ? ((size_t) 4 << 30) : ((size_t) 3 << 29);
}

uint32_t get_u32_or(const gguf_context * g, const std::string & key, uint32_t def) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0) return def;
    const gguf_type t = gguf_get_kv_type(g, id);
    if (t == GGUF_TYPE_UINT32) return gguf_get_val_u32(g, id);
    if (t == GGUF_TYPE_INT32) return (uint32_t) gguf_get_val_i32(g, id);
    if (t == GGUF_TYPE_UINT64) return (uint32_t) gguf_get_val_u64(g, id);
    if (t == GGUF_TYPE_INT64) return (uint32_t) gguf_get_val_i64(g, id);
    return def;
}

float get_f32_or(const gguf_context * g, const std::string & key, float def) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0) return def;
    const gguf_type t = gguf_get_kv_type(g, id);
    if (t == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(g, id);
    if (t == GGUF_TYPE_FLOAT64) return (float) gguf_get_val_f64(g, id);
    return def;
}

bool get_bool_or(const gguf_context * g, const std::string & key, bool def) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0) return def;
    if (gguf_get_kv_type(g, id) != GGUF_TYPE_BOOL) return def;
    return gguf_get_val_bool(g, id);
}

// Id of the vocabulary entry spelled exactly `text`, or -1.
int32_t find_token_id(const gguf_context * g, const char * text) {
    const int64_t key = gguf_find_key(g, "tokenizer.ggml.tokens");
    if (key < 0 || gguf_get_kv_type(g, key) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(g, key) != GGUF_TYPE_STRING) return -1;
    for (size_t i = gguf_get_arr_n(g, key); i-- > 0;) {
        const char * tok = gguf_get_arr_str(g, key, i);
        if (tok && std::strcmp(tok, text) == 0) return (int32_t) i;
    }
    return -1;
}

std::vector<int> get_i32_array(const gguf_context * g, const std::string & key) {
    std::vector<int> out;
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0) return out;
    const gguf_type t = gguf_get_kv_type(g, id);
    if (t == GGUF_TYPE_ARRAY) {
        const gguf_type at = gguf_get_arr_type(g, id);
        const size_t n = gguf_get_arr_n(g, id);
        const void * raw = gguf_get_arr_data(g, id);
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            if (at == GGUF_TYPE_INT32) {
                out[i] = static_cast<const int32_t *>(raw)[i];
            } else if (at == GGUF_TYPE_UINT32) {
                out[i] = (int) static_cast<const uint32_t *>(raw)[i];
            } else if (at == GGUF_TYPE_INT64) {
                out[i] = (int) static_cast<const int64_t *>(raw)[i];
            } else if (at == GGUF_TYPE_UINT64) {
                out[i] = (int) static_cast<const uint64_t *>(raw)[i];
            } else {
                out.clear();
                return out;
            }
        }
        return out;
    }
    // Scalar key: one-element vector; caller decides whether to broadcast.
    if (t == GGUF_TYPE_UINT32) out.push_back((int) gguf_get_val_u32(g, id));
    else if (t == GGUF_TYPE_INT32) out.push_back(gguf_get_val_i32(g, id));
    else if (t == GGUF_TYPE_UINT64) out.push_back((int) gguf_get_val_u64(g, id));
    else if (t == GGUF_TYPE_INT64) out.push_back((int) gguf_get_val_i64(g, id));
    return out;
}

void expand_per_layer(std::vector<int> & v, size_t n, int def) {
    if (v.size() == 1 && n > 1) {
        v.resize(n, v[0]);
    }
    if (v.size() < n) {
        const size_t old = v.size();
        v.resize(n, def);
        (void) old;
    }
}

// Discover every sibling shard of a standard split GGUF: a primary named
// "...-00001-of-00002.gguf" yields the full 2-shard list.
std::vector<std::string> discover_shard_paths(const std::string & primary) {
    const std::string ext = ".gguf";
    if (primary.size() <= ext.size() ||
        primary.compare(primary.size() - ext.size(), ext.size(), ext) != 0) {
        return {primary};
    }
    const std::string stem = primary.substr(0, primary.size() - ext.size());

    const size_t of = stem.rfind("-of-");
    if (of == std::string::npos) return {primary};

    const std::string total_str = stem.substr(of + 4);
    if (total_str.empty() || total_str.size() > 9) return {primary};
    for (const char c : total_str) {
        if (c < '0' || c > '9') return {primary};
    }

    size_t idx_start = of;
    while (idx_start > 0 && stem[idx_start - 1] >= '0' && stem[idx_start - 1] <= '9') {
        --idx_start;
    }
    const std::string idx_str = stem.substr(idx_start, of - idx_start);
    if (idx_str.empty() || idx_str.size() > 9) return {primary};

    const int index = std::atoi(idx_str.c_str());
    const int total = std::atoi(total_str.c_str());
    if (index != 1 || total < 1 || total > 99999) return {primary};

    std::vector<std::string> paths;
    paths.reserve(static_cast<size_t>(total));
    const std::string prefix = stem.substr(0, idx_start);
    for (int i = 1; i <= total; ++i) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%0*d", static_cast<int>(idx_str.size()), i);
        paths.push_back(prefix + buf + "-of-" + total_str + ext);
    }
    return paths;
}

struct TensorAllocation {
    ggml_tensor * tensor = nullptr;
    size_t data_offset = 0;
    size_t tensor_offset = 0;
    size_t file_size = 0;
    size_t buffer_offset = 0;
    size_t shard = 0;
    bool on_expert = false;
};

struct ShardSource {
    std::string    path;
    gguf_context * gctx = nullptr;
    ggml_context * meta = nullptr;
};

bool file_readable(const std::filesystem::path & p) {
    if (p.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec) || ec) return false;
    std::ifstream f(p, std::ios::binary);
    return f.good();
}

bool same_file_as_any(const std::filesystem::path & candidate,
                      const std::vector<std::string> & excluded) {
    for (const std::string & ex : excluded) {
        std::error_code ec;
        if (std::filesystem::equivalent(candidate, std::filesystem::path(ex), ec) && !ec) {
            return true;
        }
    }
    return false;
}

// Locate an optional sidecar GGUF carrying the MTP draft layer (blk.<n_layer>).
// Returns false on explicit NEMOCHONK_MTP_PATH errors (with `error` populated).
bool find_mtp_sidecar(const std::string & primary,
                      const std::vector<std::string> & shard_paths,
                      std::string & out_path,
                      std::string & error) {
    out_path.clear();
    namespace fs = std::filesystem;
    if (const char * env = std::getenv("NEMOCHONK_MTP_PATH")) {
        if (env[0]) {
            const fs::path ep(env);
            if (!file_readable(ep)) {
                error = "NEMOCHONK_MTP_PATH is not a readable regular file: " + std::string(env);
                return false;
            }
            out_path = env;
            return true;
        }
    }
    fs::path dir = fs::path(primary).parent_path();
    if (dir.empty()) dir = fs::path(".");
    const fs::path direct = dir / "mtp.gguf";
    if (!same_file_as_any(direct, shard_paths) && file_readable(direct)) {
        out_path = direct.string();
        return true;
    }
    const fs::path sub = dir / "MTP" / "mtp.gguf";
    if (!same_file_as_any(sub, shard_paths) && file_readable(sub)) {
        out_path = sub.string();
        return true;
    }
    auto scan = [&](const fs::path & d) -> std::string {
        std::error_code ec;
        if (!fs::is_directory(d, ec) || ec) return {};
        std::vector<std::string> candidates;
        for (fs::directory_iterator it(d, ec), end; !ec && it != end; it.increment(ec)) {
            const fs::path p = it->path();
            const std::string name = p.filename().string();
            std::string low = name;
            for (char & c : low) if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
            if (low.find("mtp") == std::string::npos || low.size() < 5 ||
                low.substr(low.size() - 5) != ".gguf") continue;
            if (same_file_as_any(p, shard_paths) || !file_readable(p)) continue;
            candidates.push_back(p.string());
        }
        if (candidates.empty()) return {};
        std::sort(candidates.begin(), candidates.end());
        return candidates.front();
    };
    out_path = scan(dir);
    if (!out_path.empty()) return true;
    out_path = scan(dir / "MTP");
    return true;
}

}  // namespace

bool load_nemochonk_model(const std::string & path,
                          ggml_backend_t backend,
                          ggml_backend_t expert_backend,
                          int max_ctx,
                          NemoChonkWeights & out,
                          bool caches_already_allocated) {
    const auto t_load_begin = std::chrono::steady_clock::now();
    free_nemochonk_weights(out);
    out.backend = backend;
    out.expert_backend = expert_backend;
    out.expert_split = expert_backend != nullptr;

    const std::vector<std::string> shard_paths = discover_shard_paths(path);
    std::vector<ShardSource> shards;
    shards.reserve(shard_paths.size());
    for (const std::string & shard_path : shard_paths) {
        ShardSource shard;
        shard.path = shard_path;
        gguf_init_params params{};
        params.no_alloc = true;
        params.ctx = &shard.meta;
        shard.gctx = gguf_init_from_file(shard_path.c_str(), params);
        if (!shard.gctx) {
            set_last_error("nemochonk: gguf_init_from_file failed: " + shard_path);
            for (ShardSource & opened : shards) {
                gguf_free(opened.gctx);
                if (opened.meta) ggml_free(opened.meta);
            }
            return false;
        }
        shards.push_back(std::move(shard));
    }
    gguf_context * gctx = shards.front().gctx;

    const std::string P0 = std::string(kArch) + ".";
    const uint32_t main_blocks = get_u32_or(gctx, P0 + "block_count", 0);
    const uint32_t main_nextn = get_u32_or(gctx, P0 + "nextn_predict_layers", 0);
    bool mtp_sidecar = false;
    if (main_nextn == 0) {
        std::string sidecar_path;
        std::string sidecar_err;
        if (!find_mtp_sidecar(path, shard_paths, sidecar_path, sidecar_err)) {
            set_last_error("nemochonk: " + sidecar_err);
            for (ShardSource & opened : shards) {
                gguf_free(opened.gctx);
                if (opened.meta) ggml_free(opened.meta);
            }
            return false;
        }
        if (!sidecar_path.empty()) {
            ShardSource side;
            side.path = sidecar_path;
            gguf_init_params params{};
            params.no_alloc = true;
            params.ctx = &side.meta;
            side.gctx = gguf_init_from_file(sidecar_path.c_str(), params);
            if (!side.gctx) {
                set_last_error("nemochonk: gguf_init_from_file failed for MTP sidecar: " + sidecar_path);
                for (ShardSource & opened : shards) {
                    gguf_free(opened.gctx);
                    if (opened.meta) ggml_free(opened.meta);
                }
                return false;
            }
            std::fprintf(stderr, "[nemochonk] using MTP sidecar: %s\n", sidecar_path.c_str());
            shards.push_back(std::move(side));
            mtp_sidecar = true;
        }
    }

    auto fail = [&](const std::string & message) -> bool {
        set_last_error("nemochonk: " + message);
        for (ShardSource & shard : shards) {
            if (shard.gctx) { gguf_free(shard.gctx); shard.gctx = nullptr; }
            if (shard.meta) {
                if (out.ctx == shard.meta) out.ctx = nullptr;
                for (ggml_context * & extra : out.extra_meta_ctxs) {
                    if (extra == shard.meta) extra = nullptr;
                }
                ggml_free(shard.meta);
                shard.meta = nullptr;
            }
        }
        free_nemochonk_weights(out);
        return false;
    };

    const int64_t arch_id = gguf_find_key(gctx, "general.architecture");
    const char * arch =
        (arch_id >= 0 && gguf_get_kv_type(gctx, arch_id) == GGUF_TYPE_STRING)
            ? gguf_get_val_str(gctx, arch_id) : nullptr;
    if (!arch || std::strcmp(arch, kArch) != 0) {
        return fail(std::string("unexpected architecture '") + (arch ? arch : "") + "'");
    }

    const std::string P = std::string(kArch) + ".";
    if (main_blocks == 0 || main_blocks > 1024) {
        return fail("unsupported block_count=" + std::to_string(main_blocks));
    }
    const uint32_t n_block  = main_blocks + (mtp_sidecar ? 1u : 0u);
    const uint32_t nextn    = mtp_sidecar ? 1 : main_nextn;
    if (nextn > 1 || (nextn == 1 && n_block < 2)) {
        return fail("unsupported nextn_predict_layers=" + std::to_string(nextn));
    }
    const uint32_t n_layer  = n_block - nextn;
    const uint32_t n_embd   = get_u32_or(gctx, P + "embedding_length", 0);
    const uint32_t n_head   = get_u32_or(gctx, P + "attention.head_count", 0);
    const uint32_t head_k   = get_u32_or(gctx, P + "attention.key_length", 0);
    const uint32_t head_v   = get_u32_or(gctx, P + "attention.value_length", 0);
    const uint32_t n_expert = get_u32_or(gctx, P + "expert_count", 0);
    const uint32_t n_used   = get_u32_or(gctx, P + "expert_used_count", 0);
    const uint32_t n_shared = get_u32_or(gctx, P + "expert_shared_count", 0);
    const uint32_t moe_lat  = get_u32_or(gctx, P + "moe_latent_size", 0);
    const uint32_t ssm_conv = get_u32_or(gctx, P + "ssm.conv_kernel", 0);
    const uint32_t ssm_inner = get_u32_or(gctx, P + "ssm.inner_size", 0);
    const uint32_t ssm_state = get_u32_or(gctx, P + "ssm.state_size", 0);
    const uint32_t ssm_dt   = get_u32_or(gctx, P + "ssm.time_step_rank", 0);
    const uint32_t ssm_grp  = get_u32_or(gctx, P + "ssm.group_count", 0);
    const uint32_t idx_head = get_u32_or(gctx, P + "attention.indexer.head_count", 0);
    const uint32_t idx_dim  = get_u32_or(gctx, P + "attention.indexer.key_length", 0);
    const uint32_t idx_topk = get_u32_or(gctx, P + "attention.indexer.top_k", 0);
    const uint32_t hc_count = get_u32_or(gctx, P + "hyper_connection.count", 3);

    std::vector<int> ff_arr = get_i32_array(gctx, P + "feed_forward_length");
    std::vector<int> ff_exp_arr = get_i32_array(gctx, P + "expert_feed_forward_length");
    std::vector<int> kv_arr = get_i32_array(gctx, P + "attention.head_count_kv");
    expand_per_layer(ff_arr, n_block, 0);
    expand_per_layer(ff_exp_arr, n_block, 0);
    expand_per_layer(kv_arr, n_block, 0);

    const uint32_t eos_raw = get_u32_or(gctx, "tokenizer.ggml.eos_token_id", 0xFFFFFFFFu);
    const uint32_t eot_raw = get_u32_or(gctx, "tokenizer.ggml.eot_token_id", 0xFFFFFFFFu);

    // The cache layout and attention/indexer graph dimensions are fixed to
    // head_dim 256 and indexer key_dim 128.
    if (head_k != 256 || head_v != 256) {
        char message[256];
        std::snprintf(message, sizeof(message),
            "unsupported attention head dimension %ux%u (NemoChonk requires 256x256)",
            head_k, head_v);
        return fail(message);
    }
    if (idx_dim != 128) {
        char message[256];
        std::snprintf(message, sizeof(message),
            "unsupported indexer key length %u (NemoChonk requires 128)", idx_dim);
        return fail(message);
    }

    if (n_layer == 0 || n_embd == 0 || n_head == 0 || head_k == 0 || head_v == 0 ||
        head_k != head_v || n_expert == 0 || n_used == 0 || n_used > n_expert ||
        n_shared != 1 || moe_lat == 0 || ssm_conv != 4 || ssm_state != 128 ||
        ssm_grp == 0 || ssm_grp > 256 || ssm_dt != ssm_grp ||
        ssm_inner != 64 * ssm_grp || hc_count != 3 ||
        idx_head == 0 || idx_dim != 128 || idx_topk == 0 ||
        (size_t) ff_arr.size() < n_block || (size_t) ff_exp_arr.size() < n_block ||
        (size_t) kv_arr.size() < n_block) {
        char message[512];
        std::snprintf(message, sizeof(message),
            "unsupported hparams: layers=%u embd=%u heads=%u head=%ux%u experts=%u/%u/%u "
            "latent=%u ssm{%u,%u,%u,%u,%u} indexer{%u,%u,%u} hc=%u",
            n_layer, n_embd, n_head, head_k, head_v, n_used, n_expert, n_shared,
            moe_lat, ssm_conv, ssm_inner, ssm_state, ssm_dt, ssm_grp,
            idx_head, idx_dim, idx_topk, hc_count);
        return fail(message);
    }

    const uint32_t gating_func = get_u32_or(gctx, P + "expert_gating_func", 2);
    if (gating_func != 2) {
        return fail("unsupported expert_gating_func (only sigmoid=2)");
    }
    std::string router_bias_space = "score";
    {
        const int64_t bid = gguf_find_key(gctx, (P + "router_bias_space").c_str());
        if (bid >= 0 && gguf_get_kv_type(gctx, bid) == GGUF_TYPE_STRING) {
            router_bias_space = gguf_get_val_str(gctx, bid);
        }
    }
    if (router_bias_space != "score" && router_bias_space != "logit") {
        return fail("unsupported router_bias_space '" + router_bias_space + "'");
    }

    out.n_layer = (int) n_layer;
    out.n_embd = (int) n_embd;
    out.n_head = (int) n_head;
    out.n_embd_head_k = (int) head_k;
    out.n_embd_head_v = (int) head_v;
    out.n_head_kv = 1;
    out.n_ff = ff_arr.empty() ? 0 : ff_arr[0];
    out.n_ff_layer.assign(ff_arr.begin(), ff_arr.begin() + n_layer);
    out.n_ff_exp_layer.assign(ff_exp_arr.begin(), ff_exp_arr.begin() + n_layer);
    out.head_count_kv_layer.assign(kv_arr.begin(), kv_arr.begin() + n_layer);
    out.moe_latent_size = (int) moe_lat;
    out.n_expert = (int) n_expert;
    out.n_expert_used = (int) n_used;
    out.n_expert_shared = (int) n_shared;
    out.ssm_d_conv = (int) ssm_conv;
    out.ssm_d_state = (int) ssm_state;
    out.ssm_d_inner = (int) ssm_inner;
    out.ssm_dt_rank = (int) ssm_dt;
    out.ssm_n_group = (int) ssm_grp;
    out.ssm_householder = 3;
    out.indexer_n_head = (int) idx_head;
    out.indexer_head_size = (int) idx_dim;
    out.indexer_top_k = (int) idx_topk;
    out.hc_streams = (int) hc_count;
    out.rms_eps = get_f32_or(gctx, P + "attention.layer_norm_rms_epsilon", 1e-5f);
    out.norm_eps = get_f32_or(gctx, P + "attention.layer_norm_epsilon", 1e-6f);
    out.ssm_decay_min = get_f32_or(gctx, P + "ssm.decay_min", 0.0f);
    out.expert_weights_scale = get_f32_or(gctx, P + "expert_weights_scale", 3.16f);
    out.expert_weights_norm = get_bool_or(gctx, P + "expert_weights_norm", true);
    out.router_bias_on_logits = router_bias_space == "logit";
    out.relu_clamp = 16.0f;
    out.rope_theta = get_f32_or(gctx, P + "rope.freq_base", 10000.0f);
    out.eos_id = eos_raw == 0xFFFFFFFFu ? -1 : (int32_t) eos_raw;
    out.eos_chat_id = eot_raw == 0xFFFFFFFFu ? -1 : (int32_t) eot_raw;
    out.img_id = find_token_id(gctx, "[IMG]");
    out.img_break_id = find_token_id(gctx, "[IMG_BREAK]");
    out.img_end_id = find_token_id(gctx, "[IMG_END]");

    // Resolve a tensor by name across every shard's descriptor context.
    auto tensor = [&](const char * name) -> ggml_tensor * {
        for (const ShardSource & shard : shards) {
            ggml_tensor * value = ggml_get_tensor(shard.meta, name);
            if (value) return value;
        }
        return nullptr;
    };
    auto layer_tensor = [&](uint32_t il, const char * suffix) -> ggml_tensor * {
        char name[160];
        std::snprintf(name, sizeof(name), "blk.%u.%s", il, suffix);
        return tensor(name);
    };

    out.tok_embd = tensor("token_embd.weight");
    out.output = tensor("output.weight");
    out.output_norm = tensor("output_norm.weight");
    out.hc_head_read = tensor("hc_head_read.weight");
    if (!out.tok_embd || !out.output || !out.output_norm || !out.hc_head_read) {
        return fail("missing top-level tensor");
    }
    if (out.tok_embd->ne[0] != (int64_t) n_embd || out.output->ne[0] != (int64_t) n_embd ||
        out.tok_embd->ne[1] <= 0 || out.tok_embd->ne[2] != 1 || out.tok_embd->ne[3] != 1 ||
        out.output->ne[1] != out.tok_embd->ne[1] || out.output->ne[2] != 1 || out.output->ne[3] != 1) {
        return fail("unexpected token_embd/output shape");
    }
    out.n_vocab = (int) out.tok_embd->ne[1];

    out.layers.assign(n_layer, NemoChonkLayer{});
    for (uint32_t il = 0; il < n_layer; ++il) {
        NemoChonkLayer & L = out.layers[il];
        L.attn_kind = kv_arr[il] == 0 ? NemoChonkAttnKind::Recr : NemoChonkAttnKind::Attn;
        if (L.attn_kind == NemoChonkAttnKind::Attn && kv_arr[il] != 1) {
            return fail("layer " + std::to_string(il) + ": unexpected head_count_kv");
        }
        if (ff_arr[il] > 0 && ff_exp_arr[il] > 0) {
            return fail("layer " + std::to_string(il) + ": both dense and MoE ff lengths");
        }
        L.ffn_kind = ff_arr[il] > 0 ? NemoChonkFfnKind::Dense
                   : ff_exp_arr[il] > 0 ? NemoChonkFfnKind::Moe
                   : NemoChonkFfnKind::None;

        L.attn_norm = layer_tensor(il, "attn_norm.weight");
        L.hc_attn_read = layer_tensor(il, "hc_attn_read.weight");
        L.hc_attn_write = layer_tensor(il, "hc_attn_write.weight");
        L.hc_attn_mix = layer_tensor(il, "hc_attn_mix.weight");
        if (!L.attn_norm || !L.hc_attn_read || !L.hc_attn_write || !L.hc_attn_mix) {
            return fail("layer " + std::to_string(il) + ": missing hyper-connection tensors");
        }

        L.wq = layer_tensor(il, "attn_q.weight");
        L.wk = layer_tensor(il, "attn_k.weight");
        L.wv = layer_tensor(il, "attn_v.weight");
        L.wo = layer_tensor(il, "attn_output.weight");
        if (!L.wq || !L.wk || !L.wv || !L.wo) {
            return fail("layer " + std::to_string(il) + ": missing attention projection");
        }

        if (L.attn_kind == NemoChonkAttnKind::Recr) {
            L.wg = layer_tensor(il, "attn_gate.weight");
            L.ssm_conv1d = layer_tensor(il, "ssm_conv1d.weight");
            L.ssm_alpha = layer_tensor(il, "ssm_alpha.weight");
            L.ssm_beta = layer_tensor(il, "ssm_beta.weight");
            L.ssm_a = layer_tensor(il, "ssm_a.weight");
            L.ssm_dt = layer_tensor(il, "ssm_dt.bias");
            L.ssm_norm = layer_tensor(il, "ssm_norm.weight");
            if (!L.wg || !L.ssm_conv1d || !L.ssm_alpha || !L.ssm_beta ||
                !L.ssm_a || !L.ssm_dt || !L.ssm_norm) {
                return fail("layer " + std::to_string(il) + ": missing SSM tensor");
            }
        } else {
            L.indexer_attn_k = layer_tensor(il, "indexer.attn_k.weight");
            L.indexer_attn_q_b = layer_tensor(il, "indexer.attn_q_b.weight");
            L.indexer_proj = layer_tensor(il, "indexer.proj.weight");
            L.indexer_k_norm = layer_tensor(il, "indexer.k_norm.weight");
            L.indexer_k_norm_b = layer_tensor(il, "indexer.k_norm.bias");
            L.indexer_q_norm = layer_tensor(il, "indexer.q_norm.weight");
            L.indexer_q_norm_b = layer_tensor(il, "indexer.q_norm.bias");
            if (!L.indexer_attn_k || !L.indexer_attn_q_b || !L.indexer_proj ||
                !L.indexer_k_norm || !L.indexer_k_norm_b ||
                !L.indexer_q_norm || !L.indexer_q_norm_b) {
                return fail("layer " + std::to_string(il) + ": missing indexer tensor");
            }
        }

        if (L.ffn_kind != NemoChonkFfnKind::None) {
            L.ffn_norm = layer_tensor(il, "ffn_norm.weight");
            L.hc_ffn_read = layer_tensor(il, "hc_ffn_read.weight");
            L.hc_ffn_write = layer_tensor(il, "hc_ffn_write.weight");
            L.hc_ffn_mix = layer_tensor(il, "hc_ffn_mix.weight");
            if (!L.ffn_norm || !L.hc_ffn_read || !L.hc_ffn_write || !L.hc_ffn_mix) {
                return fail("layer " + std::to_string(il) + ": missing ffn hyper-connection tensors");
            }
        }
        if (L.ffn_kind == NemoChonkFfnKind::Dense) {
            L.ffn_up = layer_tensor(il, "ffn_up.weight");
            L.ffn_down = layer_tensor(il, "ffn_down.weight");
            if (!L.ffn_up || !L.ffn_down) {
                return fail("layer " + std::to_string(il) + ": missing dense ffn tensor");
            }
        } else if (L.ffn_kind == NemoChonkFfnKind::Moe) {
            L.hc_moe_read = layer_tensor(il, "hc_moe_read.weight");
            L.ffn_pre_exp_norm = layer_tensor(il, "ffn_pre_exp_norm.weight");
            L.ffn_gate_inp = layer_tensor(il, "ffn_gate_inp.weight");
            L.exp_probs_b = layer_tensor(il, "exp_probs_b.bias");
            L.ffn_latent_down = layer_tensor(il, "ffn_latent_down.weight");
            L.ffn_latent_up = layer_tensor(il, "ffn_latent_up.weight");
            L.ffn_routed_norm = layer_tensor(il, "ffn_routed_norm.weight");
            L.ffn_up_exps = layer_tensor(il, "ffn_up_exps.weight");
            L.ffn_down_exps = layer_tensor(il, "ffn_down_exps.weight");
            L.ffn_up_shexp = layer_tensor(il, "ffn_up_shexp.weight");
            L.ffn_down_shexp = layer_tensor(il, "ffn_down_shexp.weight");
            if (!L.hc_moe_read || !L.ffn_pre_exp_norm || !L.ffn_gate_inp ||
                !L.exp_probs_b || !L.ffn_latent_down || !L.ffn_latent_up ||
                !L.ffn_routed_norm || !L.ffn_up_exps || !L.ffn_down_exps ||
                !L.ffn_up_shexp || !L.ffn_down_shexp) {
                return fail("layer " + std::to_string(il) + ": missing MoE tensor");
            }
        }
    }

    if (nextn == 1) {
        const uint32_t il = n_layer;
        NemoChonkMtpWeights & M = out.mtp;
        M = NemoChonkMtpWeights{};
        M.present = true;
        M.layer.attn_kind = NemoChonkAttnKind::Attn;
        M.layer.ffn_kind = NemoChonkFfnKind::Moe;
        M.eh_proj = layer_tensor(il, "nextn.eh_proj.weight");
        M.enorm = layer_tensor(il, "nextn.enorm.weight");
        M.hnorm = layer_tensor(il, "nextn.hnorm.weight");
        M.shared_head_norm = layer_tensor(il, "nextn.shared_head_norm.weight");
        M.draft_output = layer_tensor(il, "draft_output.weight");
        NemoChonkLayer & L = M.layer;
        L.attn_norm = layer_tensor(il, "attn_norm.weight");
        L.wq = layer_tensor(il, "attn_q.weight");
        L.wk = layer_tensor(il, "attn_k.weight");
        L.wv = layer_tensor(il, "attn_v.weight");
        L.wo = layer_tensor(il, "attn_output.weight");
        L.indexer_attn_k = layer_tensor(il, "indexer.attn_k.weight");
        L.indexer_attn_q_b = layer_tensor(il, "indexer.attn_q_b.weight");
        L.indexer_proj = layer_tensor(il, "indexer.proj.weight");
        L.indexer_k_norm = layer_tensor(il, "indexer.k_norm.weight");
        L.indexer_k_norm_b = layer_tensor(il, "indexer.k_norm.bias");
        L.indexer_q_norm = layer_tensor(il, "indexer.q_norm.weight");
        L.indexer_q_norm_b = layer_tensor(il, "indexer.q_norm.bias");
        L.ffn_norm = layer_tensor(il, "ffn_norm.weight");
        L.ffn_pre_exp_norm = layer_tensor(il, "ffn_pre_exp_norm.weight");
        L.ffn_gate_inp = layer_tensor(il, "ffn_gate_inp.weight");
        L.exp_probs_b = layer_tensor(il, "exp_probs_b.bias");
        L.ffn_latent_down = layer_tensor(il, "ffn_latent_down.weight");
        L.ffn_latent_up = layer_tensor(il, "ffn_latent_up.weight");
        L.ffn_routed_norm = layer_tensor(il, "ffn_routed_norm.weight");
        L.ffn_up_exps = layer_tensor(il, "ffn_up_exps.weight");
        L.ffn_down_exps = layer_tensor(il, "ffn_down_exps.weight");
        L.ffn_up_shexp = layer_tensor(il, "ffn_up_shexp.weight");
        L.ffn_down_shexp = layer_tensor(il, "ffn_down_shexp.weight");
        const bool mtp_complete =
            M.eh_proj && M.enorm && M.hnorm && M.shared_head_norm &&
            L.attn_norm && L.wq && L.wk && L.wv && L.wo &&
            L.indexer_attn_k && L.indexer_attn_q_b && L.indexer_proj &&
            L.indexer_k_norm && L.indexer_k_norm_b && L.indexer_q_norm && L.indexer_q_norm_b &&
            L.ffn_norm && L.ffn_gate_inp && L.exp_probs_b && L.ffn_latent_down && L.ffn_latent_up &&
            L.ffn_routed_norm && L.ffn_up_exps && L.ffn_down_exps && L.ffn_up_shexp && L.ffn_down_shexp;
        if (!mtp_complete) {
            return fail("block " + std::to_string(il) + ": missing MTP tensor");
        }
        if (M.eh_proj->ne[0] != (int64_t) 2 * n_embd || M.eh_proj->ne[1] != (int64_t) n_embd ||
            M.enorm->ne[0] != (int64_t) n_embd || M.hnorm->ne[0] != (int64_t) n_embd ||
            M.shared_head_norm->ne[0] != (int64_t) n_embd ||
            (M.draft_output && (M.draft_output->ne[0] != (int64_t) n_embd ||
                                M.draft_output->ne[1] != (int64_t) out.n_vocab ||
                                M.draft_output->ne[2] != 1 || M.draft_output->ne[3] != 1))) {
            return fail("unexpected MTP projection shape");
        }
        if (kv_arr[il] == 0 && !mtp_sidecar) {
            return fail("MTP layer is not an attention layer");
        }
        out.n_ff_exp_layer.resize(n_layer + 1, out.n_ff_exp_layer.empty() ? 0 : out.n_ff_exp_layer[0]);
        out.head_count_kv_layer.resize(n_layer + 1, 1);
        out.n_ff_exp_layer[il] = (int) L.ffn_up_exps->ne[1];
        out.head_count_kv_layer[il] = 1;
    }

    // Fuse each recurrent (GDN) layer's q/k/v/wg/alpha/beta projections into
    // one Q4_K weight matrix (same input x; rows stacked) when all six tensors
    // are Q4_K with a common input width. This turns six matvec launches into
    // one and feeds the fused conv op directly.
    struct FusedSrc { ggml_tensor * fused = nullptr; ggml_tensor * src = nullptr; size_t offset = 0; };
    std::unordered_set<ggml_tensor *> skip_wanted;
    std::vector<FusedSrc> fused_srcs;
    std::vector<ggml_tensor *> fused_tensors;
    for (uint32_t il = 0; il < n_layer; ++il) {
        NemoChonkLayer & L = out.layers[il];
        if (L.attn_kind != NemoChonkAttnKind::Recr) continue;
        ggml_tensor * srcs[6] = { L.wq, L.wk, L.wv, L.wg, L.ssm_alpha, L.ssm_beta };
        bool ok = true;
        int64_t total_rows = 0;
        for (int i = 0; i < 6; ++i) {
            if (!srcs[i] || srcs[i]->type != GGML_TYPE_Q4_K ||
                srcs[i]->ne[0] != (int64_t) n_embd || srcs[i]->ne[2] != 1 || srcs[i]->ne[3] != 1) {
                ok = false;
                break;
            }
            total_rows += srcs[i]->ne[1];
        }
        if (!ok) continue;
        if (!out.fused_ctx) {
            ggml_init_params fip{};
            fip.mem_size = ggml_tensor_overhead() * (size_t) (n_layer + 4) + 4096;
            fip.no_alloc = true;
            out.fused_ctx = ggml_init(fip);
            if (!out.fused_ctx) return fail("fused weight metadata allocation failed");
        }
        ggml_tensor * ft = ggml_new_tensor_2d(out.fused_ctx, GGML_TYPE_Q4_K, n_embd, total_rows);
        char fname[64];
        std::snprintf(fname, sizeof(fname), "blk.%u.gdn_fused.weight", il);
        ggml_set_name(ft, fname);
        L.fused_gdn = ft;
        size_t off = 0;
        for (int i = 0; i < 6; ++i) {
            L.gdn_rows[i] = (int) srcs[i]->ne[1];
            fused_srcs.push_back({ft, srcs[i], off});
            off += ggml_nbytes(srcs[i]);
            skip_wanted.insert(srcs[i]);
        }
        fused_tensors.push_back(ft);
    }

    // Collect every tensor to upload (token_embd stays on host).
    std::unordered_set<ggml_tensor *> wanted;
    auto add = [&](ggml_tensor * t) { if (t && !skip_wanted.count(t)) wanted.insert(t); };
    add(out.output);
    add(out.output_norm);
    add(out.hc_head_read);
    for (const NemoChonkLayer & L : out.layers) {
        add(L.attn_norm); add(L.hc_attn_read); add(L.hc_attn_write); add(L.hc_attn_mix);
        add(L.wq); add(L.wk); add(L.wv); add(L.wo);
        add(L.wg); add(L.ssm_conv1d); add(L.ssm_alpha); add(L.ssm_beta);
        add(L.ssm_a); add(L.ssm_dt); add(L.ssm_norm);
        add(L.indexer_attn_k); add(L.indexer_attn_q_b); add(L.indexer_proj);
        add(L.indexer_k_norm); add(L.indexer_k_norm_b);
        add(L.indexer_q_norm); add(L.indexer_q_norm_b);
        add(L.ffn_norm); add(L.hc_ffn_read); add(L.hc_ffn_write); add(L.hc_ffn_mix);
        add(L.ffn_up); add(L.ffn_down);
        add(L.hc_moe_read); add(L.ffn_pre_exp_norm); add(L.ffn_gate_inp); add(L.exp_probs_b);
        add(L.ffn_latent_down); add(L.ffn_latent_up); add(L.ffn_routed_norm);
        add(L.ffn_up_exps); add(L.ffn_down_exps); add(L.ffn_up_shexp); add(L.ffn_down_shexp);
    }
    if (out.mtp.present) {
        const NemoChonkMtpWeights & M = out.mtp;
        const NemoChonkLayer & L = M.layer;
        add(M.eh_proj); add(M.enorm); add(M.hnorm); add(M.shared_head_norm); add(M.draft_output);
        add(L.attn_norm); add(L.wq); add(L.wk); add(L.wv); add(L.wo);
        add(L.indexer_attn_k); add(L.indexer_attn_q_b); add(L.indexer_proj);
        add(L.indexer_k_norm); add(L.indexer_k_norm_b);
        add(L.indexer_q_norm); add(L.indexer_q_norm_b);
        add(L.ffn_norm); add(L.ffn_pre_exp_norm); add(L.ffn_gate_inp); add(L.exp_probs_b);
        add(L.ffn_latent_down); add(L.ffn_latent_up); add(L.ffn_routed_norm);
        add(L.ffn_up_exps); add(L.ffn_down_exps); add(L.ffn_up_shexp); add(L.ffn_down_shexp);
    }

    ggml_backend_buffer_type_t buffer_type = ggml_backend_get_default_buffer_type(backend);
    ggml_backend_buffer_type_t expert_type = expert_backend
        ? ggml_backend_get_default_buffer_type(expert_backend) : buffer_type;

    auto align_up = [](size_t v, size_t a) { return (v + a - 1) / a * a; };
    auto expert_stack_layer = [&](ggml_tensor * t) -> int {
        for (int il = 0; il < out.n_layer; ++il) {
            if (t == out.layers[il].ffn_up_exps || t == out.layers[il].ffn_down_exps) return il;
        }
        if (out.mtp.present &&
            (t == out.mtp.layer.ffn_up_exps || t == out.mtp.layer.ffn_down_exps)) {
            return out.n_layer;
        }
        return -1;
    };

    struct PendingTensor {
        ggml_tensor * tensor = nullptr;
        size_t data_offset = 0;
        size_t tensor_offset = 0;
        size_t file_size = 0;
        size_t shard = 0;
        int    layer = -1;
        bool   is_expert_stack = false;
    };
    std::vector<PendingTensor> pending;
    pending.reserve(wanted.size());
    size_t resolved_wanted = 0;
    for (size_t s = 0; s < shards.size(); ++s) {
        const int64_t n_tensors = gguf_get_n_tensors(shards[s].gctx);
        for (int64_t tid = 0; tid < n_tensors; ++tid) {
            const char * name = gguf_get_tensor_name(shards[s].gctx, tid);
            ggml_tensor * value = ggml_get_tensor(shards[s].meta, name);
            if (!value || wanted.find(value) == wanted.end()) continue;
            ++resolved_wanted;
            PendingTensor p;
            p.tensor = value;
            p.data_offset = gguf_get_data_offset(shards[s].gctx);
            p.tensor_offset = gguf_get_tensor_offset(shards[s].gctx, tid);
            p.file_size = gguf_get_tensor_size(shards[s].gctx, tid);
            p.shard = s;
            const int el = expert_stack_layer(value);
            if (el >= 0) {
                p.is_expert_stack = true;
                p.layer = el;
            }
            pending.push_back(p);
        }
    }
    if (resolved_wanted != wanted.size()) {
        return fail("failed to resolve every referenced tensor in the GGUF table (" +
                    std::to_string(resolved_wanted) + "/" + std::to_string(wanted.size()) + ")");
    }

    // Decide which MoE layers' routed expert stacks live on the target device.
    const int n_blocks_total = (int) n_layer + (out.mtp.present ? 1 : 0);
    std::vector<size_t> layer_expert_bytes((size_t) n_blocks_total, 0);
    size_t dense_bytes_est = 0;
    for (const PendingTensor & p : pending) {
        if (p.is_expert_stack) {
            layer_expert_bytes[p.layer] += ggml_backend_buft_get_alloc_size(expert_type, p.tensor);
        } else {
            dense_bytes_est += ggml_backend_buft_get_alloc_size(buffer_type, p.tensor);
        }
    }
    for (ggml_tensor * ft : fused_tensors) {
        dense_bytes_est += ggml_backend_buft_get_alloc_size(buffer_type, ft);
    }
    int n_attn_layers = 0, n_recr_layers = 0;
    for (const NemoChonkLayer & L : out.layers) {
        if (L.attn_kind == NemoChonkAttnKind::Attn) ++n_attn_layers;
        else ++n_recr_layers;
    }
    const int max_ctx_used = max_ctx > 0 ? max_ctx : 8192;
    const size_t ctx_pad = (size_t) (((max_ctx_used + 255) / 256) * 256);
    const size_t ssm_channels = (size_t) ssm_grp * (ssm_state + 3 * (ssm_state + ssm_inner / ssm_grp));
    const size_t mtp_cache_tokens = out.mtp.present
        ? (size_t) std::min<uint32_t>((uint32_t) (((max_ctx_used + 255) / 256) * 256),
                                      (uint32_t) NEMOCHONK_MTP_CACHE_TOKENS)
        : 0;
    const size_t cache_bytes_one =
        (size_t) n_attn_layers *
            ((size_t) (2 * (int) head_k + (int) idx_dim) * ctx_pad * 2) +
        (size_t) n_recr_layers *
            ((size_t) ssm_state * ssm_state * ssm_grp * sizeof(float) +
             (size_t) (ssm_conv - 1) * ssm_channels * sizeof(float)) +
        (out.mtp.present
            ? (size_t) (2 * (int) head_k + (int) idx_dim) * mtp_cache_tokens * 2
            : 0);
    // Two concurrent serving slots each own a cache. When reloading during
    // unpark(), those caches are already allocated on `backend` so target_free
    // already reflects them.
    const size_t cache_bytes = caches_already_allocated ? 0 : cache_bytes_one * 2;
    // Placement knobs (defaults are the fast/safe automatic config):
    //   NEMOCHONK_TARGET_EXPERT_LAYERS=N  place the first N MoE layers' routed
    //                                    expert stacks on the target (0 = none)
    //   NEMOCHONK_TARGET_RESERVE_MB=N    target memory kept free for caches +
    //                                    graph workspace when auto-sizing
    //                                    (default: the device's headroom)
    const int target_device = ggml_backend_cuda_get_device_id(backend);
    size_t reserve_bytes = nemochonk_device_headroom_bytes(target_device);
    if (const char * r = std::getenv("NEMOCHONK_TARGET_RESERVE_MB")) {
        if (r[0]) {
            char * end = nullptr;
            const long long v = std::strtoll(r, &end, 10);
            if (end != r && *end == '\0' && v >= 0) reserve_bytes = (size_t) v << 20;
        }
    }
    size_t target_free = 0, target_total = 0;
    if (ggml_backend_dev_t target_dev = ggml_backend_get_device(backend)) {
        ggml_backend_dev_memory(target_dev, &target_free, &target_total);
    }
    const long long target_budget = (long long) target_free - (long long) dense_bytes_est -
                                    (long long) cache_bytes - (long long) reserve_bytes;

    std::vector<int> moe_layers;
    for (int il = 0; il < out.n_layer; ++il) {
        if (out.layers[il].ffn_kind == NemoChonkFfnKind::Moe) moe_layers.push_back(il);
    }
    if (out.mtp.present) moe_layers.push_back(out.n_layer);
    std::vector<bool> layer_on_target((size_t) n_blocks_total, false);
    int override_layers = -1;
    if (const char * o = std::getenv("NEMOCHONK_TARGET_EXPERT_LAYERS")) {
        if (o[0]) {
            char * end = nullptr;
            const long v = std::strtol(o, &end, 10);
            if (end != o && *end == '\0' && v >= 0) override_layers = (int) v;
        }
    }
    if (!expert_backend) {
        for (int il : moe_layers) layer_on_target[il] = true;
    } else if (override_layers >= 0) {
        const int take = std::min((int) moe_layers.size(), override_layers);
        for (int i = 0; i < take; ++i) layer_on_target[moe_layers[i]] = true;
    } else if (target_free > 0) {
        std::vector<int> order = moe_layers;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return layer_expert_bytes[a] > layer_expert_bytes[b];
        });
        long long remaining = target_budget;
        for (int il : order) {
            const long long need = (long long) layer_expert_bytes[il];
            if (need <= remaining) {
                layer_on_target[il] = true;
                remaining -= need;
            }
        }
    }
    for (int il : moe_layers) {
        if (il < out.n_layer) out.layers[il].expert_on_target = layer_on_target[il];
        else out.mtp.layer.expert_on_target = layer_on_target[il];
    }

    auto expert_on_target = [&](int layer) -> bool {
        if (layer < out.n_layer) return out.layers[layer].expert_on_target;
        return out.mtp.layer.expert_on_target;
    };
    std::vector<TensorAllocation> allocations;
    allocations.reserve(pending.size());
    size_t allocation_size = 0, expert_size = 0;
    size_t target_expert_size = 0, dense_alloc_size = 0;
    int n_target_moe = 0, n_expert_moe = 0;
    for (const PendingTensor & p : pending) {
        const bool on_expert = expert_backend && p.is_expert_stack &&
                               !expert_on_target(p.layer);
        ggml_backend_buffer_type_t buft = on_expert ? expert_type : buffer_type;
        const size_t alignment = ggml_backend_buft_get_alignment(buft);
        size_t & size = on_expert ? expert_size : allocation_size;
        size = align_up(size, alignment);
        const size_t tensor_bytes = ggml_backend_buft_get_alloc_size(buft, p.tensor);
        TensorAllocation allocation;
        allocation.tensor = p.tensor;
        allocation.data_offset = p.data_offset;
        allocation.tensor_offset = p.tensor_offset;
        allocation.file_size = p.file_size;
        allocation.buffer_offset = size;
        allocation.shard = p.shard;
        allocation.on_expert = on_expert;
        size += tensor_bytes;
        if (on_expert) {
            // accounted in expert_size
        } else if (p.is_expert_stack) {
            target_expert_size += tensor_bytes;
        } else {
            dense_alloc_size += tensor_bytes;
        }
        allocations.push_back(allocation);
    }
    std::vector<std::pair<ggml_tensor *, size_t>> fused_allocs;
    for (ggml_tensor * ft : fused_tensors) {
        const size_t alignment = ggml_backend_buft_get_alignment(buffer_type);
        allocation_size = align_up(allocation_size, alignment);
        fused_allocs.push_back({ft, allocation_size});
        const size_t tensor_bytes = ggml_backend_buft_get_alloc_size(buffer_type, ft);
        allocation_size += tensor_bytes;
        dense_alloc_size += tensor_bytes;
    }
    for (int il : moe_layers) {
        if (expert_on_target(il)) ++n_target_moe;
        else ++n_expert_moe;
    }
    std::fprintf(stderr,
        "[nemochonk] placement: %d/%zu MoE layers on target (%.2f GiB experts), %d on expert device "
        "(%.2f GiB), dense %.2f GiB; target free=%.2f GiB, budget=%.2f GiB (cache %.2f, reserve %.2f)\n",
        n_target_moe, moe_layers.size(), target_expert_size / 1073741824.0,
        n_expert_moe, expert_size / 1073741824.0, dense_alloc_size / 1073741824.0,
        target_free / 1073741824.0, target_budget / 1073741824.0,
        cache_bytes / 1073741824.0, reserve_bytes / 1073741824.0);
    if (out.mtp.present) {
        std::fprintf(stderr, "[nemochonk] MTP draft layer present (block %u): %s experts, cache=%zu tokens\n",
                     n_layer, out.mtp.layer.expert_on_target ? "target" : "expert-device",
                     mtp_cache_tokens);
    }


    out.ctx = shards.front().meta;
    for (size_t s = 1; s < shards.size(); ++s) {
        out.extra_meta_ctxs.push_back(shards[s].meta);
    }

    out.buf = ggml_backend_alloc_buffer(backend, allocation_size);
    if (!out.buf) return fail("target weight buffer allocation failed (" +
                              std::to_string(allocation_size) + " bytes)");
    ggml_backend_buffer_set_usage(out.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    if (expert_size > 0) {
        out.expert_buf = ggml_backend_alloc_buffer(expert_backend, expert_size);
        if (!out.expert_buf) {
            return fail("expert weight buffer allocation failed (" +
                        std::to_string(expert_size) + " bytes)");
        }
        ggml_backend_buffer_set_usage(out.expert_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }

    for (const TensorAllocation & allocation : allocations) {
        ggml_backend_buffer_t buffer = allocation.on_expert ? out.expert_buf : out.buf;
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(buffer));
        if (ggml_backend_tensor_alloc(buffer, allocation.tensor, base + allocation.buffer_offset) != GGML_STATUS_SUCCESS) {
            return fail(std::string("weight tensor allocation failed: ") + allocation.tensor->name);
        }
    }
    if (!fused_allocs.empty()) {
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(out.buf));
        for (const auto & fa : fused_allocs) {
            if (ggml_backend_tensor_alloc(out.buf, fa.first, base + fa.second) != GGML_STATUS_SUCCESS) {
                return fail(std::string("fused weight tensor allocation failed: ") + fa.first->name);
            }
        }
    }

    // Map every shard and upload tensor bytes from the shard that owns them.
    std::vector<GgufMmap> mmaps(shards.size());
    for (size_t s = 0; s < shards.size(); ++s) {
        std::string mmap_error;
        if (!mmaps[s].open(shards[s].path, mmap_error)) {
            return fail(mmap_error);
        }
    }
    const auto t_upload_begin = std::chrono::steady_clock::now();
    std::vector<UploadPiece> pieces;
    if (!fused_srcs.empty()) {
        struct SrcLoc { size_t shard = 0; size_t data_offset = 0; size_t tensor_offset = 0; size_t size = 0; };
        std::unordered_map<ggml_tensor *, SrcLoc> loc;
        for (size_t s = 0; s < shards.size(); ++s) {
            const int64_t n_t = gguf_get_n_tensors(shards[s].gctx);
            for (int64_t tid = 0; tid < n_t; ++tid) {
                const char * name = gguf_get_tensor_name(shards[s].gctx, tid);
                ggml_tensor * value = ggml_get_tensor(shards[s].meta, name);
                if (!value) continue;
                loc[value] = { s,
                    gguf_get_data_offset(shards[s].gctx),
                    gguf_get_tensor_offset(shards[s].gctx, tid),
                    gguf_get_tensor_size(shards[s].gctx, tid) };
            }
        }
        for (const FusedSrc & fs : fused_srcs) {
            auto it = loc.find(fs.src);
            if (it == loc.end()) return fail("fused source tensor missing from GGUF table");
            const SrcLoc & l = it->second;
            const GgufMmap & mmap = mmaps[l.shard];
            if (!gguf_tensor_in_file(l.data_offset, l.tensor_offset, l.size, mmap.size()) ||
                l.size != ggml_nbytes(fs.src)) {
                return fail(gguf_bounds_error("nemochonk fused source", fs.src->name,
                                              ggml_type_name(fs.src->type),
                                              l.data_offset, l.tensor_offset, l.size, mmap.size()));
            }
            const uint8_t * ptr =
                static_cast<const uint8_t *>(mmap.data()) + l.data_offset + l.tensor_offset;
            const size_t piece = (size_t) 64 << 20;
            for (size_t pos = 0; pos < l.size; pos += piece) {
                const size_t n = std::min(piece, l.size - pos);
                UploadPiece up;
                up.tensor = fs.fused;
                up.src = ptr + pos;
                up.offset = fs.offset + pos;
                up.size = n;
                pieces.push_back(up);
            }
        }
    }
    for (const TensorAllocation & allocation : allocations) {
        const GgufMmap & mmap = mmaps[allocation.shard];
        if (!gguf_tensor_in_file(allocation.data_offset, allocation.tensor_offset,
                                 allocation.file_size, mmap.size()) ||
            allocation.file_size != ggml_nbytes(allocation.tensor)) {
            return fail(gguf_bounds_error("nemochonk", allocation.tensor->name,
                                          ggml_type_name(allocation.tensor->type),
                                          allocation.data_offset, allocation.tensor_offset,
                                          allocation.file_size, mmap.size()));
        }
        append_upload_pieces(pieces, allocation.tensor,
            static_cast<const uint8_t *>(mmap.data()) +
                allocation.data_offset + allocation.tensor_offset,
            allocation.file_size);
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        bool upload_ok = false;
        const size_t bytes = upload_pieces(pieces, 0, &upload_ok);
        if (!upload_ok) {
            return fail("weight upload failed");
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[nemochonk] uploaded %.2f GiB in %.2f s (%.2f GB/s, up to %d threads per device)\n",
                     bytes / 1073741824.0, s, s > 0 ? bytes / s / 1e9 : 0.0, upload_threads());
    }
    const auto t_upload_end = std::chrono::steady_clock::now();

    // Host token embedding table (CpuEmbedder dequantizes rows on demand).
    size_t token_shard = 0;
    int64_t token_tid = -1;
    for (size_t s = 0; s < shards.size(); ++s) {
        token_tid = gguf_find_tensor(shards[s].gctx, "token_embd.weight");
        if (token_tid >= 0) {
            token_shard = s;
            break;
        }
    }
    if (token_tid < 0) return fail("token_embd.weight missing from tensor table");
    const size_t token_relative_offset = gguf_get_tensor_offset(shards[token_shard].gctx, token_tid);
    const size_t token_size = gguf_get_tensor_size(shards[token_shard].gctx, token_tid);
    const size_t data_offset = gguf_get_data_offset(shards[token_shard].gctx);
    const GgufMmap & token_mmap = mmaps[token_shard];
    if (!gguf_tensor_in_file(data_offset, token_relative_offset, token_size, token_mmap.size()) ||
        token_size != ggml_nbytes(out.tok_embd)) {
        return fail(gguf_bounds_error("nemochonk", "token_embd.weight",
                                      ggml_type_name(out.tok_embd->type),
                                      data_offset, token_relative_offset, token_size,
                                      token_mmap.size()));
    }
    const size_t token_file_offset = data_offset + token_relative_offset;
    out.embedder.tok_embd_owned.assign(
        static_cast<const uint8_t *>(token_mmap.data()) + token_file_offset,
        static_cast<const uint8_t *>(token_mmap.data()) + token_file_offset + token_size);
    out.embedder.tok_embd_bytes = out.embedder.tok_embd_owned.data();
    out.embedder.tok_embd_type = gguf_get_tensor_type(shards[token_shard].gctx, token_tid);
    out.embedder.n_embd = out.n_embd;
    out.embedder.n_vocab = out.n_vocab;
    out.embedder.row_bytes = token_size / static_cast<size_t>(out.n_vocab);

    for (ShardSource & shard : shards) {
        gguf_free(shard.gctx);
        shard.gctx = nullptr;
    }

    const auto t_end = std::chrono::steady_clock::now();
    auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    std::fprintf(stderr,
        "[nemochonk] loaded: %d layers, %zu tensors, %.2f GiB on target (%.2f dense + %.2f MoE experts), "
        "%.2f GiB experts on expert device, %zu shard(s), vocab=%d, hparams: embd=%d heads=%d head_dim=%d ssm{conv=%d,state=%d,"
        "inner=%d,groups=%d} indexer{heads=%d,dim=%d,top_k=%d} moe{experts=%d,used=%d,latent=%d,scale=%.3f} "
        "eos=%d; metadata %.2f s, upload %.2f s\n",
        out.n_layer, allocations.size(),
        allocation_size / 1073741824.0, dense_alloc_size / 1073741824.0,
        target_expert_size / 1073741824.0, expert_size / 1073741824.0, shards.size(),
        out.n_vocab, out.n_embd, out.n_head, out.n_embd_head_k,
        out.ssm_d_conv, out.ssm_d_state, out.ssm_d_inner, out.ssm_n_group,
        out.indexer_n_head, out.indexer_head_size, out.indexer_top_k,
        out.n_expert, out.n_expert_used, out.moe_latent_size, out.expert_weights_scale,
        out.eos_id,
        secs(t_load_begin, t_upload_begin), secs(t_upload_begin, t_upload_end));
    if (!out.expert_buf) {
        std::fprintf(stderr, "[nemochonk] warning: no expert device; the full model is on the target device\n");
    }
    return true;
}

void free_nemochonk_weights(NemoChonkWeights & w) {
    if (w.buf) { ggml_backend_buffer_free(w.buf); w.buf = nullptr; }
    if (w.expert_buf) { ggml_backend_buffer_free(w.expert_buf); w.expert_buf = nullptr; }
    w.embedder.tok_embd_owned.clear();
    w.embedder.tok_embd_bytes = nullptr;
    w.embedder.tok_embd_type = GGML_TYPE_COUNT;
    if (w.ctx) { ggml_free(w.ctx); w.ctx = nullptr; }
    for (ggml_context * c : w.extra_meta_ctxs) {
        if (c) ggml_free(c);
    }
    w.extra_meta_ctxs.clear();
    if (w.fused_ctx) { ggml_free(w.fused_ctx); w.fused_ctx = nullptr; }
    w.layers.clear();
    w.mtp = NemoChonkMtpWeights{};
    w.tok_embd = nullptr;
    w.output = nullptr;
    w.output_norm = nullptr;
    w.hc_head_read = nullptr;
    w.backend = nullptr;
    w.expert_backend = nullptr;
    w.expert_split = false;
}

}  // namespace luce::common
