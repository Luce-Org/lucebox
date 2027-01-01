#include "device_select.h"

#include "common/chain_rollback_policy.h"
#include "common/gguf_inspect.h"
#include "common/gpu_runtime_compat.h"
#include "common/paged_attention_config.h"
#include "deepseek4/deepseek4_paged_cache.h"
#include "nemochonk/nemochonk_cache.h"
#include "nemochonk/nemochonk_loader.h"
#include "ggml-cuda.h"
#include "gguf.h"
#include "kvflash_pager.h"
#include "kv_quant.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <utility>

#if defined(__linux__) && (defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP))
#include "kfd_topology.h"

#include <unistd.h>
#endif

namespace luce::common {

namespace {

#if defined(__linux__) && (defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP))
std::string read_first_line(const std::filesystem::path & path) {
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    return line;
}

// Another process that holds a GPU, read from /sys/class/kfd/kfd/proc/<pid>:
// it has compute or copy queues there, or more than 64 MiB of device memory
// (vram_<gpu_id> also counts an APU's carve-out; it reads as a negative
// number when unused). Queues appear within a second of a server starting,
// before its weights load, and a split server holds every GPU it spans.
// Opening a runtime context alone does neither, so tools that only enumerate
// devices do not count, and neither does this process.
struct KfdGpuUser {
    std::string pid;
    std::string name;   // /proc/<pid>/comm
    std::string model;  // first .gguf on its command line
    std::vector<uint32_t> gpu_ids;
};

std::string first_gguf_argument(const std::string & pid) {
    std::ifstream in("/proc/" + pid + "/cmdline", std::ios::binary);
    std::string arg;
    while (std::getline(in, arg, '\0')) {
        if (arg.size() > 5 && arg.compare(arg.size() - 5, 5, ".gguf") == 0) {
            return std::filesystem::path(arg).filename().string();
        }
    }
    return {};
}

std::vector<KfdGpuUser> kfd_other_gpu_users(const std::vector<uint32_t> & gpu_ids) {
    namespace fs = std::filesystem;
    constexpr long long kMemoryThreshold = 64ll << 20;
    std::vector<KfdGpuUser> users;
    std::error_code ec;
    const std::string self = std::to_string(getpid());
    // Processes and queues can disappear while this snapshot is read.
    for (auto proc = fs::directory_iterator("/sys/class/kfd/kfd/proc", ec);
         !ec && proc != fs::directory_iterator(); proc.increment(ec)) {
        KfdGpuUser user;
        user.pid = proc->path().filename().string();
        if (user.pid == self) continue;
        std::vector<std::string> queue_gpus;
        std::error_code queue_ec;
        for (auto queue = fs::directory_iterator(proc->path() / "queues", queue_ec);
             !queue_ec && queue != fs::directory_iterator(); queue.increment(queue_ec)) {
            queue_gpus.push_back(read_first_line(queue->path() / "gpuid"));
        }
        for (uint32_t gpu_id : gpu_ids) {
            const std::string id = std::to_string(gpu_id);
            const bool queues =
                std::find(queue_gpus.begin(), queue_gpus.end(), id) != queue_gpus.end();
            const long long memory = (long long) std::strtoull(
                read_first_line(proc->path() / ("vram_" + id)).c_str(), nullptr, 10);
            if (gpu_id && (queues || memory > kMemoryThreshold)) user.gpu_ids.push_back(gpu_id);
        }
        if (user.gpu_ids.empty()) continue;
        user.name = read_first_line("/proc/" + user.pid + "/comm");
        user.model = first_gguf_argument(user.pid);
        users.push_back(std::move(user));
    }
    return users;
}

// Mark the devices other processes hold, naming each process, its model and
// every device it spans: "pid 42 luce_server ds4.gguf on hip:0+hip:1".
void mark_busy_devices(std::vector<GpuDeviceInfo> & devices,
                       const std::vector<uint32_t> & gpu_ids) {
    const std::vector<KfdGpuUser> users = kfd_other_gpu_users(gpu_ids);
    const std::string backend = placement_backend_name(compiled_placement_backend());
    for (size_t d = 0; d < devices.size(); ++d) {
        for (const KfdGpuUser & user : users) {
            if (!gpu_ids[d] || std::find(user.gpu_ids.begin(), user.gpu_ids.end(),
                                         gpu_ids[d]) == user.gpu_ids.end()) {
                continue;
            }
            std::string spans;
            for (size_t other = 0; other < devices.size(); ++other) {
                if (gpu_ids[other] && std::find(user.gpu_ids.begin(), user.gpu_ids.end(),
                                                gpu_ids[other]) != user.gpu_ids.end()) {
                    spans += (spans.empty() ? "" : "+") + backend + ":" +
                             std::to_string(devices[other].index);
                }
            }
            std::string & by = devices[d].busy_by;
            by += std::string(by.empty() ? "" : "; ") + "pid " + user.pid +
                  (user.name.empty() ? "" : " " + user.name) +
                  (user.model.empty() ? "" : " " + user.model) + " on " + spans;
            devices[d].busy = true;
        }
    }
}
#endif

}  // namespace

std::vector<GpuDeviceInfo> enumerate_gpu_devices(bool query_free) {
    std::vector<GpuDeviceInfo> devices;
    const int count = ggml_backend_cuda_get_device_count();
#if defined(__linux__) && (defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP))
    std::vector<uint32_t> gpu_ids(query_free ? (size_t) std::max(count, 0) : 0, 0);
#endif
    for (int i = 0; i < count; ++i) {
        GpuDeviceInfo info;
        info.index = i;
        char description[256] = {};
        ggml_backend_cuda_get_device_description(i, description, sizeof(description));
        info.name = description;
        if (query_free) {
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            ggml_backend_cuda_get_device_memory(i, &free_bytes, &total_bytes);
            info.free_bytes = free_bytes;
        }
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) {
            info.total_bytes = prop.totalGlobalMem;
            info.integrated = prop.integrated != 0;
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
            info.arch = prop.gcnArchName;
            const size_t features = info.arch.find(':');
            if (features != std::string::npos) info.arch.resize(features);
#if defined(__linux__)
            char pci_address[32] = {};
            if (query_free &&
                hipDeviceGetPCIBusId(pci_address, sizeof(pci_address), i) == hipSuccess) {
                gpu_ids[(size_t) i] = detail::kfd_gpu_id(
                    "/sys/class/kfd/kfd/topology/nodes", pci_address);
            }
#endif
#else
            info.arch = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
#endif
        }
        devices.push_back(std::move(info));
    }
#if defined(__linux__) && (defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP))
    if (query_free) mark_busy_devices(devices, gpu_ids);
#endif
    return devices;
}

namespace {

// Expand a single or split GGUF path (<stem>-<idx>-of-<total>.gguf, any zero-
// padded width matching qwen4exp_loader's discover_shard_paths) into all shard
// paths in order (1..total) and sum their file sizes. When
// `allow_missing_extra_shards` is true (e.g. qwen4exp with standalone `--ple`),
// absent shards after shard 1 are skipped instead of failing.
bool gguf_shard_paths(const std::string & path,
                      std::vector<std::string> & shards_out,
                      uint64_t & file_bytes_out,
                      bool allow_missing_extra_shards = false) {
    namespace fs = std::filesystem;
    shards_out.clear();
    file_bytes_out = 0;

    std::error_code ec;
    const uint64_t first = fs::file_size(path, ec);
    if (ec) return false;

    const fs::path p(path);
    const std::string file = p.filename().string();
    constexpr std::string_view kExt = ".gguf";
    auto single = [&]() {
        shards_out.push_back(path);
        file_bytes_out = first;
        return true;
    };
    if (file.size() <= kExt.size() ||
        file.compare(file.size() - kExt.size(), kExt.size(), kExt) != 0) {
        return single();
    }
    const std::string stem = file.substr(0, file.size() - kExt.size());
    const size_t of = stem.rfind("-of-");
    if (of == std::string::npos) return single();

    const std::string total_str = stem.substr(of + 4);
    if (total_str.empty() || total_str.size() > 9) return single();
    for (char c : total_str) {
        if (c < '0' || c > '9') return single();
    }
    size_t idx_start = of;
    while (idx_start > 0 && stem[idx_start - 1] >= '0' && stem[idx_start - 1] <= '9') {
        --idx_start;
    }
    if (idx_start == 0 || stem[idx_start - 1] != '-') return single();
    const std::string idx_str = stem.substr(idx_start, of - idx_start);
    if (idx_str.empty() || idx_str.size() > 9) return single();

    const int index = std::atoi(idx_str.c_str());
    const int parts = std::atoi(total_str.c_str());
    if (index < 1 || parts < 1 || index > parts || parts > 99999) return single();

    const std::string prefix = stem.substr(0, idx_start);
    shards_out.reserve((size_t) parts);
    for (int part = 1; part <= parts; ++part) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%0*d", (int) idx_str.size(), part);
        const fs::path sibling =
            p.parent_path() / (prefix + buf + "-of-" + total_str + ".gguf");
        std::error_code sec;
        const uint64_t size = fs::file_size(sibling, sec);
        if (sec) {
            std::error_code eec;
            const bool exists = fs::exists(sibling, eec);
            if (allow_missing_extra_shards && part > 1 && !eec && !exists) {
                continue;
            }
            shards_out.clear();
            file_bytes_out = 0;
            return false;
        }
        shards_out.push_back(sibling.string());
        file_bytes_out = sat_add_u64(file_bytes_out, size);
    }
    return !shards_out.empty();
}

// Parse the layer index from "blk.<layer>.*".
bool parse_blk_layer(const char * name, uint32_t & layer_out) {
    if (!name || std::strncmp(name, "blk.", 4) != 0) return false;
    const char * p = name + 4;
    if (*p < '0' || *p > '9') return false;
    uint32_t layer = 0;
    while (*p >= '0' && *p <= '9') {
        if (layer > 100000u) return false;
        layer = layer * 10u + (uint32_t) (*p - '0');
        ++p;
    }
    if (*p != '.') return false;
    layer_out = layer;
    return true;
}

// Safe wrapper around ggml_row_size() that rejects invalid or unaligned widths
// instead of tripping ggml's internal assertions on malformed GGUF metadata.
uint64_t checked_row_size(ggml_type type, uint32_t ne) {
    if (ne == 0 || (int) type < 0 || type >= GGML_TYPE_COUNT) return 0;
    const int64_t blck = ggml_blck_size(type);
    if (blck <= 0 || ((int64_t) ne % blck) != 0) return 0;
    return (uint64_t) ggml_row_size(type, (int64_t) ne);
}

// A u32/i32 scalar header value (or the uniform value of a u32/i32 per-layer
// array, matching common/gguf_kv.h for real Inkling2 GGUFs), or `fallback`.
uint32_t gguf_u32_or(const gguf_context * gctx, const std::string & key, uint32_t fallback) {
    const int64_t id = gguf_find_key(gctx, key.c_str());
    if (id < 0) return fallback;
    const gguf_type kv_type = gguf_get_kv_type(gctx, id);
    if (kv_type == GGUF_TYPE_UINT32) return gguf_get_val_u32(gctx, id);
    if (kv_type == GGUF_TYPE_INT32) {
        const int32_t v = gguf_get_val_i32(gctx, id);
        return v < 0 ? fallback : static_cast<uint32_t>(v);
    }
    if (kv_type == GGUF_TYPE_ARRAY) {
        const gguf_type arr_type = gguf_get_arr_type(gctx, id);
        if (arr_type != GGUF_TYPE_UINT32 && arr_type != GGUF_TYPE_INT32) return fallback;
        const size_t n = gguf_get_arr_n(gctx, id);
        if (n == 0) return fallback;
        const void * raw = gguf_get_arr_data(gctx, id);
        if (arr_type == GGUF_TYPE_UINT32) {
            const auto * arr = static_cast<const uint32_t *>(raw);
            for (size_t i = 1; i < n; ++i) {
                if (arr[i] != arr[0]) return fallback;
            }
            return arr[0];
        }
        const auto * arr = static_cast<const int32_t *>(raw);
        if (arr[0] < 0) return fallback;
        for (size_t i = 1; i < n; ++i) {
            if (arr[i] != arr[0]) return fallback;
        }
        return static_cast<uint32_t>(arr[0]);
    }
    return fallback;
}

uint32_t gguf_u32(const gguf_context * gctx, const std::string & key) {
    return gguf_u32_or(gctx, key, 0);
}

std::string gguf_key_or_alias(const gguf_context * gctx, const std::string & prefix,
                              const char * primary, const char * alias) {
    const std::string p = prefix + primary;
    if (gguf_find_key(gctx, p.c_str()) >= 0) return p;
    if (alias) {
        const std::string a = prefix + alias;
        if (gguf_find_key(gctx, a.c_str()) >= 0) return a;
    }
    return p;
}

std::vector<int32_t> gguf_i32_array(const gguf_context * gctx, const std::string & key) {
    const int64_t id = gguf_find_key(gctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(gctx, id) != GGUF_TYPE_ARRAY) return {};
    const gguf_type type = gguf_get_arr_type(gctx, id);
    if (type != GGUF_TYPE_UINT32 && type != GGUF_TYPE_INT32) return {};
    const size_t n = gguf_get_arr_n(gctx, id);
    if (n == 0) return {};
    const void * raw = gguf_get_arr_data(gctx, id);
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = type == GGUF_TYPE_UINT32
            ? static_cast<int32_t>(static_cast<const uint32_t *>(raw)[i])
            : static_cast<const int32_t *>(raw)[i];
    }
    return out;
}

std::vector<bool> gguf_bool_array(const gguf_context * gctx, const std::string & key) {
    const int64_t id = gguf_find_key(gctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(gctx, id) != GGUF_TYPE_ARRAY) return {};
    if (gguf_get_arr_type(gctx, id) != GGUF_TYPE_BOOL) return {};
    const size_t n = gguf_get_arr_n(gctx, id);
    if (n == 0) return {};
    const auto * raw = static_cast<const int8_t *>(gguf_get_arr_data(gctx, id));
    std::vector<bool> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = (raw[i] != 0);
    return out;
}

struct Inkling2TwoDsdInfo {
    bool     active = false;
    uint32_t n_layer = 5;
    uint32_t n_head_kv = 8;
    uint32_t head_dim = 128;
};

// Matches Inkling2Backend::resolve_dspark_path() + is_inkling2_2dsd_drafter_path()
// and reads the 2DSD drafter KV dimensions from config.json.
Inkling2TwoDsdInfo inspect_inkling2_2dsd(const std::string & model_path,
                                         const std::string & draft_path,
                                         int verify_width) {
    Inkling2TwoDsdInfo info;
    if (verify_width == 1) return info;
    namespace fs = std::filesystem;
    std::error_code ec;
    std::string resolved = draft_path;
    if (resolved.empty()) {
        if (const char * env = std::getenv("LUCE_INKLING2_DSPARK")) {
            if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0) return info;
            if (*env) resolved = env;
        }
        if (resolved.empty() && !model_path.empty()) {
            const fs::path cand = fs::path(model_path).parent_path() / "mtp.safetensors";
            if (fs::is_regular_file(cand, ec)) {
                resolved = cand.string();
            }
        }
    } else if (resolved == "0" || resolved == "off" || resolved == "none") {
        return info;
    }
    if (resolved.empty()) return info;

    const fs::path p(resolved);
    fs::path cfg_path;
    if (fs::is_directory(p, ec)) {
        cfg_path = p / "config.json";
    } else if (fs::is_regular_file(p, ec)) {
        cfg_path = p.parent_path() / "config.json";
    } else {
        return info;
    }
    if (!fs::is_regular_file(cfg_path, ec)) return info;
    std::ifstream ifs(cfg_path);
    if (!ifs) return info;
    try {
        const nlohmann::json j = nlohmann::json::parse(ifs);
        if (!j.is_object() || !j.contains("loopedtf_drafter") || !j["loopedtf_drafter"].is_object()) {
            return info;
        }
        info.active = true;
        auto read_u32 = [&](const char * k, uint32_t def) -> uint32_t {
            if (!j.contains(k) || !j[k].is_number_integer()) return def;
            const int64_t v = j[k].get<int64_t>();
            return (v > 0 && v <= 1000000) ? (uint32_t) v : def;
        };
        info.n_layer   = read_u32("num_hidden_layers", 5u);
        info.n_head_kv = read_u32("num_key_value_heads", 8u);
        info.head_dim  = read_u32("head_dim", 128u);
    } catch (...) {
        return {};
    }
    return info;
}

uint64_t deepseek4_kv_cache_bytes_from_gguf(const gguf_context * gctx,
                                            const std::string & arch,
                                            int max_ctx,
                                            const GgufKvCacheOptions & opts) {
    const std::string pre = arch + ".";
    const bool is_v41 = (arch == "deepseek41");
    const uint32_t n_layer = gguf_u32(gctx, gguf_key_or_alias(gctx, pre, "block_count", "num_hidden_layers"));
    const uint32_t head_dim = gguf_u32(gctx, gguf_key_or_alias(gctx, pre, "attention.key_length", "head_dim"));
    const uint32_t n_swa = gguf_u32(gctx, gguf_key_or_alias(gctx, pre, "attention.sliding_window", "sliding_window"));
    if (n_layer == 0 || n_layer > 1024u || head_dim == 0 || n_swa == 0) return 0;

    const uint32_t n_embd = gguf_u32_or(gctx, gguf_key_or_alias(gctx, pre, "embedding_length", "hidden_size"), 0u);
    const uint32_t n_hc = gguf_u32_or(gctx, gguf_key_or_alias(gctx, pre, "hyper_connection.count", "hc_mult"), 4u);
    const uint32_t idx_dim = gguf_u32_or(
        gctx, gguf_key_or_alias(gctx, pre, "attention.indexer.key_length", "index_head_dim"), 128u);

    const std::string ratios_key = gguf_key_or_alias(gctx, pre, "attention.compress_ratios", "compress_ratios");
    const std::vector<int32_t> raw_ratios = gguf_i32_array(gctx, ratios_key);
    std::vector<uint32_t> ratios;
    if (raw_ratios.size() == n_layer) {
        ratios.resize(n_layer);
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (raw_ratios[il] < 0) return 0;
            const uint32_t r = (uint32_t) raw_ratios[il];
            const bool ok = is_v41 ? (r == 0 || r == 1 || r == 2) : (r == 0 || r == 4 || r == 128);
            if (!ok) return 0;
            ratios[il] = r;
        }
    } else if (!is_v41) {
        ratios.resize(n_layer, 0);
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (il < 2) ratios[il] = 0;
            else ratios[il] = (il & 1u) == 0 ? 4u : 128u;
        }
    } else {
        return 0;
    }

    const std::string kv_src_key = gguf_key_or_alias(gctx, pre, "attention.kv_source_layers", "kv_source_layer_ids");
    const std::string idx_src_key = gguf_key_or_alias(gctx, pre, "attention.index_source_layers", "index_source_layer_ids");
    const bool kv_declared = gguf_find_key(gctx, kv_src_key.c_str()) >= 0;
    const bool idx_declared = gguf_find_key(gctx, idx_src_key.c_str()) >= 0;
    std::vector<bool> is_kv_src(n_layer, false);
    std::vector<bool> is_idx_src(n_layer, false);
    if (kv_declared) {
        for (int32_t id : gguf_i32_array(gctx, kv_src_key)) {
            if (id >= 0 && (uint32_t) id < n_layer) is_kv_src[(size_t) id] = true;
        }
    }
    if (idx_declared) {
        for (int32_t id : gguf_i32_array(gctx, idx_src_key)) {
            if (id >= 0 && (uint32_t) id < n_layer) is_idx_src[(size_t) id] = true;
        }
    }

    std::vector<DeepSeek4LayerGeometry> geoms;
    geoms.reserve(n_layer);
    for (uint32_t il = 0; il < n_layer; ++il) {
        bool kv_src = kv_declared ? is_kv_src[il] : !is_v41;
        bool idx_src = idx_declared ? is_idx_src[il] : (!is_v41 && ratios[il] == 4);
        if (is_v41 && ratios[il] > 0) {
            if (!kv_declared) {
                char name[96];
                std::snprintf(name, sizeof(name), "blk.%u.attn_compressor_kv.weight", il);
                kv_src = gguf_find_tensor(gctx, name) >= 0;
            }
            if (!idx_declared) {
                char name[96];
                std::snprintf(name, sizeof(name), "blk.%u.indexer.attn_q_b.weight", il);
                idx_src = gguf_find_tensor(gctx, name) >= 0;
            }
        }
        geoms.push_back(deepseek4_layer_geometry_from_ratio(
            ratios[il], (int64_t) head_dim, (int64_t) n_swa, (int64_t) idx_dim,
            kv_src, idx_src));
    }

    uint64_t single_cache = 0;
    for (const DeepSeek4LayerGeometry & g : geoms) {
        single_cache = sat_add_u64(single_cache,
            sat_mul_u64(sat_mul_u64((uint64_t) g.raw_rows, (uint64_t) g.head_dim), sizeof(uint16_t)));
        if (!g.has_comp) continue;
        const uint64_t comp_cap = (uint64_t) g.comp_capacity(max_ctx);
        single_cache = sat_add_u64(single_cache,
            sat_mul_u64(sat_mul_u64(comp_cap, (uint64_t) g.head_dim), sizeof(uint16_t)));
        if (g.has_comp_state()) {
            single_cache = sat_add_u64(single_cache,
                sat_mul_u64(sat_mul_u64((uint64_t) g.comp_state_rows, (uint64_t) g.comp_width), sizeof(float) * 2));
        }
        if (g.has_index) {
            single_cache = sat_add_u64(single_cache,
                sat_mul_u64(sat_mul_u64(comp_cap, (uint64_t) g.index_dim), sizeof(uint16_t)));
            if (g.has_index_state()) {
                single_cache = sat_add_u64(single_cache,
                    sat_mul_u64(sat_mul_u64((uint64_t) g.index_state_rows, (uint64_t) g.index_state_width),
                                sizeof(float) * 2));
            }
        }
    }
    single_cache = sat_add_u64(single_cache,
        sat_mul_u64(sat_mul_u64((uint64_t) n_hc, (uint64_t) n_embd), sizeof(float)));
    // Match deepseek4_index_selection_store_bytes() for V4.1 shared index top-k.
    if (is_v41) {
        const uint32_t top_k = gguf_u32_or(
            gctx, gguf_key_or_alias(gctx, pre, "attention.indexer.top_k", "index_topk"), 512u);
        const std::string cand_key =
            gguf_key_or_alias(gctx, pre, "attention.candidate_source_layer", "candidate_source_layer_id");
        const uint32_t cand_blocks = gguf_u32_or(gctx, cand_key, UINT32_MAX) != UINT32_MAX
            ? gguf_u32(gctx, gguf_key_or_alias(gctx, pre, "attention.candidate_topk_blocks", "candidate_topk_blocks"))
            : 0u;
        const uint64_t rows = sat_add_u64((uint64_t) top_k, (uint64_t) cand_blocks);
        const uint64_t max_pass = sat_add_u64(4096ull, (uint64_t) n_swa);
        const uint64_t cols = std::max<uint64_t>(std::min<uint64_t>((uint64_t) max_ctx, max_pass), 1024ull);
        single_cache = sat_add_u64(single_cache, sat_mul_u64(sat_mul_u64(rows, cols), sizeof(int32_t)));
    }

    if (!opts.paged_attention) return single_cache;

    const uint32_t slots = (uint32_t) std::max(1, opts.max_concurrency);
    uint32_t physical_blocks = 0;
    DeepSeek4PagedCachePlan paged_plan;
    if (!plan_deepseek4_paged_pool_blocks((uint32_t) max_ctx, slots, opts.kv_pool_tokens, physical_blocks) ||
        !plan_deepseek4_paged_cache(head_dim, idx_dim, slots, (uint32_t) max_ctx, physical_blocks, geoms, paged_plan)) {
        return single_cache;
    }
    uint64_t total = paged_plan.total_persistent_bytes;
    if (opts.with_vision) {
        total = sat_add_u64(total, sat_mul_u64(single_cache, (uint64_t) slots));
    }
    return total;
}

}  // namespace

bool gguf_inkling2_uses_2dsd(const std::string & model_path,
                             const std::string & draft_path,
                             int verify_width) {
    return inspect_inkling2_2dsd(model_path, draft_path, verify_width).active;
}

uint64_t gguf_model_bytes(const std::string & path) {
    std::vector<std::string> shards;
    uint64_t file_bytes = 0;
    if (!gguf_shard_paths(path, shards, file_bytes)) return 0;
    return file_bytes;
}

GgufModelMemory gguf_model_memory(const std::string & path, bool allow_missing_extra_shards) {
    GgufModelMemory mem;
    std::vector<std::string> shards;
    uint64_t file_bytes = 0;
    if (!gguf_shard_paths(path, shards, file_bytes, allow_missing_extra_shards)) return mem;

    mem.total_bytes = file_bytes;
    mem.dense_bytes = file_bytes;

    gguf_init_params params{};
    params.no_alloc = true;
    gguf_context * g0 = gguf_init_from_file(shards[0].c_str(), params);
    if (!g0) return mem;

    const int64_t arch_id = gguf_find_key(g0, "general.architecture");
    const std::string arch =
        (arch_id >= 0 && gguf_get_kv_type(g0, arch_id) == GGUF_TYPE_STRING)
            ? gguf_get_val_str(g0, arch_id) : "";
    if (!arch_supports_expert_parallel(arch)) {
        gguf_free(g0);
        return mem;
    }

    const bool is_qwen4exp = (arch == "qwen4exp");
    const bool is_ds4 = arch_is_deepseek4_family(arch);
    const bool is_nemochonk = (arch == "nemochonk");
    const std::string blocks_key = is_ds4
        ? gguf_key_or_alias(g0, arch + ".", "block_count", "num_hidden_layers")
        : (arch + ".block_count");
    const uint32_t n_blocks = gguf_u32(g0, blocks_key);
    const uint32_t n_nextn = gguf_u32(g0, arch + ".nextn_predict_layers");
    const uint32_t trunk_layers =
        (n_nextn > 0 && n_nextn < n_blocks) ? (n_blocks - n_nextn) : UINT32_MAX;

    uint64_t dense = 0;
    uint64_t experts = 0;
    bool has_unstreamable = false;
    bool all_opened = true;
    auto accumulate = [&](const gguf_context * gctx) {
        const int64_t n_tensors = gguf_get_n_tensors(gctx);
        for (int64_t tid = 0; tid < n_tensors; ++tid) {
            const char * name = gguf_get_tensor_name(gctx, tid);
            if (!name) continue;
            // Architecture-specific host-only tables: qwen4exp, deepseek4 and
            // nemochonk keep token_embd on CPU, while inkling2 uploads every
            // raw tensor to the target GPU.
            if ((is_qwen4exp || is_ds4 || is_nemochonk) &&
                std::strcmp(name, "token_embd.weight") == 0) {
                continue;
            }
            if (is_qwen4exp && std::strcmp(name, "per_layer_token_embd.weight") == 0) {
                continue;
            }
            if (is_ds4 && std::strstr(name, ".engram_embd.") != nullptr) {
                continue;
            }
            const uint64_t sz = (uint64_t) gguf_get_tensor_size(gctx, tid);
            uint32_t il = 0;
            const bool is_trunk = is_nemochonk || !parse_blk_layer(name, il) || il < trunk_layers;
            const bool is_expert = is_trunk &&
                std::strstr(name, "ffn_") != nullptr &&
                std::strstr(name, "_exps") != nullptr;
            if (is_expert) {
                const ggml_type ttype = gguf_get_tensor_type(gctx, tid);
                if (ttype == GGML_TYPE_Q3_1_ROCMFP3_MIX || ttype == GGML_TYPE_Q2_1_ROCMFP2_MIX ||
                    ttype == GGML_TYPE_LUCE_LUTVQ) {
                    has_unstreamable = true;
                }
                experts = sat_add_u64(experts, sz);
            } else {
                dense = sat_add_u64(dense, sz);
            }
        }
    };

    accumulate(g0);
    gguf_free(g0);
    for (size_t s = 1; s < shards.size(); ++s) {
        gguf_context * gs = gguf_init_from_file(shards[s].c_str(), params);
        if (!gs) {
            all_opened = false;
            break;
        }
        accumulate(gs);
        gguf_free(gs);
    }
    if (all_opened && is_nemochonk && n_nextn == 0) {
        std::string sidecar_path, sidecar_err;
        if (find_nemochonk_mtp_sidecar(path, sidecar_path, sidecar_err) &&
            !sidecar_path.empty()) {
            gguf_context * g_mtp = gguf_init_from_file(sidecar_path.c_str(), params);
            if (g_mtp) {
                accumulate(g_mtp);
                gguf_free(g_mtp);
            }
        }
    }

    if (all_opened && (dense > 0 || experts > 0)) {
        mem.dense_bytes = dense;
        mem.expert_bytes = experts;
        mem.total_bytes = sat_add_u64(dense, experts);
        mem.has_expert_split = (experts > 0);
        mem.has_unstreamable_experts = has_unstreamable;
    }
    return mem;
}

uint64_t gguf_kv_cache_bytes(const std::string & path, int max_ctx,
                             const GgufKvCacheOptions & opts) {
    if (max_ctx <= 0) return 0;
    gguf_init_params params{};
    params.no_alloc = true;
    gguf_context * gctx = gguf_init_from_file(path.c_str(), params);
    if (!gctx) return 0;

    uint64_t bytes = 0;
    const int64_t arch_id = gguf_find_key(gctx, "general.architecture");
    const std::string arch =
        (arch_id >= 0 && gguf_get_kv_type(gctx, arch_id) == GGUF_TYPE_STRING)
            ? gguf_get_val_str(gctx, arch_id) : "";
    const uint64_t slots = (uint64_t) std::max(1, opts.max_concurrency);
    if (arch == "qwen35" || arch == "qwen35moe") {
        const std::string pre = arch + ".";
        uint32_t n_layer = 0;
        std::string error;
        const uint32_t n_head_kv = gguf_u32(gctx, pre + "attention.head_count_kv");
        const uint32_t key_length = gguf_u32(gctx, pre + "attention.key_length");
        const uint32_t value_length = gguf_u32(gctx, pre + "attention.value_length");
        const uint32_t v_len = value_length ? value_length : key_length;
        const uint32_t interval = gguf_u32(gctx, pre + "full_attention_interval");
        if (n_head_kv && key_length && interval &&
            derive_effective_target_layer_count(
                arch, gguf_u32(gctx, pre + "block_count"),
                gguf_u32(gctx, pre + "nextn_predict_layers"), n_layer, error)) {
            ggml_type kv_k = GGML_TYPE_Q4_0, kv_v = GGML_TYPE_Q4_0;
            luce::resolve_kv_types(kv_k, kv_v, opts.cache_type_k, opts.cache_type_v);
            const uint64_t rk = checked_row_size(kv_k, key_length);
            const uint64_t rv = checked_row_size(kv_v, v_len);
            const uint64_t n_full = (uint64_t) n_layer / (uint64_t) interval;
            if (rk > 0 && rv > 0 && n_full > 0) {
                const uint64_t per_tok = sat_mul_u64(
                    sat_mul_u64(n_full, (uint64_t) n_head_kv), sat_add_u64(rk, rv));
                bytes = sat_mul_u64(per_tok, (uint64_t) max_ctx);
            }
        }
    } else if (arch == "qwen4exp") {
        // Matches Qwen4ExpBackend::load_target() / create_qwen4exp_cache():
        // full-attention K/V (normalized KVFlash pool), per-layer QSA indexer /
        // recall caches, and enabled MTP K/V (always sized to logical max_ctx).
        const uint32_t n_layer_all = gguf_u32(gctx, "qwen4exp.block_count");
        const uint32_t n_nextn = gguf_u32(gctx, "qwen4exp.nextn_predict_layers");
        const uint32_t n_layer = n_nextn < n_layer_all ? (n_layer_all - n_nextn) : 0;
        const uint32_t n_head_kv = gguf_u32(gctx, "qwen4exp.attention.head_count_kv");
        const uint32_t head_k = gguf_u32(gctx, "qwen4exp.attention.key_length");
        const uint32_t head_v_raw = gguf_u32(gctx, "qwen4exp.attention.value_length");
        const uint32_t head_v = head_v_raw ? head_v_raw : head_k;
        const uint32_t fai = gguf_u32(gctx, "qwen4exp.full_attention_interval");
        const uint32_t idx_dim = gguf_u32(gctx, "qwen4exp.attention.indexer.key_length");
        const std::vector<int32_t> ratios =
            gguf_i32_array(gctx, "qwen4exp.attention.compress_ratios");
        std::vector<uint32_t> full_ratios;
        if (ratios.size() >= n_layer && n_layer > 0) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                if (ratios[il] > 0) full_ratios.push_back((uint32_t) ratios[il]);
            }
        } else if (fai > 0) {
            full_ratios.assign(n_layer / fai, 1u);
        }
        const uint64_t n_full = (uint64_t) full_ratios.size();
        if (n_full > 0 && n_head_kv > 0 && head_k > 0) {
            const ggml_type req =
                opts.cache_type_k != GGML_TYPE_COUNT ? opts.cache_type_k : opts.cache_type_v;
            const ggml_type kv_type =
                (req == GGML_TYPE_F16 || req == GGML_TYPE_Q8_0) ? req : GGML_TYPE_F16;
            const uint64_t rk = checked_row_size(kv_type, head_k);
            const uint64_t rv = checked_row_size(kv_type, head_v);
            if (rk > 0 && rv > 0) {
                const uint64_t kv_per_layer = sat_mul_u64((uint64_t) n_head_kv, sat_add_u64(rk, rv));
                // Normalize explicit KVFlash pool to match kvflash_pool_from_env().
                int norm_pool = opts.kvflash_pool;
                if (norm_pool > 0) {
                    norm_pool = ((norm_pool + 255) / 256) * 256;
                    const int floor_toks =
                        ((KvFlashPager::min_pool_tokens(KvFlashConfig{}) + 255) / 256) * 256;
                    if (norm_pool < floor_toks) norm_pool = floor_toks;
                    if (norm_pool > max_ctx) norm_pool = (max_ctx / 256) * 256;
                }
                const bool kvflash_pooled = (norm_pool < 0) || (norm_pool > 0 && norm_pool < max_ctx);
                const uint64_t attn_rows = norm_pool < 0
                    ? 0ull
                    : (uint64_t) (kvflash_pooled ? norm_pool : max_ctx);
                const uint64_t attn_bytes = sat_mul_u64(
                    sat_mul_u64(sat_mul_u64(slots, n_full), kv_per_layer), attn_rows);
                uint64_t idx_bytes = 0;
                const bool qsa_recall = opts.kvflash_recall &&
                    compiled_placement_backend() == PlacementBackend::Hip;
                if (idx_dim > 0 && (!kvflash_pooled || qsa_recall)) {
                    const uint64_t raw_elem = kvflash_pooled ? sizeof(uint16_t) : sizeof(float);
                    const uint64_t raw_per_layer = sat_mul_u64(
                        sat_mul_u64((uint64_t) idx_dim, raw_elem), (uint64_t) max_ctx);
                    uint64_t per_slot_idx = 0;
                    for (uint32_t r : full_ratios) {
                        const uint64_t comp_rows =
                            sat_add_u64(((uint64_t) max_ctx + (uint64_t) r - 1ull) / (uint64_t) r, 1ull);
                        const uint64_t comp_bytes = sat_mul_u64(
                            sat_mul_u64((uint64_t) idx_dim, sizeof(float)), comp_rows);
                        per_slot_idx = sat_add_u64(per_slot_idx, sat_add_u64(raw_per_layer, comp_bytes));
                    }
                    idx_bytes = sat_mul_u64(slots, per_slot_idx);
                }
                const bool draft_disabled = (opts.verify_width == 1) || (opts.draft_path == "0");
                const bool has_mtp = !draft_disabled &&
                    (n_nextn == 1 || !opts.draft_path.empty());
                const uint64_t mtp_bytes = has_mtp
                    ? sat_mul_u64(sat_mul_u64(slots <= 4 ? slots : 1ull, kv_per_layer), (uint64_t) max_ctx)
                    : 0ull;
                bytes = sat_add_u64(sat_add_u64(attn_bytes, idx_bytes), mtp_bytes);
            }
        }
    } else if (arch_is_inkling2_family(arch)) {
        // Matches Inkling2Backend::load_all() / create_inkling2_cache():
        // global-attention K/V across effective loop visits (with 2048 context
        // floor); under 2DSD, global coda layers also keep n_passes planes,
        // plus 5-layer F16 draft KV and up to 8 slots. Without 2DSD, Inkling2
        // allocates a single sequence slot.
        const std::string pre = arch + ".";
        const bool is_loop = (arch == "inkling2_loop");
        const uint32_t n_layer_phys = gguf_u32(gctx, pre + "block_count");
        const uint32_t n_head_kv = gguf_u32(gctx, pre + "attention.head_count_kv");
        const uint32_t head_dim = gguf_u32(gctx, pre + "attention.key_length");
        const std::vector<bool> swa_pat =
            gguf_bool_array(gctx, pre + "attention.sliding_window_pattern");
        if (n_layer_phys > 0 && n_head_kv > 0 && head_dim > 0 &&
            swa_pat.size() == n_layer_phys) {
            const uint32_t core_start = is_loop ? gguf_u32_or(gctx, pre + "loop.start", 6u) : 0;
            const uint32_t core_end = is_loop ? gguf_u32_or(gctx, pre + "loop.end", 18u) : 0;
            const uint32_t n_passes = is_loop ? gguf_u32_or(gctx, pre + "loop.count", 3u) : 1;
            const Inkling2TwoDsdInfo twodsd =
                inspect_inkling2_2dsd(path, opts.draft_path, opts.verify_width);
            uint64_t n_global = 0;
            for (uint32_t il = 0; il < n_layer_phys; ++il) {
                if (!swa_pat[il]) {
                    const bool multi_plane = is_loop && il >= core_start &&
                        (twodsd.active || il < core_end);
                    n_global = sat_add_u64(n_global, multi_plane ? (uint64_t) n_passes : 1ull);
                }
            }
            const uint64_t eff_slots = (twodsd.active && opts.max_concurrency > 1)
                ? (uint64_t) std::min(opts.max_concurrency, 8)
                : 1ull;
            const uint64_t eff_ctx = (uint64_t) std::max(2048, max_ctx);
            if (n_global > 0) {
                ggml_type kv_type = GGML_TYPE_Q8_0;
                if (opts.cache_type_k != GGML_TYPE_COUNT) {
                    kv_type = opts.cache_type_k;
                } else if (const char * env_kv = std::getenv("LUCE_INKLING2_KV_TYPE")) {
                    if (std::strcmp(env_kv, "f16") == 0 || std::strcmp(env_kv, "F16") == 0) {
                        kv_type = GGML_TYPE_F16;
                    }
                }
                kv_type = (kv_type == GGML_TYPE_F16 || kv_type == GGML_TYPE_Q8_0)
                    ? kv_type : GGML_TYPE_Q8_0;
                const uint64_t kv_row_b = checked_row_size(kv_type, head_dim);
                if (kv_row_b > 0) {
                    const uint64_t main_per_tok = sat_mul_u64(
                        sat_mul_u64(eff_slots, n_global),
                        sat_mul_u64(2ull, sat_mul_u64((uint64_t) n_head_kv, kv_row_b)));
                    bytes = sat_mul_u64(main_per_tok, eff_ctx);
                    if (twodsd.active) {
                        const uint64_t draft_cap = sat_add_u64(eff_ctx, 256ull);
                        const uint64_t draft_per_tok = sat_mul_u64(
                            sat_mul_u64(eff_slots, (uint64_t) twodsd.n_layer),
                            sat_mul_u64(2ull, sat_mul_u64(
                                (uint64_t) twodsd.n_head_kv,
                                sat_mul_u64((uint64_t) twodsd.head_dim, sizeof(uint16_t)))));
                        bytes = sat_add_u64(bytes, sat_mul_u64(draft_per_tok, draft_cap));
                    }
                }
            }
        }
    } else if (arch == "nemochonk") {
        // Matches nemochonk_loader.cpp / nemochonk_cache.cpp:
        // eff_slots = clamp(max_concurrency, 1, LUCE_MAX_CONCURRENCY), each with
        // F16 attention K/V + F16 indexer K, F32 recurrent state + conv state,
        // and optional MTP F16 cache (capped at NEMOCHONK_MTP_CACHE_TOKENS) +
        // verify rollback on eff_mtp_slots.
        const uint32_t n_blocks = gguf_u32(gctx, "nemochonk.block_count");
        const uint32_t n_nextn = gguf_u32(gctx, "nemochonk.nextn_predict_layers");
        const uint32_t n_layer = n_nextn < n_blocks ? (n_blocks - n_nextn) : n_blocks;
        const uint32_t head_k = gguf_u32(gctx, "nemochonk.attention.key_length");
        const uint32_t idx_dim = gguf_u32(gctx, "nemochonk.attention.indexer.key_length");
        const uint32_t ssm_conv = gguf_u32(gctx, "nemochonk.ssm.conv_kernel");
        const uint32_t ssm_inner = gguf_u32(gctx, "nemochonk.ssm.inner_size");
        const uint32_t ssm_state = gguf_u32(gctx, "nemochonk.ssm.state_size");
        const uint32_t ssm_grp = gguf_u32(gctx, "nemochonk.ssm.group_count");
        const std::vector<int32_t> kv_arr =
            gguf_i32_array(gctx, "nemochonk.attention.head_count_kv");
        uint64_t n_attn = 0, n_recr = 0;
        if (n_layer > 0) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                const int32_t kv = il < kv_arr.size() ? kv_arr[il]
                                 : (kv_arr.size() == 1 ? kv_arr[0] : 0);
                if (kv > 0) ++n_attn;
                else ++n_recr;
            }
            const uint64_t ctx_pad = (((uint64_t) max_ctx + 255ull) / 256ull) * 256ull;
            const uint64_t attn_per_layer = sat_mul_u64(
                sat_mul_u64(sat_add_u64(sat_mul_u64(2ull, (uint64_t) head_k), (uint64_t) idx_dim),
                            ctx_pad),
                sizeof(uint16_t));
            const uint64_t ssm_v = ssm_grp > 0 ? ((uint64_t) ssm_inner / (uint64_t) ssm_grp) : 0ull;
            const uint64_t ssm_channels = sat_mul_u64(
                (uint64_t) ssm_grp,
                sat_add_u64((uint64_t) ssm_state,
                            sat_mul_u64(3ull, sat_add_u64((uint64_t) ssm_state, ssm_v))));
            const uint64_t recr_per_layer = sat_add_u64(
                sat_mul_u64(sat_mul_u64((uint64_t) ssm_state, (uint64_t) ssm_state),
                            sat_mul_u64((uint64_t) ssm_grp, sizeof(float))),
                ssm_conv > 1
                    ? sat_mul_u64(sat_mul_u64((uint64_t) (ssm_conv - 1), ssm_channels),
                                  sizeof(float))
                    : 0ull);
            const uint64_t one_slot_no_mtp = sat_add_u64(
                sat_mul_u64(n_attn, attn_per_layer),
                sat_mul_u64(n_recr, recr_per_layer));
            const uint64_t eff_slots =
                (uint64_t) std::clamp(opts.max_concurrency, 1, LUCE_MAX_CONCURRENCY);
            bool has_mtp = (n_nextn > 0);
            if (!has_mtp) {
                std::string sidecar_path, sidecar_err;
                if (find_nemochonk_mtp_sidecar(path, sidecar_path, sidecar_err) &&
                    !sidecar_path.empty()) {
                    has_mtp = true;
                }
            }
            if (nemochonk_mtp_depth_env() == 0) {
                has_mtp = false;
            }
            // Conservative upper bound before candidate device VRAM is known:
            // budget MTP on all slots so >=64 GiB placements never understate VRAM.
            const uint64_t eff_mtp_slots = has_mtp ? eff_slots : 0ull;
            uint64_t mtp_extra = 0ull;
            if (has_mtp) {
                const uint64_t mtp_toks =
                    std::min<uint64_t>(ctx_pad, (uint64_t) NEMOCHONK_MTP_CACHE_TOKENS);
                const uint64_t mtp_kv = sat_mul_u64(
                    sat_mul_u64(sat_add_u64(sat_mul_u64(2ull, (uint64_t) head_k), (uint64_t) idx_dim),
                                mtp_toks),
                    sizeof(uint16_t));
                const uint64_t rollback_conv = ssm_conv > 1
                    ? sat_mul_u64(sat_mul_u64((uint64_t) (ssm_conv - 1), ssm_channels),
                                  sat_mul_u64((uint64_t) NEMOCHONK_MTP_MAX_VERIFY, sizeof(float)))
                    : 0ull;
                const uint64_t rollback_log = sat_mul_u64(
                    sat_mul_u64(sat_add_u64(sat_mul_u64(2ull, (uint64_t) ssm_state), 1ull),
                                (uint64_t) ssm_grp),
                    sat_mul_u64((uint64_t) NEMOCHONK_MTP_MAX_VERIFY * 3ull, sizeof(float)));
                const uint64_t rollback_bytes =
                    sat_mul_u64(n_recr, sat_add_u64(rollback_conv, rollback_log));
                mtp_extra = sat_add_u64(mtp_kv, rollback_bytes);
            }
            bytes = sat_add_u64(
                sat_mul_u64(eff_slots, one_slot_no_mtp),
                sat_mul_u64(eff_mtp_slots, mtp_extra));
        }
    } else if (arch_is_muse_glimmer_family(arch)) {
        // Hybrid SWA (il % 4 != 3) + full attention (il % 4 == 3).
        const uint32_t n_layer = gguf_u32(gctx, arch + ".block_count");
        const uint32_t n_head_kv = gguf_u32(gctx, arch + ".attention.head_count_kv");
        const uint32_t head_dim = gguf_u32(gctx, arch + ".attention.key_length");
        const uint32_t swa_win = gguf_u32(gctx, arch + ".attention.sliding_window");
        if (n_layer > 0 && n_head_kv > 0 && head_dim > 0) {
            const uint64_t n_full = n_layer / 4;
            const uint64_t n_swa = (uint64_t) n_layer - n_full;
            const ggml_type req_k = opts.cache_type_k;
            const ggml_type req_v = opts.cache_type_v;
            const bool same = (req_k == GGML_TYPE_COUNT || req_v == GGML_TYPE_COUNT || req_k == req_v);
            const ggml_type requested = req_k != GGML_TYPE_COUNT ? req_k : req_v;
            const ggml_type full_t = (same && requested == GGML_TYPE_Q8_0)
                ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
            const char * hybrid_env = std::getenv("LUCE_MUSE_KV_HYBRID");
            const bool hybrid = hybrid_env
                ? (std::atoi(hybrid_env) != 0)
                : (full_t == GGML_TYPE_Q8_0);
            const ggml_type swa_t = hybrid ? GGML_TYPE_F16 : full_t;
            const uint64_t full_row = sat_mul_u64(
                2ull, (uint64_t) ggml_row_size(full_t, (int64_t) head_dim * n_head_kv));
            const uint64_t swa_row = sat_mul_u64(
                2ull, (uint64_t) ggml_row_size(swa_t, (int64_t) head_dim * n_head_kv));
            const uint64_t swa_headroom = (uint64_t) std::max(opts.chunk, 2048);
            const uint64_t swa_min = std::max<uint64_t>(
                (uint64_t) (swa_win > 0 ? swa_win : 2048u) + swa_headroom, 4096ull);
            const uint64_t swa_cap = opts.paged_attention
                ? (((swa_min + 15ull) / 16ull) * 16ull)
                : std::min<uint64_t>((uint64_t) max_ctx, swa_min);
            const uint64_t slots = opts.paged_attention
                ? (uint64_t) std::max(1, opts.max_concurrency)
                : 1ull;
            uint64_t full_toks = (opts.paged_attention && opts.kv_pool_tokens > 0)
                ? opts.kv_pool_tokens
                : (uint64_t) max_ctx;
            if (opts.paged_attention && opts.kvflash_pool != 0) {
                const int per_slot = muse_effective_kvflash_pool(
                    max_ctx, opts.kvflash_pool < 0 ? 1 : opts.kvflash_pool);
                if (per_slot > 0) {
                    const uint64_t needed = sat_mul_u64(slots, (uint64_t) per_slot);
                    full_toks = opts.kv_pool_tokens > 0
                        ? std::min(opts.kv_pool_tokens, needed)
                        : needed;
                }
            }
            const uint64_t full_bytes = sat_mul_u64(sat_mul_u64(n_full, full_row), full_toks);
            const uint64_t swa_bytes = sat_mul_u64(
                sat_mul_u64(sat_mul_u64(n_swa, swa_row), swa_cap), slots);
            bytes = sat_add_u64(full_bytes, swa_bytes);
        }
    } else if (arch_is_deepseek4_family(arch)) {
        bytes = deepseek4_kv_cache_bytes_from_gguf(gctx, arch, max_ctx, opts);
    }
    gguf_free(gctx);
    return bytes;
}

uint32_t gguf_draft_block_size(const std::string & draft_path) {
    gguf_init_params params{};
    params.no_alloc = true;
    gguf_context * gctx = gguf_init_from_file(draft_path.c_str(), params);
    if (!gctx) return 0;
    const int64_t arch_id = gguf_find_key(gctx, "general.architecture");
    const std::string arch =
        (arch_id >= 0 && gguf_get_kv_type(gctx, arch_id) == GGUF_TYPE_STRING)
            ? gguf_get_val_str(gctx, arch_id) : "";
    const uint32_t block_size = arch.empty() ? 0 : gguf_u32(gctx, arch + ".dflash.block_size");
    gguf_free(gctx);
    return block_size;
}

uint64_t gguf_rollback_cache_bytes(const std::string & model_path, int max_verify_tokens,
                                   bool checkpoint_f32, bool specla) {
    gguf_init_params params{};
    params.no_alloc = true;
    gguf_context * gctx = gguf_init_from_file(model_path.c_str(), params);
    if (!gctx) return 0;

    uint64_t bytes = 0;
    const int64_t arch_id = gguf_find_key(gctx, "general.architecture");
    const std::string arch =
        (arch_id >= 0 && gguf_get_kv_type(gctx, arch_id) == GGUF_TYPE_STRING)
            ? gguf_get_val_str(gctx, arch_id) : "";
    if (arch == "qwen35") {
        const std::string pre = arch + ".";
        uint32_t n_layer = 0;
        std::string error;
        const uint32_t interval = gguf_u32(gctx, pre + "full_attention_interval");
        if (interval &&
            derive_effective_target_layer_count(
                arch, gguf_u32(gctx, pre + "block_count"),
                gguf_u32(gctx, pre + "nextn_predict_layers"), n_layer, error)) {
            RollbackCacheDims dims;
            dims.n_delta_layers = (int) (n_layer - n_layer / interval);
            dims.ssm_d_inner = (int) gguf_u32(gctx, pre + "ssm.inner_size");
            dims.ssm_dt_rank = (int) gguf_u32(gctx, pre + "ssm.time_step_rank");
            dims.ssm_d_state = (int) gguf_u32(gctx, pre + "ssm.state_size");
            dims.ssm_n_group = (int) gguf_u32(gctx, pre + "ssm.group_count");
            dims.ssm_d_conv = (int) gguf_u32(gctx, pre + "ssm.conv_kernel");
            bytes = rollback_cache_bytes(dims, max_verify_tokens, checkpoint_f32, specla);
        }
    }
    gguf_free(gctx);
    return bytes;
}

}  // namespace luce::common
