// NemoChonk multi-shard GGUF loader.
#include "nemochonk_loader.h"

#include "common/gguf_bounds.h"
#include "common/gguf_mmap.h"
#include "common/gpu_runtime_compat.h"
#include "common/parallel_upload.h"
#include "nemochonk_graph.h"
#include "nemochonk_hot.h"
#include "ggml-cuda.h"
#include "nemochonk_cache.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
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

NemoChonkExpertMode parse_nemochonk_expert_mode(bool has_expert_backend) {
    if (!has_expert_backend) return NemoChonkExpertMode::LayerSplit;
    const char * v = std::getenv("NEMOCHONK_EXPERT_MODE");
    if (v && v[0]) {
        if (std::strcmp(v, "tp") == 0 || std::strcmp(v, "TP") == 0) {
            return NemoChonkExpertMode::AsymmetricTP;
        }
        if (std::strcmp(v, "ep") == 0 || std::strcmp(v, "EP") == 0) {
            return NemoChonkExpertMode::DynamicHotEP;
        }
        return NemoChonkExpertMode::LayerSplit;
    }
    // Preserve explicit layer-count overrides as LayerSplit; otherwise default
    // dual-GPU runs to AsymmetricTP for balanced concurrent decode + prefill.
    const char * layers_ov = std::getenv("NEMOCHONK_TARGET_EXPERT_LAYERS");
    if (layers_ov && layers_ov[0]) return NemoChonkExpertMode::LayerSplit;
    return NemoChonkExpertMode::AsymmetricTP;
}

struct Q8_0Block {
    ggml_fp16_t d;
    int8_t qs[32];
};
struct Q4_0Block {
    ggml_fp16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(Q8_0Block) == 34 && sizeof(Q4_0Block) == 18, "unexpected Q8_0/Q4_0 block size");

void quantize_q8_0_to_q4_0(const uint8_t * src, uint8_t * dst, int64_t n_blocks) {
    const auto * b8 = reinterpret_cast<const Q8_0Block *>(src);
    auto * b4 = reinterpret_cast<Q4_0Block *>(dst);
    for (int64_t i = 0; i < n_blocks; ++i) {
        int max_abs = 0;
        int max_q = 0;
        for (int j = 0; j < 32; ++j) {
            const int q = b8[i].qs[j];
            const int a = q < 0 ? -q : q;
            if (a > max_abs) {
                max_abs = a;
                max_q = q;
            }
        }
        const float d8 = ggml_fp16_to_fp32(b8[i].d);
        const float d4 = (d8 * (float) max_q) / -8.0f;
        const float scale = (max_q != 0) ? (-8.0f / (float) max_q) : 0.0f;
        b4[i].d = ggml_fp32_to_fp16(d4);
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::clamp((int) ((float) b8[i].qs[j] * scale + 8.5f), 0, 15);
            const int q1 = std::clamp((int) ((float) b8[i].qs[j + 16] * scale + 8.5f), 0, 15);
            b4[i].qs[j] = (uint8_t) (q0 | (q1 << 4));
        }
    }
}

int parse_env_int_or(const char * name, int def) {
    const char * v = std::getenv(name);
    if (!v || !v[0]) return def;
    char * end = nullptr;
    const long val = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') return def;
    return (int) val;
}

double parse_env_double_or(const char * name, double def) {
    const char * v = std::getenv(name);
    if (!v || !v[0]) return def;
    char * end = nullptr;
    const double val = std::strtod(v, &end);
    if (end == v || *end != '\0') return def;
    return val;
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

bool upload_synth_draft_q4(const NemoChonkWeights & out,
                           const std::vector<GgufMmap> & mmaps,
                           size_t shard, size_t data_offset,
                           size_t tensor_offset, size_t file_size,
                           size_t & bytes_added,
                           std::string & error) {
    const GgufMmap & mmap = mmaps[shard];
    if (!gguf_tensor_in_file(data_offset, tensor_offset, file_size, mmap.size()) ||
        file_size != ggml_nbytes(out.output)) {
        error = "output.weight out of GGUF bounds for Q4_0 draft shadow";
        return false;
    }
    const auto t_q4 = std::chrono::steady_clock::now();
    const uint8_t * src_base = static_cast<const uint8_t *>(mmap.data()) + data_offset + tensor_offset;
    const int64_t blocks_per_row = out.n_embd / 32;
    const size_t src_row_b = ggml_row_size(GGML_TYPE_Q8_0, out.n_embd);
    const size_t dst_row_b = ggml_row_size(GGML_TYPE_Q4_0, out.n_embd);
    constexpr int64_t kChunkRows = 4096;
    const int64_t n_chunks = (out.n_vocab + kChunkRows - 1) / kChunkRows;
    const size_t n_workers = std::min<size_t>(
        (size_t) std::max(1, std::min(8, (int) std::thread::hardware_concurrency())),
        (size_t) n_chunks);
    std::atomic<int64_t> next_chunk{0};
    std::atomic<bool> failed_q4{false};
    std::mutex mu_q4;
    auto worker_q4 = [&]() {
        try {
            std::vector<uint8_t> tmp;
            while (!failed_q4.load(std::memory_order_relaxed)) {
                const int64_t ci = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (ci >= n_chunks) break;
                const int64_t r0 = ci * kChunkRows;
                const int64_t rc = std::min<int64_t>(kChunkRows, (int64_t) out.n_vocab - r0);
                tmp.resize((size_t) rc * dst_row_b);
                quantize_q8_0_to_q4_0(src_base + (size_t) r0 * src_row_b, tmp.data(), rc * blocks_per_row);
                std::lock_guard<std::mutex> lk(mu_q4);
                ggml_backend_tensor_set(out.mtp.draft_output, tmp.data(),
                                        (size_t) r0 * dst_row_b, tmp.size());
            }
        } catch (...) {
            failed_q4.store(true, std::memory_order_relaxed);
        }
    };
    {
        std::vector<std::thread> q4_threads;
        q4_threads.reserve(n_workers);
        struct JoinAll {
            std::vector<std::thread> & ts;
            ~JoinAll() { for (std::thread & th : ts) if (th.joinable()) th.join(); }
        } joiner{q4_threads};
        try {
            for (size_t wi = 0; wi < n_workers; ++wi) q4_threads.emplace_back(worker_q4);
        } catch (...) {
            failed_q4.store(true, std::memory_order_relaxed);
        }
    }
    if (failed_q4.load(std::memory_order_relaxed)) {
        error = "Q4_0 MTP draft_output synthesis failed";
        return false;
    }
    const size_t q4_bytes = ggml_nbytes(out.mtp.draft_output);
    bytes_added += q4_bytes;
    const double q4_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_q4).count();
    std::fprintf(stderr, "[nemochonk] synthesized q4_0 MTP draft_output (%.0f MiB in %.2f s)\n",
                 q4_bytes / 1048576.0, q4_s);
    return true;
}

bool safe_upload_pieces(const std::vector<UploadPiece> & pieces,
                        size_t & bytes_added,
                        std::string & error,
                        const char * label) {
    if (pieces.empty()) return true;
    bool ok = false;
    try {
        bytes_added += upload_pieces(pieces, 0, &ok);
    } catch (const std::exception & e) {
        error = std::string(label) + ": " + e.what();
        return false;
    } catch (...) {
        error = std::string(label) + ": unexpected upload exception";
        return false;
    }
    if (!ok) {
        error = std::string(label) + " failed";
        return false;
    }
    return true;
}

bool upload_tp_slices_common(const std::vector<NemoChonkKeptTpTarget> & tp_slices,
                             const std::vector<GgufMmap> & mmaps,
                             bool upload_expert,
                             size_t & bytes_added,
                             std::string & error) {
    if (tp_slices.empty()) return true;
    struct TpChunkTask {
        size_t slice_idx;
        int64_t e0;
        int64_t cnt;
    };
    constexpr int64_t kChunkExperts = 64;
    std::vector<TpChunkTask> tasks;
    std::vector<UploadPiece> flat_2d_pieces;
    for (size_t si = 0; si < tp_slices.size(); ++si) {
        const NemoChonkKeptTpTarget & ts = tp_slices[si];
        const GgufMmap & mmap = mmaps[ts.shard];
        if (!gguf_tensor_in_file(ts.data_offset, ts.tensor_offset,
                                 ts.file_size, mmap.size()) ||
            ts.file_size != ggml_nbytes(ts.src_meta)) {
            error = gguf_bounds_error("nemochonk TP", ts.src_meta->name,
                                      ggml_type_name(ts.src_meta->type),
                                      ts.data_offset, ts.tensor_offset,
                                      ts.file_size, mmap.size());
            return false;
        }
        const uint8_t * src_base =
            static_cast<const uint8_t *>(mmap.data()) + ts.data_offset + ts.tensor_offset;
        const int64_t n_exp = ts.src_meta->ne[2];
        if (ts.is_up && n_exp == 1) {
            const size_t tgt_b = ggml_nbytes(ts.dst_target);
            const size_t exp_b = ggml_nbytes(ts.dst_expert);
            if (tgt_b + exp_b != ts.file_size) {
                error = "TP 2D ne[1] slice size mismatch";
                return false;
            }
            append_upload_pieces(flat_2d_pieces, ts.dst_target, src_base, tgt_b);
            if (upload_expert) {
                append_upload_pieces(flat_2d_pieces, ts.dst_expert, src_base + tgt_b, exp_b);
            }
        } else {
            if (!ts.is_up) {
                const size_t src_row_b = ggml_row_size(ts.src_meta->type, ts.src_meta->ne[0]);
                const size_t tgt_row_b = ggml_row_size(ts.dst_target->type, ts.dst_target->ne[0]);
                const size_t exp_row_b = ggml_row_size(ts.dst_expert->type, ts.dst_expert->ne[0]);
                if (tgt_row_b + exp_row_b != src_row_b) {
                    error = "TP ffn_down_exps row size mismatch";
                    return false;
                }
            }
            for (int64_t e0 = 0; e0 < n_exp; e0 += kChunkExperts) {
                tasks.push_back({si, e0, std::min(kChunkExperts, n_exp - e0)});
            }
        }
    }
    if (!safe_upload_pieces(flat_2d_pieces, bytes_added, error, "TP 2D ne[1] slice upload")) {
        return false;
    }
    if (!tasks.empty()) {
        const size_t n_workers = std::min<size_t>(
            (size_t) std::max(1, std::min(8, upload_threads())), tasks.size());
        std::atomic<size_t> next_task{0};
        std::atomic<size_t> total_tp_bytes{0};
        std::atomic<bool> failed{false};
        std::mutex mu_target, mu_expert, mu_err;
        std::string worker_err;
        auto set_worker_err = [&](const std::string & msg) {
            failed.store(true, std::memory_order_release);
            std::lock_guard<std::mutex> lk(mu_err);
            if (worker_err.empty()) worker_err = msg;
        };
        auto worker = [&]() {
            try {
                std::vector<uint8_t> buf_t, buf_e;
                while (!failed.load(std::memory_order_acquire)) {
                    const size_t ti = next_task.fetch_add(1, std::memory_order_relaxed);
                    if (ti >= tasks.size()) break;
                    const TpChunkTask & task = tasks[ti];
                    const NemoChonkKeptTpTarget & ts = tp_slices[task.slice_idx];
                    const GgufMmap & mmap = mmaps[ts.shard];
                    const uint8_t * src_base =
                        static_cast<const uint8_t *>(mmap.data()) + ts.data_offset + ts.tensor_offset;
                    size_t tgt_off = 0, exp_off = 0;
                    if (ts.is_up) {
                        const size_t row_b = ggml_row_size(ts.src_meta->type, ts.src_meta->ne[0]);
                        const size_t src_exp_b = (size_t) ts.src_meta->ne[1] * row_b;
                        const size_t tgt_exp_b = (size_t) ts.dst_target->ne[1] * row_b;
                        const size_t exp_exp_b = (size_t) ts.dst_expert->ne[1] * row_b;
                        buf_t.resize((size_t) task.cnt * tgt_exp_b);
                        if (upload_expert) buf_e.resize((size_t) task.cnt * exp_exp_b);
                        for (int64_t i = 0; i < task.cnt; ++i) {
                            const uint8_t * sp = src_base + (size_t) (task.e0 + i) * src_exp_b;
                            std::memcpy(buf_t.data() + (size_t) i * tgt_exp_b, sp, tgt_exp_b);
                            if (upload_expert) {
                                std::memcpy(buf_e.data() + (size_t) i * exp_exp_b, sp + tgt_exp_b, exp_exp_b);
                            }
                        }
                        tgt_off = (size_t) task.e0 * tgt_exp_b;
                        exp_off = (size_t) task.e0 * exp_exp_b;
                    } else {
                        const int64_t dim = ts.src_meta->ne[1];
                        const size_t src_row_b = ggml_row_size(ts.src_meta->type, ts.src_meta->ne[0]);
                        const size_t tgt_row_b = ggml_row_size(ts.dst_target->type, ts.dst_target->ne[0]);
                        const size_t exp_row_b = ggml_row_size(ts.dst_expert->type, ts.dst_expert->ne[0]);
                        const size_t tgt_exp_b = (size_t) dim * tgt_row_b;
                        const size_t exp_exp_b = (size_t) dim * exp_row_b;
                        buf_t.resize((size_t) task.cnt * tgt_exp_b);
                        if (upload_expert) buf_e.resize((size_t) task.cnt * exp_exp_b);
                        const int64_t rows_total = task.cnt * dim;
                        const uint8_t * chunk_src = src_base + (size_t) (task.e0 * dim) * src_row_b;
                        for (int64_t r = 0; r < rows_total; ++r) {
                            const uint8_t * sp = chunk_src + (size_t) r * src_row_b;
                            std::memcpy(buf_t.data() + (size_t) r * tgt_row_b, sp, tgt_row_b);
                            if (upload_expert) {
                                std::memcpy(buf_e.data() + (size_t) r * exp_row_b, sp + tgt_row_b, exp_row_b);
                            }
                        }
                        tgt_off = (size_t) task.e0 * tgt_exp_b;
                        exp_off = (size_t) task.e0 * exp_exp_b;
                    }
                    if (!upload_expert) {
                        std::lock_guard<std::mutex> lk(mu_target);
                        ggml_backend_tensor_set(ts.dst_target, buf_t.data(), tgt_off, buf_t.size());
                        total_tp_bytes.fetch_add(buf_t.size(), std::memory_order_relaxed);
                    } else if ((ti & 1) == 0) {
                        {
                            std::lock_guard<std::mutex> lk(mu_target);
                            ggml_backend_tensor_set(ts.dst_target, buf_t.data(), tgt_off, buf_t.size());
                        }
                        {
                            std::lock_guard<std::mutex> lk(mu_expert);
                            ggml_backend_tensor_set(ts.dst_expert, buf_e.data(), exp_off, buf_e.size());
                        }
                        total_tp_bytes.fetch_add(buf_t.size() + buf_e.size(), std::memory_order_relaxed);
                    } else {
                        {
                            std::lock_guard<std::mutex> lk(mu_expert);
                            ggml_backend_tensor_set(ts.dst_expert, buf_e.data(), exp_off, buf_e.size());
                        }
                        {
                            std::lock_guard<std::mutex> lk(mu_target);
                            ggml_backend_tensor_set(ts.dst_target, buf_t.data(), tgt_off, buf_t.size());
                        }
                        total_tp_bytes.fetch_add(buf_t.size() + buf_e.size(), std::memory_order_relaxed);
                    }
                }
            } catch (const std::exception & e) {
                set_worker_err(std::string("TP slice upload failed: ") + e.what());
            } catch (...) {
                set_worker_err("TP slice upload failed");
            }
        };
        std::vector<std::thread> threads;
        threads.reserve(n_workers);
        struct JoinAll {
            std::vector<std::thread> & ts;
            ~JoinAll() { for (std::thread & th : ts) if (th.joinable()) th.join(); }
        } joiner{threads};
        try {
            for (size_t w = 0; w < n_workers; ++w) threads.emplace_back(worker);
        } catch (const std::exception & e) {
            set_worker_err(std::string("TP slice worker launch failed: ") + e.what());
        } catch (...) {
            set_worker_err("TP slice worker launch failed");
        }
        for (std::thread & th : threads) if (th.joinable()) th.join();
        if (failed.load(std::memory_order_acquire)) {
            error = worker_err.empty() ? "TP slice upload failed" : worker_err;
            return false;
        }
        bytes_added += total_tp_bytes.load(std::memory_order_relaxed);
    }
    return true;
}

bool upload_hot_ep_set(ggml_backend_t backend,
                       NemoChonkWeights & out,
                       const std::vector<NemoChonkKeptHotSeed> & hot_seeds,
                       const std::vector<GgufMmap> & mmaps,
                       uint64_t hot_budget,
                       int fixed_slots,
                       bool required,
                       size_t & bytes_added,
                       std::string & error) {
    auto hot = std::make_shared<NemochonkHotSet>();
    if (!hot->init(backend, out, hot_budget, fixed_slots)) {
        if (required) {
            error = "hot-expert EP init failed (fixed_slots=" + std::to_string(fixed_slots) + ")";
            return false;
        }
        std::fprintf(stderr, "[nemochonk] hot-expert EP init skipped (insufficient target budget %.2f GiB)\n",
                     hot_budget / 1073741824.0);
        return true;
    }
    std::vector<UploadPiece> hot_pieces;
    for (const NemoChonkKeptHotSeed & hs : hot_seeds) {
        ggml_tensor * dst = hs.is_up ? hot->up[(size_t) hs.layer] : hot->down[(size_t) hs.layer];
        if (!dst) continue;
        const GgufMmap & mmap = mmaps[hs.shard];
        const size_t copy_bytes = ggml_nbytes(dst);
        if (copy_bytes > hs.file_size ||
            !gguf_tensor_in_file(hs.data_offset, hs.tensor_offset, copy_bytes, mmap.size())) {
            error = "hot-expert EP seed slice out of GGUF bounds";
            return false;
        }
        append_upload_pieces(hot_pieces, dst,
            static_cast<const uint8_t *>(mmap.data()) + hs.data_offset + hs.tensor_offset,
            copy_bytes);
    }
    if (!safe_upload_pieces(hot_pieces, bytes_added, error, "hot-expert EP initial upload")) {
        return false;
    }
    for (int il = 0; il < out.n_layer; ++il) {
        if (!hot->up[(size_t) il]) continue;
        for (int s = 0; s < hot->slots; ++s) {
            hot->seed_slot(il, s, s);
        }
    }
    hot->start(backend);
    out.hot = std::move(hot);
    return true;
}

bool kept_shards_match(const std::string & path,
                       const NemoChonkKeptTargetPlan & kt) {
    if (!kt.valid || kt.shard_paths.empty() ||
        kt.shard_paths.size() != kt.shard_identities.size()) {
        return false;
    }
    std::vector<std::string> expected_paths = discover_shard_paths(path);
    if (kt.shard_paths.size() == expected_paths.size() + 1) {
        std::string sidecar_path, sidecar_err;
        if (!find_mtp_sidecar(path, expected_paths, sidecar_path, sidecar_err) ||
            sidecar_path.empty()) {
            return false;
        }
        expected_paths.push_back(std::move(sidecar_path));
    }
    if (expected_paths != kt.shard_paths) return false;
    for (size_t s = 0; s < kt.shard_paths.size(); ++s) {
        FileIdentity cur_id;
        if (!query_file_identity(kt.shard_paths[s], cur_id) ||
            cur_id != kt.shard_identities[s]) {
            return false;
        }
    }
    return true;
}

// Geometry-derived estimate of retained batched graph workspaces (not an exact
// ggml_gallocr dry-run): covers ragged F32/F16 attention masks, representative
// dense/MoE/attention activation buffers, and LM-head logits for the widest
// active AR or verify batch across up to kNemochonkMaxBatchedWorkspaces retained
// LRU workspaces.
size_t estimate_nemochonk_batched_workspace_bytes(const NemoChonkWeights & w,
                                                  int max_ctx_pad,
                                                  int eff_slots,
                                                  int eff_mtp_slots) {
    if (eff_slots <= 1) return 0;
    const size_t t_ar = (size_t) eff_slots;
    const size_t t_ver = (eff_mtp_slots >= 2)
        ? (size_t) std::min(eff_mtp_slots, kNemochonkMaxBatchedVerifySlots) * 4
        : 0;
    const size_t T = std::max(t_ar, t_ver);
    const size_t ctx_pad = (size_t) std::max(0, max_ctx_pad);
    const size_t mask_bytes = T * ctx_pad * (sizeof(float) + sizeof(uint16_t));
    const size_t n_embd = (size_t) std::max(0, w.n_embd);
    const size_t n_vocab = (size_t) std::max(0, w.n_vocab);
    const size_t moe_ff = w.n_ff_exp_layer.empty()
        ? 0
        : (size_t) std::max(0, *std::max_element(w.n_ff_exp_layer.begin(), w.n_ff_exp_layer.end()));
    const size_t moe_bytes = (size_t) std::max(0, w.n_expert_used) * moe_ff * sizeof(float);
    const size_t act_bytes =
        T * (16 * n_embd * sizeof(float) + moe_bytes + n_vocab * sizeof(float));
    const size_t retained = (size_t) nemochonk_batched_workspace_cap(eff_slots);
    const size_t per_ws_bytes = mask_bytes + act_bytes;
    // Allow 2x for gallocr double-buffering / cross-backend copy staging.
    const size_t est = retained * per_ws_bytes * 2;
    return std::min<size_t>(est, (size_t) 512 << 20);
}

}  // namespace

bool find_nemochonk_mtp_sidecar(const std::string & model_path,
                                std::string & out_path,
                                std::string & err) {
    const std::vector<std::string> shard_paths = discover_shard_paths(model_path);
    return find_mtp_sidecar(model_path, shard_paths, out_path, err);
}

bool load_nemochonk_model(const std::string & path,
                          ggml_backend_t backend,
                          ggml_backend_t expert_backend,
                          int max_ctx,
                          NemoChonkWeights & out,
                          bool caches_already_allocated,
                          int n_slots,
                          size_t target_pflash_reserve_bytes,
                          size_t expert_pflash_reserve_bytes,
                          NemoChonkPlacementPlan * plan) {
    const auto t_load_begin = std::chrono::steady_clock::now();
    const int target_device = backend && ggml_backend_is_cuda(backend)
        ? ggml_backend_cuda_get_device_id(backend) : -1;
    const int expert_device = expert_backend && ggml_backend_is_cuda(expert_backend)
        ? ggml_backend_cuda_get_device_id(expert_backend) : -1;

    // Fast target-only reload: when expert_buf was retained across a
    // target-only release, rebind and upload only target tensors using the
    // retained descriptor contexts and in-RAM token_embd_owned.
    if (out.kept_expert_buf != nullptr && out.kept_target_plan.valid) {
        const NemoChonkKeptTargetPlan & kt = out.kept_target_plan;
        if (out.backend == backend && out.expert_backend == expert_backend &&
            kept_shards_match(path, kt)) {
            auto fast_fail = [&](const std::string & msg) -> bool {
                set_last_error("nemochonk: " + msg);
                free_nemochonk_weights(out, /*keep_experts=*/false);
                return false;
            };
            out.expert_buf = out.kept_expert_buf;
            out.kept_expert_buf = nullptr;
            out.buf = alloc_backend_buffer_with_kfd_retry(backend, kt.target_alloc_size, target_device);
            if (!out.buf) {
                return fast_fail("target weight buffer reload failed (" +
                                 std::to_string(kt.target_alloc_size) + " bytes)");
            }
            ggml_backend_buffer_set_usage(out.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            char * base_t = static_cast<char *>(ggml_backend_buffer_get_base(out.buf));
            for (const NemoChonkKeptTargetTensor & tt : kt.target_tensors) {
                if (ggml_backend_tensor_alloc(out.buf, tt.tensor, base_t + tt.buffer_offset) != GGML_STATUS_SUCCESS) {
                    return fast_fail(std::string("target weight tensor reload failed: ") + tt.tensor->name);
                }
            }
            for (const auto & fa : kt.fused_allocs) {
                if (ggml_backend_tensor_alloc(out.buf, fa.first, base_t + fa.second) != GGML_STATUS_SUCCESS) {
                    return fast_fail(std::string("fused weight tensor reload failed: ") + fa.first->name);
                }
            }
            for (const NemoChonkKeptTpTarget & ts : kt.tp_targets) {
                if (ggml_backend_tensor_alloc(out.buf, ts.dst_target, base_t + ts.target_offset) != GGML_STATUS_SUCCESS) {
                    return fast_fail(std::string("TP target tensor reload failed: ") + ts.src_meta->name);
                }
            }
            std::vector<GgufMmap> mmaps(kt.shard_paths.size());
            for (size_t s = 0; s < kt.shard_paths.size(); ++s) {
                std::string mmap_error;
                if (!mmaps[s].open(kt.shard_paths[s], mmap_error)) {
                    return fast_fail(mmap_error);
                }
                if (mmaps[s].identity() != kt.shard_identities[s]) {
                    return fast_fail("shard file changed during target-only reload: " + kt.shard_paths[s]);
                }
            }
            const auto t_up0 = std::chrono::steady_clock::now();
            std::vector<UploadPiece> pieces;
            for (const NemoChonkKeptFusedSrc & fs : kt.fused_srcs) {
                const GgufMmap & mmap = mmaps[fs.shard];
                if (!gguf_tensor_in_file(fs.data_offset, fs.tensor_offset, fs.file_size, mmap.size())) {
                    return fast_fail("fused source tensor out of GGUF bounds during reload");
                }
                const uint8_t * ptr = static_cast<const uint8_t *>(mmap.data()) +
                                      fs.data_offset + fs.tensor_offset;
                const size_t piece = (size_t) 64 << 20;
                for (size_t pos = 0; pos < fs.file_size; pos += piece) {
                    const size_t n = std::min(piece, fs.file_size - pos);
                    pieces.push_back({fs.fused, ptr + pos, fs.fused_offset + pos, n});
                }
            }
            for (const NemoChonkKeptTargetTensor & tt : kt.target_tensors) {
                const GgufMmap & mmap = mmaps[tt.shard];
                if (!gguf_tensor_in_file(tt.data_offset, tt.tensor_offset, tt.file_size, mmap.size()) ||
                    tt.file_size != ggml_nbytes(tt.tensor)) {
                    return fast_fail(gguf_bounds_error("nemochonk reload", tt.tensor->name,
                                                       ggml_type_name(tt.tensor->type),
                                                       tt.data_offset, tt.tensor_offset,
                                                       tt.file_size, mmap.size()));
                }
                append_upload_pieces(pieces, tt.tensor,
                    static_cast<const uint8_t *>(mmap.data()) + tt.data_offset + tt.tensor_offset,
                    tt.file_size);
            }
            size_t bytes = 0;
            std::string helper_err;
            if (!safe_upload_pieces(pieces, bytes, helper_err, "target weight reload upload")) {
                return fast_fail(helper_err);
            }
            if (kt.has_synth_draft_q4 && out.mtp.draft_output) {
                if (!upload_synth_draft_q4(out, mmaps, kt.output_src_info.shard,
                                           kt.output_src_info.data_offset,
                                           kt.output_src_info.tensor_offset,
                                           kt.output_src_info.file_size, bytes, helper_err)) {
                    return fast_fail(helper_err);
                }
            }
            if (!upload_tp_slices_common(kt.tp_targets, mmaps, /*upload_expert=*/false, bytes, helper_err)) {
                return fast_fail(helper_err);
            }
            if (out.expert_mode == NemoChonkExpertMode::DynamicHotEP && kt.ep_slots > 0) {
                if (!upload_hot_ep_set(backend, out, kt.hot_seeds, mmaps, 0, kt.ep_slots,
                                       /*required=*/true, bytes, helper_err)) {
                    return fast_fail(helper_err);
                }
            }
            if (kt.has_tok_embd_gpu && out.tok_embd_gpu) {
                if (out.embedder.tok_embd_owned.size() != ggml_nbytes(out.tok_embd_gpu)) {
                    return fast_fail("retained host token_embd size mismatch during reload");
                }
                std::vector<UploadPiece> emb_pieces;
                append_upload_pieces(emb_pieces, out.tok_embd_gpu,
                                     out.embedder.tok_embd_owned.data(),
                                     out.embedder.tok_embd_owned.size());
                if (!safe_upload_pieces(emb_pieces, bytes, helper_err, "GPU token_embd reload upload")) {
                    return fast_fail(helper_err);
                }
            }
            const double up_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_up0).count();
            std::fprintf(stderr,
                "[nemochonk] target-only reload: %.2f GiB uploaded in %.2f s (%.2f GB/s), kept %.2f GiB experts\n",
                bytes / 1073741824.0, up_s, up_s > 0 ? bytes / up_s / 1e9 : 0.0,
                kt.expert_size / 1073741824.0);
            return true;
        }
        std::fprintf(stderr, "[nemochonk] shard file identity changed on disk; falling back to full reload\n");
    }

    free_nemochonk_weights(out, /*keep_experts=*/false);
    out.backend = backend;
    out.expert_backend = expert_backend;
    out.expert_split = expert_backend != nullptr;
    const bool replaying = (plan != nullptr && plan->valid);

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

    // Fuse each recurrent (GDN) layer's quantized projections (Q4_K or Q8_0)
    // into one stacked weight matrix: all 6 (q,k,v,wg,alpha,beta) when wv
    // matches, or the 5 matching ones (leaving mixed-type wv separate while
    // still enabling nemo_gdn_conv + nemo_gdn_post).
    struct FusedSrc { ggml_tensor * fused = nullptr; ggml_tensor * src = nullptr; size_t offset = 0; };
    std::unordered_set<ggml_tensor *> skip_wanted;
    std::vector<FusedSrc> fused_srcs;
    std::vector<ggml_tensor *> fused_tensors;
    int n_fused6 = 0, n_fused5 = 0;
    for (uint32_t il = 0; il < n_layer; ++il) {
        NemoChonkLayer & L = out.layers[il];
        if (L.attn_kind != NemoChonkAttnKind::Recr) continue;
        ggml_tensor * srcs[6] = { L.wq, L.wk, L.wv, L.wg, L.ssm_alpha, L.ssm_beta };
        const ggml_type base_t = L.wq ? L.wq->type : GGML_TYPE_COUNT;
        if (base_t != GGML_TYPE_Q4_K && base_t != GGML_TYPE_Q8_0) continue;
        auto is_match_2d = [&](ggml_tensor * t) {
            return t && t->type == base_t &&
                   t->ne[0] == (int64_t) n_embd && t->ne[2] == 1 && t->ne[3] == 1;
        };
        const bool ok5 = is_match_2d(L.wq) && is_match_2d(L.wk) && is_match_2d(L.wg) &&
                         is_match_2d(L.ssm_alpha) && is_match_2d(L.ssm_beta) &&
                         L.wv && L.wv->ne[0] == (int64_t) n_embd && L.wv->ne[2] == 1 && L.wv->ne[3] == 1;
        if (!ok5) continue;
        const bool has_v = is_match_2d(L.wv);
        int64_t total_rows = L.wq->ne[1] + L.wk->ne[1] + (has_v ? L.wv->ne[1] : 0) +
                             L.wg->ne[1] + L.ssm_alpha->ne[1] + L.ssm_beta->ne[1];
        if (!out.fused_ctx) {
            ggml_init_params fip{};
            fip.mem_size = ggml_tensor_overhead() * (size_t) (n_layer * 2 + 8) + 4096;
            fip.no_alloc = true;
            out.fused_ctx = ggml_init(fip);
            if (!out.fused_ctx) return fail("fused weight metadata allocation failed");
        }
        ggml_tensor * ft = ggml_new_tensor_2d(out.fused_ctx, base_t, n_embd, total_rows);
        char fname[64];
        std::snprintf(fname, sizeof(fname), "blk.%u.gdn_fused.weight", il);
        ggml_set_name(ft, fname);
        L.fused_gdn = ft;
        L.fused_gdn_has_v = has_v;
        size_t off = 0;
        for (int i = 0; i < 6; ++i) {
            L.gdn_rows[i] = (int) srcs[i]->ne[1];
            if (!has_v && i == 2) continue;
            fused_srcs.push_back({ft, srcs[i], off});
            off += ggml_nbytes(srcs[i]);
            skip_wanted.insert(srcs[i]);
        }
        fused_tensors.push_back(ft);
        if (has_v) ++n_fused6;
        else ++n_fused5;
    }
    if (n_fused6 > 0 || n_fused5 > 0) {
        std::fprintf(stderr, "[nemochonk] GDN projection fusion: %d 6-way, %d 5-way (split attn_v)\n",
                     n_fused6, n_fused5);
    }

    // Fuse each MQA attention layer's quantized input projections (Q4_K or Q8_0:
    // wq, wk, wv, indexer_attn_k — or wq, wk, indexer_attn_k when wv differs)
    // into one stacked matrix. Eliminates low-occupancy 256-row wk/wv launches
    // (~20 us each on RDNA4) and duplicate quantize_q8_1 calls.
    int n_mqa4 = 0, n_mqa3 = 0;
    auto try_fuse_mqa = [&](NemoChonkLayer & L, uint32_t il, bool keep_kvi) -> bool {
        if (L.attn_kind != NemoChonkAttnKind::Attn) return true;
        const ggml_type base_t = L.wq ? L.wq->type : GGML_TYPE_COUNT;
        if (base_t != GGML_TYPE_Q4_K && base_t != GGML_TYPE_Q8_0) return true;
        auto is_match_2d = [&](ggml_tensor * t) {
            return t && t->type == base_t &&
                   t->ne[0] == (int64_t) n_embd && t->ne[2] == 1 && t->ne[3] == 1;
        };
        const bool ok3 = is_match_2d(L.wq) && is_match_2d(L.wk) && is_match_2d(L.indexer_attn_k) &&
                         L.wv && L.wv->ne[0] == (int64_t) n_embd && L.wv->ne[2] == 1 && L.wv->ne[3] == 1;
        if (!ok3) return true;
        const bool has_v = is_match_2d(L.wv);
        const int64_t total_rows = L.wq->ne[1] + L.wk->ne[1] + (has_v ? L.wv->ne[1] : 0) +
                                   L.indexer_attn_k->ne[1];
        if (!out.fused_ctx) {
            ggml_init_params fip{};
            fip.mem_size = ggml_tensor_overhead() * (size_t) (n_layer * 2 + 16) + 4096;
            fip.no_alloc = true;
            out.fused_ctx = ggml_init(fip);
            if (!out.fused_ctx) return false;
        }
        ggml_tensor * ft = ggml_new_tensor_2d(out.fused_ctx, base_t, n_embd, total_rows);
        char fname[64];
        std::snprintf(fname, sizeof(fname), "blk.%u.mqa_fused.weight", il);
        ggml_set_name(ft, fname);
        L.fused_mqa = ft;
        L.fused_mqa_has_v = has_v;
        ggml_tensor * mqa_srcs[4] = { L.wq, L.wk, L.wv, L.indexer_attn_k };
        size_t off = 0;
        for (int i = 0; i < 4; ++i) {
            L.mqa_rows[i] = (int) mqa_srcs[i]->ne[1];
            if (!has_v && i == 2) continue;
            fused_srcs.push_back({ft, mqa_srcs[i], off});
            off += ggml_nbytes(mqa_srcs[i]);
            // For the MTP block, keep wk/wv/indexer_attn_k separate for kv_update.
            if (!keep_kvi || i == 0) skip_wanted.insert(mqa_srcs[i]);
        }
        fused_tensors.push_back(ft);
        if (has_v) ++n_mqa4;
        else ++n_mqa3;
        return true;
    };
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (!try_fuse_mqa(out.layers[il], il, /*keep_kvi=*/false)) {
            return fail("fused weight metadata allocation failed");
        }
    }
    if (out.mtp.present) {
        if (!try_fuse_mqa(out.mtp.layer, n_layer, /*keep_kvi=*/true)) {
            return fail("fused MTP weight metadata allocation failed");
        }
    }
    if (n_mqa4 > 0 || n_mqa3 > 0) {
        std::fprintf(stderr, "[nemochonk] MQA projection fusion: %d 4-way, %d 3-way (split attn_v)\n",
                     n_mqa4, n_mqa3);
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
    if (replaying) {
        if (!plan->shard_paths.empty()) {
            if (plan->shard_paths.size() != shards.size() ||
                plan->shard_identities.size() != shards.size()) {
                return fail("frozen placement plan shard count does not match files on disk");
            }
            for (size_t s = 0; s < shards.size(); ++s) {
                FileIdentity cur_id;
                if (shards[s].path != plan->shard_paths[s] ||
                    !query_file_identity(shards[s].path, cur_id) ||
                    cur_id != plan->shard_identities[s]) {
                    return fail("shard file changed on disk; cannot replay frozen placement plan");
                }
            }
        }
        if (plan->n_layer != (int) n_layer || plan->mtp_present != out.mtp.present ||
            plan->layer_on_target.size() != (size_t) n_blocks_total ||
            plan->tp_ff_target.size() != (size_t) n_blocks_total ||
            plan->tp_ff_expert.size() != (size_t) n_blocks_total ||
            plan->ff_exp_prefill_target.size() != (size_t) n_blocks_total) {
            return fail("frozen placement plan does not match model geometry");
        }
    }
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
    size_t total_expert_bytes = 0;
    for (size_t b_il : layer_expert_bytes) total_expert_bytes += b_il;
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
    const size_t rollback_bytes_one = out.mtp.present
        ? (size_t) n_recr_layers *
              ((size_t) (ssm_conv - 1) * ssm_channels * NEMOCHONK_MTP_MAX_VERIFY * sizeof(float) +
               (size_t) ((2 * ssm_state + 1) * ssm_grp) * NEMOCHONK_MTP_MAX_VERIFY * 3 * sizeof(float))
        : 0;
    const size_t cache_bytes_no_mtp =
        (size_t) n_attn_layers *
            ((size_t) (2 * (int) head_k + (int) idx_dim) * ctx_pad * 2) +
        (size_t) n_recr_layers *
            ((size_t) ssm_state * ssm_state * ssm_grp * sizeof(float) +
             (size_t) (ssm_conv - 1) * ssm_channels * sizeof(float));
    const size_t mtp_extra_bytes_one =
        (out.mtp.present
            ? (size_t) (2 * (int) head_k + (int) idx_dim) * mtp_cache_tokens * 2
            : 0) +
        rollback_bytes_one;
    // Placement knobs (defaults are the fast/safe automatic config):
    //   NEMOCHONK_TARGET_EXPERT_LAYERS=N  place the first N MoE layers' routed
    //                                    expert stacks on the target (0 = none)
    //   NEMOCHONK_TARGET_RESERVE_MB=N    target memory kept free for caches +
    //                                    graph workspace when auto-sizing
    //                                    (default: the device's headroom)
    size_t reserve_bytes = nemochonk_device_headroom_bytes(target_device);
    if (const char * r = std::getenv("NEMOCHONK_TARGET_RESERVE_MB")) {
        if (r[0]) {
            char * end = nullptr;
            const long long v = std::strtoll(r, &end, 10);
            if (end != r && *end == '\0' && v >= 0) reserve_bytes = (size_t) v << 20;
        }
    }
    reserve_bytes += target_pflash_reserve_bytes;
    size_t target_free = 0, target_total = 0;
    if (ggml_backend_dev_t target_dev = ggml_backend_get_device(backend)) {
        ggml_backend_dev_memory(target_dev, &target_free, &target_total);
    }
    // Concurrent serving slots each own a base KV/recurrent cache. MTP cache +
    // rollback buffers are sized from actual target VRAM headroom (capped at
    // kNemochonkMaxBatchedVerifySlots when expert-split competes for target
    // VRAM, expanding up to eff_slots only when spare headroom remains after
    // all weights) and frozen in `plan` for exact reinstate replay. When
    // reloading during unpark(), slot caches are already allocated on `backend`
    // so `target_free` already reflects them, while batched workspaces were
    // freed by park().
    const bool mtp_rollback_ok =
        nemochonk_gdn_verify_rollback_supported(backend, (int) ssm_state);
    const bool mtp_enabled =
        out.mtp.present && mtp_rollback_ok && nemochonk_mtp_depth_env() != 0;
    const int eff_slots = std::max(1, n_slots);
    const size_t base_caches_bytes = caches_already_allocated
        ? 0
        : (size_t) eff_slots * cache_bytes_no_mtp;
    int eff_mtp_slots = 0;
    if (replaying) {
        eff_mtp_slots = mtp_enabled ? std::clamp(plan->n_mtp_slots, 0, eff_slots) : 0;
    } else if (mtp_enabled) {
        const size_t batch_ws_upper = estimate_nemochonk_batched_workspace_bytes(
            out, (int) ctx_pad, eff_slots, eff_slots);
        const bool vram_known = (target_free > 0);
        int64_t avail_for_mtp = 0;
        int64_t spare_after_all_experts = 0;
        if (vram_known) {
            const int64_t mandatory_no_experts =
                (int64_t) dense_bytes_est + (int64_t) base_caches_bytes +
                (int64_t) batch_ws_upper + (int64_t) reserve_bytes;
            avail_for_mtp = (int64_t) target_free - mandatory_no_experts -
                (expert_backend ? 0 : (int64_t) total_expert_bytes);
            spare_after_all_experts = avail_for_mtp -
                (expert_backend ? (int64_t) total_expert_bytes : 0);
        }
        eff_mtp_slots = nemochonk_affordable_mtp_slots(
            eff_slots, /*mtp_enabled=*/true, mtp_extra_bytes_one,
            vram_known, avail_for_mtp, spare_after_all_experts);
    }
    out.n_mtp_slots = eff_mtp_slots;
    const size_t batch_ws_bytes =
        estimate_nemochonk_batched_workspace_bytes(out, (int) ctx_pad, eff_slots, eff_mtp_slots);
    const size_t cache_bytes = batch_ws_bytes + (caches_already_allocated
        ? 0
        : (base_caches_bytes + (size_t) eff_mtp_slots * mtp_extra_bytes_one));
    // Optional Q4_0 shadow copy of Q8_0 output.weight for speculative MTP
    // drafting when MTP (including grouped-column rollback) is enabled and
    // target VRAM reports comfortable headroom.
    const size_t synth_draft_q4_bytes =
        (eff_mtp_slots > 0 && out.mtp.draft_output == nullptr &&
         out.output != nullptr && out.output->type == GGML_TYPE_Q8_0 &&
         (out.n_embd % 32) == 0 && out.n_vocab >= 4096)
        ? ggml_row_size(GGML_TYPE_Q4_0, out.n_embd) * (size_t) out.n_vocab
        : 0;
    const size_t required_without_opt =
        dense_bytes_est + cache_bytes + reserve_bytes + (expert_backend ? 0 : total_expert_bytes);
    const bool synth_draft_q4_eligible =
        (out.output != nullptr && out.output->type == GGML_TYPE_Q8_0 &&
         (out.n_embd % 32) == 0 && out.n_vocab >= 4096);
    if (replaying && plan->synth_draft_q4 && !synth_draft_q4_eligible) {
        return fail("frozen placement plan requires Q8_0 output.weight for synth_draft_q4");
    }
    const bool synth_draft_q4 = replaying
        ? plan->synth_draft_q4
        : (synth_draft_q4_bytes > 0 && target_free > 0 &&
           (long long) target_free >= (long long) (required_without_opt + synth_draft_q4_bytes + ((size_t) 512 << 20)));
    if (synth_draft_q4) dense_bytes_est += synth_draft_q4_bytes;
    const long long target_budget = (long long) target_free - (long long) dense_bytes_est -
                                    (long long) cache_bytes - (long long) reserve_bytes;

    std::vector<int> moe_layers;
    for (int il = 0; il < out.n_layer; ++il) {
        if (out.layers[il].ffn_kind == NemoChonkFfnKind::Moe) moe_layers.push_back(il);
    }
    if (out.mtp.present) moe_layers.push_back(out.n_layer);
    out.expert_mode = replaying ? plan->expert_mode : parse_nemochonk_expert_mode(expert_backend != nullptr);

    std::vector<bool> layer_on_target((size_t) n_blocks_total, false);
    std::vector<int> tp_ff_target((size_t) n_blocks_total, 0);
    std::vector<int> tp_ff_expert((size_t) n_blocks_total, 0);
    std::vector<bool> layer_is_tp((size_t) n_blocks_total, false);

    auto ensure_tp_ctx = [&]() -> bool {
        if (out.tp_ctx) return true;
        ggml_init_params tip{};
        tip.mem_size = ggml_tensor_overhead() * (size_t) (8 * n_layer + 32) + 8192;
        tip.no_alloc = true;
        out.tp_ctx = ggml_init(tip);
        return out.tp_ctx != nullptr;
    };

    auto build_tp_tensors = [&](int il, int ft, int fe) -> bool {
        if (il < 0 || il >= out.n_layer || ft <= 0 || fe <= 0) return false;
        NemoChonkLayer & L = out.layers[(size_t) il];
        if (L.ffn_kind != NemoChonkFfnKind::Moe || !L.ffn_up_exps || !L.ffn_down_exps ||
            ft + fe != (int) L.ffn_up_exps->ne[1] || ft + fe != (int) L.ffn_down_exps->ne[0]) {
            return false;
        }
        if (!ensure_tp_ctx()) return false;
        L.ff_exp_target = ft;
        L.ff_exp_expert = fe;
        char tname[96];
        L.ffn_up_exps_target = ggml_new_tensor_3d(out.tp_ctx, L.ffn_up_exps->type,
                                                  L.ffn_up_exps->ne[0], ft, L.ffn_up_exps->ne[2]);
        std::snprintf(tname, sizeof(tname), "blk.%d.ffn_up_exps.target", il);
        ggml_set_name(L.ffn_up_exps_target, tname);
        L.ffn_up_exps_expert = ggml_new_tensor_3d(out.tp_ctx, L.ffn_up_exps->type,
                                                  L.ffn_up_exps->ne[0], fe, L.ffn_up_exps->ne[2]);
        std::snprintf(tname, sizeof(tname), "blk.%d.ffn_up_exps.expert", il);
        ggml_set_name(L.ffn_up_exps_expert, tname);
        L.ffn_down_exps_target = ggml_new_tensor_3d(out.tp_ctx, L.ffn_down_exps->type,
                                                    ft, L.ffn_down_exps->ne[1], L.ffn_down_exps->ne[2]);
        std::snprintf(tname, sizeof(tname), "blk.%d.ffn_down_exps.target", il);
        ggml_set_name(L.ffn_down_exps_target, tname);
        L.ffn_down_exps_expert = ggml_new_tensor_3d(out.tp_ctx, L.ffn_down_exps->type,
                                                    fe, L.ffn_down_exps->ne[1], L.ffn_down_exps->ne[2]);
        std::snprintf(tname, sizeof(tname), "blk.%d.ffn_down_exps.expert", il);
        ggml_set_name(L.ffn_down_exps_expert, tname);
        return true;
    };

    auto build_prefill_tp_tensors = [&](int il, int ft, int fe) -> bool {
        if (il < 0 || il >= out.n_layer || ft <= 0 || fe <= 0) return false;
        NemoChonkLayer & L = out.layers[(size_t) il];
        if (L.ffn_kind != NemoChonkFfnKind::Moe || !L.ffn_up_exps || !L.ffn_down_exps ||
            ft + fe != (int) L.ffn_up_exps->ne[1] || ft + fe != (int) L.ffn_down_exps->ne[0]) {
            return false;
        }
        if (!ensure_tp_ctx()) return false;
        L.ff_exp_prefill_target = ft;
        char tname[96];
        L.ffn_up_exps_prefill_target = ggml_new_tensor_3d(out.tp_ctx, L.ffn_up_exps->type,
                                                          L.ffn_up_exps->ne[0], ft, L.ffn_up_exps->ne[2]);
        std::snprintf(tname, sizeof(tname), "blk.%d.ffn_up_exps.pf_target", il);
        ggml_set_name(L.ffn_up_exps_prefill_target, tname);
        L.ffn_up_exps_prefill_expert = ggml_new_tensor_3d(out.tp_ctx, L.ffn_up_exps->type,
                                                          L.ffn_up_exps->ne[0], fe, L.ffn_up_exps->ne[2]);
        std::snprintf(tname, sizeof(tname), "blk.%d.ffn_up_exps.pf_expert", il);
        ggml_set_name(L.ffn_up_exps_prefill_expert, tname);
        L.ffn_down_exps_prefill_target = ggml_new_tensor_3d(out.tp_ctx, L.ffn_down_exps->type,
                                                            ft, L.ffn_down_exps->ne[1], L.ffn_down_exps->ne[2]);
        std::snprintf(tname, sizeof(tname), "blk.%d.ffn_down_exps.pf_target", il);
        ggml_set_name(L.ffn_down_exps_prefill_target, tname);
        L.ffn_down_exps_prefill_expert = ggml_new_tensor_3d(out.tp_ctx, L.ffn_down_exps->type,
                                                            fe, L.ffn_down_exps->ne[1], L.ffn_down_exps->ne[2]);
        std::snprintf(tname, sizeof(tname), "blk.%d.ffn_down_exps.pf_expert", il);
        ggml_set_name(L.ffn_down_exps_prefill_expert, tname);
        return true;
    };

    if (replaying) {
        for (int il = 0; il < n_blocks_total; ++il) {
            layer_on_target[(size_t) il] = plan->layer_on_target[(size_t) il] != 0;
            tp_ff_target[(size_t) il] = plan->tp_ff_target[(size_t) il];
            tp_ff_expert[(size_t) il] = plan->tp_ff_expert[(size_t) il];
            if (il < out.n_layer) {
                if (tp_ff_target[(size_t) il] < 0 || tp_ff_expert[(size_t) il] < 0) {
                    return fail("frozen TP expert split has negative width");
                }
                if (tp_ff_target[(size_t) il] > 0 && tp_ff_expert[(size_t) il] > 0) {
                    layer_is_tp[(size_t) il] = true;
                    if (!build_tp_tensors(il, tp_ff_target[(size_t) il], tp_ff_expert[(size_t) il])) {
                        return fail("frozen TP expert split does not match model geometry");
                    }
                } else if (tp_ff_target[(size_t) il] > 0 || tp_ff_expert[(size_t) il] > 0) {
                    const NemoChonkLayer & L = out.layers[(size_t) il];
                    if (L.ffn_kind != NemoChonkFfnKind::Moe || !L.ffn_up_exps ||
                        tp_ff_target[(size_t) il] + tp_ff_expert[(size_t) il] != (int) L.ffn_up_exps->ne[1]) {
                        return fail("frozen whole-layer expert width does not match model geometry");
                    }
                }
            }
        }
    } else if (!expert_backend) {
        for (int il : moe_layers) layer_on_target[il] = true;
    } else if (out.expert_mode == NemoChonkExpertMode::AsymmetricTP) {
        // Compute overlapping dense weight bytes per MoE layer (attention/GDN +
        // shared expert) so we solve exact zero-idle target/expert balance:
        //   (D_il + f * E_il) / B0 == ((1 - f) * E_il) / B1
        //   => f* = (r * E_il - D_il) / ((r + 1) * E_il), where r = B0 / B1.
        const double bw_ratio = std::max(0.25, parse_env_double_or("NEMOCHONK_TP_BW_RATIO", 2.62));
        const int override_all = parse_env_int_or("NEMOCHONK_TP_TARGET_FF", -1);
        const bool has_gdn_env = std::getenv("NEMOCHONK_TP_GDN_FF") != nullptr;
        const bool has_mqa_env = std::getenv("NEMOCHONK_TP_MQA_FF") != nullptr;
        const int override_gdn = parse_env_int_or("NEMOCHONK_TP_GDN_FF", override_all >= 0 ? -1 : 0);
        const int override_q6k_gdn = parse_env_int_or("NEMOCHONK_TP_Q6K_GDN_FF", override_all >= 0 ? -1 : 1024);
        const int override_mqa = parse_env_int_or("NEMOCHONK_TP_MQA_FF", override_all >= 0 ? -1 : 1024);

        std::vector<double> layer_active_exp_bytes((size_t) n_blocks_total, 0.0);
        std::vector<int> layer_ff_exp((size_t) n_blocks_total, 0);
        std::vector<int> layer_step((size_t) n_blocks_total, 256);

        for (int il : moe_layers) {
            if (il >= out.n_layer) continue;  // MTP handled separately below
            const NemoChonkLayer & L = out.layers[(size_t) il];
            const ggml_tensor * up = L.ffn_up_exps;
            const ggml_tensor * dn = L.ffn_down_exps;
            const int ff_exp = (int) up->ne[1];
            const int blck_dn = (int) ggml_blck_size(dn->type);
            const int step = std::max(256, blck_dn);
            layer_ff_exp[il] = ff_exp;
            layer_step[il] = step;
            if (ff_exp < 2 * step || (ff_exp % step) != 0) {
                layer_on_target[il] = false;
                continue;
            }
            size_t D = 0;
            auto add_b = [&](const ggml_tensor * t) { if (t) D += ggml_nbytes(t); };
            if (L.fused_gdn) {
                add_b(L.fused_gdn);
                if (!L.fused_gdn_has_v) add_b(L.wv);
            } else {
                add_b(L.wq); add_b(L.wk); add_b(L.wv); add_b(L.wg);
                add_b(L.ssm_alpha); add_b(L.ssm_beta);
            }
            add_b(L.wo);
            add_b(L.indexer_attn_k); add_b(L.indexer_attn_q_b); add_b(L.indexer_proj);
            add_b(L.ffn_up_shexp); add_b(L.ffn_down_shexp);

            const double E = (double) (ggml_nbytes(up) + ggml_nbytes(dn)) *
                             (double) out.n_expert_used / (double) std::max(1, out.n_expert);
            layer_active_exp_bytes[il] = E;

            int want_ff = 0;
            const bool is_q6k_exp = (up->type == GGML_TYPE_Q6_K || dn->type == GGML_TYPE_Q6_K);
            const bool is_mxfp4_mtp = (up->type == GGML_TYPE_MXFP4 && out.mtp.present);
            int kind_ov = (L.attn_kind == NemoChonkAttnKind::Attn)
                ? override_mqa
                : ((is_q6k_exp && override_q6k_gdn >= 0) ? override_q6k_gdn : override_gdn);
            if (is_mxfp4_mtp && override_all < 0 &&
                ((L.attn_kind == NemoChonkAttnKind::Attn && !has_mqa_env) ||
                 (L.attn_kind != NemoChonkAttnKind::Attn && !has_gdn_env))) {
                // MXFP4 + MTP verifies T=3..5 tokens per step; MQA layers have
                // lighter target dense work than GDN layers, so give MQA layers
                // 2048/4096 on R9700 and GDN layers 1536/4096 for zero-idle
                // balance across both GPUs with zero dual-mode duplication.
                kind_ov = (L.attn_kind == NemoChonkAttnKind::Attn) ? 2048 : 1536;
            }
            if (kind_ov >= 0) {
                want_ff = (kind_ov / step) * step;
            } else if (override_all >= 0) {
                want_ff = (override_all / step) * step;
            } else {
                const double f_ideal = std::clamp(
                    (bw_ratio * E - (double) D) / ((bw_ratio + 1.0) * E),
                    0.0, 0.875);
                want_ff = (int) std::llround(f_ideal * (double) ff_exp / (double) step) * step;
            }
            want_ff = std::clamp(want_ff, 0, ff_exp);
            tp_ff_target[il] = want_ff;
            tp_ff_expert[il] = ff_exp - want_ff;
        }

        auto calc_tp_target_bytes = [&]() -> long long {
            long long total = 0;
            for (int il : moe_layers) {
                if (il >= out.n_layer || layer_ff_exp[il] <= 0) continue;
                total += (long long) ((uint64_t) layer_expert_bytes[il] *
                                      (uint64_t) tp_ff_target[il] / (uint64_t) layer_ff_exp[il]);
            }
            return total;
        };
        const long long safe_budget = std::max<long long>(0, target_budget - ((long long) 64 << 20));
        while (calc_tp_target_bytes() > safe_budget) {
            int best_il = -1;
            double best_strix_after = 1e30;
            for (int il : moe_layers) {
                if (il >= out.n_layer) continue;
                const int step = layer_step[il];
                if (tp_ff_target[il] < step || layer_ff_exp[il] <= 0) continue;
                const double strix_after =
                    (double) (layer_ff_exp[il] - (tp_ff_target[il] - step)) /
                    (double) layer_ff_exp[il] * layer_active_exp_bytes[il];
                if (strix_after < best_strix_after) {
                    best_strix_after = strix_after;
                    best_il = il;
                }
            }
            if (best_il < 0) break;
            tp_ff_target[best_il] -= layer_step[best_il];
            tp_ff_expert[best_il] += layer_step[best_il];
        }

        int n_tp_layers = 0, n_gdn_tp = 0, n_mqa_tp = 0;
        long long sum_gdn_ff = 0, sum_mqa_ff = 0;
        for (int il : moe_layers) {
            if (il >= out.n_layer) {
                const long long rem = safe_budget - calc_tp_target_bytes();
                layer_on_target[il] = (long long) layer_expert_bytes[il] <= rem;
                continue;
            }
            const int ff_exp = layer_ff_exp[il];
            if (tp_ff_target[il] <= 0) {
                layer_on_target[il] = false;
            } else if (tp_ff_target[il] >= ff_exp) {
                layer_on_target[il] = true;
            } else {
                layer_is_tp[il] = true;
                ++n_tp_layers;
                if (out.layers[(size_t) il].attn_kind == NemoChonkAttnKind::Attn) {
                    ++n_mqa_tp;
                    sum_mqa_ff += tp_ff_target[il];
                } else {
                    ++n_gdn_tp;
                    sum_gdn_ff += tp_ff_target[il];
                }
            }
        }
        if (n_tp_layers > 0) {
            if (!out.tp_ctx) {
                ggml_init_params tip{};
                tip.mem_size = ggml_tensor_overhead() * (size_t) (8 * n_layer + 32) + 8192;
                tip.no_alloc = true;
                out.tp_ctx = ggml_init(tip);
                if (!out.tp_ctx) return fail("TP expert metadata allocation failed");
            }
            for (int il : moe_layers) {
                if (!layer_is_tp[il]) continue;
                if (!build_tp_tensors(il, tp_ff_target[il], tp_ff_expert[il])) {
                    return fail("TP expert metadata allocation failed");
                }
            }
        }
        std::fprintf(stderr,
            "[nemochonk] asymmetric TP plan (bw_ratio=%.2f): %d split MoE layers "
            "(GDN=%d avg ff_t=%.0f/4096, MQA=%d avg ff_t=%.0f/4096), target TP experts=%.2f GiB / budget %.2f GiB\n",
            bw_ratio, n_tp_layers,
            n_gdn_tp, n_gdn_tp > 0 ? (double) sum_gdn_ff / n_gdn_tp : 0.0,
            n_mqa_tp, n_mqa_tp > 0 ? (double) sum_mqa_ff / n_mqa_tp : 0.0,
            calc_tp_target_bytes() / 1073741824.0,
            safe_budget / 1073741824.0);
    } else if (out.expert_mode == NemoChonkExpertMode::DynamicHotEP) {
        // Keep all 512 routed experts per trunk MoE layer on expert_backend;
        // NemochonkHotSet allocates hot slots on target within target_budget.
        for (int il : moe_layers) layer_on_target[il] = false;
    } else {
        int override_layers = -1;
        if (const char * o = std::getenv("NEMOCHONK_TARGET_EXPERT_LAYERS")) {
            if (o[0]) {
                char * end = nullptr;
                const long v = std::strtol(o, &end, 10);
                if (end != o && *end == '\0' && v >= 0) override_layers = (int) v;
            }
        }
        if (override_layers >= 0) {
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
    }
    for (int il : moe_layers) {
        if (il < out.n_layer) out.layers[il].expert_on_target = layer_on_target[il];
        else out.mtp.layer.expert_on_target = layer_on_target[il];
    }

    // Dual-Mode Prefill TP: for pure-expert decode layers (e.g. Q4_K GDN layers
    // where decode puts 0 experts on target), mirror a balanced TP split used
    // ONLY for prompt chunks (T > NEMOCHONK_MTP_MAX_VERIFY) when both target
    // and expert devices have comfortable headroom.
    int n_prefill_tp = 0;
    size_t prefill_tp_target_bytes = 0;
    const bool opt_prefill_tp =
        expert_backend != nullptr &&
        out.expert_mode == NemoChonkExpertMode::AsymmetricTP &&
        parse_env_int_or("NEMOCHONK_PREFILL_TP", 1) != 0;
    if (replaying) {
        for (int il = 0; il < out.n_layer; ++il) {
            const int ft = plan->ff_exp_prefill_target[(size_t) il];
            if (ft <= 0) continue;
            const NemoChonkLayer & L = out.layers[(size_t) il];
            if (!L.ffn_up_exps || !L.ffn_down_exps) {
                return fail("frozen prefill TP plan references a non-MoE layer");
            }
            const int fe = (int) L.ffn_up_exps->ne[1] - ft;
            if (!build_prefill_tp_tensors(il, ft, fe)) {
                return fail("frozen prefill TP split does not match model geometry");
            }
            ++n_prefill_tp;
        }
    } else if (opt_prefill_tp) {
        std::vector<int> pure_expert_layers;
        size_t pure_expert_bytes = 0;
        size_t decode_tp_target_bytes = 0;
        size_t expert_decode_bytes = 0;
        for (int il : moe_layers) {
            if (il >= out.n_layer) {
                if (layer_on_target[il]) decode_tp_target_bytes += layer_expert_bytes[il];
                else expert_decode_bytes += layer_expert_bytes[il];
                continue;
            }
            const NemoChonkLayer & L = out.layers[(size_t) il];
            if (layer_is_tp[il]) {
                decode_tp_target_bytes +=
                    (size_t) ggml_nbytes(L.ffn_up_exps_target) + (size_t) ggml_nbytes(L.ffn_down_exps_target);
                expert_decode_bytes +=
                    (size_t) ggml_nbytes(L.ffn_up_exps_expert) + (size_t) ggml_nbytes(L.ffn_down_exps_expert);
            } else if (!layer_on_target[il]) {
                pure_expert_layers.push_back(il);
                pure_expert_bytes += layer_expert_bytes[il];
                expert_decode_bytes += layer_expert_bytes[il];
            }
        }
        size_t expert_free = 0, expert_total = 0;
        if (ggml_backend_dev_t exp_dev = ggml_backend_get_device(expert_backend)) {
            ggml_backend_dev_memory(exp_dev, &expert_free, &expert_total);
        }
        constexpr size_t kTargetPrefillHeadroom = (size_t) 5500 << 20;
        constexpr size_t kExpertPrefillHeadroom = (size_t) 8 << 30;
        const long long avail_target = target_budget - (long long) decode_tp_target_bytes - (long long) kTargetPrefillHeadroom;
        const long long avail_expert = (long long) expert_free - (long long) expert_decode_bytes - (long long) kExpertPrefillHeadroom - (long long) expert_pflash_reserve_bytes;
        if (!pure_expert_layers.empty() && avail_target > 0 && avail_expert > 0) {
            const int want_ff = parse_env_int_or("NEMOCHONK_PREFILL_TP_FF", 2560);
            int chosen_ff = 0;
            for (int cand : {want_ff, 2048, 1536, 1024}) {
                if (cand <= 0) continue;
                size_t need_t = 0, need_e = 0;
                for (int il : pure_expert_layers) {
                    const NemoChonkLayer & L = out.layers[(size_t) il];
                    const int ff = (int) L.ffn_up_exps->ne[1];
                    const int step = std::max(256, (int) ggml_blck_size(L.ffn_down_exps->type));
                    const int ft = (std::min(cand, ff - step) / step) * step;
                    const int fe = ff - ft;
                    if (ft <= 0 || fe <= 0) continue;
                    need_t += (size_t) ((uint64_t) layer_expert_bytes[il] * (uint64_t) ft / (uint64_t) ff);
                    need_e += (size_t) ((uint64_t) layer_expert_bytes[il] * (uint64_t) fe / (uint64_t) ff);
                }
                if ((long long) need_t <= avail_target && (long long) need_e <= avail_expert) {
                    chosen_ff = cand;
                    prefill_tp_target_bytes = need_t;
                    break;
                }
            }
            if (chosen_ff > 0 && ensure_tp_ctx()) {
                for (int il : pure_expert_layers) {
                    const NemoChonkLayer & L = out.layers[(size_t) il];
                    const int ff = (int) L.ffn_up_exps->ne[1];
                    const int step = std::max(256, (int) ggml_blck_size(L.ffn_down_exps->type));
                    const int ft = (std::min(chosen_ff, ff - step) / step) * step;
                    const int fe = ff - ft;
                    if (ft <= 0 || fe <= 0 || (ff % step) != 0) continue;
                    if (!build_prefill_tp_tensors(il, ft, fe)) {
                        return fail("prefill TP metadata allocation failed");
                    }
                    ++n_prefill_tp;
                }
                if (n_prefill_tp > 0) {
                    std::fprintf(stderr,
                        "[nemochonk] dual-mode batch TP: %d pure-expert decode layers mirrored at ff_t=%d/4096 "
                        "(+%.2f GiB target, active for T > 1)\n",
                        n_prefill_tp, chosen_ff, prefill_tp_target_bytes / 1073741824.0);
                }
            }
        }
    }

    // Synthesize a Q4_0 shadow copy of output.weight for speculative MTP
    // drafting when the model ships Q8_0 output.weight without a dedicated
    // draft_output. Target verification still uses the exact Q8_0 weights, and
    // having draft_output also unlocks dual-GPU LM-head TP on target verify.
    if (synth_draft_q4) {
        if (!ensure_tp_ctx()) return fail("MTP draft_output metadata allocation failed");
        out.mtp.draft_output = ggml_new_tensor_2d(out.tp_ctx, GGML_TYPE_Q4_0, out.n_embd, out.n_vocab);
        ggml_set_name(out.mtp.draft_output, "mtp.draft_output.q4_0");
    }

    // Dual-GPU offloading of post-MoE (ffn_routed_norm + ffn_latent_up) and
    // optionally pre-MoE (router + ffn_latent_down) onto expert_backend for
    // pure-expert layers, plus Asymmetric Dense FFN TP (blk.0,1,38,39) and
    // Vocab-Parallel LM Head TP (output.weight).
    const bool opt_post_moe = replaying
        ? plan->opt_post_moe
        : (expert_backend != nullptr && parse_env_int_or("NEMOCHONK_EXPERT_POST_MOE", 0) != 0);
    const bool opt_router_exp = replaying
        ? plan->opt_router_exp
        : (expert_backend != nullptr && parse_env_int_or("NEMOCHONK_EXPERT_ROUTER", 0) != 0);
    const int dense_tp_ff_e = replaying
        ? plan->dense_tp_ff_e
        : (expert_backend != nullptr ? parse_env_int_or("NEMOCHONK_DENSE_TP_FF", 0) : 0);
    bool has_mxfp4_moe = false;
    for (int il : moe_layers) {
        if (il < out.n_layer && out.layers[(size_t) il].ffn_up_exps &&
            out.layers[(size_t) il].ffn_up_exps->type == GGML_TYPE_MXFP4) {
            has_mxfp4_moe = true;
            break;
        }
    }
    const int default_lmhead_pct = (has_mxfp4_moe && out.mtp.present) ? 25 : 29;
    int lmhead_tp_pct = replaying ? 0
        : ((expert_backend != nullptr && (!out.mtp.present || out.mtp.draft_output != nullptr))
            ? std::clamp(parse_env_int_or("NEMOCHONK_LMHEAD_TP_PCT", default_lmhead_pct), 0, 60) : 0);
    if (!replaying && lmhead_tp_pct > 0 && expert_backend && out.output && out.n_vocab >= 512) {
        size_t exp_free_chk = 0, exp_total_chk = 0;
        if (ggml_backend_dev_t exp_dev = ggml_backend_get_device(expert_backend)) {
            ggml_backend_dev_memory(exp_dev, &exp_free_chk, &exp_total_chk);
        }
        size_t exp_committed_est = 0;
        for (int il : moe_layers) {
            if (il >= out.n_layer) {
                if (!layer_on_target[il]) exp_committed_est += layer_expert_bytes[il];
                continue;
            }
            const NemoChonkLayer & L = out.layers[(size_t) il];
            if (layer_is_tp[il]) {
                exp_committed_est +=
                    (size_t) ggml_nbytes(L.ffn_up_exps_expert) + (size_t) ggml_nbytes(L.ffn_down_exps_expert);
            } else if (!layer_on_target[il]) {
                exp_committed_est += layer_expert_bytes[il];
                if (L.ffn_up_exps_prefill_expert && L.ffn_down_exps_prefill_expert) {
                    exp_committed_est +=
                        (size_t) ggml_nbytes(L.ffn_up_exps_prefill_expert) +
                        (size_t) ggml_nbytes(L.ffn_down_exps_prefill_expert);
                }
            }
        }
        const int ve_est = (((int) ((int64_t) out.n_vocab * lmhead_tp_pct / 100)) / 256) * 256;
        const size_t lm_exp_est = ve_est > 0
            ? ggml_row_size(out.output->type, out.output->ne[0]) * (size_t) ve_est : 0;
        if (exp_free_chk == 0 ||
            (long long) exp_free_chk < (long long) (exp_committed_est + lm_exp_est + expert_pflash_reserve_bytes + ((size_t) 1 << 30))) {
            lmhead_tp_pct = 0;
        }
    }

    std::unordered_set<ggml_tensor *> extra_on_expert;
    int n_post_moe_exp = 0, n_router_exp = 0;
    if (expert_backend && out.expert_mode != NemoChonkExpertMode::DynamicHotEP) {
        for (int il : moe_layers) {
            if (il >= out.n_layer) continue;
            NemoChonkLayer & L = out.layers[(size_t) il];
            if (L.expert_on_target || layer_is_tp[il]) continue;
            if (opt_post_moe) {
                L.post_moe_on_expert = true;
                extra_on_expert.insert(L.ffn_routed_norm);
                extra_on_expert.insert(L.ffn_latent_up);
                ++n_post_moe_exp;
            }
            if (opt_router_exp) {
                L.router_on_expert = true;
                extra_on_expert.insert(L.ffn_gate_inp);
                extra_on_expert.insert(L.exp_probs_b);
                extra_on_expert.insert(L.ffn_latent_down);
                ++n_router_exp;
            }
        }
    }

    int n_dense_tp = 0;
    if (dense_tp_ff_e > 0) {
        for (int il = 0; il < out.n_layer; ++il) {
            NemoChonkLayer & L = out.layers[(size_t) il];
            if (L.ffn_kind != NemoChonkFfnKind::Dense || !L.ffn_up || !L.ffn_down) continue;
            const int ff = (int) L.ffn_up->ne[1];
            const int step = std::max(256, (int) ggml_blck_size(L.ffn_down->type));
            const int fe = (std::min(dense_tp_ff_e, ff - step) / step) * step;
            const int ft = ff - fe;
            if (fe <= 0 || ft <= 0 || (ff % step) != 0) continue;
            if (!ensure_tp_ctx()) return fail("TP metadata allocation failed");
            char tname[96];
            L.ffn_up_target = ggml_new_tensor_2d(out.tp_ctx, L.ffn_up->type, L.ffn_up->ne[0], ft);
            std::snprintf(tname, sizeof(tname), "blk.%d.ffn_up.target", il);
            ggml_set_name(L.ffn_up_target, tname);
            L.ffn_up_expert = ggml_new_tensor_2d(out.tp_ctx, L.ffn_up->type, L.ffn_up->ne[0], fe);
            std::snprintf(tname, sizeof(tname), "blk.%d.ffn_up.expert", il);
            ggml_set_name(L.ffn_up_expert, tname);
            L.ffn_down_target = ggml_new_tensor_2d(out.tp_ctx, L.ffn_down->type, ft, L.ffn_down->ne[1]);
            std::snprintf(tname, sizeof(tname), "blk.%d.ffn_down.target", il);
            ggml_set_name(L.ffn_down_target, tname);
            L.ffn_down_expert = ggml_new_tensor_2d(out.tp_ctx, L.ffn_down->type, fe, L.ffn_down->ne[1]);
            std::snprintf(tname, sizeof(tname), "blk.%d.ffn_down.expert", il);
            ggml_set_name(L.ffn_down_expert, tname);
            ++n_dense_tp;
        }
    }

    if (replaying) {
        if (plan->vocab_expert > 0 || plan->vocab_target > 0) {
            if (!out.output || plan->vocab_expert <= 0 || plan->vocab_target <= 0 ||
                plan->vocab_target + plan->vocab_expert != out.n_vocab) {
                return fail("frozen LM head TP split does not match model vocab size");
            }
            if (!ensure_tp_ctx()) return fail("LM head TP metadata allocation failed");
            out.vocab_target = plan->vocab_target;
            out.vocab_expert = plan->vocab_expert;
            out.output_target = ggml_new_tensor_2d(out.tp_ctx, out.output->type, out.output->ne[0], plan->vocab_target);
            ggml_set_name(out.output_target, "output.target");
            out.output_expert = ggml_new_tensor_2d(out.tp_ctx, out.output->type, out.output->ne[0], plan->vocab_expert);
            ggml_set_name(out.output_expert, "output.expert");
        }
    } else if (lmhead_tp_pct > 0 && out.output && out.n_vocab >= 512) {
        const int ve = (((int) ((int64_t) out.n_vocab * lmhead_tp_pct / 100)) / 256) * 256;
        const int vt = out.n_vocab - ve;
        if (ve > 0 && vt > 0) {
            if (!ensure_tp_ctx()) return fail("LM head TP metadata allocation failed");
            out.vocab_target = vt;
            out.vocab_expert = ve;
            out.output_target = ggml_new_tensor_2d(out.tp_ctx, out.output->type, out.output->ne[0], vt);
            ggml_set_name(out.output_target, "output.target");
            out.output_expert = ggml_new_tensor_2d(out.tp_ctx, out.output->type, out.output->ne[0], ve);
            ggml_set_name(out.output_expert, "output.expert");
        }
    }
    if (n_post_moe_exp > 0 || n_router_exp > 0 || n_dense_tp > 0 || out.output_expert) {
        std::fprintf(stderr,
            "[nemochonk] dual-GPU offload: post_moe=%d layers, router=%d layers, dense_ffn_tp=%d (ff_e=%d), "
            "lm_head_tp=%s (%d/%d vocab)\n",
            n_post_moe_exp, n_router_exp, n_dense_tp, dense_tp_ff_e,
            out.output_expert ? "on" : "off", out.vocab_target, out.vocab_expert);
    }

    auto expert_on_target = [&](int layer) -> bool {
        if (layer < out.n_layer) return out.layers[layer].expert_on_target;
        return out.mtp.layer.expert_on_target;
    };
    std::vector<NemoChonkKeptTpTarget> tp_slices;
    std::vector<size_t> tp_expert_offsets;
    std::vector<NemoChonkKeptHotSeed> hot_seeds;

    std::vector<TensorAllocation> allocations;
    allocations.reserve(pending.size());
    size_t allocation_size = 0, expert_size = 0;
    size_t target_expert_size = 0, dense_alloc_size = 0;
    int n_target_moe = 0, n_expert_moe = 0, n_tp_moe = 0;

    auto add_tp_slice = [&](int layer, bool is_up, const PendingTensor & p,
                            ggml_tensor * t_tgt, ggml_tensor * t_exp, bool is_exp_stack) {
        const size_t align_t = ggml_backend_buft_get_alignment(buffer_type);
        allocation_size = align_up(allocation_size, align_t);
        const size_t off_t = allocation_size;
        const size_t bytes_t = ggml_backend_buft_get_alloc_size(buffer_type, t_tgt);
        allocation_size += bytes_t;
        if (is_exp_stack) target_expert_size += bytes_t;
        else dense_alloc_size += bytes_t;

        const size_t align_e = ggml_backend_buft_get_alignment(expert_type);
        expert_size = align_up(expert_size, align_e);
        const size_t off_e = expert_size;
        const size_t bytes_e = ggml_backend_buft_get_alloc_size(expert_type, t_exp);
        expert_size += bytes_e;

        NemoChonkKeptTpTarget ts;
        ts.is_up = is_up;
        ts.src_meta = p.tensor;
        ts.dst_target = t_tgt;
        ts.dst_expert = t_exp;
        ts.target_offset = off_t;
        ts.shard = p.shard;
        ts.data_offset = p.data_offset;
        ts.tensor_offset = p.tensor_offset;
        ts.file_size = p.file_size;
        (void) layer;
        tp_slices.push_back(ts);
        tp_expert_offsets.push_back(off_e);
    };
    PendingTensor output_src_info{};
    bool has_output_src_info = false;
    for (const PendingTensor & p : pending) {
        if (p.tensor == out.output) {
            output_src_info = p;
            has_output_src_info = true;
        }
        if (out.output_expert && p.tensor == out.output) {
            add_tp_slice(-1, /*is_up=*/true, p, out.output_target, out.output_expert, /*is_exp_stack=*/false);
            continue;
        }
        bool handled_dense_tp = false;
        if (n_dense_tp > 0) {
            for (int il = 0; il < out.n_layer; ++il) {
                NemoChonkLayer & L = out.layers[(size_t) il];
                if (!L.ffn_up_expert) continue;
                if (p.tensor == L.ffn_up) {
                    add_tp_slice(il, /*is_up=*/true, p, L.ffn_up_target, L.ffn_up_expert, /*is_exp_stack=*/false);
                    handled_dense_tp = true;
                    break;
                }
                if (p.tensor == L.ffn_down) {
                    add_tp_slice(il, /*is_up=*/false, p, L.ffn_down_target, L.ffn_down_expert, /*is_exp_stack=*/false);
                    handled_dense_tp = true;
                    break;
                }
            }
        }
        if (handled_dense_tp) continue;
        if (p.is_expert_stack && p.layer >= 0 && p.layer < out.n_layer && layer_is_tp[p.layer]) {
            NemoChonkLayer & L = out.layers[(size_t) p.layer];
            const bool is_up = (p.tensor == L.ffn_up_exps);
            ggml_tensor * t_tgt = is_up ? L.ffn_up_exps_target : L.ffn_down_exps_target;
            ggml_tensor * t_exp = is_up ? L.ffn_up_exps_expert : L.ffn_down_exps_expert;
            add_tp_slice(p.layer, is_up, p, t_tgt, t_exp, /*is_exp_stack=*/true);
            continue;
        }
        if (p.is_expert_stack && p.layer >= 0 && p.layer < out.n_layer &&
            out.layers[(size_t) p.layer].ffn_up_exps_prefill_target != nullptr) {
            NemoChonkLayer & L = out.layers[(size_t) p.layer];
            const bool is_up = (p.tensor == L.ffn_up_exps);
            ggml_tensor * t_tgt = is_up ? L.ffn_up_exps_prefill_target : L.ffn_down_exps_prefill_target;
            ggml_tensor * t_exp = is_up ? L.ffn_up_exps_prefill_expert : L.ffn_down_exps_prefill_expert;
            add_tp_slice(p.layer, is_up, p, t_tgt, t_exp, /*is_exp_stack=*/true);
            // Fall through so the full unsplit expert tensor is ALSO uploaded on
            // expert_backend for zero-overhead pure-expert decode!
        }
        if (out.expert_mode == NemoChonkExpertMode::DynamicHotEP &&
            p.is_expert_stack && p.layer >= 0 && p.layer < out.n_layer && !expert_on_target(p.layer)) {
            const bool is_up = (p.tensor == out.layers[(size_t) p.layer].ffn_up_exps);
            hot_seeds.push_back({p.layer, is_up, p.shard, p.data_offset, p.tensor_offset, p.file_size});
        }
        const bool on_expert = expert_backend &&
                               ((p.is_expert_stack && !expert_on_target(p.layer)) ||
                                extra_on_expert.count(p.tensor) != 0);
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
    const size_t alloc_before_draft = allocation_size;
    const size_t fused_before_draft = fused_allocs.size();
    const size_t dense_before_draft = dense_alloc_size;
    if (synth_draft_q4 && out.mtp.draft_output) {
        const size_t alignment = ggml_backend_buft_get_alignment(buffer_type);
        allocation_size = align_up(allocation_size, alignment);
        fused_allocs.push_back({out.mtp.draft_output, allocation_size});
        const size_t tensor_bytes = ggml_backend_buft_get_alloc_size(buffer_type, out.mtp.draft_output);
        allocation_size += tensor_bytes;
        dense_alloc_size += tensor_bytes;
    }
    const size_t alloc_before_emb = allocation_size;
    const size_t fused_before_emb = fused_allocs.size();
    const size_t dense_before_emb = dense_alloc_size;
    // Optional GPU copy of token_embd on target for zero-sync GPU-chained MTP
    // drafting, allocated only when target VRAM reports >= 2 GiB spare headroom
    // and the backend natively supports GET_ROWS on token_embd's quant type.
    if (replaying) {
        if (plan->tok_embd_gpu) {
            if (!out.tok_embd || !ensure_tp_ctx()) {
                return fail("GPU token_embd metadata allocation failed");
            }
            const size_t emb_need = ggml_backend_buft_get_alloc_size(buffer_type, out.tok_embd);
            out.tok_embd_gpu = ggml_new_tensor_2d(out.tp_ctx, out.tok_embd->type,
                                                  out.tok_embd->ne[0], out.tok_embd->ne[1]);
            ggml_set_name(out.tok_embd_gpu, "token_embd.gpu");
            const size_t alignment = ggml_backend_buft_get_alignment(buffer_type);
            allocation_size = align_up(allocation_size, alignment);
            fused_allocs.push_back({out.tok_embd_gpu, allocation_size});
            allocation_size += emb_need;
            dense_alloc_size += emb_need;
        }
    } else if (eff_mtp_slots > 0 && target_free > 0 && out.mtp.layer.expert_on_target && out.tok_embd &&
        (out.tok_embd->type == GGML_TYPE_Q8_0 || out.tok_embd->type == GGML_TYPE_F16 ||
         out.tok_embd->type == GGML_TYPE_BF16)) {
        ggml_tensor probe_src = *out.tok_embd;
        ggml_tensor probe_idx{};
        probe_idx.type = GGML_TYPE_I32;
        probe_idx.ne[0] = 1; probe_idx.ne[1] = probe_idx.ne[2] = probe_idx.ne[3] = 1;
        probe_idx.nb[0] = sizeof(int32_t);
        probe_idx.nb[1] = probe_idx.nb[2] = probe_idx.nb[3] = sizeof(int32_t);
        ggml_tensor probe_op{};
        probe_op.op = GGML_OP_GET_ROWS;
        probe_op.type = GGML_TYPE_F32;
        probe_op.ne[0] = out.tok_embd->ne[0]; probe_op.ne[1] = 1; probe_op.ne[2] = probe_op.ne[3] = 1;
        probe_op.nb[0] = sizeof(float);
        probe_op.nb[1] = probe_op.nb[2] = probe_op.nb[3] = (size_t) out.tok_embd->ne[0] * sizeof(float);
        probe_op.src[0] = &probe_src;
        probe_op.src[1] = &probe_idx;
        const size_t emb_need = ggml_backend_buft_get_alloc_size(buffer_type, out.tok_embd);
        const long long spare = target_budget - (long long) target_expert_size - ((long long) 2 << 30);
        if (ggml_backend_supports_op(backend, &probe_op) && spare >= (long long) emb_need && ensure_tp_ctx()) {
            out.tok_embd_gpu = ggml_new_tensor_2d(out.tp_ctx, out.tok_embd->type,
                                                  out.tok_embd->ne[0], out.tok_embd->ne[1]);
            ggml_set_name(out.tok_embd_gpu, "token_embd.gpu");
            const size_t alignment = ggml_backend_buft_get_alignment(buffer_type);
            allocation_size = align_up(allocation_size, alignment);
            fused_allocs.push_back({out.tok_embd_gpu, allocation_size});
            allocation_size += emb_need;
            dense_alloc_size += emb_need;
        }
    }
    for (int il : moe_layers) {
        if (il < out.n_layer && layer_is_tp[il]) ++n_tp_moe;
        else if (expert_on_target(il)) ++n_target_moe;
        else ++n_expert_moe;
    }
    const char * mode_name =
        out.expert_mode == NemoChonkExpertMode::AsymmetricTP ? "tp" :
        out.expert_mode == NemoChonkExpertMode::DynamicHotEP ? "ep" : "layer";
    std::fprintf(stderr,
        "[nemochonk] placement (mode=%s): %d/%zu MoE layers on target (%.2f GiB experts), %d TP-split, "
        "%d on expert device (%.2f GiB), dense %.2f GiB; target free=%.2f GiB, budget=%.2f GiB (cache %.2f, reserve %.2f)\n",
        mode_name, n_target_moe, moe_layers.size(), target_expert_size / 1073741824.0, n_tp_moe,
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

    auto drop_tok_embd_gpu = [&]() {
        out.tok_embd_gpu = nullptr;
        fused_allocs.resize(fused_before_emb);
        allocation_size = alloc_before_emb;
        dense_alloc_size = dense_before_emb;
    };
    auto drop_synth_draft_q4 = [&]() {
        out.mtp.draft_output = nullptr;
        fused_allocs.resize(fused_before_draft);
        allocation_size = alloc_before_draft;
        dense_alloc_size = dense_before_draft;
    };
    const auto target_exceeds_free = [&]() -> bool {
        return allocation_size > target_free ||
               cache_bytes > target_free - allocation_size ||
               reserve_bytes > target_free - allocation_size - cache_bytes;
    };
    if (!replaying && target_pflash_reserve_bytes > 0 && target_free > 0 && target_exceeds_free()) {
        if (out.tok_embd_gpu) {
            std::fprintf(stderr, "[nemochonk] target PFlash reserve tight; dropping optional token_embd.gpu\n");
            drop_tok_embd_gpu();
        }
        if (target_exceeds_free() && synth_draft_q4 && out.mtp.draft_output && out.output_target == nullptr) {
            std::fprintf(stderr, "[nemochonk] target PFlash reserve tight; dropping optional q4_0 draft_output\n");
            drop_synth_draft_q4();
        }
        if (target_exceeds_free()) {
            return fail("target weights (" + std::to_string(allocation_size) +
                        " bytes) + caches (" + std::to_string(cache_bytes) +
                        " bytes) + reserve including PFlash (" + std::to_string(reserve_bytes) +
                        " bytes, pflash=" + std::to_string(target_pflash_reserve_bytes) +
                        " bytes) exceed free target VRAM (" + std::to_string(target_free) + " bytes)");
        }
    }

    out.buf = alloc_backend_buffer_with_kfd_retry(backend, allocation_size, target_device);
    if (!replaying && !out.buf && out.tok_embd_gpu) {
        std::fprintf(stderr, "[nemochonk] target buffer OOM; retrying without optional token_embd.gpu\n");
        drop_tok_embd_gpu();
        out.buf = alloc_backend_buffer_with_kfd_retry(backend, allocation_size, target_device);
    }
    if (!replaying && !out.buf && synth_draft_q4 && out.mtp.draft_output && out.output_target == nullptr) {
        std::fprintf(stderr, "[nemochonk] target buffer OOM; retrying without optional q4_0 draft_output\n");
        drop_synth_draft_q4();
        out.buf = alloc_backend_buffer_with_kfd_retry(backend, allocation_size, target_device);
    }
    if (!out.buf) return fail("target weight buffer allocation failed (" +
                              std::to_string(allocation_size) + " bytes)");
    ggml_backend_buffer_set_usage(out.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    if (expert_size > 0) {
        if (!replaying && expert_pflash_reserve_bytes > 0 && expert_backend != nullptr) {
            size_t exp_free = 0, exp_total = 0;
            if (ggml_backend_dev_t exp_dev = ggml_backend_get_device(expert_backend)) {
                ggml_backend_dev_memory(exp_dev, &exp_free, &exp_total);
            }
            if (exp_free > 0 &&
                (expert_size > exp_free || expert_pflash_reserve_bytes > exp_free - expert_size)) {
                return fail("expert weights (" + std::to_string(expert_size) +
                            " bytes) + PFlash reserve (" +
                            std::to_string(expert_pflash_reserve_bytes) +
                            " bytes) exceed free expert VRAM (" +
                            std::to_string(exp_free) + " bytes)");
            }
        }
        out.expert_buf = alloc_backend_buffer_with_kfd_retry(expert_backend, expert_size, expert_device);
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
    if (!tp_slices.empty()) {
        char * base_t = static_cast<char *>(ggml_backend_buffer_get_base(out.buf));
        char * base_e = static_cast<char *>(ggml_backend_buffer_get_base(out.expert_buf));
        for (size_t ti = 0; ti < tp_slices.size(); ++ti) {
            const NemoChonkKeptTpTarget & ts = tp_slices[ti];
            if (ggml_backend_tensor_alloc(out.buf, ts.dst_target, base_t + ts.target_offset) != GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(out.expert_buf, ts.dst_expert, base_e + tp_expert_offsets[ti]) != GGML_STATUS_SUCCESS) {
                return fail(std::string("TP expert tensor allocation failed: ") + ts.src_meta->name);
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
        if (replaying && s < plan->shard_identities.size() &&
            (!mmaps[s].identity().valid || mmaps[s].identity() != plan->shard_identities[s])) {
            return fail("shard file changed on disk during frozen placement replay");
        }
    }
    const auto t_upload_begin = std::chrono::steady_clock::now();
    std::vector<UploadPiece> pieces;
    std::vector<NemoChonkKeptFusedSrc> kept_fused_srcs;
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
        kept_fused_srcs.reserve(fused_srcs.size());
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
            kept_fused_srcs.push_back({fs.fused, fs.offset, l.shard, l.data_offset, l.tensor_offset, l.size});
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
        size_t bytes = 0;
        std::string helper_err;
        if (!safe_upload_pieces(pieces, bytes, helper_err, "weight upload")) {
            return fail(helper_err);
        }
        if (synth_draft_q4 && out.mtp.draft_output && has_output_src_info) {
            if (!upload_synth_draft_q4(out, mmaps, output_src_info.shard,
                                       output_src_info.data_offset,
                                       output_src_info.tensor_offset,
                                       output_src_info.file_size, bytes, helper_err)) {
                return fail(helper_err);
            }
        }
        // Upload Asymmetric Expert TP slices in parallel across worker threads
        // (64-expert chunks per task so peak extra host staging RAM stays modest
        // while saturating both memory packing and concurrent dual-GPU uploads).
        if (!upload_tp_slices_common(tp_slices, mmaps, /*upload_expert=*/true, bytes, helper_err)) {
            return fail(helper_err);
        }
        // Dynamic Hot-Expert EP: allocate hot slots on target within target_budget
        // (or frozen plan->ep_slots on replay) and pre-seed slots directly from mmap.
        if (out.expert_mode == NemoChonkExpertMode::DynamicHotEP) {
            if (replaying) {
                if (plan->ep_slots > 0) {
                    if (!upload_hot_ep_set(backend, out, hot_seeds, mmaps, 0, plan->ep_slots,
                                           /*required=*/true, bytes, helper_err)) {
                        return fail(helper_err);
                    }
                }
            } else if (target_budget > 0) {
                const uint64_t hot_budget = (uint64_t) std::max<long long>(0, target_budget - ((long long) 64 << 20));
                if (!upload_hot_ep_set(backend, out, hot_seeds, mmaps, hot_budget, 0,
                                       /*required=*/false, bytes, helper_err)) {
                    return fail(helper_err);
                }
            }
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
    if (out.tok_embd_gpu) {
        std::vector<UploadPiece> emb_pieces;
        append_upload_pieces(emb_pieces, out.tok_embd_gpu, out.embedder.tok_embd_owned.data(), token_size);
        size_t emb_bytes = 0;
        std::string emb_err;
        if (!safe_upload_pieces(emb_pieces, emb_bytes, emb_err, "GPU token_embd upload")) {
            return fail(emb_err);
        }
    }

    // Capture target-only reload plan whenever routed experts live on expert_buf.
    out.kept_target_plan = NemoChonkKeptTargetPlan{};
    if (out.expert_buf != nullptr) {
        NemoChonkKeptTargetPlan & kt = out.kept_target_plan;
        kt.shard_paths.reserve(shards.size());
        kt.shard_identities.reserve(shards.size());
        bool ids_ok = true;
        for (size_t s = 0; s < shards.size(); ++s) {
            kt.shard_paths.push_back(shards[s].path);
            kt.shard_identities.push_back(mmaps[s].identity());
            if (!mmaps[s].identity().valid) ids_ok = false;
        }
        if (ids_ok) {
            kt.target_alloc_size = allocation_size;
            kt.expert_size = expert_size;
            kt.target_tensors.reserve(allocations.size());
            for (const TensorAllocation & a : allocations) {
                if (a.on_expert) continue;
                kt.target_tensors.push_back({a.tensor, a.shard, a.data_offset, a.tensor_offset,
                                             a.file_size, a.buffer_offset});
            }
            kt.fused_allocs = fused_allocs;
            kt.fused_srcs = std::move(kept_fused_srcs);
            kt.tp_targets = tp_slices;
            kt.has_synth_draft_q4 = (synth_draft_q4 && out.mtp.draft_output != nullptr && has_output_src_info);
            if (kt.has_synth_draft_q4) {
                kt.output_src_info = {out.output, output_src_info.shard, output_src_info.data_offset,
                                      output_src_info.tensor_offset, output_src_info.file_size, 0};
            }
            kt.has_tok_embd_gpu = (out.tok_embd_gpu != nullptr);
            kt.ep_slots = out.hot ? out.hot->slots : 0;
            kt.hot_seeds = hot_seeds;
            kt.valid = true;
        } else {
            kt = NemoChonkKeptTargetPlan{};
        }
    }

    // Freeze first-load placement decisions so full reload after release_gpus()
    // reproduces this exact layout regardless of transient free VRAM.
    if (plan && !plan->valid) {
        plan->expert_mode = out.expert_mode;
        plan->n_layer = out.n_layer;
        plan->mtp_present = out.mtp.present;
        plan->layer_on_target.assign((size_t) n_blocks_total, 0);
        for (int il = 0; il < n_blocks_total; ++il) {
            plan->layer_on_target[(size_t) il] = layer_on_target[(size_t) il] ? 1 : 0;
        }
        plan->tp_ff_target = tp_ff_target;
        plan->tp_ff_expert = tp_ff_expert;
        plan->ff_exp_prefill_target.assign((size_t) n_blocks_total, 0);
        for (int il = 0; il < out.n_layer; ++il) {
            plan->ff_exp_prefill_target[(size_t) il] = out.layers[(size_t) il].ff_exp_prefill_target;
        }
        plan->synth_draft_q4 = (synth_draft_q4 && out.mtp.draft_output != nullptr);
        plan->vocab_target = out.vocab_target;
        plan->vocab_expert = out.vocab_expert;
        plan->dense_tp_ff_e = dense_tp_ff_e;
        plan->opt_post_moe = opt_post_moe;
        plan->opt_router_exp = opt_router_exp;
        plan->tok_embd_gpu = (out.tok_embd_gpu != nullptr);
        plan->ep_slots = out.hot ? out.hot->slots : 0;
        plan->n_mtp_slots = eff_mtp_slots;
        plan->shard_paths.clear();
        plan->shard_identities.clear();
        bool plan_ids_ok = true;
        for (size_t s = 0; s < shards.size(); ++s) {
            if (!mmaps[s].identity().valid) {
                plan_ids_ok = false;
                break;
            }
        }
        if (plan_ids_ok) {
            plan->shard_paths.reserve(shards.size());
            plan->shard_identities.reserve(shards.size());
            for (size_t s = 0; s < shards.size(); ++s) {
                plan->shard_paths.push_back(shards[s].path);
                plan->shard_identities.push_back(mmaps[s].identity());
            }
        }
        plan->valid = true;
    }

    for (ShardSource & shard : shards) {
        gguf_free(shard.gctx);
        shard.gctx = nullptr;
    }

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

void free_nemochonk_weights(NemoChonkWeights & w, bool keep_experts) {
    // Always stop and join the hot-expert copier thread BEFORE freeing any
    // weight buffer or metadata context.
    w.hot.reset();

    if (keep_experts && w.expert_buf && w.kept_target_plan.valid) {
        auto clear_if_on_target = [&](ggml_tensor * t) {
            if (t && t->buffer == w.buf) {
                t->buffer = nullptr;
                t->data = nullptr;
            }
        };
        if (w.buf) {
            for (const NemoChonkKeptTargetTensor & tt : w.kept_target_plan.target_tensors) {
                clear_if_on_target(tt.tensor);
            }
            for (const auto & fa : w.kept_target_plan.fused_allocs) {
                clear_if_on_target(fa.first);
            }
            for (const NemoChonkKeptTpTarget & ts : w.kept_target_plan.tp_targets) {
                clear_if_on_target(ts.dst_target);
            }
            clear_if_on_target(w.output_target);
            clear_if_on_target(w.tok_embd_gpu);
            clear_if_on_target(w.mtp.draft_output);
            ggml_backend_buffer_free(w.buf);
            w.buf = nullptr;
        }
        w.kept_expert_buf = w.expert_buf;
        w.expert_buf = nullptr;
        return;
    }

    if (w.buf) { ggml_backend_buffer_free(w.buf); w.buf = nullptr; }
    if (w.expert_buf) { ggml_backend_buffer_free(w.expert_buf); w.expert_buf = nullptr; }
    if (w.kept_expert_buf) { ggml_backend_buffer_free(w.kept_expert_buf); w.kept_expert_buf = nullptr; }
    w.kept_target_plan = NemoChonkKeptTargetPlan{};
    w.embedder.tok_embd_owned.clear();
    w.embedder.tok_embd_bytes = nullptr;
    w.embedder.tok_embd_type = GGML_TYPE_COUNT;
    if (w.ctx) { ggml_free(w.ctx); w.ctx = nullptr; }
    for (ggml_context * c : w.extra_meta_ctxs) {
        if (c) ggml_free(c);
    }
    w.extra_meta_ctxs.clear();
    if (w.fused_ctx) { ggml_free(w.fused_ctx); w.fused_ctx = nullptr; }
    if (w.tp_ctx) { ggml_free(w.tp_ctx); w.tp_ctx = nullptr; }
    w.layers.clear();
    w.mtp = NemoChonkMtpWeights{};
    w.tok_embd = nullptr;
    w.tok_embd_gpu = nullptr;
    w.output = nullptr;
    w.output_target = nullptr;
    w.output_expert = nullptr;
    w.vocab_target = 0;
    w.vocab_expert = 0;
    w.output_norm = nullptr;
    w.hc_head_read = nullptr;
    w.backend = nullptr;
    w.expert_backend = nullptr;
    w.expert_split = false;
    w.expert_mode = NemoChonkExpertMode::LayerSplit;
    w.n_mtp_slots = 0;
}

}  // namespace luce::common
