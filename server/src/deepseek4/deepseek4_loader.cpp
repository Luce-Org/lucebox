// Loads DeepSeek V4 Flash ("deepseek4") and V4.1 Flash ("deepseek41") from a
// GGUF file. Metadata keys are `<arch>.<key>`; the sidecar keys our encoder
// writes (deepseek4.{p4mix,dmix,gumix}.sidecar) stay literal.
//
// Tensor naming follows the ds4 GGUF conversion:
//   token_embd.weight, output_norm.weight, output.weight,
//   output_hc_base.weight, output_hc_fn.weight, output_hc_scale.weight (V4)
//   blk.<i>.attn_norm.weight, blk.<i>.attn_q_a.weight, attn_q_a_norm,
//   attn_q_b, attn_kv, attn_kv_a_norm, attn_sinks, attn_output_a, attn_output_b,
//   attn_compressor_{ape,kv,gate,norm}, indexer.{attn_q_b, proj},
//   indexer_compressor_{ape,kv,gate,norm} (V4),
//   indexer.{attn_k, k_norm}, engram_{q,k,wkv} (V4.1; engram_embd is skipped),
//   hc_attn_fn, hc_attn_scale, hc_attn_base,
//   ffn_norm, ffn_gate_inp, exp_probs_b (bias), ffn_gate_tid2eid,
//   ffn_gate_exps, ffn_up_exps, ffn_down_exps,
//   ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp,
//   hc_ffn_fn, hc_ffn_scale, hc_ffn_base
//
// Two converters write deepseek41 files with different key vocabularies (see
// kKeyAliases below). The kv / index source layer lists are optional: when
// absent they are inferred from tensor presence (a kv source carries
// attn_compressor_kv, an index source carries indexer.attn_q_b), which is exact
// for the released checkpoint and for every V4 file.

#include "deepseek4_internal.h"
#include "internal.h"
#include "luce.h"
#include "common/gguf_bounds.h"
#include "../common/moe_hybrid_storage.h"
#include "../common/tensor_file_reader.h"
#include "../common/copied_source_reclaim.h"
#include "../common/copied_source_upload.h"
#include "../common/moe_hybrid_types.h"
#include "ggml-cuda.h"
#include "ggml-luce-lutvq.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>   // SIZE_MAX, used by the portable checked-size helpers below
#include <cstdio>
#include <cstring>
#include <utility>
#include <cstdlib>
#include <limits>
#include <string>
#include <array>
#include <vector>
#include <thread>
#include <atomic>

extern "C" bool ggml_backend_cuda_buffer_is_managed(ggml_backend_buffer_t buffer);

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace luce::common {

namespace {

struct DS4Mmap {
    void *  addr = nullptr;
    size_t  len  = 0;
#if defined(_WIN32)
    HANDLE  hFile = INVALID_HANDLE_VALUE;
    HANDLE  hMap  = nullptr;
#else
    int     fd   = -1;
#endif

    void close_fd() {
#if defined(_WIN32)
        if (hFile != INVALID_HANDLE_VALUE) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
#else
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
    }

    bool open_ro(const std::string & path, std::string & err) {
#if defined(_WIN32)
        // Convert UTF-8 path to UTF-16 for CreateFileW — CreateFileA uses the
        // active ANSI code page and fails on non-ASCII paths (e.g. CJK chars).
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (wlen == 0) {
            err = "MultiByteToWideChar: " + path + ": error " + std::to_string(GetLastError());
            return false;
        }
        std::wstring wpath(wlen, L'\0');
        if (MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen) == 0) {
            err = "MultiByteToWideChar (fill): " + path + ": error " + std::to_string(GetLastError());
            return false;
        }

        hFile = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ,
                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) {
            err = "CreateFileW: " + path + ": error " + std::to_string(GetLastError());
            return false;
        }
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(hFile, &sz)) {
            err = "GetFileSizeEx: error " + std::to_string(GetLastError());
            CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE;
            return false;
        }
        len = (size_t)sz.QuadPart;
        hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) {
            err = "CreateFileMappingW: error " + std::to_string(GetLastError());
            CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE;
            return false;
        }
        addr = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        if (!addr) {
            err = "MapViewOfFile: error " + std::to_string(GetLastError());
            CloseHandle(hMap); hMap = nullptr;
            CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE;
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

// Any numeric scalar as a double. Converters disagree on the storage type of
// the same key (llama.cpp writes rope_theta as f32, DwarfStar as u32), and the
// typed gguf getters assert on a mismatch, so every scalar read goes through
// here. A one-element numeric array counts as the scalar. Returns false for
// absent keys, strings, and non-numeric arrays.
static bool get_number(gguf_context * g, int64_t id, double & out) {
    if (id < 0) return false;
    enum gguf_type t = gguf_get_kv_type(g, id);
    const void * raw = nullptr;
    if (t == GGUF_TYPE_ARRAY) {
        if (gguf_get_arr_n(g, id) == 0) return false;
        t = gguf_get_arr_type(g, id);
        raw = gguf_get_arr_data(g, id);
    }
    switch (t) {
        case GGUF_TYPE_UINT8:   out = raw ? *(const uint8_t *) raw  : gguf_get_val_u8(g, id);  return true;
        case GGUF_TYPE_INT8:    out = raw ? *(const int8_t *) raw   : gguf_get_val_i8(g, id);  return true;
        case GGUF_TYPE_UINT16:  out = raw ? *(const uint16_t *) raw : gguf_get_val_u16(g, id); return true;
        case GGUF_TYPE_INT16:   out = raw ? *(const int16_t *) raw  : gguf_get_val_i16(g, id); return true;
        case GGUF_TYPE_UINT32:  out = raw ? *(const uint32_t *) raw : gguf_get_val_u32(g, id); return true;
        case GGUF_TYPE_INT32:   out = raw ? *(const int32_t *) raw  : gguf_get_val_i32(g, id); return true;
        case GGUF_TYPE_FLOAT32: out = raw ? *(const float *) raw    : gguf_get_val_f32(g, id); return true;
        case GGUF_TYPE_BOOL:    out = raw ? *(const bool *) raw     : gguf_get_val_bool(g, id); return true;
        case GGUF_TYPE_UINT64:  out = (double) (raw ? *(const uint64_t *) raw : gguf_get_val_u64(g, id)); return true;
        case GGUF_TYPE_INT64:   out = (double) (raw ? *(const int64_t *) raw  : gguf_get_val_i64(g, id)); return true;
        case GGUF_TYPE_FLOAT64: out = raw ? *(const double *) raw   : gguf_get_val_f64(g, id); return true;
        default: return false;
    }
}

uint32_t get_u32_or(gguf_context * g, const char * key, uint32_t def) {
    double v;
    if (!get_number(g, gguf_find_key(g, key), v) || v < 0 || v > (double) UINT32_MAX) return def;
    return (uint32_t) v;
}

uint64_t get_u64_or(gguf_context * g, const char * key, uint64_t def) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) return def;
    const enum gguf_type t = gguf_get_kv_type(g, id);
    if (t == GGUF_TYPE_UINT64) return gguf_get_val_u64(g, id);   // exact
    double v;
    if (!get_number(g, id, v) || !std::isfinite(v) || v < 0 || v >= 18446744073709551616.0 ||
        v != std::floor(v)) {
        return def;
    }
    return (uint64_t) v;
}

float get_f32_or(gguf_context * g, const char * key, float def) {
    double v;
    if (!get_number(g, gguf_find_key(g, key), v)) return def;
    return (float) v;
}

bool get_u32_arr(gguf_context * g, const char * key, std::vector<uint32_t> & out,
                 std::string * err = nullptr) {
    out.clear();
    int64_t id = gguf_find_key(g, key);
    if (id < 0) return true;
    if (gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY) {
        if (err) *err = std::string(key) + " must be an array";
        return false;
    }
    const enum gguf_type arr_type = gguf_get_arr_type(g, id);
    if (arr_type != GGUF_TYPE_INT32 && arr_type != GGUF_TYPE_UINT32) {
        if (err) {
            *err = std::string(key) + " array element type must be i32 or u32";
        }
        return false;
    }

    const size_t n = gguf_get_arr_n(g, id);
    const void * raw = gguf_get_arr_data(g, id);
    out.resize(n);
    if (arr_type == GGUF_TYPE_INT32) {
        const int32_t * vals = static_cast<const int32_t *>(raw);
        for (size_t i = 0; i < n; ++i) {
            if (vals[i] < 0) {
                if (err) *err = std::string(key) + " array values must be non-negative";
                out.clear();
                return false;
            }
            out[i] = (uint32_t)vals[i];
        }
    } else {
        const uint32_t * vals = static_cast<const uint32_t *>(raw);
        out.assign(vals, vals + n);
    }
    return true;
}

// Scalar i32 (or u32) with a default; used for values that may be -1.
int32_t get_i32_or(gguf_context * g, const char * key, int32_t def) {
    double v;
    if (!get_number(g, gguf_find_key(g, key), v) || v < (double) INT32_MIN || v > (double) INT32_MAX) return def;
    return (int32_t) v;
}

// i32/u32 array into ints (layer ids, token maps). Absent key = empty + true.
bool get_i32_arr(gguf_context * g, const char * key, std::vector<int32_t> & out,
                 std::string * err = nullptr) {
    out.clear();
    int64_t id = gguf_find_key(g, key);
    if (id < 0) return true;
    if (gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY) {
        if (err) *err = std::string(key) + " must be an array";
        return false;
    }
    const enum gguf_type arr_type = gguf_get_arr_type(g, id);
    const size_t n = gguf_get_arr_n(g, id);
    const void * raw = gguf_get_arr_data(g, id);
    out.resize(n);
    if (arr_type == GGUF_TYPE_INT32) {
        const int32_t * vals = static_cast<const int32_t *>(raw);
        out.assign(vals, vals + n);
    } else if (arr_type == GGUF_TYPE_UINT32) {
        const uint32_t * vals = static_cast<const uint32_t *>(raw);
        for (size_t i = 0; i < n; ++i) {
            if (vals[i] > (uint32_t) INT32_MAX) {
                if (err) *err = std::string(key) + " array value exceeds i32";
                out.clear();
                return false;
            }
            out[i] = (int32_t) vals[i];
        }
    } else {
        if (err) *err = std::string(key) + " array element type must be i32 or u32";
        out.clear();
        return false;
    }
    return true;
}

// u64/i64 (or u32/i32) array into uint64 (engram hash constants). Negative
// values are rejected. Absent key = empty + true.
bool get_u64_arr(gguf_context * g, const char * key, std::vector<uint64_t> & out,
                 std::string * err = nullptr) {
    out.clear();
    int64_t id = gguf_find_key(g, key);
    if (id < 0) return true;
    if (gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY) {
        if (err) *err = std::string(key) + " must be an array";
        return false;
    }
    const enum gguf_type arr_type = gguf_get_arr_type(g, id);
    const size_t n = gguf_get_arr_n(g, id);
    const void * raw = gguf_get_arr_data(g, id);
    out.resize(n);
    auto reject_negative = [&](bool negative) {
        if (!negative) return true;
        if (err) *err = std::string(key) + " array values must be non-negative";
        out.clear();
        return false;
    };
    switch (arr_type) {
        case GGUF_TYPE_UINT64: {
            const uint64_t * vals = static_cast<const uint64_t *>(raw);
            out.assign(vals, vals + n);
            return true;
        }
        case GGUF_TYPE_INT64: {
            const int64_t * vals = static_cast<const int64_t *>(raw);
            for (size_t i = 0; i < n; ++i) {
                if (!reject_negative(vals[i] < 0)) return false;
                out[i] = (uint64_t) vals[i];
            }
            return true;
        }
        case GGUF_TYPE_UINT32: {
            const uint32_t * vals = static_cast<const uint32_t *>(raw);
            for (size_t i = 0; i < n; ++i) out[i] = vals[i];
            return true;
        }
        case GGUF_TYPE_INT32: {
            const int32_t * vals = static_cast<const int32_t *>(raw);
            for (size_t i = 0; i < n; ++i) {
                if (!reject_negative(vals[i] < 0)) return false;
                out[i] = (uint64_t) vals[i];
            }
            return true;
        }
        default:
            if (err) *err = std::string(key) + " array element type must be u64, i64, u32 or i32";
            out.clear();
            return false;
    }
}

ggml_tensor * find_tensor(ggml_context * ctx, const char * name) {
    return ggml_get_tensor(ctx, name);
}

// Compact "[a, b, c]" rendering for the load log.
template <typename T>
std::string join_ints(const std::vector<T> & v, size_t limit = 64) {
    std::string s = "[";
    for (size_t i = 0; i < v.size() && i < limit; ++i) {
        if (i) s += ", ";
        s += std::to_string(v[i]);
    }
    if (v.size() > limit) s += ", ... (" + std::to_string(v.size()) + " values)";
    return s + "]";
}

static size_t align_up_size(size_t x, size_t a) {
    if (a == 0) return x;
    const size_t r = x % a;
    return r == 0 ? x : x + (a - r);
}

static bool align_up_size_checked(size_t x, size_t a, size_t * out) {
    if (a == 0) {
        *out = x;
        return true;
    }
    const size_t r = x % a;
    if (r == 0) {
        *out = x;
        return true;
    }
    const size_t pad = a - r;
    if (pad > std::numeric_limits<size_t>::max() - x) return false;
    *out = x + pad;
    return true;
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

static bool is_expert_tensor(const char * name) {
    return std::strstr(name, "ffn_gate_exps") != nullptr ||
           std::strstr(name, "ffn_up_exps") != nullptr ||
           std::strstr(name, "ffn_down_exps") != nullptr;
}

// Attention-side weights (MLA projections, sinks, compressor and indexer).
// The HC projections are hc_attn_* and deliberately do not match ".attn_".
static bool is_attention_tensor(const char * name) {
    return std::strstr(name, ".attn_") != nullptr ||
           std::strstr(name, ".indexer.") != nullptr ||
           std::strstr(name, ".indexer_") != nullptr;
}

// The single shared expert per layer (ffn_gate_inp_shexp is not a DeepSeek4
// tensor; that router lives on the routed path).
static bool is_shared_expert_tensor(const char * name) {
    return std::strstr(name, "ffn_gate_shexp") != nullptr ||
           std::strstr(name, "ffn_up_shexp") != nullptr ||
           std::strstr(name, "ffn_down_shexp") != nullptr;
}

// Layer index of an image router bias, or -1. Two spellings exist: the source
// checkpoint's "layers.N.ffn.gate.bias_vl" (kept by our converter) and
// llama.cpp's "blk.N.exp_probs_b_vl.bias" (published GGUFs). Leading zeros and
// trailing text are rejected.
static int image_bias_layer(const char * name) {
    for (const auto & [prefix, suffix] : {std::pair<const char *, const char *>
             {"layers.", ".ffn.gate.bias_vl"}, {"blk.", ".exp_probs_b_vl.bias"}}) {
        const size_t prefix_len = std::strlen(prefix);
        if (std::strncmp(name, prefix, prefix_len) != 0) continue;
        const char * number = name + prefix_len;
        if (*number < '0' || *number > '9') return -1;
        char * rest = nullptr;
        const long layer = std::strtol(number, &rest, 10);
        if (layer < 0 || layer > std::numeric_limits<int>::max() ||
            std::strcmp(rest, suffix) != 0 ||
            std::string(name) != prefix + std::to_string(layer) + suffix) return -1;
        return int(layer);
    }
    return -1;
}

// The Engram hash tables (about 95 GiB per layer) are never kept or mapped;
// their rows are read on demand (deepseek4_engram.h).
static bool is_engram_table_tensor(const char * name) {
    return std::strstr(name, ".engram_embd.") != nullptr;
}

static bool should_keep_ds4_tensor(const char * name,
                                   const TargetLoadPlan & plan) {
    int layer_id = -1;
    if (is_engram_table_tensor(name)) return false;
    if (plan.expert_metadata_only) {
        return parse_block_tensor_name(name, layer_id) &&
               layer_id >= plan.layer_begin &&
               layer_id < plan.layer_end &&
               is_expert_tensor(name);
    }

    const int image_layer = image_bias_layer(name);
    if (image_layer >= 0) {
        return plan.load_ds4_image_bias && image_layer >= plan.layer_begin &&
               image_layer < plan.layer_end;
    }

    // Global tensors
    if (std::strcmp(name, "luce.lutvq.q256_signs") == 0) {
        return !plan.skip_expert_tensors;
    }
    if (std::strcmp(name, "token_embd.weight") == 0 ||
        std::strcmp(name, "output_norm.weight") == 0 ||
        std::strcmp(name, "output.weight") == 0 ||
        std::strcmp(name, "output_hc_base.weight") == 0 ||
        std::strcmp(name, "output_hc_fn.weight") == 0 ||
        std::strcmp(name, "output_hc_scale.weight") == 0) {
        return plan.load_output;
    }

    if (!parse_block_tensor_name(name, layer_id)) return false;
    if (plan.skip_dense_attention && is_attention_tensor(name)) return false;
    if (plan.skip_shared_expert && is_shared_expert_tensor(name)) return false;
    return layer_id >= plan.layer_begin && layer_id < plan.layer_end;
}

static bool should_upload_ds4_tensor(const char * name,
                                     const TargetLoadPlan & plan) {
    if (!should_keep_ds4_tensor(name, plan)) return false;
    if (plan.expert_metadata_only) return false;
    // token_embd stays on CPU for embedding lookup
    if (std::strcmp(name, "token_embd.weight") == 0) return false;
    return !(plan.skip_expert_tensors && is_expert_tensor(name));
}

static int ds4_dense_tp_mask() {
    const char * value = std::getenv("LUCE_DS4_DENSE_TP_MASK");
    if (!value || !value[0]) return 0;
    return std::max(0, std::atoi(value));
}

static bool should_split_ds4_dense_tensor(const char * name, int mask) {
    if (mask == 0 || !name) return false;
    // Each selected tensor is consumed as src0 of a plain 2-D MUL_MAT. Expert
    // tensors and the grouped output-A view are deliberately excluded: the
    // CUDA/HIP split-buffer implementation cannot split 3-D weight views.
    if ((mask & 1) && std::strcmp(name, "output.weight") == 0) return true;
    if ((mask & 2) && std::strstr(name, ".attn_q_b.weight") &&
        !std::strstr(name, ".indexer.attn_q_b.weight")) return true;
    if ((mask & 4) && std::strstr(name, ".attn_output_b.weight")) return true;
    if ((mask & 8) && (std::strstr(name, ".attn_q_a.weight") ||
                       std::strstr(name, ".attn_kv.weight") ||
                       std::strstr(name, ".indexer.attn_q_b.weight") ||
                       std::strstr(name, ".attn_compressor_kv.weight") ||
                       std::strstr(name, ".attn_compressor_gate.weight") ||
                       std::strstr(name, ".indexer_compressor_kv.weight") ||
                       std::strstr(name, ".indexer_compressor_gate.weight"))) {
        return true;
    }
    return false;
}

// A rank's slice of a dense tensor (TargetLoadPlan slice_*): `count` rows
// (or columns, or elements of a vector) starting at `first`, out of the
// file's full rows of `full_ne0` elements.
struct DS4TensorSlice {
    enum Kind { None, Rows, Columns } kind = None;
    int64_t first = 0;
    int64_t count = 0;
    int64_t full_ne0 = 0;
    int64_t full_ne1 = 0;
};

struct DS4TensorAlloc {
    ggml_tensor * tensor = nullptr;
    size_t tensor_offset = 0;
    size_t file_offset = 0;
    size_t file_size = 0;
    size_t buffer_offset = 0;
    bool upload_to_backend = true;
    bool dense_split = false;
    DS4TensorSlice slice;
};

// Reshape `t` to its slice, in place (metadata only, before allocation).
static void ds4_apply_slice_shape(ggml_tensor * t, const DS4TensorSlice & s) {
    if (s.kind == DS4TensorSlice::Rows) {
        t->ne[1] = s.count;
    } else if (s.kind == DS4TensorSlice::Columns) {
        t->ne[0] = s.count;
        t->nb[1] = ggml_row_size(t->type, t->ne[0]);
    }
    t->nb[2] = t->nb[1] * t->ne[1];
    t->nb[3] = t->nb[2] * t->ne[2];
}
}  // namespace

// ─── Source-layer resolution ────────────────────────────────────────────
// Fills kv_src / idx_src and the per-layer source flags from the declared
// (or inferred) source lists. A compressing layer resolves to the latest
// source at or below it with the same ratio; V4 lists every compressing layer
// (and every ratio-4 layer for the indexer), so every layer resolves to itself.
static bool deepseek4_resolve_layer_sources(DeepSeek4Weights & w, std::string & err) {
    const int n_layer = w.n_layer;
    auto check_list = [&](const std::vector<int> & ids, const char * what) {
        int prev = -1;
        for (int id : ids) {
            if (id < 0 || id >= n_layer) {
                err = std::string(what) + " layer id " + std::to_string(id) + " is out of range";
                return false;
            }
            if (id <= prev) {
                err = std::string(what) + " layer ids must be strictly ascending";
                return false;
            }
            if (w.compress_ratios[(size_t) id] == 0) {
                err = std::string(what) + " layer " + std::to_string(id) + " has compress ratio 0";
                return false;
            }
            prev = id;
        }
        return true;
    };
    if (!check_list(w.kv_source_layer_ids, "kv source") ||
        !check_list(w.index_source_layer_ids, "index source")) {
        return false;
    }
    // Every compressing layer must find its compressed rows (strict). A
    // compressing layer with no index source of its own ratio attends densely
    // over them, which is what V4's ratio-128 layers do (no indexer at all).
    auto resolve = [&](const std::vector<int> & ids, std::vector<int> & src,
                       std::vector<uint8_t> & flags, const char * what, bool strict) {
        src.assign((size_t) n_layer, 0);
        flags.assign((size_t) n_layer, 0);
        for (int id : ids) flags[(size_t) id] = 1;
        int latest = -1;
        for (int il = 0; il < n_layer; ++il) {
            if (flags[(size_t) il]) latest = il;
            src[(size_t) il] = il;
            const uint32_t ratio = w.compress_ratios[(size_t) il];
            if (ratio == 0 || flags[(size_t) il]) continue;
            const bool matched = latest >= 0 && w.compress_ratios[(size_t) latest] == ratio;
            if (matched) {
                src[(size_t) il] = latest;
            } else if (strict) {
                err = "layer " + std::to_string(il) + " (ratio " + std::to_string(ratio) +
                      ") has no " + what + " of the same ratio at or below it" +
                      (latest >= 0 ? " (nearest is layer " + std::to_string(latest) + ", ratio " +
                                     std::to_string(w.compress_ratios[(size_t) latest]) + ")"
                                   : std::string());
                return false;
            }
        }
        return true;
    };
    if (!resolve(w.kv_source_layer_ids, w.kv_src, w.kv_source_flags, "kv source", true) ||
        !resolve(w.index_source_layer_ids, w.idx_src, w.index_source_flags, "index source", false)) {
        return false;
    }
    // Index keys are produced where the compressed rows are (the reference
    // creates indexer.wk only at a kv source that is also an index source), so
    // every index source must score keys that exist: its kv source must be an
    // index source too. V4's ratio-4 layers are both; ratio-128 layers are neither.
    for (int il : w.index_source_layer_ids) {
        const int src = w.kv_src[(size_t) il];
        if (!w.index_source_flags[(size_t) src]) {
            err = "index source layer " + std::to_string(il) + " reads index keys from kv source layer " +
                  std::to_string(src) + ", which is not an index source and produces none";
            return false;
        }
    }
    w.shared_comp_cache = false;
    for (int il = 0; il < n_layer; ++il) {
        w.shared_comp_cache = w.shared_comp_cache || w.kv_src[(size_t) il] != il;
    }
    return true;
}

// ─── Engram metadata (V4.1) ─────────────────────────────────────────────
// llama.cpp PR #28696 writes the geometry (head_count, key_length,
// max_ngram_size) and the bucket offsets; the DwarfStar converter writes only
// the hash arrays and per-layer row counts, and embeds the tables. Whatever is
// missing is derived here, then everything is checked against the geometry.
// The tables themselves are never mapped: only their location is recorded.
static bool read_deepseek4_engram(gguf_context * gctx, ggml_context * meta_ctx,
                                  const std::string & prefix, uint32_t n_layer,
                                  uint32_t n_vocab, DeepSeek4Weights::Engram & e,
                                  std::string & err) {
    auto key = [&](const char * name) { return prefix + name; };
    std::vector<int32_t> layer_ids;
    if (!get_i32_arr(gctx, key("layer_ids").c_str(), layer_ids, &err)) return false;
    if (layer_ids.empty()) return true;
    e.layer_ids.assign(layer_ids.begin(), layer_ids.end());
    e.n_heads   = (int) get_u32_or(gctx, key("head_count").c_str(), 0);
    e.key_len   = (int) get_u32_or(gctx, key("key_length").c_str(), 0);
    e.max_ngram = (int) get_u32_or(gctx, key("max_ngram_size").c_str(), 0);
    e.pad_id    = get_i32_or(gctx, key("pad_id").c_str(), -1);
    if (!get_u64_arr(gctx, key("multipliers").c_str(), e.multipliers, &err) ||
        !get_u64_arr(gctx, key("primes").c_str(), e.primes, &err) ||
        !get_u64_arr(gctx, key("offsets").c_str(), e.offsets, &err) ||
        !get_u64_arr(gctx, key("rows").c_str(), e.rows, &err) ||
        !get_i32_arr(gctx, key("token_map").c_str(), e.token_map, &err)) {
        return false;
    }
    int prev = -1;
    for (int id : e.layer_ids) {
        if (id < 0 || (uint32_t) id >= n_layer || id <= prev) {
            err = "engram layer ids must be ascending and in range";
            return false;
        }
        prev = id;
    }
    const size_t n_eng = e.layer_ids.size();
    if (e.max_ngram == 0 && e.multipliers.size() % n_eng == 0) {
        e.max_ngram = (int) (e.multipliers.size() / n_eng);
    }
    if (e.n_heads == 0 && e.max_ngram >= 2 &&
        e.primes.size() % (n_eng * (size_t) (e.max_ngram - 1)) == 0) {
        e.n_heads = (int) (e.primes.size() / (n_eng * (size_t) (e.max_ngram - 1)));
    }
    if (e.key_len == 0 && e.n_heads > 0 && e.max_ngram >= 2 && meta_ctx) {
        // wkv takes the concatenated keys: ne[0] = cols * key_len.
        const int64_t cols = (int64_t) (e.max_ngram - 1) * e.n_heads;
        for (const char * suffix : {"engram_kv.weight", "engram_wkv.weight"}) {
            const std::string name = "blk." + std::to_string(e.layer_ids[0]) + "." + suffix;
            const ggml_tensor * wkv = ggml_get_tensor(meta_ctx, name.c_str());
            if (wkv && wkv->ne[0] % cols == 0) {
                e.key_len = (int) (wkv->ne[0] / cols);
                break;
            }
        }
    }
    if (e.n_heads <= 0 || e.key_len <= 0 || e.max_ngram < 2) {
        err = "engram geometry missing: head_count/key_length/max_ngram_size (and not derivable)";
        return false;
    }
    const size_t cols = (size_t) (e.max_ngram - 1) * (size_t) e.n_heads;
    if (e.offsets.empty() && e.primes.size() == n_eng * cols) {
        // Bucket offsets are the running sum of the primes within each layer.
        e.offsets.resize(n_eng * cols);
        for (size_t l = 0; l < n_eng; ++l) {
            uint64_t off = 0;
            for (size_t c = 0; c < cols; ++c) {
                e.offsets[l * cols + c] = off;
                off += e.primes[l * cols + c];
            }
        }
    }
    if (e.multipliers.size() != n_eng * (size_t) e.max_ngram ||
        e.primes.size() != n_eng * cols || e.offsets.size() != n_eng * cols) {
        err = "engram hash arrays do not match the geometry (" + std::to_string(n_eng) +
              " layers, max_ngram " + std::to_string(e.max_ngram) + ", " +
              std::to_string(e.n_heads) + " heads)";
        return false;
    }
    // A layer's table has exactly as many rows as the hash can address: the
    // sum of that layer's primes.
    std::vector<uint64_t> addressable(n_eng, 0);
    for (size_t l = 0; l < n_eng; ++l) {
        for (size_t c = 0; c < cols; ++c) addressable[l] += e.primes[l * cols + c];
    }
    if (e.rows.empty()) e.rows = addressable;
    if (e.rows != addressable) {
        err = "engram rows disagree with the sum of each layer's primes";
        return false;
    }
    if (e.token_map.size() != n_vocab) {
        err = "engram token_map has " + std::to_string(e.token_map.size()) +
              " entries, expected n_vocab " + std::to_string(n_vocab);
        return false;
    }
    for (int32_t t : e.token_map) {
        if (t < 0) {
            err = "engram token_map has a negative entry";
            return false;
        }
    }
    // The token that fills n-gram slots with no history; the reference
    // (model.py engram_pad_id) uses 2.
    if (gguf_find_key(gctx, key("pad_id").c_str()) < 0) e.pad_id = 2;
    if (e.pad_id < 0) {
        err = "engram pad_id is negative";
        return false;
    }
    for (size_t l = 0; l < n_eng; ++l) {
        const std::string name = "blk." + std::to_string(e.layer_ids[l]) + ".engram_embd.weight";
        const int64_t tid = gguf_find_tensor(gctx, name.c_str());
        if (tid < 0) continue;
        const ggml_tensor * t = meta_ctx ? ggml_get_tensor(meta_ctx, name.c_str()) : nullptr;
        DeepSeek4Weights::Engram::Table tab;
        tab.layer_id    = e.layer_ids[l];
        tab.file_offset = (uint64_t) gguf_get_data_offset(gctx) + (uint64_t) gguf_get_tensor_offset(gctx, tid);
        tab.ggml_type   = (int) gguf_get_tensor_type(gctx, tid);
        // Rows are 256 E4M3 values and 8 E8M0 scales as raw bytes.
        if (tab.ggml_type != GGML_TYPE_I8) {
            err = name + " must be an I8 table (E4M3 + E8M0 rows), not " +
                  ggml_type_name((ggml_type) tab.ggml_type);
            return false;
        }
        if (t) {
            tab.row_bytes = (uint32_t) ggml_row_size(t->type, t->ne[0]);
            tab.rows      = (uint64_t) t->ne[1];
        }
        if (tab.rows != e.rows[l]) {
            err = name + " has " + std::to_string(tab.rows) + " rows, the hash addresses " +
                  std::to_string(e.rows[l]);
            return false;
        }
        e.tables.push_back(tab);
    }
    return true;
}

bool deepseek4_read_engram_metadata(const std::string & path, DeepSeek4Weights::Engram & out,
                                    std::string * err) {
    out = DeepSeek4Weights::Engram{};
    ggml_context * meta_ctx = nullptr;
    gguf_init_params gip{};
    gip.no_alloc = true;
    gip.ctx      = &meta_ctx;
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gip);
    if (!gctx) { if (err) *err = "gguf_init failed: " + path; return false; }
    std::string why;
    const int64_t aid = gguf_find_key(gctx, "general.architecture");
    const std::string P = aid >= 0 ? std::string(gguf_get_val_str(gctx, aid)) + "." : std::string();
    // llama.cpp and DwarfStar spellings of the layer count.
    uint32_t n_layer = get_u32_or(gctx, (P + "block_count").c_str(), 0);
    if (n_layer == 0) n_layer = get_u32_or(gctx, (P + "num_hidden_layers").c_str(), 0);
    uint32_t n_vocab = get_u32_or(gctx, (P + "vocab_size").c_str(), 0);
    const int64_t tokens_key = gguf_find_key(gctx, "tokenizer.ggml.tokens");
    if (n_vocab == 0 && tokens_key >= 0 && gguf_get_kv_type(gctx, tokens_key) == GGUF_TYPE_ARRAY) {
        n_vocab = (uint32_t) gguf_get_arr_n(gctx, tokens_key);
    }
    bool ok = aid >= 0 && n_layer > 0;
    if (!ok) why = "not a DeepSeek4 GGUF: " + path;
    ok = ok && read_deepseek4_engram(gctx, meta_ctx, P + "engram.", n_layer, n_vocab, out, why);
    gguf_free(gctx);
    if (meta_ctx) ggml_free(meta_ctx);
    if (!ok && err) *err = why;
    return ok;
}

// ─── Compute per-layer compression ratios (matches ds4.c logic) ─────────
static std::vector<uint32_t> compute_compress_ratios(int n_layer) {
    std::vector<uint32_t> ratios(n_layer, 0);
    for (int il = 0; il < n_layer; il++) {
        if (il < 2) {
            ratios[il] = 0;  // First 2 layers: no compression
        } else if ((il & 1) == 0) {
            ratios[il] = 4;  // Even layers ≥2: ratio 4
        } else {
            ratios[il] = 128;  // Odd layers ≥2: ratio 128
        }
    }
    return ratios;
}

namespace {
constexpr int DS4_QTYPE_ROCMFP3_MIX = 105;  // GGML_TYPE_Q3_1_ROCMFP3_MIX


// 64-bit-safe forward seek. std::fseek takes long, which is 32 bits on Windows, so a
// size_t payload that passed the checked arithmetic above it could still truncate in
// the cast. Current dimension ceilings keep sidecar payloads KB-scale, but the seek
// must not be the one unchecked conversion in a chain built on checked arithmetic.
static bool ds4_seek_fwd(std::FILE * f, size_t bytes) {
#ifdef _WIN32
    return _fseeki64(f, (long long) bytes, SEEK_CUR) == 0;
#else
    return fseeko(f, (off_t) bytes, SEEK_CUR) == 0;
#endif
}

// Bounds for untrusted decode-table metadata. They are well above supported DS4
// shapes but prevent corrupt headers from driving allocations or integer casts.
constexpr uint32_t DS4_P4MIX_MAX_EXPERTS = 1u << 16;   // 65536
constexpr uint32_t DS4_P4MIX_MAX_DIM     = 1u << 20;   // 1,048,576
constexpr uint32_t DS4_P4MIX_C           = 2;          // codebooks per expert
constexpr uint32_t DS4_P4MIX_K           = 8;          // levels per codebook
constexpr uint32_t DS4_P4MIX_QK          = 32;         // MIX_QK block width (rocmfp3_mix.cu)
constexpr uint8_t  DS4_P4MIX_MAX_MODE    = 1;          // 0 = fixed, 1 = adaptive
constexpr uint32_t DS4_GUMIX_K           = 4;          // qtype-106 levels per codebook
constexpr uint32_t DS4_ROCMFP2_ROW_ALIGN = 128;        // qtype-106 wide-load invariant

struct Ds4MixTable {
    ggml_type type;
    uint32_t n_experts;
    uint32_t out_dim;
    uint32_t in_dim;
    const std::vector<uint16_t> & books;
    const std::vector<uint8_t> & modes;
};

static bool ds4_register_compact_mix_tensor(
        ggml_tensor * target,
        const std::vector<int32_t> & global_expert_ids,
        const Ds4MixTable & table,
        const std::string & label,
        std::vector<const void *> & registered_bases) {
    if (!target) {
        if (global_expert_ids.empty()) return true;
        std::fprintf(stderr,
                     "[deepseek4] %s has %zu assigned experts but no tensor\n",
                     label.c_str(), global_expert_ids.size());
        return false;
    }
    if (global_expert_ids.empty()) {
        std::fprintf(stderr,
                     "[deepseek4] %s has a tensor but no assigned experts\n",
                     label.c_str());
        return false;
    }
    if (table.type != GGML_TYPE_Q3_1_ROCMFP3_MIX &&
        table.type != GGML_TYPE_Q2_1_ROCMFP2_MIX) {
        std::fprintf(stderr, "[deepseek4] %s has unsupported mix qtype %d\n",
                     label.c_str(), (int) table.type);
        return false;
    }
    const size_t books_per_expert =
        table.type == GGML_TYPE_Q3_1_ROCMFP3_MIX ? 2u * DS4_P4MIX_K
                                                  : 2u * DS4_GUMIX_K;
    if ((size_t) table.n_experts >
            std::numeric_limits<size_t>::max() / books_per_expert ||
        global_expert_ids.size() > (size_t) table.n_experts ||
        global_expert_ids.size() >
            (size_t) std::numeric_limits<int>::max()) {
        std::fprintf(stderr,
                     "[deepseek4] compact mix metadata is too large for %s\n",
                     label.c_str());
        return false;
    }
    const size_t expected_books =
        (size_t) table.n_experts * books_per_expert;
    if (target->type != table.type || !target->data ||
        target->ne[0] != (int64_t) table.in_dim ||
        target->ne[1] != (int64_t) table.out_dim ||
        target->ne[2] != (int64_t) global_expert_ids.size() ||
        table.modes.size() != table.n_experts ||
        table.books.size() != expected_books) {
        std::fprintf(stderr,
                     "[deepseek4] invalid compact mix metadata for %s\n",
                     label.c_str());
        return false;
    }
    std::vector<uint16_t> books(
        global_expert_ids.size() * books_per_expert);
    std::vector<uint8_t> modes(global_expert_ids.size());
    std::vector<bool> seen(table.n_experts, false);
    for (size_t local = 0; local < global_expert_ids.size(); ++local) {
        const int32_t global = global_expert_ids[local];
        if (global < 0 || (uint32_t) global >= table.n_experts) {
            std::fprintf(stderr,
                         "[deepseek4] %s has out-of-range expert id %d\n",
                         label.c_str(), (int) global);
            return false;
        }
        if (seen[(size_t) global]) {
            std::fprintf(stderr,
                         "[deepseek4] %s assigns expert id %d more than once\n",
                         label.c_str(), (int) global);
            return false;
        }
        seen[(size_t) global] = true;
        if (table.modes[(size_t) global] > DS4_P4MIX_MAX_MODE) {
            std::fprintf(stderr,
                         "[deepseek4] %s expert id %d has unsupported mode %u\n",
                         label.c_str(), (int) global,
                         (unsigned) table.modes[(size_t) global]);
            return false;
        }
        std::memcpy(
            books.data() + local * books_per_expert,
            table.books.data() + (size_t) global * books_per_expert,
            books_per_expert * sizeof(uint16_t));
        modes[local] = table.modes[(size_t) global];
    }

    const bool registered = table.type == GGML_TYPE_Q3_1_ROCMFP3_MIX
        ? ggml_cuda_rocmfp3_mix_register_host(
            target->data, target->nb[2], (int) global_expert_ids.size(),
            (int) table.out_dim, (int) table.in_dim, books.data(),
            modes.data())
        : ggml_cuda_rocmfp2_mix_register_host(
            target->data, target->nb[2], (int) global_expert_ids.size(),
            (int) table.out_dim, (int) table.in_dim, books.data(),
            modes.data());
    if (!registered) {
        std::fprintf(stderr,
                     "[deepseek4] failed to register mixed tensor for %s\n",
                     label.c_str());
        return false;
    }
    registered_bases.push_back(target->data);
    return true;
}

static bool ds4_register_hybrid_mix_tensors(
        MoeHybridStorage & hybrid,
        uint32_t layer,
        uint32_t surface,
        const Ds4MixTable & table,
        std::vector<const void *> & registered_bases) {
    if (layer >= hybrid.layers.size() || surface > 2) {
        std::fprintf(stderr,
                     "[deepseek4] compact mix target layer/surface is out of range\n");
        return false;
    }

    MoeHybridLayerStorage & storage = hybrid.layers[layer];
    ggml_tensor * hot = surface == 0 ? storage.gate_hot
                      : surface == 1 ? storage.up_hot
                                     : storage.down_hot;
    ggml_tensor * cold = surface == 0 ? storage.gate_cold
                       : surface == 1 ? storage.up_cold
                                      : storage.down_cold;

    const std::string prefix = "layer " + std::to_string(layer) + " " +
        (surface == 0 ? "gate" : surface == 1 ? "up" : "down");
    if (!ds4_register_compact_mix_tensor(
            hot, storage.hot_expert_ids, table,
            prefix + " primary owner", registered_bases)) {
        return false;
    }
    return ds4_register_compact_mix_tensor(
        cold, storage.cold_expert_ids, table,
        prefix + " secondary owner", registered_bases);
}

// ---- learned-codebook sidecars: embedded in the GGUF, or a loose file beside it ----
// The adaptive mix qtypes keep per-expert codebooks out of band because a ggml block has
// nowhere to put a learned table. Shipping that as a second file makes the model a
// two-part download whose halves can be separated -- and it is REQUIRED, so a model
// without it is undecodable. Prefer a copy embedded in the GGUF KV block; fall back to
// the loose file so already-published two-file artifacts keep loading unchanged.
//
// fmemopen is what keeps this small: the callers' existing FILE* parsers read the
// embedded bytes with no change, so the sidecar layout still has exactly one parser.
// A read-only FILE* over a memory buffer, portably.
//
// fmemopen is POSIX and absent from the MSVC CRT, and this file carries real Windows support
// (several _WIN32 branches above), so calling it unconditionally would break that build. The
// fallback writes the blob to a tmpfile and rewinds: one extra copy of ~375 KB, once per
// load, against keeping a single FILE*-based parser for the layout. Duplicating the parsers
// to take byte buffers instead would trade a trivial cost for exactly the drift risk the
// single-parser design exists to avoid.
static FILE * ds4_fopen_memory(std::vector<uint8_t> & backing) {
#if defined(_WIN32)
    FILE * f = std::tmpfile();
    if (!f) {
        return nullptr;
    }
    if (!backing.empty() &&
        std::fwrite(backing.data(), 1, backing.size(), f) != backing.size()) {
        std::fclose(f);
        return nullptr;
    }
    std::rewind(f);
    return f;
#else
    return fmemopen(backing.data(), backing.size(), "rb");
#endif
}

// Checked size arithmetic, portably. The __builtin_*_overflow forms these replace are
// GCC/Clang-only; MSVC has neither, and the sidecar parsers use them on every header field
// that sizes a read or an allocation, so they cannot simply be dropped on that compiler.
static inline bool ds4_size_mul_overflow(size_t a, size_t b, size_t * out) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_mul_overflow(a, b, out);
#else
    if (a != 0 && b > (SIZE_MAX / a)) {
        return true;
    }
    *out = a * b;
    return false;
#endif
}

static inline bool ds4_size_add_overflow(size_t a, size_t b, size_t * out) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_add_overflow(a, b, out);
#else
    if (b > (SIZE_MAX - a)) {
        return true;
    }
    *out = a + b;
    return false;
#endif
}

// Current embedded tables are below 1 MiB. Keep format headroom without allowing
// an unbounded metadata copy during model load.
constexpr size_t DS4_MAX_EMBEDDED_TABLE_BYTES = 64u * 1024u * 1024u;

struct Ds4TableInput {
    FILE * file = nullptr;
    std::string source;
};

static Ds4TableInput ds4_open_decode_table(
        const std::string & gguf_path,
        const char * kv_key,
        const char * suffix,
        std::vector<uint8_t> & backing) {
    Ds4TableInput result;
    struct gguf_init_params gip = { /*no_alloc=*/ true, /*ctx=*/ nullptr };
    struct gguf_context * g = gguf_init_from_file(gguf_path.c_str(), gip);
    if (g) {
        const int64_t id = gguf_find_key(g, kv_key);
        if (id >= 0) {
            if (gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY ||
                gguf_get_arr_type(g, id) != GGUF_TYPE_UINT8) {
                std::fprintf(stderr,
                             "[deepseek4] embedded decode table %s has the wrong type\n",
                             kv_key);
                gguf_free(g);
                return result;
            }
            const size_t n = gguf_get_arr_n(g, id);
            const uint8_t * d = (const uint8_t *) gguf_get_arr_data(g, id);
            if (n == 0 || n > DS4_MAX_EMBEDDED_TABLE_BYTES || !d) {
                std::fprintf(stderr,
                             "[deepseek4] embedded decode table %s has invalid size %zu\n",
                             kv_key, n);
                gguf_free(g);
                return result;
            }
            backing.assign(d, d + n);
            gguf_free(g);
            result.file = ds4_fopen_memory(backing);
            if (!result.file) {
                std::fprintf(stderr,
                             "[deepseek4] could not open embedded decode table %s\n",
                             kv_key);
                return result;
            }
            result.source = "embedded GGUF metadata";
            return result;
        }
        gguf_free(g);
    }
    result.source = gguf_path + suffix;
    result.file = std::fopen(result.source.c_str(), "rb");
    return result;
}

static bool ds4_register_p4mix_sidecar(const std::string & gguf_path,
                                       const TargetLoadPlan & plan,
                                       const DeepSeek4Weights & out,
                                       MoeHybridStorage * hybrid = nullptr) {
    // required[layer] == true for a qtype-105 down-expert resident on this shard.
    std::vector<bool> required(out.layers.size(), false);
    int n_qtype105 = 0;
    for (size_t li = 0; li < out.layers.size(); ++li) {
        const DeepSeek4Layer & layer = out.layers[li];
        if ((layer.ffn_gate_exps &&
             (int) layer.ffn_gate_exps->type == DS4_QTYPE_ROCMFP3_MIX) ||
            (layer.ffn_up_exps &&
             (int) layer.ffn_up_exps->type == DS4_QTYPE_ROCMFP3_MIX)) {
            std::fprintf(stderr,
                         "[deepseek4] qtype-105 is supported only for down experts "
                         "(layer %zu)\n",
                         li);
            return false;
        }
        const ggml_tensor * dt = layer.ffn_down_exps;
        if (dt && (int) dt->type == DS4_QTYPE_ROCMFP3_MIX) { required[li] = true; n_qtype105++; }
    }
    if (n_qtype105 == 0) return true;  // uniform (qtype-104) model — nothing to do

    // Metadata-only shards do not own expert data. Hybrid loading also skips
    // the original expert tensors, but registers the compact owner tensors
    // after both GPU allocations have been materialized.
    if (plan.skip_expert_tensors && !hybrid) {
        std::fprintf(stderr, "[deepseek4] qtype-105 down-experts not resident on this "
                     "shard (skip_expert_tensors) — fused decode disabled here\n");
        return true;
    }

    std::vector<uint8_t> embedded_table;  // keeps an embedded FILE view alive
    const Ds4TableInput table_input = ds4_open_decode_table(
        gguf_path, "deepseek4.p4mix.sidecar", ".p4mix.bin", embedded_table);
    FILE * f = table_input.file;
    if (!f) {
        if (!table_input.source.empty()) {
            std::fprintf(stderr,
                         "[deepseek4] qtype-105 decode tables are missing from GGUF "
                         "metadata and legacy file %s\n",
                         table_input.source.c_str());
        }
        return false;
    }
    char magic[8];
    uint32_t n_layers = 0, reserved = 0;
    if (std::fread(magic, 1, 8, f) != 8 ||
        std::memcmp(magic, "P4MIXv1\0", 8) != 0 ||
        std::fread(&n_layers, 4, 1, f) != 1 ||
        std::fread(&reserved, 4, 1, f) != 1) {
        std::fprintf(stderr, "[deepseek4] bad p4mix table header in %s\n",
                     table_input.source.c_str());
        std::fclose(f);
        return false;
    }
    (void) reserved;
    if (n_layers == 0 || (size_t) n_layers > out.layers.size()) {
        std::fprintf(stderr,
                     "[deepseek4] p4mix table has invalid entry count %u\n",
                     n_layers);
        std::fclose(f);
        return false;
    }

    std::vector<bool> done(out.layers.size(), false);  // resident layers registered
    std::vector<const void *> registered_bases;        // for unwind on failure
    bool ok = true;
    for (uint32_t i = 0; i < n_layers && ok; i++) {
        uint32_t hdr[6];
        if (std::fread(hdr, 4, 6, f) != 6) {
            std::fprintf(stderr, "[deepseek4] truncated p4mix sidecar (entry %u header)\n", i);
            ok = false; break;
        }
        const uint32_t layer = hdr[0], E = hdr[1], odim = hdr[2], idim = hdr[3],
                       C = hdr[4], K = hdr[5];

        // ── Structural validation BEFORE sizing any allocation (finding: reject
        //    oversized/overflowing dims without allocating) ──
        if (C != DS4_P4MIX_C || K != DS4_P4MIX_K) {
            std::fprintf(stderr, "[deepseek4] p4mix entry %u (layer %u) unexpected C=%u K=%u\n",
                         i, layer, C, K);
            ok = false; break;
        }
        if (E == 0 || E > DS4_P4MIX_MAX_EXPERTS ||
            odim == 0 || odim > DS4_P4MIX_MAX_DIM ||
            idim == 0 || idim > DS4_P4MIX_MAX_DIM) {
            std::fprintf(stderr, "[deepseek4] p4mix layer %u dims out of range: E=%u out=%u in=%u\n",
                         layer, E, odim, idim);
            ok = false; break;
        }
        // Checked payload size = modes(E) + rots(E) + books(E*C*K * 2 bytes).
        size_t book_elems = 0, book_bytes = 0, payload = 0;
        if (ds4_size_mul_overflow((size_t) E, (size_t) (C * K), &book_elems) ||
            ds4_size_mul_overflow(book_elems, (size_t) sizeof(uint16_t), &book_bytes) ||
            ds4_size_add_overflow((size_t) E + (size_t) E, book_bytes, &payload)) {
            std::fprintf(stderr, "[deepseek4] p4mix layer %u payload size overflow\n", layer);
            ok = false; break;
        }

        // Layers outside this shard's range aren't resident — skip their payload
        // without allocating or reading it.
        ggml_tensor * dt = (layer < out.layers.size())
                               ? out.layers[layer].ffn_down_exps : nullptr;
        const bool resident105 = dt && (int) dt->type == DS4_QTYPE_ROCMFP3_MIX;
        if (!resident105) {
            if (!ds4_seek_fwd(f, payload)) {
                std::fprintf(stderr, "[deepseek4] p4mix seek past layer %u failed\n", layer);
                ok = false; break;
            }
            continue;
        }

        // ── Dimensions must match the resident tensor so routed expert ids and
        //    decode offsets stay in-bounds. Tensor ne = [in, out, E]. ──
        if ((int64_t) E != dt->ne[2] || (int64_t) odim != dt->ne[1] ||
            (int64_t) idim != dt->ne[0]) {
            std::fprintf(stderr, "[deepseek4] p4mix layer %u dim mismatch: sidecar "
                         "E=%u out=%u in=%u vs tensor ne2=%lld ne1=%lld ne0=%lld\n",
                         layer, E, odim, idim, (long long) dt->ne[2],
                         (long long) dt->ne[1], (long long) dt->ne[0]);
            ok = false; break;
        }
        if (idim % DS4_P4MIX_QK != 0) {
            std::fprintf(stderr, "[deepseek4] p4mix layer %u in=%u not a multiple of %u\n",
                         layer, idim, DS4_P4MIX_QK);
            ok = false; break;
        }
        if (!dt->data && !hybrid) {
            std::fprintf(stderr, "[deepseek4] p4mix layer %u expert data not resident\n", layer);
            ok = false; break;
        }
        // Reject a duplicate entry for an already-registered layer (a repeated
        // layer could otherwise mask an omitted one and still match the count).
        if (done[layer]) {
            std::fprintf(stderr, "[deepseek4] p4mix layer %u appears more than once\n", layer);
            ok = false; break;
        }

        // Safe to allocate now: E == ne[2] and bounded above.
        std::vector<uint8_t> modes(E), rots(E);
        std::vector<uint16_t> books(book_elems);
        if (std::fread(modes.data(), 1, E, f) != E ||
            std::fread(rots.data(), 1, E, f) != E ||
            std::fread(books.data(), sizeof(uint16_t), books.size(), f) != books.size()) {
            std::fprintf(stderr, "[deepseek4] truncated p4mix entry (layer %u)\n", layer);
            ok = false; break;
        }
        // Only modes 0/1 are decoded. Rotation is not implemented, so accepting
        // a nonzero value would silently produce incorrect output.
        for (uint32_t e = 0; e < E && ok; ++e) {
            if (modes[e] > DS4_P4MIX_MAX_MODE) {
                std::fprintf(stderr, "[deepseek4] p4mix layer %u expert %u unsupported mode %u\n",
                             layer, e, modes[e]);
                ok = false;
            } else if (rots[e] != 0) {
                std::fprintf(stderr, "[deepseek4] p4mix layer %u expert %u nonzero rotation %u "
                             "(rotation not implemented)\n", layer, e, rots[e]);
                ok = false;
            }
        }
        if (!ok) break;

        if (hybrid) {
            const Ds4MixTable table{
                GGML_TYPE_Q3_1_ROCMFP3_MIX, E, odim, idim,
                books, modes};
            ok = ds4_register_hybrid_mix_tensors(
                *hybrid, layer, 2, table, registered_bases);
        } else {
            if (!ggml_cuda_rocmfp3_mix_register_host(
                    dt->data, dt->nb[2], (int) E, (int) odim, (int) idim,
                    books.data(), modes.data())) {
                std::fprintf(stderr,
                             "[deepseek4] failed to register p4mix layer %u\n",
                             layer);
                ok = false;
                break;
            }
            registered_bases.push_back(dt->data);
        }
        if (!ok) break;
        done[layer] = true;
    }
    std::fclose(f);

    // Every resident qtype-105 layer must be covered exactly once (finding:
    // duplicate/missing-layer sidecars must fail the load).
    if (ok) {
        for (size_t li = 0; li < required.size(); ++li) {
            if (required[li] && !done[li]) {
                std::fprintf(stderr, "[deepseek4] p4mix sidecar missing resident qtype-105 "
                             "layer %zu; refusing to load\n", li);
                ok = false; break;
            }
        }
    }

    if (!ok) {
        // Unwind partial registration so a failed load leaves no live entries or
        // device allocations behind.
        for (const void * b : registered_bases) ggml_cuda_rocmfp3_mix_unregister(b);
        return false;
    }
    std::fprintf(stderr, "[deepseek4] registered %d qtype-105 down-expert tensor(s) "
                 "from %s\n", (int) registered_bases.size(),
                 table_input.source.c_str());
    return true;
}
constexpr int DS4_QTYPE_ROCMFP2_MIX = 106;  // GGML_TYPE_Q2_1_ROCMFP2_MIX

// Read the "<gguf>.gumix.bin" sidecar and register each qtype-106 expert tensor's
// device base and per-expert decode tables. This format differs from p4mix in
// three ways:
//
//   1. TWO tensors per layer. The serving GGUF stores gate and up separately
//      (ffn_gate_exps / ffn_up_exps), so an entry carries a `surface` selector and
//      a layer is only covered when BOTH halves are registered.
//   2. Codebooks are SHARED between a layer's halves. One pair is fitted per fused
//      expert covering both, so the sidecar repeats it per tensor and each half
//      registers its own device copy. That duplication is deliberate: the registry
//      is keyed by base pointer and frees what it owns, so sharing one buffer
//      between two entries would double-free on unregister.
//   3. No rotation field. The qtype-106 encoder never emits rotation, so the wire
//      omits it entirely rather than carrying a byte that must always be zero.
// ---- "<gguf>.dmix.bin": per-tensor codebooks for DENSE mix-qtype tensors ----
// Registers dense (non-MoE) qtype-105/106 tensors -- the attention stack -- with the
// device decoder. Motivated by measurement rather than symmetry: on attention the learned
// codebook is worth -25%/-40% ppl damage at byte-identical size, and attention is 46.2% of
// per-token read bytes, both measured. Without registration the fused kernels
// return false and every dense mix tensor falls to dequantize->cuBLAS, which reads MORE
// bytes than the f16 it replaced.
//
// Three things differ from the p4mix / gumix readers, and each is why this is its own
// function rather than a parameterisation:
//
//   1. ONE codebook per TENSOR, not per expert. A dense weight is a single matrix, so the
//      wire carries exactly C*K levels and this reader replicates them across the slice
//      count below. Cheap (a few hundred bytes) and it means the kernels need no
//      "dense" special case at all.
//   2. SLICES ARE A VIEW, not storage. attn_output_a is stored 2-D and reshaped to
//      [group_dim, n_lora_o, n_out_group] at graph build time (deepseek4_graph.cpp:2122),
//      so src1->ne[2] > 1 and only the 3-D fused entry point can serve it. The registry
//      is keyed by base pointer with expert = (p - base)/nb02, so registering nslices
//      entries of stride ggml_nbytes/nslices makes the view's slices resolve correctly
//      while the 2-D base still resolves to slice 0. `nslices` comes from the SIDECAR,
//      not from a hardcoded class list here -- the exporter knows which classes the graph
//      views as 3-D, and baking that knowledge into two places is how they drift apart.
//   3. Classes, not surfaces. Five attention weight classes per layer, any subset of
//      which may be a mix qtype in a given artifact.
constexpr uint32_t DS4_DMIX_CLASSES = 5;   // q_a, q_b, kv, output_a, output_b

static const char * ds4_dmix_class_name(uint32_t cls) {
    switch (cls) {
        case 0: return "attn_q_a";
        case 1: return "attn_q_b";
        case 2: return "attn_kv";
        case 3: return "attn_output_a";
        case 4: return "attn_output_b";
        default: return "?";
    }
}

// Header validation for one dmix sidecar entry, factored out so the malformed cases are
// reachable from a unit test: the parser that calls it is static and reads from a FILE*, so
// covering "rejects mode 2" or "rejects a duplicate" through it would need a fixture model
// and a hand-forged sidecar on disk for every case.
//
// `already_covered` is the caller's covered[layer][cls]; passing it in keeps the duplicate
// rule here with the rest of the entry rules rather than split across two places.
// Returns nullptr when the entry is acceptable, else a short reason for the caller to log.
const char * ds4_dmix_entry_reject_reason_impl(
        uint32_t layer, uint32_t cls, uint32_t qtype, uint32_t nslices,
        uint32_t C, uint32_t K, uint8_t mode,
        uint32_t n_layers, bool already_covered) {
    if (layer >= n_layers || cls >= DS4_DMIX_CLASSES) {
        return "out of range";
    }
    const uint32_t want_K = (qtype == (uint32_t) DS4_QTYPE_ROCMFP3_MIX) ? 8u : 4u;
    if (C != 2 || K != want_K ||
        (qtype != (uint32_t) DS4_QTYPE_ROCMFP3_MIX &&
         qtype != (uint32_t) DS4_QTYPE_ROCMFP2_MIX)) {
        return "unexpected qtype/C/K";
    }
    if (nslices == 0 || nslices > 4096) {
        return "bad nslices";
    }
    // The kernels branch on mode != 0, so an unrecognised future mode would be silently
    // decoded as adaptive against a codebook that means something else.
    if (mode > DS4_P4MIX_MAX_MODE) {
        return "unsupported mode";
    }
    // Exact coverage once per tensor is the loader's contract; the caller enforces the
    // "at least once" half. Without this a second entry silently replaces the first
    // registration -- later codebook wins, earlier one leaks, nothing reported.
    if (already_covered) {
        return "duplicate (layer, class)";
    }
    return nullptr;
}

static ggml_tensor * ds4_dmix_class_tensor(const DeepSeek4Layer & L, uint32_t cls) {
    switch (cls) {
        case 0: return L.attn_q_a;
        case 1: return L.attn_q_b;
        case 2: return L.attn_kv;
        case 3: return L.attn_output_a;
        case 4: return L.attn_output_b;
        default: return nullptr;
    }
}

static bool ds4_register_dmix_sidecar(const std::string & gguf_path,
                                      DeepSeek4Weights & out) {
    // covered[layer][cls]: a dense mix-qtype attention tensor resident on this shard.
    const size_t n_layers_out = out.layers.size();
    std::vector<std::array<bool, DS4_DMIX_CLASSES>> required(
        n_layers_out, std::array<bool, DS4_DMIX_CLASSES>{});
    std::vector<std::array<bool, DS4_DMIX_CLASSES>> covered(
        n_layers_out, std::array<bool, DS4_DMIX_CLASSES>{});
    int n_dense_mix = 0;
    for (size_t li = 0; li < n_layers_out; ++li) {
        for (uint32_t c = 0; c < DS4_DMIX_CLASSES; ++c) {
            const ggml_tensor * t = ds4_dmix_class_tensor(out.layers[li], c);
            if (t && ((int) t->type == DS4_QTYPE_ROCMFP3_MIX ||
                      (int) t->type == DS4_QTYPE_ROCMFP2_MIX)) {
                required[li][c] = true; n_dense_mix++;
            }
        }
    }
    if (n_dense_mix == 0) return true;  // uniform dense (101/104/107) -- nothing to do

    std::vector<uint8_t> embedded_table;  // keeps an embedded FILE view alive
    const Ds4TableInput table_input = ds4_open_decode_table(
        gguf_path, "deepseek4.dmix.sidecar", ".dmix.bin", embedded_table);
    FILE * f = table_input.file;
    if (!f) {
        if (!table_input.source.empty()) {
            std::fprintf(stderr,
                         "[deepseek4] decode tables for %d dense mix-qtype attention "
                         "tensors are missing from GGUF metadata and legacy file %s\n",
                         n_dense_mix, table_input.source.c_str());
        }
        return false;
    }
    char magic[8];
    uint32_t n_entries = 0, reserved = 0;
    if (std::fread(magic, 1, 8, f) != 8 ||
        std::memcmp(magic, "DMIXs1\0\0", 8) != 0 ||
        std::fread(&n_entries, 4, 1, f) != 1 ||
        std::fread(&reserved, 4, 1, f) != 1) {
        std::fprintf(stderr, "[deepseek4] bad dmix table header in %s\n",
                     table_input.source.c_str());
        std::fclose(f);
        return false;
    }
    const uint64_t max_entries =
        (uint64_t) n_layers_out * DS4_DMIX_CLASSES;
    if (n_entries == 0 || (uint64_t) n_entries > max_entries) {
        std::fprintf(stderr,
                     "[deepseek4] dmix table has invalid entry count %u\n",
                     n_entries);
        std::fclose(f);
        return false;
    }

    std::vector<const void *> registered_bases;  // unwound on any failure below
    bool ok = true;
    for (uint32_t i = 0; i < n_entries && ok; ++i) {
        uint32_t layer = 0, cls = 0, qtype = 0, nslices = 0, C = 0, K = 0;
        uint8_t  mode = 0, pad[3] = {0, 0, 0};
        if (std::fread(&layer, 4, 1, f) != 1 || std::fread(&cls, 4, 1, f) != 1 ||
            std::fread(&qtype, 4, 1, f) != 1 || std::fread(&nslices, 4, 1, f) != 1 ||
            std::fread(&C, 4, 1, f) != 1 || std::fread(&K, 4, 1, f) != 1 ||
            std::fread(&mode, 1, 1, f) != 1 || std::fread(pad, 1, 3, f) != 3) {
            std::fprintf(stderr, "[deepseek4] truncated dmix sidecar (entry %u header)\n", i);
            ok = false; break;
        }
        // Bound everything BEFORE it is used to size a read or an allocation. Shared with
        // the unit test so the rules cannot drift from what is covered.
        const bool dup = layer < n_layers_out && cls < DS4_DMIX_CLASSES
                         && covered[layer][cls];
        if (const char * why = ds4_dmix_entry_reject_reason_impl(
                layer, cls, qtype, nslices, C, K, mode, n_layers_out, dup)) {
            std::fprintf(stderr, "[deepseek4] dmix entry %u (L%u %s) rejected: %s "
                         "(qtype=%u C=%u K=%u nslices=%u mode=%u)\n",
                         i, layer,
                         cls < DS4_DMIX_CLASSES ? ds4_dmix_class_name(cls) : "?",
                         why, qtype, C, K, nslices, (unsigned) mode);
            ok = false; break;
        }
        std::vector<uint16_t> book_one((size_t) C * K);
        if (std::fread(book_one.data(), 2, book_one.size(), f) != book_one.size()) {
            std::fprintf(stderr, "[deepseek4] truncated dmix sidecar (entry %u payload)\n", i);
            ok = false; break;
        }

        ggml_tensor * t = ds4_dmix_class_tensor(out.layers[layer], cls);
        if (!t) continue;                       // class not resident on this shard
        if (!required[layer][cls]) {
            // The sidecar describes a tensor that is NOT a mix qtype here. Registering it
            // would attach a codebook to a tensor whose decoder never consults one, so the
            // artifact and the sidecar disagree about the plan -- refuse rather than guess.
            std::fprintf(stderr, "[deepseek4] dmix entry %u describes L%u %s but its type "
                         "is %d, not a mix qtype\n", i, layer, ds4_dmix_class_name(cls),
                         (int) t->type);
            ok = false; break;
        }
        if ((uint32_t) t->type != qtype) {
            std::fprintf(stderr, "[deepseek4] dmix L%u %s qtype mismatch: sidecar %u, "
                         "tensor %d\n", layer, ds4_dmix_class_name(cls), qtype,
                         (int) t->type);
            ok = false; break;
        }
        if (t->ne[1] % (int64_t) nslices != 0) {
            std::fprintf(stderr, "[deepseek4] dmix L%u %s: nslices=%u does not divide "
                         "ne[1]=%lld\n", layer, ds4_dmix_class_name(cls), nslices,
                         (long long) t->ne[1]);
            ok = false; break;
        }
        const size_t total_bytes = ggml_nbytes(t);
        if (total_bytes % nslices != 0) {
            std::fprintf(stderr, "[deepseek4] dmix L%u %s: %zu bytes not divisible by "
                         "nslices=%u\n", layer, ds4_dmix_class_name(cls), total_bytes,
                         nslices);
            ok = false; break;
        }
        const size_t nb02 = total_bytes / nslices;

        const int64_t out_dim64 = t->ne[1] / (int64_t) nslices;
        if (t->ne[0] <= 0 ||
            t->ne[0] > (int64_t) std::numeric_limits<int>::max() ||
            out_dim64 <= 0 ||
            out_dim64 > (int64_t) std::numeric_limits<int>::max()) {
            std::fprintf(stderr,
                         "[deepseek4] dmix L%u %s dimensions are out of range\n",
                         layer, ds4_dmix_class_name(cls));
            ok = false;
            break;
        }
        const int in_dim = (int) t->ne[0];
        const int out_dim = (int) out_dim64;
        // Replicate the single per-tensor codebook/mode across slices, so the kernels'
        // `codebooks + slice*C*K` and `modes[slice]` striding resolves to the same values
        // for every slice with no dense-specific branch in device code.
        std::vector<uint16_t> books((size_t) nslices * C * K);
        for (uint32_t sl = 0; sl < nslices; ++sl) {
            std::memcpy(books.data() + (size_t) sl * C * K, book_one.data(),
                        book_one.size() * 2);
        }
        std::vector<uint8_t> modes(nslices, mode);

        const bool registered = qtype == (uint32_t) DS4_QTYPE_ROCMFP3_MIX
            ? ggml_cuda_rocmfp3_mix_register_host(
                t->data, nb02, (int) nslices, out_dim, in_dim,
                books.data(), modes.data())
            : ggml_cuda_rocmfp2_mix_register_host(
                t->data, nb02, (int) nslices, out_dim, in_dim,
                books.data(), modes.data());
        if (!registered) {
            std::fprintf(stderr,
                         "[deepseek4] failed to register dmix L%u %s\n",
                         layer, ds4_dmix_class_name(cls));
            ok = false;
            break;
        }
        registered_bases.push_back(t->data);
        covered[layer][cls] = true;
    }
    std::fclose(f);

    // Every resident dense mix tensor must be covered exactly once. An uncovered one
    // silently falls back to dequant->cuBLAS, which is slower than the f16 it replaced
    // AND decodes its adaptive levels with the uniform fallback -- wrong numbers, not just
    // slow. Refuse the load instead.
    if (ok) {
        for (size_t li = 0; li < n_layers_out && ok; ++li) {
            for (uint32_t c = 0; c < DS4_DMIX_CLASSES; ++c) {
                if (required[li][c] && !covered[li][c]) {
                    std::fprintf(stderr, "[deepseek4] dmix sidecar does not cover L%zu %s\n",
                                 li, ds4_dmix_class_name(c));
                    ok = false; break;
                }
            }
        }
    }
    if (!ok) {
        for (const void * b : registered_bases) {
            ggml_cuda_rocmfp3_mix_unregister(b);
            ggml_cuda_rocmfp2_mix_unregister(b);
        }
        return false;
    }
    std::fprintf(stderr, "[deepseek4] dmix: registered %d dense mix-qtype attention "
                 "tensors from %s\n", n_dense_mix, table_input.source.c_str());
    return true;
}

constexpr uint32_t DS4_GUMIX_C        = 2;   // codebooks per expert
constexpr uint32_t DS4_GUMIX_SURFACES = 3;   // 0 = gate, 1 = up, 2 = down

static bool ds4_register_gumix_sidecar(const std::string & gguf_path,
                                      const TargetLoadPlan & plan,
                                      const DeepSeek4Weights & out,
                                      MoeHybridStorage * hybrid = nullptr) {
    // required[layer][surface]: a resident qtype-106 expert tensor on this shard.
    const size_t n_layers_out = out.layers.size();
    std::vector<std::array<bool, DS4_GUMIX_SURFACES>> required(
        n_layers_out, std::array<bool, DS4_GUMIX_SURFACES>{false, false, false});
    int n_qtype106 = 0;
    for (size_t li = 0; li < n_layers_out; ++li) {
        const ggml_tensor * ts[DS4_GUMIX_SURFACES] = {
            out.layers[li].ffn_gate_exps, out.layers[li].ffn_up_exps,
            out.layers[li].ffn_down_exps };
        for (uint32_t s = 0; s < DS4_GUMIX_SURFACES; ++s) {
            if (ts[s] && (int) ts[s]->type == DS4_QTYPE_ROCMFP2_MIX) {
                required[li][s] = true; n_qtype106++;
            }
        }
    }
    if (n_qtype106 == 0) return true;  // uniform (qtype-107) experts — nothing to do

    if (plan.skip_expert_tensors && !hybrid) {
        std::fprintf(stderr, "[deepseek4] qtype-106 experts not resident on this "
                     "shard (skip_expert_tensors) — fused decode disabled here\n");
        return true;
    }

    std::vector<uint8_t> embedded_table;  // keeps an embedded FILE view alive
    const Ds4TableInput table_input = ds4_open_decode_table(
        gguf_path, "deepseek4.gumix.sidecar", ".gumix.bin", embedded_table);
    FILE * f = table_input.file;
    if (!f) {
        if (!table_input.source.empty()) {
            std::fprintf(stderr,
                         "[deepseek4] qtype-106 decode tables are missing from GGUF "
                         "metadata and legacy file %s\n",
                         table_input.source.c_str());
        }
        return false;
    }
    char magic[8];
    uint32_t n_entries = 0, reserved = 0;
    if (std::fread(magic, 1, 8, f) != 8 ||
        std::memcmp(magic, "GUMIXs1\0", 8) != 0 ||
        std::fread(&n_entries, 4, 1, f) != 1 ||
        std::fread(&reserved, 4, 1, f) != 1) {
        // 's' = split form. A FUSED sidecar (GUMIXv1) describes one tensor per layer
        // and would silently mis-register against the split GGUF, so its magic is
        // rejected here rather than tolerated.
        std::fprintf(stderr, "[deepseek4] bad gumix sidecar header (need split-form "
                     "GUMIXs1) in %s\n", table_input.source.c_str());
        std::fclose(f);
        return false;
    }
    (void) reserved;
    const uint64_t max_entries =
        (uint64_t) n_layers_out * DS4_GUMIX_SURFACES;
    if (n_entries == 0 || (uint64_t) n_entries > max_entries) {
        std::fprintf(stderr,
                     "[deepseek4] gumix table has invalid entry count %u\n",
                     n_entries);
        std::fclose(f);
        return false;
    }

    std::vector<std::array<bool, DS4_GUMIX_SURFACES>> done(
        n_layers_out, std::array<bool, DS4_GUMIX_SURFACES>{false, false, false});
    std::vector<const void *> registered_bases;
    bool ok = true;
    for (uint32_t i = 0; i < n_entries && ok; i++) {
        uint32_t hdr[7];
        if (std::fread(hdr, 4, 7, f) != 7) {
            std::fprintf(stderr, "[deepseek4] truncated gumix sidecar (entry %u header)\n", i);
            ok = false; break;
        }
        const uint32_t layer = hdr[0], surface = hdr[1], E = hdr[2], odim = hdr[3],
                       idim = hdr[4], C = hdr[5], K = hdr[6];

        // ── Structural validation BEFORE sizing any allocation ──
        if (surface >= DS4_GUMIX_SURFACES) {
            std::fprintf(stderr, "[deepseek4] gumix entry %u (layer %u) bad surface %u\n",
                         i, layer, surface);
            ok = false; break;
        }
        if (C != DS4_GUMIX_C || K != DS4_GUMIX_K) {
            std::fprintf(stderr, "[deepseek4] gumix entry %u (layer %u) unexpected C=%u K=%u\n",
                         i, layer, C, K);
            ok = false; break;
        }
        if (E == 0 || E > DS4_P4MIX_MAX_EXPERTS ||
            odim == 0 || odim > DS4_P4MIX_MAX_DIM ||
            idim == 0 || idim > DS4_P4MIX_MAX_DIM) {
            std::fprintf(stderr, "[deepseek4] gumix layer %u surface %u dims out of range: "
                         "E=%u out=%u in=%u\n", layer, surface, E, odim, idim);
            ok = false; break;
        }
        // Checked payload = modes(E) + books(E*C*K * 2 bytes). No rotation field.
        size_t book_elems = 0, book_bytes = 0, payload = 0;
        if (ds4_size_mul_overflow((size_t) E, (size_t) (C * K), &book_elems) ||
            ds4_size_mul_overflow(book_elems, (size_t) sizeof(uint16_t), &book_bytes) ||
            ds4_size_add_overflow((size_t) E, book_bytes, &payload)) {
            std::fprintf(stderr, "[deepseek4] gumix layer %u payload size overflow\n", layer);
            ok = false; break;
        }

        ggml_tensor * gt = nullptr;
        if (layer < n_layers_out) {
            gt = (surface == 0) ? out.layers[layer].ffn_gate_exps
               : (surface == 1) ? out.layers[layer].ffn_up_exps
                                : out.layers[layer].ffn_down_exps;
        }
        const bool resident106 = gt && (int) gt->type == DS4_QTYPE_ROCMFP2_MIX;
        if (!resident106) {
            if (!ds4_seek_fwd(f, payload)) {
                std::fprintf(stderr, "[deepseek4] gumix seek past layer %u surface %u failed\n",
                             layer, surface);
                ok = false; break;
            }
            continue;
        }

        // Tensor ne = [in, out, E].
        if ((int64_t) E != gt->ne[2] || (int64_t) odim != gt->ne[1] ||
            (int64_t) idim != gt->ne[0]) {
            std::fprintf(stderr, "[deepseek4] gumix layer %u surface %u dim mismatch: sidecar "
                         "E=%u out=%u in=%u vs tensor ne2=%lld ne1=%lld ne0=%lld\n",
                         layer, surface, E, odim, idim, (long long) gt->ne[2],
                         (long long) gt->ne[1], (long long) gt->ne[0]);
            ok = false; break;
        }
        if (idim % DS4_ROCMFP2_ROW_ALIGN != 0) {
            std::fprintf(stderr, "[deepseek4] gumix layer %u surface %u in=%u not a multiple "
                         "of %u\n", layer, surface, idim,
                         DS4_ROCMFP2_ROW_ALIGN);
            ok = false; break;
        }
        if (!gt->data && !hybrid) {
            std::fprintf(stderr, "[deepseek4] gumix layer %u surface %u expert data not "
                         "resident\n", layer, surface);
            ok = false; break;
        }
        if (done[layer][surface]) {
            std::fprintf(stderr, "[deepseek4] gumix layer %u surface %u appears more than "
                         "once\n", layer, surface);
            ok = false; break;
        }

        std::vector<uint8_t> modes(E);
        std::vector<uint16_t> books(book_elems);
        if (std::fread(modes.data(), 1, E, f) != E ||
            std::fread(books.data(), sizeof(uint16_t), books.size(), f) != books.size()) {
            std::fprintf(stderr, "[deepseek4] truncated gumix entry (layer %u surface %u)\n",
                         layer, surface);
            ok = false; break;
        }
        for (uint32_t e = 0; e < E && ok; ++e) {
            if (modes[e] > DS4_P4MIX_MAX_MODE) {
                std::fprintf(stderr, "[deepseek4] gumix layer %u surface %u expert %u "
                             "unsupported mode %u\n", layer, surface, e, modes[e]);
                ok = false;
            }
        }
        if (!ok) break;

        if (hybrid) {
            const Ds4MixTable table{
                GGML_TYPE_Q2_1_ROCMFP2_MIX, E, odim, idim,
                books, modes};
            ok = ds4_register_hybrid_mix_tensors(
                *hybrid, layer, surface, table, registered_bases);
        } else {
            if (!ggml_cuda_rocmfp2_mix_register_host(
                    gt->data, gt->nb[2], (int) E, (int) odim, (int) idim,
                    books.data(), modes.data())) {
                std::fprintf(stderr,
                             "[deepseek4] failed to register gumix layer %u "
                             "surface %u\n",
                             layer, surface);
                ok = false;
                break;
            }
            registered_bases.push_back(gt->data);
        }
        if (!ok) break;
        done[layer][surface] = true;
    }
    std::fclose(f);

    // Every resident qtype-106 half must be covered exactly once. A layer with only
    // one half registered is worse than none: the unregistered tensor's to_fp16 shim
    // GGML_ABORTs at first decode.
    if (ok) {
        for (size_t li = 0; li < required.size() && ok; ++li) {
            for (uint32_t s = 0; s < DS4_GUMIX_SURFACES; ++s) {
                if (required[li][s] && !done[li][s]) {
                    std::fprintf(stderr, "[deepseek4] gumix sidecar missing resident qtype-106 "
                                 "layer %zu %s; refusing to load\n",
                                 li, s == 0 ? "gate" : s == 1 ? "up" : "down");
                    ok = false; break;
                }
            }
        }
    }

    if (!ok) {
        for (const void * b : registered_bases) ggml_cuda_rocmfp2_mix_unregister(b);
        return false;
    }
    std::fprintf(stderr, "[deepseek4] registered %d qtype-106 expert tensor(s) "
                 "from %s\n", (int) registered_bases.size(),
                 table_input.source.c_str());
    return true;
}

// ---- GGML_TYPE_LUCE_LUTVQ (108): Lucechip L=10 Trellis LUT-VQ metadata & registration ----
static bool ds4_lutvq_checked_add(size_t & acc, size_t add) {
    if (add > std::numeric_limits<size_t>::max() - acc) return false;
    acc += add;
    return true;
}

static bool ds4_lutvq_align256_checked(size_t x, size_t & out) {
    if (x > std::numeric_limits<size_t>::max() - 255u) return false;
    out = (x + 255u) & ~size_t(255u);
    return true;
}

static bool ds4_lutvq_shape_matches_model(
        const ggml_tensor * t,
        int part,
        uint32_t n_embd,
        uint32_t n_ff_exp,
        uint32_t n_expert) {
    if (!t || n_embd == 0 || n_ff_exp == 0 || n_expert == 0) return false;
    const int64_t want_in  = (part == 2) ? (int64_t) n_ff_exp : (int64_t) n_embd;
    const int64_t want_out = (part == 2) ? (int64_t) n_embd   : (int64_t) n_ff_exp;
    return t->ne[0] == want_in && t->ne[1] == want_out &&
           t->ne[2] == (int64_t) n_expert && t->ne[3] == 1;
}

static bool ds4_populate_lutvq_memory_metadata(
        const std::string & gguf_path,
        DeepSeek4Weights & out) {
    bool has_lutvq = false;
    for (const DeepSeek4Layer & L : out.layers) {
        if ((L.ffn_gate_exps && L.ffn_gate_exps->type == GGML_TYPE_LUCE_LUTVQ) ||
            (L.ffn_up_exps   && L.ffn_up_exps->type   == GGML_TYPE_LUCE_LUTVQ) ||
            (L.ffn_down_exps && L.ffn_down_exps->type == GGML_TYPE_LUCE_LUTVQ)) {
            has_lutvq = true;
            break;
        }
    }
    if (!has_lutvq) return true;

    ggml_context * tmp_meta = nullptr;
    gguf_init_params gip{};
    gip.no_alloc = true;
    gip.ctx = &tmp_meta;
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gip);
    if (!gctx) {
        std::fprintf(stderr, "[deepseek4] lutvq: failed to open GGUF %s for metadata\n", gguf_path.c_str());
        return false;
    }
    DS4Mmap mmap;
    std::string mmap_err;
    if (!mmap.open_ro(gguf_path, mmap_err)) {
        std::fprintf(stderr, "[deepseek4] lutvq: mmap failed for %s: %s\n",
                     gguf_path.c_str(), mmap_err.c_str());
        gguf_free(gctx);
        if (tmp_meta) ggml_free(tmp_meta);
        return false;
    }
    const size_t data_start = gguf_get_data_offset(gctx);
    const auto * file_bytes = static_cast<const uint8_t *>(mmap.addr);
    static const char * k_part_prefix[3] = {
        "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"
    };

    bool ok = true;
    for (size_t li = 0; li < out.layers.size() && ok; ++li) {
        DeepSeek4Layer & L = out.layers[li];
        ggml_tensor * const ts[3] = { L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps };
        for (int p = 0; p < 3 && ok; ++p) {
            ggml_tensor * t = ts[p];
            if (!t || t->type != GGML_TYPE_LUCE_LUTVQ) continue;
            const int in_dim  = (int) t->ne[0];
            const int out_dim = (int) t->ne[1];
            const int n_exp   = (int) t->ne[2];
            if (in_dim <= 0 || out_dim <= 0 || n_exp <= 0 || (in_dim % QK_LUCE_LUTVQ) != 0 ||
                !ds4_lutvq_shape_matches_model(t, p, (uint32_t) out.n_embd, (uint32_t) out.n_ff_exp, (uint32_t) out.n_expert)) {
                std::fprintf(stderr, "[deepseek4] lutvq: invalid shape or model geometry on layer %zu %s\n",
                             li, k_part_prefix[p]);
                ok = false; break;
            }
            const int n_sg = in_dim / QK_LUCE_LUTVQ;
            const uint64_t want_scales = luce_lutvq_expected_scales_bytes(out_dim, in_dim);
            const std::string base_name = "blk." + std::to_string(li) + "." + k_part_prefix[p];
            const int64_t idx_tid = gguf_find_tensor(gctx, (base_name + ".lutvq_index").c_str());
            if (idx_tid < 0 || gguf_get_tensor_type(gctx, idx_tid) != GGML_TYPE_I8) {
                std::fprintf(stderr, "[deepseek4] lutvq: missing or non-I8 %s.lutvq_index\n", base_name.c_str());
                ok = false; break;
            }
            const size_t idx_off = gguf_get_tensor_offset(gctx, idx_tid);
            const size_t idx_sz  = gguf_get_tensor_size(gctx, idx_tid);
            if (idx_sz != (size_t) n_exp * sizeof(luce_lutvq_expert_desc) ||
                !gguf_tensor_in_file(data_start, idx_off, idx_sz, mmap.len)) {
                std::fprintf(stderr, "[deepseek4] lutvq: invalid %s.lutvq_index bounds/size\n", base_name.c_str());
                ok = false; break;
            }
            const int64_t codes_tid = gguf_find_tensor(gctx, (base_name + ".lutvq_codes").c_str());
            if (codes_tid < 0 || gguf_get_tensor_type(gctx, codes_tid) != GGML_TYPE_I8) {
                std::fprintf(stderr, "[deepseek4] lutvq: missing or non-I8 %s.lutvq_codes\n", base_name.c_str());
                ok = false; break;
            }
            const size_t codes_off = gguf_get_tensor_offset(gctx, codes_tid);
            const size_t codes_sz  = gguf_get_tensor_size(gctx, codes_tid);
            if (!gguf_tensor_in_file(data_start, codes_off, codes_sz, mmap.len)) {
                std::fprintf(stderr, "[deepseek4] lutvq: invalid %s.lutvq_codes file bounds\n", base_name.c_str());
                ok = false; break;
            }

            uint64_t fixed_lut = 256u;  // replicated Q256 signs per owner registration
            bool has_lut[3] = { false, false, false };
            const struct { const char * suffix; size_t D; } luts[3] = {
                { ".lutvq_lut_d8", 8u }, { ".lutvq_lut_d4", 4u }, { ".lutvq_lut_d2", 2u },
            };
            for (int li_d = 0; li_d < 3; ++li_d) {
                const auto & lt = luts[li_d];
                const int64_t tid = gguf_find_tensor(gctx, (base_name + lt.suffix).c_str());
                if (tid < 0) continue;
                const size_t want_sz = (size_t) n_sg * LUCE_LUTVQ_LUT_SIZE * lt.D;
                const size_t lt_off  = gguf_get_tensor_offset(gctx, tid);
                const size_t lt_sz   = gguf_get_tensor_size(gctx, tid);
                if (gguf_get_tensor_type(gctx, tid) != GGML_TYPE_I8 ||
                    lt_sz != want_sz ||
                    !gguf_tensor_in_file(data_start, lt_off, lt_sz, mmap.len)) {
                    std::fprintf(stderr, "[deepseek4] lutvq: invalid %s%s type/size/bounds\n",
                                 base_name.c_str(), lt.suffix);
                    ok = false; break;
                }
                has_lut[li_d] = true;
                fixed_lut += (uint64_t) want_sz;
            }
            if (!ok) break;

            const auto * descs = reinterpret_cast<const luce_lutvq_expert_desc *>(
                    file_bytes + data_start + idx_off);
            L.lutvq[p].expert_codes_bytes.resize((size_t) n_exp);
            for (int e = 0; e < n_exp; ++e) {
                const luce_lutvq_expert_desc & d = descs[e];
                const uint64_t want_codes = luce_lutvq_expected_codes_bytes(d.mode, out_dim, in_dim);
                if (!luce_lutvq_mode_valid(d.mode) || want_codes == 0 ||
                    (uint64_t) d.codes_bytes != want_codes ||
                    (uint64_t) d.scales_bytes != want_scales ||
                    (d.codes_offset % 256u) != 0 ||
                    d.codes_offset > codes_sz || want_codes > codes_sz - d.codes_offset ||
                    d.rotation_id != 0 || d.flags != LUCE_LUTVQ_FLAGS_V1) {
                    std::fprintf(stderr, "[deepseek4] lutvq: invalid descriptor for %s expert %d\n",
                                 base_name.c_str(), e);
                    ok = false; break;
                }
                const luce_lutvq_mode_spec sp = luce_lutvq_get_mode_spec(d.mode);
                if (!has_lut[sp.d_idx]) {
                    std::fprintf(stderr, "[deepseek4] lutvq: %s expert %d requires missing D=%u LUT\n",
                                 base_name.c_str(), e, (unsigned) sp.D);
                    ok = false; break;
                }
                size_t aligned = 0;
                if (!ds4_lutvq_align256_checked((size_t) d.codes_bytes, aligned)) {
                    ok = false; break;
                }
                L.lutvq[p].expert_codes_bytes[(size_t) e] = (uint64_t) aligned;
            }
            if (!ok) break;
            L.lutvq[p].fixed_lut_bytes = fixed_lut;
        }
    }

    mmap.close_map();
    gguf_free(gctx);
    if (tmp_meta) ggml_free(tmp_meta);
    return ok;
}

static bool ds4_register_lutvq_tensors(
        const std::string & gguf_path,
        const TargetLoadPlan & plan,
        const DeepSeek4Weights & out,
        MoeHybridStorage * hybrid = nullptr,
        bool register_cold = true) {
    const size_t n_layers_out = out.layers.size();
    int n_lutvq = 0;
    for (size_t li = 0; li < n_layers_out; ++li) {
        const ggml_tensor * ts[3] = {
            out.layers[li].ffn_gate_exps,
            out.layers[li].ffn_up_exps,
            out.layers[li].ffn_down_exps,
        };
        for (int p = 0; p < 3; ++p) {
            if (ts[p] && ts[p]->type == GGML_TYPE_LUCE_LUTVQ) n_lutvq++;
        }
    }
    if (n_lutvq == 0) return true;

    if (plan.skip_expert_tensors && !hybrid) {
        std::fprintf(stderr, "[deepseek4] qtype-108 (Lucechip LUT-VQ) experts not resident "
                     "on this shard (skip_expert_tensors)\n");
        return true;
    }

    ggml_context * tmp_meta = nullptr;
    gguf_init_params gip{};
    gip.no_alloc = true;
    gip.ctx = &tmp_meta;
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gip);
    if (!gctx) {
        std::fprintf(stderr, "[deepseek4] lutvq: failed to open GGUF %s\n", gguf_path.c_str());
        return false;
    }
    DS4Mmap mmap;
    std::string mmap_err;
    if (!mmap.open_ro(gguf_path, mmap_err)) {
        std::fprintf(stderr, "[deepseek4] lutvq: mmap failed for %s: %s\n",
                     gguf_path.c_str(), mmap_err.c_str());
        gguf_free(gctx);
        if (tmp_meta) ggml_free(tmp_meta);
        return false;
    }
    const size_t data_start = gguf_get_data_offset(gctx);
    const auto * file_bytes = static_cast<const uint8_t *>(mmap.addr);

    struct SliceView {
        const uint8_t * ptr = nullptr;
        size_t size = 0;
        ggml_type type = GGML_TYPE_COUNT;
        bool found = false;
        bool valid = true;
    };
    auto find_slice = [&](const std::string & tname) -> SliceView {
        SliceView v;
        const int64_t tid = gguf_find_tensor(gctx, tname.c_str());
        if (tid < 0) return v;
        v.found = true;
        v.type = gguf_get_tensor_type(gctx, tid);
        const size_t off = gguf_get_tensor_offset(gctx, tid);
        const size_t sz  = gguf_get_tensor_size(gctx, tid);
        if (!gguf_tensor_in_file(data_start, off, sz, mmap.len)) {
            v.valid = false;
            return v;
        }
        v.ptr  = file_bytes + data_start + off;
        v.size = sz;
        return v;
    };

    static const char * k_part_prefix[3] = {
        "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"
    };

    std::vector<const void *> registered_bases;
    bool ok = true;

    const SliceView signs_view = find_slice("luce.lutvq.q256_signs");
    if (!signs_view.found || !signs_view.valid ||
        signs_view.type != GGML_TYPE_I8 || signs_view.size != 256u) {
        std::fprintf(stderr, "[deepseek4] lutvq: missing or invalid luce.lutvq.q256_signs (need 256 I8 bytes)\n");
        ok = false;
    } else {
        const auto * sp = reinterpret_cast<const int8_t *>(signs_view.ptr);
        for (int i = 0; i < 256; ++i) {
            if (sp[i] != 1 && sp[i] != -1) {
                std::fprintf(stderr, "[deepseek4] lutvq: invalid q256_signs[%d]=%d (expected +/-1)\n",
                             i, (int) sp[i]);
                ok = false; break;
            }
        }
    }
    if (ok && !hybrid) {
        if (!out.lutvq_q256_signs || !out.lutvq_q256_signs->data ||
            out.lutvq_q256_signs->type != GGML_TYPE_I8 ||
            ggml_nbytes(out.lutvq_q256_signs) != 256u) {
            std::fprintf(stderr, "[deepseek4] lutvq: resident luce.lutvq.q256_signs missing or invalid on device\n");
            ok = false;
        }
    }

    for (size_t li = 0; li < n_layers_out && ok; ++li) {
        const DeepSeek4Layer & L = out.layers[li];
        ggml_tensor * const ts[3] = { L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps };

        for (int p = 0; p < 3 && ok; ++p) {
            ggml_tensor * t = ts[p];
            if (!t || t->type != GGML_TYPE_LUCE_LUTVQ) continue;

            const int in_dim  = (int) t->ne[0];
            const int out_dim = (int) t->ne[1];
            const int n_exp   = (int) t->ne[2];
            if (in_dim <= 0 || out_dim <= 0 || n_exp <= 0 || (in_dim % QK_LUCE_LUTVQ) != 0 ||
                !ds4_lutvq_shape_matches_model(t, p, (uint32_t) out.n_embd, (uint32_t) out.n_ff_exp, (uint32_t) out.n_expert)) {
                std::fprintf(stderr, "[deepseek4] lutvq: invalid shape or model geometry on layer %zu %s\n",
                             li, k_part_prefix[p]);
                ok = false; break;
            }
            const int n_sg = in_dim / QK_LUCE_LUTVQ;
            const uint64_t want_scales = luce_lutvq_expected_scales_bytes(out_dim, in_dim);
            const size_t want_d8 = (size_t) n_sg * LUCE_LUTVQ_LUT_SIZE * 8u;
            const size_t want_d4 = (size_t) n_sg * LUCE_LUTVQ_LUT_SIZE * 4u;
            const size_t want_d2 = (size_t) n_sg * LUCE_LUTVQ_LUT_SIZE * 2u;
            const std::string base_name = "blk." + std::to_string(li) + "." + k_part_prefix[p];
            const SliceView idx_view = find_slice(base_name + ".lutvq_index");
            if (!idx_view.found || !idx_view.valid || idx_view.type != GGML_TYPE_I8 ||
                idx_view.size != (size_t) n_exp * sizeof(luce_lutvq_expert_desc)) {
                std::fprintf(stderr, "[deepseek4] lutvq: invalid %s.lutvq_index\n", base_name.c_str());
                ok = false; break;
            }

            if (!hybrid) {
                const auto & comp = L.lutvq[p];
                if (!t->data || !t->buffer ||
                    !comp.codes || !comp.codes->data || comp.codes->type != GGML_TYPE_I8 ||
                    !comp.index || !comp.index->data || comp.index->type != GGML_TYPE_I8 ||
                    ggml_nbytes(comp.index) != (size_t) n_exp * sizeof(luce_lutvq_expert_desc)) {
                    std::fprintf(stderr, "[deepseek4] lutvq: missing or invalid resident tensors for %s\n",
                                 base_name.c_str());
                    ok = false; break;
                }
                int owner_dev = -1;
                if (!ggml_backend_cuda_buffer_inspect(t->buffer, &owner_dev, nullptr) || owner_dev < 0) {
                    std::fprintf(stderr, "[deepseek4] lutvq: cannot determine owning device for %s\n",
                                 base_name.c_str());
                    ok = false; break;
                }
                auto validate_dev_lut = [&](ggml_tensor * lt, size_t want_bytes, const char * tag,
                                            const int8_t *& out_ptr, size_t & out_bytes) -> bool {
                    out_ptr = nullptr;
                    out_bytes = 0;
                    if (!lt) return true;
                    if (!lt->data || lt->type != GGML_TYPE_I8 || ggml_nbytes(lt) != want_bytes) {
                        std::fprintf(stderr, "[deepseek4] lutvq: invalid resident %s.%s (bytes=%zu want=%zu)\n",
                                     base_name.c_str(), tag, lt ? ggml_nbytes(lt) : 0u, want_bytes);
                        return false;
                    }
                    out_ptr = (const int8_t *) lt->data;
                    out_bytes = want_bytes;
                    return true;
                };
                const int8_t * d8 = nullptr; size_t d8_bytes = 0;
                const int8_t * d4 = nullptr; size_t d4_bytes = 0;
                const int8_t * d2 = nullptr; size_t d2_bytes = 0;
                if (!validate_dev_lut(comp.lut_d8, want_d8, "lutvq_lut_d8", d8, d8_bytes) ||
                    !validate_dev_lut(comp.lut_d4, want_d4, "lutvq_lut_d4", d4, d4_bytes) ||
                    !validate_dev_lut(comp.lut_d2, want_d2, "lutvq_lut_d2", d2, d2_bytes)) {
                    ok = false; break;
                }
                if (!ggml_cuda_lutvq_register_device(
                        owner_dev,
                        t->data, t->nb[2], n_exp, out_dim, in_dim,
                        comp.codes->data, ggml_nbytes(comp.codes),
                        comp.index->data, idx_view.ptr,
                        d8, d8_bytes, d4, d4_bytes, d2, d2_bytes,
                        (const int8_t *) out.lutvq_q256_signs->data,
                        (const int8_t *) signs_view.ptr, 256u)) {
                    std::fprintf(stderr, "[deepseek4] lutvq: register_device failed for %s\n",
                                 base_name.c_str());
                    ok = false; break;
                }
                registered_bases.push_back(t->data);
            } else {
                const SliceView codes_view = find_slice(base_name + ".lutvq_codes");
                const SliceView d8_view    = find_slice(base_name + ".lutvq_lut_d8");
                const SliceView d4_view    = find_slice(base_name + ".lutvq_lut_d4");
                const SliceView d2_view    = find_slice(base_name + ".lutvq_lut_d2");
                if (!codes_view.found || !codes_view.valid || codes_view.type != GGML_TYPE_I8 ||
                    !d8_view.valid || !d4_view.valid || !d2_view.valid) {
                    std::fprintf(stderr, "[deepseek4] lutvq: invalid companion slabs for %s\n",
                                 base_name.c_str());
                    ok = false; break;
                }
                auto check_opt_lut = [&](const SliceView & v, size_t want, const char * tag,
                                         const int8_t *& ptr_out) -> bool {
                    ptr_out = nullptr;
                    if (!v.found) return true;
                    if (v.type != GGML_TYPE_I8 || v.size != want) {
                        std::fprintf(stderr, "[deepseek4] lutvq: invalid %s.%s (type=%d size=%zu want=%zu)\n",
                                     base_name.c_str(), tag, (int) v.type, v.size, want);
                        return false;
                    }
                    ptr_out = (const int8_t *) v.ptr;
                    return true;
                };
                const int8_t * h_d8 = nullptr;
                const int8_t * h_d4 = nullptr;
                const int8_t * h_d2 = nullptr;
                if (!check_opt_lut(d8_view, want_d8, "lutvq_lut_d8", h_d8) ||
                    !check_opt_lut(d4_view, want_d4, "lutvq_lut_d4", h_d4) ||
                    !check_opt_lut(d2_view, want_d2, "lutvq_lut_d2", h_d2)) {
                    ok = false; break;
                }
                const auto * full_descs = reinterpret_cast<const luce_lutvq_expert_desc *>(idx_view.ptr);

                auto register_subset = [&](ggml_tensor * target,
                                           const std::vector<int32_t> & global_ids,
                                           const char * owner_tag) -> bool {
                    if (!target) {
                        return global_ids.empty();
                    }
                    if (global_ids.empty() || !target->data || !target->buffer ||
                        target->type != GGML_TYPE_LUCE_LUTVQ ||
                        target->ne[0] != in_dim || target->ne[1] != out_dim ||
                        target->ne[2] != (int64_t) global_ids.size()) {
                        std::fprintf(stderr, "[deepseek4] lutvq: invalid hybrid %s tensor for %s\n",
                                     owner_tag, base_name.c_str());
                        return false;
                    }
                    int owner_dev = -1;
                    if (!ggml_backend_cuda_buffer_inspect(target->buffer, &owner_dev, nullptr) || owner_dev < 0) {
                        std::fprintf(stderr, "[deepseek4] lutvq: cannot determine owning device for %s %s\n",
                                     base_name.c_str(), owner_tag);
                        return false;
                    }
                    std::vector<bool> seen((size_t) n_exp, false);
                    size_t compact_total = 0;
                    bool need_d8 = false, need_d4 = false, need_d2 = false;
                    for (int32_t g : global_ids) {
                        if (g < 0 || g >= n_exp || seen[(size_t) g]) {
                            std::fprintf(stderr, "[deepseek4] lutvq: invalid/dup expert id %d in %s %s\n",
                                         (int) g, base_name.c_str(), owner_tag);
                            return false;
                        }
                        seen[(size_t) g] = true;
                        const luce_lutvq_expert_desc & d = full_descs[g];
                        if (!luce_lutvq_mode_valid(d.mode)) {
                            std::fprintf(stderr, "[deepseek4] lutvq: invalid mode %u for expert %d in %s\n",
                                         (unsigned) d.mode, (int) g, base_name.c_str());
                            return false;
                        }
                        const uint64_t want_codes = luce_lutvq_expected_codes_bytes(d.mode, out_dim, in_dim);
                        if (want_codes == 0 ||
                            (uint64_t) d.codes_bytes != want_codes ||
                            (uint64_t) d.scales_bytes != want_scales ||
                            (d.codes_offset % 256u) != 0 ||
                            d.rotation_id != 0 || d.flags != LUCE_LUTVQ_FLAGS_V1 ||
                            d.codes_offset > codes_view.size ||
                            want_codes > codes_view.size - d.codes_offset) {
                            std::fprintf(stderr, "[deepseek4] lutvq: corrupt desc for expert %d in %s\n",
                                         (int) g, base_name.c_str());
                            return false;
                        }
                        const luce_lutvq_mode_spec sp = luce_lutvq_get_mode_spec(d.mode);
                        if (sp.D == 8) {
                            if (!h_d8) {
                                std::fprintf(stderr, "[deepseek4] lutvq: missing D=8 LUT for %s expert %d\n",
                                             base_name.c_str(), (int) g);
                                return false;
                            }
                            need_d8 = true;
                        } else if (sp.D == 4) {
                            if (!h_d4) {
                                std::fprintf(stderr, "[deepseek4] lutvq: missing D=4 LUT for %s expert %d\n",
                                             base_name.c_str(), (int) g);
                                return false;
                            }
                            need_d4 = true;
                        } else {
                            if (!h_d2) {
                                std::fprintf(stderr, "[deepseek4] lutvq: missing D=2 LUT for %s expert %d\n",
                                             base_name.c_str(), (int) g);
                                return false;
                            }
                            need_d2 = true;
                        }
                        size_t aligned_codes = 0;
                        if (!ds4_lutvq_align256_checked((size_t) d.codes_bytes, aligned_codes) ||
                            !ds4_lutvq_checked_add(compact_total, aligned_codes)) {
                            std::fprintf(stderr, "[deepseek4] lutvq: compact slab size overflow for %s %s\n",
                                         base_name.c_str(), owner_tag);
                            return false;
                        }
                    }
                    std::vector<uint8_t> compact_codes(compact_total, 0);
                    std::vector<luce_lutvq_expert_desc> compact_descs(global_ids.size());
                    size_t cur_off = 0;
                    for (size_t loc = 0; loc < global_ids.size(); ++loc) {
                        const luce_lutvq_expert_desc & src_d = full_descs[global_ids[loc]];
                        std::memcpy(compact_codes.data() + cur_off,
                                    codes_view.ptr + src_d.codes_offset,
                                    src_d.codes_bytes);
                        luce_lutvq_expert_desc dst_d = src_d;
                        dst_d.codes_offset  = cur_off;
                        dst_d.scales_offset = loc * target->nb[2];
                        compact_descs[loc]  = dst_d;
                        size_t aligned_codes = 0;
                        (void) ds4_lutvq_align256_checked((size_t) src_d.codes_bytes, aligned_codes);
                        cur_off += aligned_codes;
                    }
                    if (!ggml_cuda_lutvq_register_host(
                            owner_dev,
                            target->data, target->nb[2], (int) global_ids.size(), out_dim, in_dim,
                            compact_codes.data(), compact_codes.size(), compact_descs.data(),
                            need_d8 ? h_d8 : nullptr, need_d8 ? want_d8 : 0u,
                            need_d4 ? h_d4 : nullptr, need_d4 ? want_d4 : 0u,
                            need_d2 ? h_d2 : nullptr, need_d2 ? want_d2 : 0u,
                            (const int8_t *) signs_view.ptr, 256u)) {
                        std::fprintf(stderr, "[deepseek4] lutvq: register_host failed for %s %s (dev=%d)\n",
                                     base_name.c_str(), owner_tag, owner_dev);
                        return false;
                    }
                    registered_bases.push_back(target->data);
                    return true;
                };

                MoeHybridLayerStorage & st = hybrid->layers[li];
                ggml_tensor * hot  = (p == 0) ? st.gate_hot  : (p == 1 ? st.up_hot  : st.down_hot);
                ggml_tensor * cold = (p == 0) ? st.gate_cold : (p == 1 ? st.up_cold : st.down_cold);
                if (!register_subset(hot, st.hot_expert_ids, "primary")) {
                    ok = false; break;
                }
                if (register_cold && !register_subset(cold, st.cold_expert_ids, "secondary")) {
                    ok = false; break;
                }
            }
        }
    }

    mmap.close_map();
    gguf_free(gctx);
    if (tmp_meta) ggml_free(tmp_meta);

    if (!ok) {
        for (const void * b : registered_bases) ggml_cuda_lutvq_unregister(b);
        return false;
    }
    std::fprintf(stderr, "[deepseek4] registered %d qtype-108 (Lucechip LUT-VQ) expert tensor(s)%s\n",
                 n_lutvq,
                 hybrid ? (register_cold ? " [hybrid dual-owner compact slabs]"
                                         : " [hybrid primary-only compact slabs]")
                        : " [zero-copy device]");
    return true;
}

static bool ds4_parse_canonical_lutvq_weight_name(
        const char * name,
        uint32_t n_layer,
        uint32_t * layer_out,
        int * part_out) {
    if (!name) return false;
    int li = -1;
    if (!parse_block_tensor_name(name, li) || li < 0 || (uint32_t) li >= n_layer) {
        return false;
    }
    static const char * k_part_prefix[3] = {
        "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"
    };
    for (int p = 0; p < 3; ++p) {
        const std::string canonical =
            "blk." + std::to_string(li) + "." + k_part_prefix[p] + ".weight";
        if (canonical == name) {
            if (layer_out) *layer_out = (uint32_t) li;
            if (part_out)  *part_out  = p;
            return true;
        }
    }
    return false;
}

static bool ds4_parse_canonical_lutvq_companion_name(
        const char * name,
        uint32_t n_layer,
        uint32_t * layer_out,
        int * part_out,
        int * role_out) {
    if (!name) return false;
    int li = -1;
    if (!parse_block_tensor_name(name, li) || li < 0 || (uint32_t) li >= n_layer) {
        return false;
    }
    static const char * k_part_prefix[3] = {
        "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"
    };
    static const char * k_roles[5] = {
        "codes", "index", "lut_d8", "lut_d4", "lut_d2"
    };
    for (int p = 0; p < 3; ++p) {
        const std::string base = "blk." + std::to_string(li) + "." + k_part_prefix[p] + ".lutvq_";
        for (int r = 0; r < 5; ++r) {
            if (base + k_roles[r] == name) {
                if (layer_out) *layer_out = (uint32_t) li;
                if (part_out)  *part_out  = p;
                if (role_out)  *role_out  = r;
                return true;
            }
        }
    }
    return false;
}

static bool ds4_is_expert_weight_suffix(const char * name) {
    if (!name) return false;
    int li = -1;
    if (!parse_block_tensor_name(name, li)) return false;
    const char * p = name;
    while (*p && *p != '.') ++p;
    if (*p == '.') ++p;
    while (*p && *p != '.') ++p;
    if (*p == '.') ++p;
    return std::strcmp(p, "ffn_gate_exps.weight") == 0 ||
           std::strcmp(p, "ffn_up_exps.weight") == 0 ||
           std::strcmp(p, "ffn_down_exps.weight") == 0;
}

// Complete pre-allocation validation of all kept GGML_TYPE_LUCE_LUTVQ tensors and
// their companion slabs (Q256 signs, descriptors, 256B-aligned code bounds, and
// Direct INT8 LUTs) BEFORE allocating any GPU weight buffers.
static bool ds4_validate_lutvq_file_prealloc(
        gguf_context * gctx,
        const std::vector<DS4TensorAlloc> & allocs,
        const DS4Mmap & mmap,
        size_t data_offset,
        uint32_t n_layer,
        uint32_t n_embd,
        uint32_t n_ff_exp,
        uint32_t n_expert,
        std::string & err_out) {
    static const char * k_part_prefix[3] = {
        "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"
    };
    const auto * file_bytes = static_cast<const uint8_t *>(mmap.addr);

    struct LutVqTarget {
        const ggml_tensor * tensor;
        uint32_t li;
        int part;
    };
    std::vector<LutVqTarget> lutvq_targets;
    std::vector<std::array<bool, 3>> seen_exp(n_layer, std::array<bool, 3>{ false, false, false });
    std::vector<std::array<std::array<bool, 5>, 3>> seen_comp(n_layer);
    for (auto & layer_arr : seen_comp) {
        for (auto & part_arr : layer_arr) part_arr.fill(false);
    }
    bool seen_signs = false;

    // 0. Inspect EVERY retained tensor in `allocs`:
    //    - Reject noncanonical or duplicate routed-expert weight bindings of ANY
    //      tensor type (so zero-padded F16/quantized tensors can never shadow or
    //      overwrite a validated canonical weight during binding).
    //    - Reject GGML_TYPE_LUCE_LUTVQ on unsupported tensor roles (e.g. token_embd,
    //      dense/attn weights) and noncanonical or duplicate LUT-VQ companions
    //      BEFORE any GPU allocation.
    for (const auto & a : allocs) {
        if (!a.tensor) continue;
        const char * tname = ggml_get_name(a.tensor);
        if (a.tensor->type == GGML_TYPE_LUCE_LUTVQ) {
            uint32_t li = 0;
            int part = -1;
            if (!ds4_parse_canonical_lutvq_weight_name(tname, n_layer, &li, &part)) {
                err_out = "lutvq pre-alloc: unsupported or noncanonical GGML_TYPE_LUCE_LUTVQ tensor: " +
                          std::string(tname ? tname : "<null>");
                return false;
            }
            if (seen_exp[li][(size_t) part]) {
                err_out = "lutvq pre-alloc: duplicate routed expert weight tensor: " + std::string(tname);
                return false;
            }
            seen_exp[li][(size_t) part] = true;
            lutvq_targets.push_back({ a.tensor, li, part });
        } else if (ds4_is_expert_weight_suffix(tname)) {
            uint32_t li = 0;
            int part = -1;
            if (!ds4_parse_canonical_lutvq_weight_name(tname, n_layer, &li, &part)) {
                err_out = "lutvq pre-alloc: noncanonical routed expert weight tensor: " +
                          std::string(tname ? tname : "<null>");
                return false;
            }
            if (seen_exp[li][(size_t) part]) {
                err_out = "lutvq pre-alloc: duplicate routed expert weight tensor: " + std::string(tname);
                return false;
            }
            seen_exp[li][(size_t) part] = true;
        } else if (tname && std::strcmp(tname, "luce.lutvq.q256_signs") == 0) {
            if (seen_signs) {
                err_out = "lutvq pre-alloc: duplicate luce.lutvq.q256_signs tensor";
                return false;
            }
            seen_signs = true;
        } else if (tname && std::strstr(tname, ".lutvq_") != nullptr) {
            uint32_t li = 0;
            int part = -1, role = -1;
            if (!ds4_parse_canonical_lutvq_companion_name(tname, n_layer, &li, &part, &role)) {
                err_out = "lutvq pre-alloc: unsupported or noncanonical LUT-VQ companion tensor: " +
                          std::string(tname);
                return false;
            }
            if (seen_comp[li][(size_t) part][(size_t) role]) {
                err_out = "lutvq pre-alloc: duplicate LUT-VQ companion tensor: " + std::string(tname);
                return false;
            }
            seen_comp[li][(size_t) part][(size_t) role] = true;
        }
    }
    if (lutvq_targets.empty()) return true;

    // 1. Validate global Q256 Rademacher signs tensor.
    const int64_t signs_tid = gguf_find_tensor(gctx, "luce.lutvq.q256_signs");
    if (signs_tid < 0 || gguf_get_tensor_type(gctx, signs_tid) != GGML_TYPE_I8 ||
        gguf_get_tensor_size(gctx, signs_tid) != 256u) {
        err_out = "lutvq pre-alloc: missing or invalid luce.lutvq.q256_signs (need 256 I8 bytes)";
        return false;
    }
    const size_t signs_off = gguf_get_tensor_offset(gctx, signs_tid);
    if (!gguf_tensor_in_file(data_offset, signs_off, 256u, mmap.len)) {
        err_out = "lutvq pre-alloc: luce.lutvq.q256_signs exceeds file bounds";
        return false;
    }
    const auto * signs = reinterpret_cast<const int8_t *>(file_bytes + data_offset + signs_off);
    for (int i = 0; i < 256; ++i) {
        if (signs[i] != 1 && signs[i] != -1) {
            err_out = "lutvq pre-alloc: luce.lutvq.q256_signs[" + std::to_string(i) + "] is not +/-1";
            return false;
        }
    }

    // 2. Validate every kept LUT-VQ expert projection and its companions.
    for (const LutVqTarget & tgt : lutvq_targets) {
        const ggml_tensor * t = tgt.tensor;
        const uint32_t li = tgt.li;
        const int p = tgt.part;
        const std::string base_name = "blk." + std::to_string(li) + "." + k_part_prefix[p];
        const std::string wname = base_name + ".weight";

        if (t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] != 1 ||
            t->ne[0] > std::numeric_limits<int>::max() ||
            t->ne[1] > std::numeric_limits<int>::max() ||
            t->ne[2] > std::numeric_limits<int>::max() ||
            (t->ne[0] % QK_LUCE_LUTVQ) != 0 ||
            (t->ne[0] / QK_LUCE_LUTVQ) > 65535) {
            err_out = "lutvq pre-alloc: invalid shape on " + wname;
            return false;
        }
        if (!ds4_lutvq_shape_matches_model(t, p, n_embd, n_ff_exp, n_expert)) {
            err_out = "lutvq pre-alloc: " + wname + " shape does not match model geometry";
            return false;
        }
        const int in_dim  = (int) t->ne[0];
        const int out_dim = (int) t->ne[1];
        const int n_exp   = (int) t->ne[2];
        const int n_sg    = in_dim / QK_LUCE_LUTVQ;

        const uint64_t want_scales = luce_lutvq_expected_scales_bytes(out_dim, in_dim);
        size_t total_scales_bytes = 0;
        if (want_scales == 0 || want_scales > std::numeric_limits<size_t>::max() ||
            ds4_size_mul_overflow((size_t) n_exp, (size_t) want_scales, &total_scales_bytes) ||
            ggml_nbytes(t) != total_scales_bytes) {
            err_out = "lutvq pre-alloc: invalid scales byte size on " + wname;
            return false;
        }

        size_t want_idx_bytes = 0;
        if (ds4_size_mul_overflow((size_t) n_exp, sizeof(luce_lutvq_expert_desc), &want_idx_bytes)) {
            err_out = "lutvq pre-alloc: descriptor table size overflow on " + base_name;
            return false;
        }
        const int64_t idx_tid = gguf_find_tensor(gctx, (base_name + ".lutvq_index").c_str());
        if (idx_tid < 0 || gguf_get_tensor_type(gctx, idx_tid) != GGML_TYPE_I8 ||
            gguf_get_tensor_size(gctx, idx_tid) != want_idx_bytes) {
            err_out = "lutvq pre-alloc: missing or invalid " + base_name + ".lutvq_index";
            return false;
        }
        const size_t idx_off = gguf_get_tensor_offset(gctx, idx_tid);
        if (!gguf_tensor_in_file(data_offset, idx_off, want_idx_bytes, mmap.len)) {
            err_out = "lutvq pre-alloc: " + base_name + ".lutvq_index exceeds file bounds";
            return false;
        }

        const int64_t codes_tid = gguf_find_tensor(gctx, (base_name + ".lutvq_codes").c_str());
        if (codes_tid < 0 || gguf_get_tensor_type(gctx, codes_tid) != GGML_TYPE_I8) {
            err_out = "lutvq pre-alloc: missing or invalid " + base_name + ".lutvq_codes";
            return false;
        }
        const size_t codes_off = gguf_get_tensor_offset(gctx, codes_tid);
        const size_t codes_sz  = gguf_get_tensor_size(gctx, codes_tid);
        if (!gguf_tensor_in_file(data_offset, codes_off, codes_sz, mmap.len)) {
            err_out = "lutvq pre-alloc: " + base_name + ".lutvq_codes exceeds file bounds";
            return false;
        }

        bool has_lut[3] = { false, false, false };
        const struct { const char * suffix; size_t D; } luts[3] = {
            { ".lutvq_lut_d8", 8u }, { ".lutvq_lut_d4", 4u }, { ".lutvq_lut_d2", 2u },
        };
        for (int d_idx = 0; d_idx < 3; ++d_idx) {
            const auto & lt = luts[d_idx];
            const int64_t tid = gguf_find_tensor(gctx, (base_name + lt.suffix).c_str());
            if (tid < 0) continue;
            size_t sg_entries = 0, want_sz = 0;
            if (ds4_size_mul_overflow((size_t) n_sg, (size_t) LUCE_LUTVQ_LUT_SIZE, &sg_entries) ||
                ds4_size_mul_overflow(sg_entries, lt.D, &want_sz)) {
                err_out = "lutvq pre-alloc: LUT size overflow on " + base_name + lt.suffix;
                return false;
            }
            const size_t lt_off = gguf_get_tensor_offset(gctx, tid);
            const size_t lt_sz  = gguf_get_tensor_size(gctx, tid);
            if (gguf_get_tensor_type(gctx, tid) != GGML_TYPE_I8 ||
                lt_sz != want_sz ||
                !gguf_tensor_in_file(data_offset, lt_off, lt_sz, mmap.len)) {
                err_out = "lutvq pre-alloc: invalid " + base_name + lt.suffix + " type/size/bounds";
                return false;
            }
            has_lut[d_idx] = true;
        }

        const auto * descs = reinterpret_cast<const luce_lutvq_expert_desc *>(
                file_bytes + data_offset + idx_off);
        for (int e = 0; e < n_exp; ++e) {
            const luce_lutvq_expert_desc & d = descs[e];
            if (!luce_lutvq_mode_valid(d.mode)) {
                err_out = "lutvq pre-alloc: invalid mode on " + base_name + " expert " + std::to_string(e);
                return false;
            }
            const uint64_t want_codes = luce_lutvq_expected_codes_bytes(d.mode, out_dim, in_dim);
            if (want_codes == 0 ||
                (uint64_t) d.codes_bytes != want_codes ||
                (uint64_t) d.scales_bytes != want_scales ||
                (d.codes_offset % 256u) != 0 ||
                d.codes_offset > codes_sz || want_codes > codes_sz - d.codes_offset ||
                d.rotation_id != 0 || d.flags != LUCE_LUTVQ_FLAGS_V1) {
                err_out = "lutvq pre-alloc: corrupt or unaligned descriptor on " +
                          base_name + " expert " + std::to_string(e);
                return false;
            }
            const luce_lutvq_mode_spec sp = luce_lutvq_get_mode_spec(d.mode);
            if (!has_lut[sp.d_idx]) {
                err_out = "lutvq pre-alloc: " + base_name + " expert " + std::to_string(e) +
                          " references missing D=" + std::to_string(sp.D) + " LUT";
                return false;
            }
            size_t aligned = 0;
            if (!ds4_lutvq_align256_checked((size_t) d.codes_bytes, aligned)) {
                err_out = "lutvq pre-alloc: aligned code size overflow on " + base_name;
                return false;
            }
        }
    }
    return true;
}

}  // namespace

bool register_deepseek4_moe_hybrid_mix_tables(
        const std::string & path,
        const DeepSeek4Weights & w,
        MoeHybridStorage & storage,
        std::string * err,
        bool register_cold) {
    bool has_mix_experts = false;
    for (const DeepSeek4Layer & layer : w.layers) {
        const ggml_tensor * experts[] = {
            layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps,
        };
        for (const ggml_tensor * tensor : experts) {
            has_mix_experts = has_mix_experts ||
                (tensor &&
                 (tensor->type == GGML_TYPE_Q2_1_ROCMFP2_MIX ||
                  tensor->type == GGML_TYPE_Q3_1_ROCMFP3_MIX ||
                  tensor->type == GGML_TYPE_LUCE_LUTVQ));
        }
    }
    if (!has_mix_experts) return true;

    const bool hot_only =
        storage.cold_backend_kind == MoeHybridColdBackend::None &&
        !storage.materialized_cold_experts;
    const bool gpu_owners =
        storage.cold_backend_kind == MoeHybridColdBackend::Gpu &&
        storage.materialized_cold_experts;
    if (storage.layers.size() != w.layers.size() ||
        !storage.materialized_hot_experts ||
        !(hot_only || gpu_owners)) {
        if (err) *err = "mixed expert qtypes require materialized hot experts with "
                        "either a materialized GPU cold owner or no cold owner";
        return false;
    }

    TargetLoadPlan plan;
    plan.skip_expert_tensors = true;
    if (!ds4_register_gumix_sidecar(path, plan, w, &storage)) {
        storage.unregister_mix_tensors();
        if (err) *err = "failed to register compact qtype-106 expert tensors";
        return false;
    }
    if (!ds4_register_p4mix_sidecar(path, plan, w, &storage)) {
        storage.unregister_mix_tensors();
        if (err) *err = "failed to register compact qtype-105 expert tensors";
        return false;
    }
    if (!ds4_register_lutvq_tensors(path, plan, w, &storage, register_cold)) {
        if (register_cold) {
            storage.unregister_mix_tensors();
        } else {
            for (MoeHybridLayerStorage & layer : storage.layers) {
                for (ggml_tensor * t : { layer.gate_hot, layer.up_hot, layer.down_hot, layer.gate_up_hot }) {
                    if (t && t->data && t->type == GGML_TYPE_LUCE_LUTVQ) {
                        ggml_cuda_lutvq_unregister(t->data);
                    }
                }
            }
        }
        if (err) *err = "failed to register compact qtype-108 (Lucechip LUT-VQ) expert tensors";
        return false;
    }

    std::fprintf(stderr,
                 "[deepseek4] compact mixed-expert decode tables registered\n");
    return true;
}

extern "C" bool ds4_should_keep_lutvq_signs_for_plan(
        bool load_output, bool skip_expert_tensors, bool expert_metadata_only) {
    TargetLoadPlan plan;
    plan.load_output = load_output;
    plan.skip_expert_tensors = skip_expert_tensors;
    plan.expert_metadata_only = expert_metadata_only;
    return should_keep_ds4_tensor("luce.lutvq.q256_signs", plan);
}

extern "C" bool ds4_should_upload_lutvq_signs_for_plan(
        bool load_output, bool skip_expert_tensors, bool expert_metadata_only) {
    TargetLoadPlan plan;
    plan.load_output = load_output;
    plan.skip_expert_tensors = skip_expert_tensors;
    plan.expert_metadata_only = expert_metadata_only;
    return should_upload_ds4_tensor("luce.lutvq.q256_signs", plan);
}

// Exported with C linkage purely so the unit test can reach the dmix entry rules: they live
// in the anonymous namespace above (internal linkage), which is right for the parser but
// makes them unlinkable from outside the TU. A thin forwarding wrapper keeps one definition
// of the rules rather than a second copy that could drift from what the loader enforces.
extern "C" const char * ds4_dmix_entry_reject_reason(
        uint32_t layer, uint32_t cls, uint32_t qtype, uint32_t nslices,
        uint32_t C, uint32_t K, uint8_t mode, uint32_t n_layers, bool already_covered) {
    return ds4_dmix_entry_reject_reason_impl(layer, cls, qtype, nslices, C, K, mode,
                                             n_layers, already_covered);
}


bool load_deepseek4_gguf(const std::string & path,
                          ggml_backend_t backend,
                          DeepSeek4Weights & out) {
    TargetLoadPlan plan;
    return load_deepseek4_gguf_partial(path, backend, plan, out);
}

bool load_deepseek4_gguf_partial(const std::string & path,
                                  ggml_backend_t backend,
                                  const TargetLoadPlan & plan_in,
                                  DeepSeek4Weights & out) {
    ggml_context * meta_ctx = nullptr;
    gguf_init_params gip{};
    gip.no_alloc = true;
    gip.ctx      = &meta_ctx;
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gip);
    if (!gctx) { set_last_error("gguf_init failed: " + path); return false; }

    // Validate arch
    {
        int64_t aid = gguf_find_key(gctx, "general.architecture");
        if (aid < 0) {
            set_last_error("missing general.architecture");
            gguf_free(gctx);
            if (meta_ctx) ggml_free(meta_ctx);
            return false;
        }
        const char * arch = gguf_get_val_str(gctx, aid);
        if (std::string(arch) != "deepseek4" && std::string(arch) != "deepseek41") {
            set_last_error(std::string("unexpected arch: ") + arch + " (expected deepseek4 or deepseek41)");
            gguf_free(gctx);
            if (meta_ctx) ggml_free(meta_ctx);
            return false;
        }
        out.arch = arch;
        const int64_t rid = gguf_find_key(gctx, "general.source.revision");
        out.source_revision = rid >= 0 && gguf_get_kv_type(gctx, rid) == GGUF_TYPE_STRING
            ? gguf_get_val_str(gctx, rid) : "";
    }
    const bool is_v41 = out.arch == "deepseek41";
    // Every model key is `<arch>.<name>`. Two converters write deepseek41 files:
    // llama.cpp PR #28696 uses llama.cpp names (block_count, attention.head_count,
    // ...) and antirez's DwarfStar converter uses the HF config names
    // (num_hidden_layers, num_attention_heads, ...). key() returns whichever
    // spelling the file carries, the llama.cpp one when neither does, so every
    // read and every error message below stays in one vocabulary.
    static const std::pair<const char *, const char *> kKeyAliases[] = {
        {"block_count",                          "num_hidden_layers"},
        {"embedding_length",                     "hidden_size"},
        {"context_length",                       "max_position_embeddings"},
        {"attention.head_count",                 "num_attention_heads"},
        {"attention.head_count_kv",              "num_key_value_heads"},
        {"attention.key_length",                 "head_dim"},
        {"rope.dimension_count",                 "qk_rope_head_dim"},
        {"attention.q_lora_rank",                "q_lora_rank"},
        {"attention.output_lora_rank",           "o_lora_rank"},
        {"attention.output_group_count",         "o_groups"},
        {"expert_count",                         "n_routed_experts"},
        {"expert_used_count",                    "num_experts_per_tok"},
        {"expert_shared_count",                  "n_shared_experts"},
        {"expert_feed_forward_length",           "moe_intermediate_size"},
        {"attention.sliding_window",             "sliding_window"},
        {"attention.indexer.head_count",         "index_n_heads"},
        {"attention.indexer.key_length",         "index_head_dim"},
        {"attention.indexer.top_k",              "index_topk"},
        {"hyper_connection.count",               "hc_mult"},
        {"hyper_connection.sinkhorn_iterations", "hc_sinkhorn_iters"},
        {"hyper_connection.epsilon",             "hc_eps"},
        {"rope.freq_base",                       "rope_theta"},
        {"rope.scaling.factor",                  "rope_scaling.factor"},
        {"rope.scaling.yarn_beta_fast",          "rope_scaling.beta_fast"},
        {"rope.scaling.yarn_beta_slow",          "rope_scaling.beta_slow"},
        {"rope.scaling.original_context_length", "rope_scaling.original_max_position_embeddings"},
        {"attention.compress_rope_freq_base",    "compress_rope_theta"},
        {"attention.layer_norm_rms_epsilon",     "rms_norm_eps"},
        {"expert_weights_scale",                 "routed_scaling_factor"},
        {"swiglu_clamp_exp",                     "swiglu_limit"},
        {"attention.compress_ratios",            "compress_ratios"},
        {"attention.kv_source_layers",           "kv_source_layer_ids"},
        {"attention.index_source_layers",        "index_source_layer_ids"},
        {"attention.candidate_source_layer",     "candidate_source_layer_id"},
        {"attention.candidate_topk_blocks",      "candidate_topk_blocks"},
        {"attention.candidate_block_size",       "candidate_block_size"},
    };
    const std::string P = out.arch + ".";
    auto key = [&](const char * name) -> std::string {
        std::string k = P + name;
        if (gguf_find_key(gctx, k.c_str()) >= 0) return k;
        for (const auto & a : kKeyAliases) {
            if (std::strcmp(a.first, name) != 0) continue;
            const std::string alt = P + a.second;
            if (gguf_find_key(gctx, alt.c_str()) >= 0) return alt;
        }
        return k;
    };
    auto fail = [&](const std::string & msg) {
        set_last_error(msg);
        gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    };

    // hash_layer_count is optional (V4.1 has no hash-routed layers) and so is
    // vocab_size (llama.cpp converters omit it; the token list says it).
    static const char * kRequiredU32Keys[] = {
        "block_count",
        "embedding_length",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "rope.dimension_count",
        "attention.q_lora_rank",
        "attention.output_lora_rank",
        "attention.output_group_count",
        "expert_count",
        "expert_used_count",
        "expert_shared_count",
        "expert_feed_forward_length",
        "attention.sliding_window",
        "attention.indexer.head_count",
        "attention.indexer.key_length",
        "attention.indexer.top_k",
        "hyper_connection.count",
        "hyper_connection.sinkhorn_iterations",
    };
    for (const char * name : kRequiredU32Keys) {
        if (gguf_find_key(gctx, key(name).c_str()) < 0) {
            return fail("missing required key: " + key(name));
        }
    }

    // ── Read hyperparameters ────────────────────────────────────────────
    const uint32_t n_layer        = get_u32_or(gctx, key("block_count").c_str(), 43);
    const uint32_t n_embd         = get_u32_or(gctx, key("embedding_length").c_str(), 4096);
    // llama.cpp conversions carry no vocab_size key; the token list has the size.
    uint32_t n_vocab = get_u32_or(gctx, key("vocab_size").c_str(), 0);
    if (n_vocab == 0) {
        const int64_t tokens_key = gguf_find_key(gctx, "tokenizer.ggml.tokens");
        if (tokens_key >= 0 && gguf_get_kv_type(gctx, tokens_key) == GGUF_TYPE_ARRAY) {
            const int64_t n_tokens = (int64_t) gguf_get_arr_n(gctx, tokens_key);
            if (n_tokens > 0 && n_tokens <= std::numeric_limits<int32_t>::max()) n_vocab = (uint32_t) n_tokens;
        }
    }
    const uint32_t n_head         = get_u32_or(gctx, key("attention.head_count").c_str(), 64);
    const uint32_t n_head_kv      = get_u32_or(gctx, key("attention.head_count_kv").c_str(), 1);
    const uint32_t head_dim       = get_u32_or(gctx, key("attention.key_length").c_str(), 512);
    const uint32_t n_rot          = get_u32_or(gctx, key("rope.dimension_count").c_str(), 64);
    const uint32_t n_lora_q       = get_u32_or(gctx, key("attention.q_lora_rank").c_str(), 1024);
    const uint32_t n_lora_o       = get_u32_or(gctx, key("attention.output_lora_rank").c_str(), 1024);
    const uint32_t n_out_group    = get_u32_or(gctx, key("attention.output_group_count").c_str(), 8);
    const uint32_t n_expert       = get_u32_or(gctx, key("expert_count").c_str(), 256);
    const uint32_t n_expert_used  = get_u32_or(gctx, key("expert_used_count").c_str(), 6);
    const uint32_t n_expert_shared = get_u32_or(gctx, key("expert_shared_count").c_str(), 1);
    const uint32_t n_ff_exp       = get_u32_or(gctx, key("expert_feed_forward_length").c_str(), 2048);
    // V4 routes its first layers by token hash and must say how many; V4.1
    // has no hash routing.
    if (!is_v41 && gguf_find_key(gctx, key("hash_layer_count").c_str()) < 0) {
        return fail("missing " + key("hash_layer_count"));
    }
    const uint32_t n_hash_layer   = get_u32_or(gctx, key("hash_layer_count").c_str(), 0);
    const uint32_t n_swa          = get_u32_or(gctx, key("attention.sliding_window").c_str(), 128);
    const uint32_t n_indexer_head = get_u32_or(gctx, key("attention.indexer.head_count").c_str(), 64);
    const uint32_t n_indexer_head_dim = get_u32_or(gctx, key("attention.indexer.key_length").c_str(), 128);
    const uint32_t n_indexer_top_k = get_u32_or(gctx, key("attention.indexer.top_k").c_str(), 512);
    const uint32_t n_hc           = get_u32_or(gctx, key("hyper_connection.count").c_str(), 4);
    const uint32_t n_hc_sinkhorn  = get_u32_or(gctx, key("hyper_connection.sinkhorn_iterations").c_str(), 20);

    // RoPE parameters
    const float rope_freq_base    = get_f32_or(gctx, key("rope.freq_base").c_str(), 10000.0f);
    const float rope_scale_factor = get_f32_or(gctx, key("rope.scaling.factor").c_str(), 16.0f);
    const float rope_yarn_beta_fast = get_f32_or(gctx, key("rope.scaling.yarn_beta_fast").c_str(), 32.0f);
    const float rope_yarn_beta_slow = get_f32_or(gctx, key("rope.scaling.yarn_beta_slow").c_str(), 1.0f);
    const float compress_rope_freq_base = get_f32_or(gctx, key("attention.compress_rope_freq_base").c_str(), 160000.0f);
    const uint64_t rope_orig_ctx  = get_u64_or(gctx, key("rope.scaling.original_context_length").c_str(), 65536);

    // Other parameters
    const float rms_eps           = get_f32_or(gctx, key("attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    const float hc_eps            = get_f32_or(gctx, key("hyper_connection.epsilon").c_str(), 1e-6f);
    const float expert_weight_scale = get_f32_or(gctx, key("expert_weights_scale").c_str(), 1.5f);
    const float swiglu_clamp      = get_f32_or(gctx, key("swiglu_clamp_exp").c_str(), 10.0f);

    if (n_vocab == 0) {
        return fail("no vocabulary size: need " + key("vocab_size") + " or tokenizer.ggml.tokens");
    }

    // Compression ratios from metadata (V4 may fall back to the fixed pattern;
    // V4.1's 2-vs-1 split cannot be inferred, so the array is required).
    std::vector<uint32_t> compress_ratios_meta;
    std::string compress_ratios_err;
    if (!get_u32_arr(gctx, key("attention.compress_ratios").c_str(),
                     compress_ratios_meta, &compress_ratios_err)) {
        return fail(compress_ratios_err);
    }
    std::vector<uint32_t> compress_ratios;
    if (compress_ratios_meta.size() == n_layer) {
        compress_ratios = compress_ratios_meta;
    } else if (!is_v41) {
        compress_ratios = compute_compress_ratios((int)n_layer);
    } else {
        return fail(key("attention.compress_ratios") + " must list every layer (" +
                    std::to_string(compress_ratios_meta.size()) + " of " +
                    std::to_string(n_layer) + ")");
    }
    for (size_t il = 0; il < compress_ratios.size(); ++il) {
        const uint32_t r = compress_ratios[il];
        const bool ok = is_v41 ? (r == 0 || r == 1 || r == 2) : (r == 0 || r == 4 || r == 128);
        if (!ok) {
            return fail("layer " + std::to_string(il) + " compress ratio " + std::to_string(r) +
                        " is not supported for " + out.arch);
        }
    }

    // ── V4.1 source layers, candidates, Engram constants ───────────────
    std::vector<int32_t> kv_source_ids, index_source_ids;
    std::string arr_err;
    if (!get_i32_arr(gctx, key("attention.kv_source_layers").c_str(), kv_source_ids, &arr_err) ||
        !get_i32_arr(gctx, key("attention.index_source_layers").c_str(), index_source_ids, &arr_err)) {
        return fail(arr_err);
    }
    // Each list is inferred when the file does not declare it. V4 shares no
    // compressed cache: every compressing layer is its own kv source and
    // every ratio-4 layer its own index source. V4.1 files without the lists
    // (llama.cpp PR #28696 writes none) are inferred from tensor presence.
    const bool kv_declared = gguf_find_key(gctx, key("attention.kv_source_layers").c_str()) >= 0;
    const bool index_declared = gguf_find_key(gctx, key("attention.index_source_layers").c_str()) >= 0;
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (compress_ratios[il] == 0) continue;
        bool kv_source = !is_v41, index_source = !is_v41 && compress_ratios[il] == 4;
        if (is_v41) {
            char name[96];
            std::snprintf(name, sizeof(name), "blk.%u.attn_compressor_kv.weight", il);
            kv_source = gguf_find_tensor(gctx, name) >= 0;
            std::snprintf(name, sizeof(name), "blk.%u.indexer.attn_q_b.weight", il);
            index_source = gguf_find_tensor(gctx, name) >= 0;
        }
        if (!kv_declared && kv_source) kv_source_ids.push_back((int32_t) il);
        if (!index_declared && index_source) index_source_ids.push_back((int32_t) il);
    }
    const int32_t candidate_source_layer = get_i32_or(gctx, key("attention.candidate_source_layer").c_str(), -1);
    const uint32_t candidate_topk_blocks = get_u32_or(gctx, key("attention.candidate_topk_blocks").c_str(), 0);
    const uint32_t candidate_block_size = get_u32_or(gctx, key("attention.candidate_block_size").c_str(), 0);
    if (candidate_source_layer >= 0 &&
        ((uint32_t) candidate_source_layer >= n_layer || candidate_topk_blocks == 0 || candidate_block_size == 0)) {
        return fail("candidate source layer " + std::to_string(candidate_source_layer) +
                    " needs candidate_topk_blocks and candidate_block_size > 0 and a valid layer");
    }

    DeepSeek4Weights::Engram engram;
    {
        std::string engram_err;
        if (!read_deepseek4_engram(gctx, meta_ctx, P + "engram.", n_layer, n_vocab, engram, engram_err)) {
            return fail(engram_err);
        }
        // V4.1 applies its Engram on every path: a file without it would
        // serve tokens that do not match the model.
        if (is_v41 && engram.layer_ids.empty()) {
            return fail("a deepseek41 GGUF needs its Engram metadata (" + P + "engram.*)");
        }
    }

    const uint32_t kMissingSpecial = 0xFFFFFFFFu;
    const uint32_t raw_eos = get_u32_or(gctx, "tokenizer.ggml.eos_token_id", kMissingSpecial);
    const uint32_t raw_eot = get_u32_or(gctx, "tokenizer.ggml.eot_token_id", kMissingSpecial);

    std::fprintf(stderr, "[deepseek4] arch=%s model: layers=%u embd=%u heads=%u head_dim=%u "
                 "lora_q=%u lora_o=%u out_groups=%u\n",
                 out.arch.c_str(), n_layer, n_embd, n_head, head_dim, n_lora_q, n_lora_o, n_out_group);
    std::fprintf(stderr, "[deepseek4] moe: experts=%u used=%u shared=%u ff=%u hash_layers=%u\n",
                 n_expert, n_expert_used, n_expert_shared, n_ff_exp, n_hash_layer);
    std::fprintf(stderr, "[deepseek4] attention: swa=%u rot=%u indexer_heads=%u top_k=%u hc=%u\n",
                 n_swa, n_rot, n_indexer_head, n_indexer_top_k, n_hc);

    // Fill output metadata
    out.n_layer         = (int)n_layer;
    out.n_embd          = (int)n_embd;
    out.n_vocab         = (int)n_vocab;
    out.n_head          = (int)n_head;
    out.n_head_kv       = (int)n_head_kv;
    out.head_dim        = (int)head_dim;
    out.n_rot           = (int)n_rot;
    out.n_out_group     = (int)n_out_group;
    out.n_lora_q        = (int)n_lora_q;
    out.n_lora_o        = (int)n_lora_o;
    out.n_expert        = (int)n_expert;
    out.n_expert_used   = (int)n_expert_used;
    out.n_expert_shared = (int)n_expert_shared;
    out.n_ff_exp        = (int)n_ff_exp;
    out.n_hash_layer    = (int)n_hash_layer;
    out.n_swa           = (int)n_swa;
    out.n_indexer_head  = (int)n_indexer_head;
    out.n_indexer_head_dim = (int)n_indexer_head_dim;
    out.n_indexer_top_k = (int)n_indexer_top_k;
    out.n_hc            = (int)n_hc;
    out.n_hc_sinkhorn_iter = (int)n_hc_sinkhorn;
    out.compress_ratios = compress_ratios;
    out.expert_weight_scale = expert_weight_scale;
    out.rope_freq_base  = rope_freq_base;
    out.rope_scale_factor = rope_scale_factor;
    out.rope_yarn_beta_fast = rope_yarn_beta_fast;
    out.rope_yarn_beta_slow = rope_yarn_beta_slow;
    out.compress_rope_freq_base = compress_rope_freq_base;
    out.rope_orig_ctx   = rope_orig_ctx;
    out.rms_eps         = rms_eps;
    out.hc_eps          = hc_eps;
    out.swiglu_clamp_exp = swiglu_clamp;
    out.eos_id          = (raw_eos == kMissingSpecial) ? -1 : (int32_t)raw_eos;
    out.eos_chat_id     = (raw_eot == kMissingSpecial) ? -1 : (int32_t)raw_eot;
    out.kv_source_layer_ids.assign(kv_source_ids.begin(), kv_source_ids.end());
    out.index_source_layer_ids.assign(index_source_ids.begin(), index_source_ids.end());
    out.candidate_source_layer = candidate_source_layer;
    out.candidate_topk_blocks  = (int) candidate_topk_blocks;
    out.candidate_block_size   = (int) candidate_block_size;
    out.engram = std::move(engram);

    // V4.1 dropped the per-head query norm, staggers the hyper-connection
    // pre-mix and normalizes the HC mixes with norm_eps (model.py hc_mixes).
    out.attn_q_head_norm = !is_v41;
    out.hc_staggered_pre = is_v41;
    // V4.1 shares each index source's top-k with the layers after it and
    // quantizes indexer queries and keys without a Hadamard rotation.
    out.shared_index_topk = is_v41;
    out.indexer_rotate = !is_v41;
    if (is_v41) out.hc_eps = rms_eps;

    {
        std::string src_err;
        if (!deepseek4_resolve_layer_sources(out, src_err)) {
            return fail("compressed cache ownership: " + src_err);
        }
    }
    if (out.shared_comp_cache) {
        std::fprintf(stderr, "[deepseek4] compress_ratios=%s kv_sources=%s (%s) index_sources=%s\n",
                     join_ints(compress_ratios).c_str(), join_ints(out.kv_source_layer_ids).c_str(),
                     kv_declared && index_declared ? "declared"
                         : kv_declared || index_declared ? "partly inferred from tensors"
                                                         : "inferred from tensors",
                     join_ints(out.index_source_layer_ids).c_str());
    }
    if (out.candidate_source_layer >= 0) {
        std::fprintf(stderr, "[deepseek4] candidates: source_layer=%d topk_blocks=%d block_size=%d\n",
                     out.candidate_source_layer, out.candidate_topk_blocks, out.candidate_block_size);
    }
    if (out.engram.present()) {
        std::fprintf(stderr, "[deepseek4] engram: layers=%s heads=%d key_len=%d max_ngram=%d rows=%s, "
                     "%zu table(s) embedded in the GGUF (not mapped)\n",
                     join_ints(out.engram.layer_ids).c_str(), out.engram.n_heads, out.engram.key_len,
                     out.engram.max_ngram, join_ints(out.engram.rows).c_str(), out.engram.tables.size());
    }

    out.layers.resize(n_layer);
    out.backend = backend;

    // ── Build load plan ─────────────────────────────────────────────────
    TargetLoadPlan plan = plan_in;
    if (plan.layer_end < 0) plan.layer_end = (int)n_layer;
    if (plan.expert_metadata_only) {
        plan.load_output = false;
        plan.skip_expert_tensors = true;
    }
    // A shard must hold the compressed rows its layers read: a layer split may
    // only cut where every reader's source is inside the same range.
    for (int il = std::max(0, plan.layer_begin); il < plan.layer_end && il < (int) n_layer; ++il) {
        const int src = deepseek4_kv_source_layer(out, il);
        if (compress_ratios[(size_t) il] > 0 && (src < plan.layer_begin || src >= plan.layer_end)) {
            return fail("layer range [" + std::to_string(plan.layer_begin) + ", " +
                        std::to_string(plan.layer_end) + ") cuts a shared compressed cache: layer " +
                        std::to_string(il) + " reads kv source layer " + std::to_string(src));
        }
    }

    // ── Collect tensors for allocation ──────────────────────────────────
    const int n_tensors = gguf_get_n_tensors(gctx);
    if (plan.load_ds4_image_bias && !plan.expert_metadata_only) {
        // Image routing needs one F32[n_expert] router bias per decoder layer.
        bool valid = plan.layer_begin == 0 && plan.layer_end == int(n_layer);
        std::vector<int> counts(size_t(n_layer), 0);
        for (int ti = 0; ti < n_tensors; ++ti) {
            const char * name = gguf_get_tensor_name(gctx, ti);
            const int layer = image_bias_layer(name);
            if (layer < 0) continue;
            if (layer >= int(n_layer)) continue;  // the MTP block's bias is not loaded
            ++counts[size_t(layer)];
            const ggml_tensor * tensor = find_tensor(meta_ctx, name);
            valid = valid && tensor && tensor->type == GGML_TYPE_F32 &&
                    tensor->ne[0] == int64_t(n_expert) && tensor->ne[1] == 1 &&
                    tensor->ne[2] == 1 && tensor->ne[3] == 1;
        }
        valid = valid && std::all_of(counts.begin(), counts.end(), [](int count) { return count == 1; });
        if (!valid) {
            set_last_error("--mmproj requires a full-range load and one F32[n_expert] image router bias per layer");
            gguf_free(gctx);
            if (meta_ctx) ggml_free(meta_ctx);
            return false;
        }
    }
    // A vision load packs the primary GPU tightly: hand file-backed source
    // pages back to the kernel as soon as each tensor has been copied.
    const bool reclaim_sources = plan.load_ds4_image_bias;
    const size_t data_offset = gguf_get_data_offset(gctx);
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    int dense_tp_mask = ds4_dense_tp_mask();
    if (dense_tp_mask != 0) {
        const char * fused_verify = std::getenv("LUCE_DS4_FUSED_VERIFY");
        if (fused_verify && fused_verify[0] &&
            std::strcmp(fused_verify, "0") != 0) {
            std::fprintf(stderr,
                "[deepseek4-dense-tp] disabling mask=%d: split-buffer dense "
                "weights are incompatible with fused verifier graph replay\n",
                dense_tp_mask);
            dense_tp_mask = 0;
        }
    }
    ggml_backend_buffer_type_t split_buft = nullptr;
    size_t split_alignment = 1;
    if (dense_tp_mask != 0 && ggml_backend_is_cuda(backend) &&
        ggml_backend_cuda_get_device_count() >= 2) {
        float strix_fraction = 0.28f;
        if (const char * value = std::getenv("LUCE_DS4_DENSE_TP_STRIX_FRACTION")) {
            const float parsed = std::strtof(value, nullptr);
            if (parsed > 0.0f && parsed < 1.0f) strix_fraction = parsed;
        }
        float tensor_split[GGML_CUDA_MAX_DEVICES] = {};
        tensor_split[0] = 1.0f - strix_fraction;
        tensor_split[1] = strix_fraction;
        split_buft = ggml_backend_cuda_split_buffer_type(0, tensor_split);
        split_alignment = ggml_backend_buft_get_alignment(split_buft);
        std::fprintf(stderr,
                     "[deepseek4-dense-tp] mask=%d row split R9700=%.3f Strix=%.3f\n",
                     dense_tp_mask, 1.0f - strix_fraction, strix_fraction);
    }

    // Cluster rank slices: whole output groups of heads, block-aligned
    // shared-expert units, or nothing (the full tensors are loaded).
    int slice_head_first = 0, slice_heads = 0, slice_group_first = 0, slice_groups = 0;
    int slice_ff_first = 0, slice_ff = 0;
    if (plan.slice_ranks > 1 && plan.slice_attention &&
        n_head % (uint32_t) plan.slice_ranks == 0 && n_out_group % (uint32_t) plan.slice_ranks == 0) {
        slice_heads = (int) n_head / plan.slice_ranks;
        slice_head_first = plan.slice_rank * slice_heads;
        slice_groups = (int) n_out_group / plan.slice_ranks;
        slice_group_first = plan.slice_rank * slice_groups;
    }
    if (plan.slice_ranks > 1 && plan.slice_shared_expert &&
        n_ff_exp % (uint32_t) plan.slice_ranks == 0 &&
        (n_ff_exp / (uint32_t) plan.slice_ranks) % 256 == 0) {
        slice_ff = (int) n_ff_exp / plan.slice_ranks;
        slice_ff_first = plan.slice_rank * slice_ff;
    }
    // A slice the quant blocks cannot follow fails the load: keeping that one
    // tensor whole would no longer match its sliced partner.
    std::string slice_error;
    const auto slice_for = [&](const char * name, const ggml_tensor * t) {
        DS4TensorSlice s;
        int layer_id = -1;
        if (!parse_block_tensor_name(name, layer_id)) return s;
        const auto ends_with = [&](const char * suffix) {
            const size_t n = std::strlen(name), m = std::strlen(suffix);
            return n >= m && std::strcmp(name + n - m, suffix) == 0;
        };
        s.full_ne0 = t->ne[0];
        s.full_ne1 = t->ne[1];
        if (slice_heads > 0 && !std::strstr(name, ".indexer.")) {
            if (ends_with(".attn_q_b.weight") && t->ne[1] == (int64_t) n_head * head_dim) {
                s.kind = DS4TensorSlice::Rows;
                s.first = (int64_t) slice_head_first * head_dim;
                s.count = (int64_t) slice_heads * head_dim;
            } else if (ends_with(".attn_sinks.weight") && t->ne[0] == (int64_t) n_head) {
                s.kind = DS4TensorSlice::Columns;
                s.first = slice_head_first;
                s.count = slice_heads;
            } else if (ends_with(".attn_output_a.weight") &&
                       t->ne[1] == (int64_t) n_lora_o * n_out_group) {
                s.kind = DS4TensorSlice::Rows;
                s.first = (int64_t) slice_group_first * n_lora_o;
                s.count = (int64_t) slice_groups * n_lora_o;
            } else if (ends_with(".attn_output_b.weight") &&
                       t->ne[0] == (int64_t) n_lora_o * n_out_group) {
                s.kind = DS4TensorSlice::Columns;
                s.first = (int64_t) slice_group_first * n_lora_o;
                s.count = (int64_t) slice_groups * n_lora_o;
            }
        }
        if (s.kind == DS4TensorSlice::None && slice_ff > 0) {
            if ((ends_with(".ffn_gate_shexp.weight") || ends_with(".ffn_up_shexp.weight")) &&
                t->ne[1] == (int64_t) n_ff_exp) {
                s.kind = DS4TensorSlice::Rows;
                s.first = slice_ff_first;
                s.count = slice_ff;
            } else if (ends_with(".ffn_down_shexp.weight") && t->ne[0] == (int64_t) n_ff_exp) {
                s.kind = DS4TensorSlice::Columns;
                s.first = slice_ff_first;
                s.count = slice_ff;
            }
        }
        if (s.kind == DS4TensorSlice::Columns && ggml_blck_size(t->type) > 1 &&
            (s.first % ggml_blck_size(t->type) != 0 || s.count % ggml_blck_size(t->type) != 0)) {
            if (slice_error.empty()) slice_error = name;
            s.kind = DS4TensorSlice::None;
        }
        return s;
    };
    size_t sliced_bytes_saved = 0;

    std::vector<DS4TensorAlloc> allocs;
    allocs.reserve(n_tensors);
    size_t total_buf_size = 0;
    size_t split_total_buf_size = 0;
    size_t tok_embd_alloc_idx = SIZE_MAX;

    for (int ti = 0; ti < n_tensors; ti++) {
        const char * tname = gguf_get_tensor_name(gctx, ti);
        if (!should_keep_ds4_tensor(tname, plan)) continue;

        ggml_tensor * t = find_tensor(meta_ctx, tname);
        if (!t) continue;

        const size_t tensor_offset = gguf_get_tensor_offset(gctx, ti);
        const bool upload_to_backend = should_upload_ds4_tensor(tname, plan);

        DS4TensorAlloc a;
        a.tensor = t;
        a.tensor_offset = tensor_offset;
        a.file_size = gguf_get_tensor_size(gctx, ti);
        a.upload_to_backend = upload_to_backend;
        a.dense_split = upload_to_backend && split_buft &&
                        should_split_ds4_dense_tensor(tname, dense_tp_mask);
        if (upload_to_backend && !a.dense_split) {
            a.slice = slice_for(tname, t);
            if (a.slice.kind != DS4TensorSlice::None) {
                const size_t full_bytes = ggml_nbytes(t);
                ds4_apply_slice_shape(t, a.slice);
                sliced_bytes_saved += full_bytes - ggml_nbytes(t);
            }
        }
        if (upload_to_backend) {
            if (a.dense_split) {
                const size_t alloc_sz = ggml_backend_buft_get_alloc_size(split_buft, t);
                size_t aligned_off = 0, next_total = 0;
                if (!align_up_size_checked(split_total_buf_size, split_alignment, &aligned_off) ||
                    ds4_size_add_overflow(aligned_off, alloc_sz, &next_total)) {
                    return fail("dense TP split GPU buffer size overflow at " + std::string(tname));
                }
                a.buffer_offset = aligned_off;
                split_total_buf_size = next_total;
            } else {
                const size_t alloc_sz = ggml_backend_buft_get_alloc_size(buft, t);
                size_t aligned_off = 0, next_total = 0;
                if (!align_up_size_checked(total_buf_size, alignment, &aligned_off) ||
                    ds4_size_add_overflow(aligned_off, alloc_sz, &next_total)) {
                    return fail("GPU buffer size overflow at " + std::string(tname));
                }
                a.buffer_offset = aligned_off;
                total_buf_size = next_total;
            }
        }
        allocs.push_back(a);
        if (std::strcmp(tname, "token_embd.weight") == 0) {
            tok_embd_alloc_idx = allocs.size() - 1;
        }
    }

    if (!slice_error.empty()) {
        set_last_error("cluster slice of " + slice_error + " is not aligned to its quant blocks; " +
                       "this model cannot be sliced over " + std::to_string(plan.slice_ranks) + " ranks");
        gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }

    // ── Memory-map the file and validate all tensor bounds & LUT-VQ companions
    //    BEFORE allocating any GPU buffers ──────────────────────────────────
    DS4Mmap mmap;
    std::string mmap_err;
    if (!mmap.open_ro(path, mmap_err)) {
        return fail("mmap: " + mmap_err);
    }
    for (auto & a : allocs) {
        if (!gguf_tensor_in_file(data_offset, a.tensor_offset, a.file_size, mmap.len)) {
            set_last_error(gguf_bounds_error("deepseek4 GGUF",
                                             ggml_get_name(a.tensor),
                                             ggml_type_name(a.tensor->type),
                                             data_offset,
                                             a.tensor_offset,
                                             a.file_size,
                                             mmap.len));
            mmap.close_map();
            gguf_free(gctx);
            ggml_free(meta_ctx);
            return false;
        }
        a.file_offset = data_offset + a.tensor_offset;
    }
    {
        std::string lutvq_err;
        if (!ds4_validate_lutvq_file_prealloc(
                gctx, allocs, mmap, data_offset, n_layer, n_embd, n_ff_exp, n_expert,
                lutvq_err)) {
            mmap.close_map();
            return fail(lutvq_err);
        }
    }

    // ── Allocate GPU buffer ─────────────────────────────────────────────
    ggml_backend_buffer_t buf = nullptr;
    ggml_backend_buffer_t split_buf = nullptr;
    if (total_buf_size > 0) {
        buf = ggml_backend_alloc_buffer(backend, total_buf_size);
        if (!buf) {
            set_last_error("failed to allocate GPU buffer (" + std::to_string(total_buf_size) + " bytes)");
            mmap.close_map();
            gguf_free(gctx);
            if (meta_ctx) ggml_free(meta_ctx);
            return false;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    if (split_total_buf_size > 0) {
        split_buf = ggml_backend_buft_alloc_buffer(
            split_buft, split_total_buf_size);
        if (!split_buf) {
            set_last_error("failed to allocate dense TP split buffer (" +
                           std::to_string(split_total_buf_size) + " bytes)");
            mmap.close_map();
            if (buf) ggml_backend_buffer_free(buf);
            gguf_free(gctx);
            if (meta_ctx) ggml_free(meta_ctx);
            return false;
        }
        ggml_backend_buffer_set_usage(
            split_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }

    // ── Assign tensors from meta_ctx to the backend buffer ──────────────
    // Use ggml_backend_tensor_alloc to properly set the buffer association.
    char * buf_base = buf ? (char *)ggml_backend_buffer_get_base(buf) : nullptr;
    char * split_buf_base = split_buf
        ? (char *)ggml_backend_buffer_get_base(split_buf) : nullptr;
    for (auto & a : allocs) {
        if (!a.upload_to_backend) continue;
        ggml_backend_buffer_t tensor_buf = a.dense_split ? split_buf : buf;
        char * tensor_base = a.dense_split ? split_buf_base : buf_base;
        if (!tensor_buf ||
            ggml_backend_tensor_alloc(tensor_buf, a.tensor,
                                      tensor_base + a.buffer_offset) !=
                GGML_STATUS_SUCCESS) {
            set_last_error("ggml_backend_tensor_alloc failed");
            mmap.close_map();
            if (split_buf) ggml_backend_buffer_free(split_buf);
            if (buf) ggml_backend_buffer_free(buf);
            gguf_free(gctx);
            ggml_free(meta_ctx);
            return false;
        }
    }

    // Tensors in one plain buffer are read from the file on several threads
    // (tensor_file_reader.h). A split tensor has no single base address: its
    // rows go through the split buffer, which distributes them to each GPU.
    TensorFileReader reader;
    const bool read_file = reader.open(path);
    std::vector<TensorFileSpan> spans;
#if defined(__linux__) && (defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP))
    std::vector<uint8_t> upload_scratch;
#endif
    for (auto & a : allocs) {
        if (!a.upload_to_backend) continue;
        if (a.slice.kind != DS4TensorSlice::None) {
            // A rank slice: its rows are one contiguous range of the file;
            // its columns are a range of every row, gathered on the host.
            const uint8_t * full = (const uint8_t *) mmap.addr + a.file_offset;
            const size_t full_row = ggml_row_size(a.tensor->type, a.slice.full_ne0);
            if (a.slice.kind == DS4TensorSlice::Rows) {
                ggml_backend_tensor_set(a.tensor, full + (size_t) a.slice.first * full_row, 0,
                                        ggml_nbytes(a.tensor));
            } else {
                const size_t row = ggml_row_size(a.tensor->type, a.slice.count);
                const size_t skip = ggml_row_size(a.tensor->type, a.slice.first);
                const int64_t rows = a.slice.full_ne1 * a.tensor->ne[2] * a.tensor->ne[3];
                std::vector<uint8_t> gathered((size_t) rows * row);
                for (int64_t r = 0; r < rows; ++r) {
                    std::memcpy(gathered.data() + (size_t) r * row,
                                full + (size_t) r * full_row + skip, row);
                }
                ggml_backend_tensor_set(a.tensor, gathered.data(), 0, gathered.size());
            }
            continue;
        }
        if (read_file && !a.dense_split) {
            spans.push_back({a.tensor, 0, a.file_offset, a.file_size});
            continue;
        }
        const void * src_data = (const char *)mmap.addr + a.file_offset;
#if defined(__linux__) && (defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP))
        if (reclaim_sources && !a.dense_split && ggml_backend_is_cuda(backend) &&
            !ggml_backend_cuda_buffer_is_managed(buf)) {
            // HIP may pin pageable upload sources. Keep file-backed pages
            // out of that path so completed-source cache advice can act.
            if (!upload_copied_file_chunks(mmap.addr, mmap.len, a.file_offset,
                    a.file_size, upload_scratch,
                    [&](const uint8_t * bytes, size_t offset, size_t count) {
                        ggml_backend_tensor_set(a.tensor, bytes, offset, count);
                    })) {
                set_last_error("invalid dense staged-upload source range");
                mmap.close_map();
                if (split_buf) ggml_backend_buffer_free(split_buf);
                if (buf) ggml_backend_buffer_free(buf);
                gguf_free(gctx);
                ggml_free(meta_ctx);
                return false;
            }
        } else
#endif
        {
            ggml_backend_tensor_set(a.tensor, src_data, 0, a.file_size);
        }
#if defined(__linux__)
        // set_tensor has completed its source copy, including split buffers.
        if (reclaim_sources) {
            reclaim_copied_file_source(mmap.addr, mmap.len, src_data, a.file_size,
                                       mmap.fd, ggml_get_name(a.tensor));
        }
#endif
    }
    std::string read_err;
    const bool read_ok = spans.empty() || reader.load(spans, &read_err);
    // Writes into a managed buffer come from the host: make them visible to
    // the device before its first graph.
    if (!spans.empty()) ggml_backend_synchronize(backend);
#if defined(__linux__)
    // Buffered reads (including direct reads the file system refused) left
    // the file's pages cached, as the mapped copies did: release them the
    // same way.
    if (read_ok && reclaim_sources && !reader.reads_bypassed_cache()) {
        for (const TensorFileSpan & sp : spans) {
            reclaim_copied_file_source(mmap.addr, mmap.len, (const char *)mmap.addr + sp.file_offset,
                                       sp.size, mmap.fd, ggml_get_name(sp.tensor));
        }
    }
#endif
    if (!read_ok) {
        set_last_error(read_err);
        mmap.close_map();
        if (split_buf) ggml_backend_buffer_free(split_buf);
        if (buf) ggml_backend_buffer_free(buf);
        gguf_free(gctx);
        ggml_free(meta_ctx);
        return false;
    }
    mmap.close_map();

    // ── Set up CPU embedder ─────────────────────────────────────────────
    // The embedder is set up using the mmap data directly (like gemma4).
    // For now, we use an owned copy of the token embedding table bytes.
    if (tok_embd_alloc_idx != SIZE_MAX) {
        const auto & a = allocs[tok_embd_alloc_idx];
        out.embedder.tok_embd_owned.resize(a.file_size);
        // Re-read from mmap (already closed). Use the GPU tensor instead:
        // Actually, we need the raw bytes for dequantization. Reopen mmap briefly.
        DS4Mmap emb_mmap;
        std::string emb_err;
        if (emb_mmap.open_ro(path, emb_err)) {
            std::memcpy(out.embedder.tok_embd_owned.data(),
                        (const char *)emb_mmap.addr + a.file_offset, a.file_size);
#if defined(__linux__)
            if (reclaim_sources) {
                reclaim_copied_file_source(emb_mmap.addr, emb_mmap.len,
                    (const char *)emb_mmap.addr + a.file_offset, a.file_size,
                    emb_mmap.fd, "token_embd.weight");
            }
#endif
            emb_mmap.close_map();
        } else {
            set_last_error("embedder mmap: " + emb_err);
            if (split_buf) ggml_backend_buffer_free(split_buf);
            if (buf) ggml_backend_buffer_free(buf);
            gguf_free(gctx);
            ggml_free(meta_ctx);
            return false;
        }
        out.embedder.tok_embd_bytes = out.embedder.tok_embd_owned.data();
        out.embedder.tok_embd_type  = a.tensor->type;
        out.embedder.n_embd         = n_embd;
        out.embedder.n_vocab        = (int64_t)n_vocab;
        out.embedder.row_bytes      = a.file_size / (size_t)n_vocab;
    }

    if (slice_heads > 0 || slice_ff > 0) {
        out.cluster_heads_local = slice_heads;
        out.cluster_shexp_ff_local = slice_ff;
        std::fprintf(stderr, "[deepseek4-cluster] rank %d/%d dense slices: heads %d..%d of %u, "
                     "shared expert units %d..%d of %u (%.2f GiB not loaded)\n",
                     plan.slice_rank, plan.slice_ranks, slice_head_first,
                     slice_head_first + slice_heads - 1, n_head, slice_ff_first,
                     slice_ff_first + slice_ff - 1, n_ff_exp,
                     sliced_bytes_saved / 1073741824.0);
    }

    // ── Bind tensors to weight struct fields ────────────────────────────
    for (auto & a : allocs) {
        const char * name = ggml_get_name(a.tensor);

        const int image_layer = image_bias_layer(name);
        if (plan.load_ds4_image_bias && image_layer >= 0 && image_layer < int(n_layer)) {
            out.layers[size_t(image_layer)].ffn_gate_bias_vl = a.tensor;
            continue;
        }

        // Global tensors
        if (std::strcmp(name, "token_embd.weight") == 0) { out.tok_embd = a.tensor; continue; }
        if (std::strcmp(name, "output_norm.weight") == 0) { out.out_norm = a.tensor; continue; }
        if (std::strcmp(name, "output.weight") == 0) { out.output = a.tensor; continue; }
        if (std::strcmp(name, "output_hc_base.weight") == 0) { out.output_hc_base = a.tensor; continue; }
        if (std::strcmp(name, "output_hc_fn.weight") == 0) { out.output_hc_fn = a.tensor; continue; }
        if (std::strcmp(name, "output_hc_scale.weight") == 0) { out.output_hc_scale = a.tensor; continue; }
        if (std::strcmp(name, "luce.lutvq.q256_signs") == 0)  { out.lutvq_q256_signs = a.tensor; continue; }

        // Per-layer tensors
        int il = -1;
        if (!parse_block_tensor_name(name, il) || il < 0 || il >= (int)n_layer) continue;
        DeepSeek4Layer & L = out.layers[il];

        // Find the suffix after "blk.<il>."
        const char * p = name;
        while (*p && *p != '.') p++;  // skip "blk"
        if (*p == '.') p++;           // skip first '.'
        while (*p && *p != '.') p++;  // skip layer number
        if (*p == '.') p++;           // skip second '.'
        const std::string suffix(p);

        // Attention
        if (suffix == "attn_norm.weight")          { L.attn_norm = a.tensor; continue; }
        if (suffix == "attn_q_a.weight")           { L.attn_q_a = a.tensor; continue; }
        if (suffix == "attn_q_a_norm.weight")      { L.attn_q_a_norm = a.tensor; continue; }
        if (suffix == "attn_q_b.weight")           { L.attn_q_b = a.tensor; continue; }
        if (suffix == "attn_kv.weight")            { L.attn_kv = a.tensor; continue; }
        if (suffix == "attn_kv_a_norm.weight")     { L.attn_kv_a_norm = a.tensor; continue; }
        if (suffix == "attn_sinks.weight")         { L.attn_sinks = a.tensor; continue; }
        if (suffix == "attn_output_a.weight")      { L.attn_output_a = a.tensor; continue; }
        if (suffix == "attn_output_b.weight")      { L.attn_output_b = a.tensor; continue; }

        // Compressor
        if (suffix == "attn_compressor_ape.weight")  { L.attn_compressor_ape = a.tensor; continue; }
        if (suffix == "attn_compressor_kv.weight")   { L.attn_compressor_kv = a.tensor; continue; }
        if (suffix == "attn_compressor_gate.weight") { L.attn_compressor_gate = a.tensor; continue; }
        if (suffix == "attn_compressor_norm.weight") { L.attn_compressor_norm = a.tensor; continue; }

        // Indexer
        if (suffix == "indexer.attn_q_b.weight")     { L.indexer_attn_q_b = a.tensor; continue; }
        if (suffix == "indexer.proj.weight")          { L.indexer_proj = a.tensor; continue; }
        if (suffix == "indexer_compressor_ape.weight")  { L.indexer_compressor_ape = a.tensor; continue; }
        if (suffix == "indexer_compressor_kv.weight")   { L.indexer_compressor_kv = a.tensor; continue; }
        if (suffix == "indexer_compressor_gate.weight") { L.indexer_compressor_gate = a.tensor; continue; }
        if (suffix == "indexer_compressor_norm.weight") { L.indexer_compressor_norm = a.tensor; continue; }
        // V4.1 index keys from the latent (kv source layers that are index sources)
        if (suffix == "indexer.attn_k.weight")        { L.indexer_k = a.tensor; continue; }
        if (suffix == "indexer.k_norm.weight")        { L.indexer_k_norm = a.tensor; continue; }

        // Engram (V4.1 engram layers; engram_embd is filtered out above).
        // llama.cpp PR #28696 names first, DwarfStar names second.
        if (suffix == "engram_q.weight"   || suffix == "engram_q_norm.weight") { L.engram_q = a.tensor; continue; }
        if (suffix == "engram_k.weight"   || suffix == "engram_k_norm.weight") { L.engram_k = a.tensor; continue; }
        if (suffix == "engram_wkv.weight" || suffix == "engram_kv.weight")     { L.engram_wkv = a.tensor; continue; }

        // HC attention
        if (suffix == "hc_attn_fn.weight")         { L.hc_attn_fn = a.tensor; continue; }
        if (suffix == "hc_attn_scale.weight")      { L.hc_attn_scale = a.tensor; continue; }
        if (suffix == "hc_attn_base.weight")       { L.hc_attn_base = a.tensor; continue; }

        // FFN
        if (suffix == "ffn_norm.weight")           { L.ffn_norm = a.tensor; continue; }
        if (suffix == "ffn_gate_inp.weight")       { L.ffn_gate_inp = a.tensor; continue; }
        if (suffix == "exp_probs_b.bias")          { L.ffn_exp_probs_b = a.tensor; continue; }
        if (suffix == "ffn_gate_tid2eid.weight")   { L.ffn_gate_tid2eid = a.tensor; continue; }
        {
            uint32_t exp_li = 0;
            int exp_part = -1;
            if (ds4_parse_canonical_lutvq_weight_name(name, n_layer, &exp_li, &exp_part) &&
                exp_li == (uint32_t) il) {
                if (exp_part == 0) { L.ffn_gate_exps = a.tensor; continue; }
                if (exp_part == 1) { L.ffn_up_exps   = a.tensor; continue; }
                if (exp_part == 2) { L.ffn_down_exps = a.tensor; continue; }
            }
        }
        {
            uint32_t comp_li = 0;
            int lutvq_part = -1, lutvq_role = -1;
            if (ds4_parse_canonical_lutvq_companion_name(
                    name, n_layer, &comp_li, &lutvq_part, &lutvq_role) &&
                comp_li == (uint32_t) il) {
                switch (lutvq_role) {
                    case 0: L.lutvq[lutvq_part].codes  = a.tensor; continue;
                    case 1: L.lutvq[lutvq_part].index  = a.tensor; continue;
                    case 2: L.lutvq[lutvq_part].lut_d8 = a.tensor; continue;
                    case 3: L.lutvq[lutvq_part].lut_d4 = a.tensor; continue;
                    case 4: L.lutvq[lutvq_part].lut_d2 = a.tensor; continue;
                    default: break;
                }
            }
        }
        if (suffix == "ffn_gate_shexp.weight")     { L.ffn_gate_shexp = a.tensor; continue; }
        if (suffix == "ffn_up_shexp.weight")       { L.ffn_up_shexp = a.tensor; continue; }
        if (suffix == "ffn_down_shexp.weight")     { L.ffn_down_shexp = a.tensor; continue; }

        // HC FFN
        if (suffix == "hc_ffn_fn.weight")          { L.hc_ffn_fn = a.tensor; continue; }
        if (suffix == "hc_ffn_scale.weight")       { L.hc_ffn_scale = a.tensor; continue; }
        if (suffix == "hc_ffn_base.weight")        { L.hc_ffn_base = a.tensor; continue; }
    }

    out.ctx = meta_ctx;
    out.buf = buf;
    out.dense_split_buf = split_buf;
    gguf_free(gctx);
    // Note: meta_ctx is now owned by out.ctx — do NOT free it here.

    // Populate exact per-expert LUT-VQ byte sizes and replicated LUT/sign overhead
    // from `lutvq_index` before hybrid placement or image admission runs.
    if (!ds4_populate_lutvq_memory_metadata(path, out)) {
        std::fprintf(stderr, "[deepseek4] qtype-108 (Lucechip LUT-VQ) metadata validation failed for %s\n",
                     path.c_str());
        free_deepseek4_weights(out);
        return false;
    }

    // Register mixed-expert decode tables after tensor data pointers are final.
    // A missing or invalid table makes the corresponding qtype undecodable, so
    // fail the load here instead of crashing on the first request.
    // Dense (attention) mix-qtype tensors first: a dense failure unwinds before any MoE
    // entries exist, keeping the teardown order the reverse of registration.
    if (!ds4_register_dmix_sidecar(path, out)) {
        std::fprintf(stderr, "[deepseek4] dense mix-qtype sidecar registration failed "
                     "for %s\n", path.c_str());
        free_deepseek4_weights(out);
        return false;
    }

    if (!ds4_register_gumix_sidecar(path, plan, out)) {
        std::fprintf(stderr, "[deepseek4] qtype-106 sidecar registration failed "
                     "for %s\n", path.c_str());
        free_deepseek4_weights(out);
        return false;
    }

    if (!ds4_register_p4mix_sidecar(path, plan, out)) {
        std::fprintf(stderr, "[deepseek4] qtype-105 sidecar registration failed for %s\n",
                     path.c_str());
        // out.ctx / out.buf are already live at this point. Release them (and any
        // remaining registry entries) so the failed load leaves `out` empty —
        // otherwise load_model()'s fallback to init_hybrid_model() reuses the same
        // DeepSeek4Weights and overwrites out.ctx/out.buf, permanently leaking the
        // context + GPU buffer allocated above. free_deepseek4_weights is safe to
        // call here (it null-checks and its qtype-105 unregister loop is a no-op
        // for the entries the sidecar path already unwound).
        free_deepseek4_weights(out);
        return false;
    }

    if (!ds4_register_lutvq_tensors(path, plan, out)) {
        std::fprintf(stderr, "[deepseek4] qtype-108 (Lucechip LUT-VQ) registration failed for %s\n",
                     path.c_str());
        free_deepseek4_weights(out);
        return false;
    }

    std::fprintf(stderr, "[deepseek4] loaded %zu tensors, %.1f MB GPU buffer, %.1f MB dense TP split%s\n",
                 allocs.size(), (double)total_buf_size / (1024.0 * 1024.0),
                 (double)split_total_buf_size / (1024.0 * 1024.0),
                 plan.expert_metadata_only ? " [expert-metadata-only]" : "");
    return true;
}

namespace {

static MoeHybridColdBackend ds4_cold_backend_from_env() {
    const char * value = std::getenv("LUCE_MOE_COLD_BACKEND");
    if (!value || !value[0]) return MoeHybridColdBackend::Cpu;
    if (std::strcmp(value, "gpu") == 0 || std::strcmp(value, "hip") == 0 ||
        std::strcmp(value, "rocm") == 0) {
        return MoeHybridColdBackend::Gpu;
    }
    return MoeHybridColdBackend::Cpu;
}

static MoeHybridConfig make_ds4_moe_hybrid_config(const DeepSeek4Weights & w) {
    MoeHybridConfig cfg;
    cfg.mixed_mmq_policy = w.mixed_mmq_policy;
    cfg.n_embd = w.n_embd;
    cfg.n_expert = w.n_expert;
    cfg.n_expert_used = w.n_expert_used;
    cfg.n_ff_exp = w.n_ff_exp;
    cfg.n_ff_shexp = w.n_ff_exp;
    cfg.n_layer = w.n_layer;
    cfg.first_moe_layer = 0;
    cfg.cold_expert_backend = ds4_cold_backend_from_env();
    return cfg;
}

static MoeLayerDesc make_ds4_moe_layer_desc(const DeepSeek4Layer & L) {
    MoeLayerDesc desc;
    desc.ffn_gate_exps = L.ffn_gate_exps;
    desc.ffn_up_exps = L.ffn_up_exps;
    desc.ffn_down_exps = L.ffn_down_exps;
    desc.ffn_gate_up_exps = nullptr;
    desc.ffn_gate_shexp = L.ffn_gate_shexp;
    desc.ffn_up_shexp = L.ffn_up_shexp;
    desc.ffn_down_shexp = L.ffn_down_shexp;
    desc.ffn_gate_inp_shexp = nullptr;
    return desc;
}

static std::vector<MoeLayerDesc> make_ds4_moe_layer_descs(const DeepSeek4Weights & w) {
    std::vector<MoeLayerDesc> descs((size_t) w.n_layer);
    for (int il = 0; il < w.n_layer; ++il) descs[(size_t) il] = make_ds4_moe_layer_desc(w.layers[(size_t) il]);
    return descs;
}

}  // namespace

bool build_deepseek4_moe_hybrid_storage_from_file(
        const std::string & path,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const MoeHybridPlacement & placement,
        const MoeHybridConfig * cfg_override,
        MoeHybridStorage & out,
        std::string * err) {
    ggml_context * expert_meta = nullptr;
    gguf_init_params gip{};
    gip.no_alloc = true;
    gip.ctx = &expert_meta;
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gip);
    if (!gctx) {
        if (err) *err = "failed to re-open GGUF for expert loading";
        return false;
    }

    DS4Mmap mmap;
    std::string mmap_err;
    if (!mmap.open_ro(path, mmap_err)) {
        gguf_free(gctx);
        if (expert_meta) ggml_free(expert_meta);
        if (err) *err = mmap_err;
        return false;
    }

    const size_t data_start = gguf_get_data_offset(gctx);
    const auto * file_bytes = static_cast<const uint8_t *>(mmap.addr);
    std::vector<LayerExpertFileData> layer_file_data((size_t)w.n_layer);
    bool bad_bounds = false;
    std::string bounds_err;

    for (int il = 0; il < w.n_layer; ++il) {
        char name[128];
        auto find_tensor_data = [&](const char * suffix) -> ExpertTensorFileData {
            std::snprintf(name, sizeof(name), "blk.%d.%s.weight", il, suffix);
            int64_t tid = gguf_find_tensor(gctx, name);
            if (tid < 0) return {};
            const size_t tensor_off = gguf_get_tensor_offset(gctx, tid);
            const size_t sz = gguf_get_tensor_size(gctx, tid);
            if (!gguf_tensor_in_file(data_start, tensor_off, sz, mmap.len)) {
                bad_bounds = true;
                bounds_err = gguf_bounds_error("deepseek4 expert GGUF", name,
                                               ggml_type_name(gguf_get_tensor_type(gctx, tid)),
                                               data_start, tensor_off, sz, mmap.len);
                return {};
            }
            const size_t off = data_start + tensor_off;
            return { file_bytes + off, sz };
        };

        layer_file_data[(size_t)il].gate_exps = find_tensor_data("ffn_gate_exps");
        layer_file_data[(size_t)il].up_exps = find_tensor_data("ffn_up_exps");
        layer_file_data[(size_t)il].down_exps = find_tensor_data("ffn_down_exps");
        if (bad_bounds) {
            mmap.close_map();
            gguf_free(gctx);
            if (expert_meta) ggml_free(expert_meta);
            if (err) *err = bounds_err;
            return false;
        }
    }

    const std::vector<MoeLayerDesc> layer_descs = make_ds4_moe_layer_descs(w);

    const MoeHybridConfig cfg = cfg_override ? *cfg_override : make_ds4_moe_hybrid_config(w);
    const bool ok = build_moe_hybrid_storage_from_file(
        cfg, backend, placement, layer_descs, layer_file_data, out, err);

    mmap.close_map();
    gguf_free(gctx);
    if (expert_meta) ggml_free(expert_meta);
    return ok;
}

bool build_deepseek4_moe_hybrid_storage_from_file_with_mmap(
        const std::string & path,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const MoeHybridPlacement & placement,
        const MoeHybridConfig * cfg_override,
        MoeHybridStorage & out,
        std::string * err,
        ggml_backend_t cold_gpu_backend) {
    ggml_context * expert_meta = nullptr;
    gguf_init_params gip{};
    gip.no_alloc = true;
    gip.ctx = &expert_meta;
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gip);
    if (!gctx) {
        if (err) *err = "failed to re-open GGUF for expert loading";
        return false;
    }

    DS4Mmap mmap;
    std::string mmap_err;
    if (!mmap.open_ro(path, mmap_err)) {
        gguf_free(gctx);
        if (expert_meta) ggml_free(expert_meta);
        if (err) *err = mmap_err;
        return false;
    }
#if !defined(__linux__)
    mmap.close_fd();
#endif

    const size_t data_start = gguf_get_data_offset(gctx);
    const auto * file_bytes = static_cast<const uint8_t *>(mmap.addr);
    std::vector<LayerExpertFileData> layer_file_data((size_t)w.n_layer);
    bool bad_bounds = false;
    std::string bounds_err;

    for (int il = 0; il < w.n_layer; ++il) {
        char name[128];
        auto find_tensor_data = [&](const char * suffix) -> ExpertTensorFileData {
            std::snprintf(name, sizeof(name), "blk.%d.%s.weight", il, suffix);
            int64_t tid = gguf_find_tensor(gctx, name);
            if (tid < 0) return {};
            const size_t tensor_off = gguf_get_tensor_offset(gctx, tid);
            const size_t sz = gguf_get_tensor_size(gctx, tid);
            if (!gguf_tensor_in_file(data_start, tensor_off, sz, mmap.len)) {
                bad_bounds = true;
                bounds_err = gguf_bounds_error("deepseek4 expert GGUF", name,
                                               ggml_type_name(gguf_get_tensor_type(gctx, tid)),
                                               data_start, tensor_off, sz, mmap.len);
                return {};
            }
            const size_t off = data_start + tensor_off;
            return { file_bytes + off, sz };
        };

        layer_file_data[(size_t)il].gate_exps = find_tensor_data("ffn_gate_exps");
        layer_file_data[(size_t)il].up_exps = find_tensor_data("ffn_up_exps");
        layer_file_data[(size_t)il].down_exps = find_tensor_data("ffn_down_exps");
        if (bad_bounds) {
            mmap.close_map();
            gguf_free(gctx);
            if (expert_meta) ggml_free(expert_meta);
            if (err) *err = bounds_err;
            return false;
        }
    }

    const std::vector<MoeLayerDesc> layer_descs = make_ds4_moe_layer_descs(w);

    const MoeHybridConfig cfg = cfg_override ? *cfg_override : make_ds4_moe_hybrid_config(w);
    TensorFileReader reader;
    const bool read_file = reader.open(path);
    int advice_fd = -1;
#if defined(__linux__)
    advice_fd = ds4_image_capable(w) ? mmap.fd : -1;
#endif
    const bool ok = build_moe_hybrid_storage_from_file_with_mmap(
        cfg, backend, placement, layer_descs, layer_file_data,
        mmap.addr, mmap.len, out, err, 0, cold_gpu_backend, advice_fd,
        read_file ? &reader : nullptr);
    // Advice borrows the original fd only while construction is in progress.
    mmap.close_fd();

    if (!ok) {
        mmap.close_map();
    } else {
        mmap.addr = nullptr;
        mmap.len = 0;
    }
    gguf_free(gctx);
    if (expert_meta) ggml_free(expert_meta);
    return ok;
}

bool rematerialize_deepseek4_moe_hybrid_hot_experts(
        const std::string & path,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        MoeHybridStorage & storage,
        std::string * err) {
    const std::vector<MoeLayerDesc> layer_descs = make_ds4_moe_layer_descs(w);
    TensorFileReader reader;
    const bool read_file = reader.open(path);
    return rematerialize_moe_hybrid_hot_experts(backend, layer_descs, storage, err,
                                                read_file ? &reader : nullptr);
}

bool build_deepseek4_moe_hybrid_storage_from_file(
        const std::string & path,
        ggml_backend_t backend,
        const DeepSeek4Weights & w,
        const MoeHybridPlacement & placement,
        MoeHybridStorage & out,
        std::string * err) {
    return build_deepseek4_moe_hybrid_storage_from_file(
        path, backend, w, placement, nullptr, out, err);
}

void free_deepseek4_weights(DeepSeek4Weights & w) {
    deepseek4_release_runtime_graphs(w);
    w.lora.reset();
    // Drop expert registry entries before their GPU buffers. Otherwise reloads can
    // resolve a reused device address to stale decode tables.
    for (auto & L : w.layers) {
        ggml_tensor * const experts[] = {
            L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
        };
        for (ggml_tensor * t : experts) {
            if (!t || !t->data) continue;
            if (t->type == GGML_TYPE_Q3_1_ROCMFP3_MIX) {
                ggml_cuda_rocmfp3_mix_unregister(t->data);
            } else if (t->type == GGML_TYPE_Q2_1_ROCMFP2_MIX) {
                ggml_cuda_rocmfp2_mix_unregister(t->data);
            } else if (t->type == GGML_TYPE_LUCE_LUTVQ) {
                ggml_cuda_lutvq_unregister(t->data);
            }
        }
    }
    // And the DENSE mix tensors. ds4_register_dmix_sidecar registers up to five attention
    // classes per layer through the same two registries, but they were never torn down: the
    // expert loops above key off the ffn_* members and cannot reach attn_q_a/q_b/kv/
    // output_a/output_b. Every load/free cycle therefore leaked their device-side codebooks
    // and left registry ranges pointing at released buffers -- and a later allocation landing
    // on one of those addresses resolves to the stale side data rather than failing. The
    // dispatch is by TENSOR TYPE, not by class, because a dense artifact may mix 105 and 106
    // across classes; the sidecar records a qtype per entry precisely so it can.
    for (auto & L : w.layers) {
        for (uint32_t c = 0; c < DS4_DMIX_CLASSES; ++c) {
            ggml_tensor * t = ds4_dmix_class_tensor(L, c);
            if (!t || !t->data) {
                continue;
            }
            if (t->type == GGML_TYPE_Q3_1_ROCMFP3_MIX) {
                ggml_cuda_rocmfp3_mix_unregister(t->data);
            } else if (t->type == GGML_TYPE_Q2_1_ROCMFP2_MIX) {
                ggml_cuda_rocmfp2_mix_unregister(t->data);
            } else if (t->type == GGML_TYPE_LUCE_LUTVQ) {
                ggml_cuda_lutvq_unregister(t->data);
            }
        }
    }
    if (w.ctx) { ggml_free(w.ctx); w.ctx = nullptr; }
    if (w.dense_split_buf) {
        ggml_backend_buffer_free(w.dense_split_buf);
        w.dense_split_buf = nullptr;
    }
    if (w.buf) { ggml_backend_buffer_free(w.buf); w.buf = nullptr; }
    if (w.routing_buf) { ggml_backend_buffer_free(w.routing_buf); w.routing_buf = nullptr; }
    if (w.routing_ctx) { ggml_free(w.routing_ctx); w.routing_ctx = nullptr; }
    w.layers.clear();
    w.selection_bias_host.clear();
    w.embedder.tok_embd_owned.clear();
    w.embedder.tok_embd_bytes = nullptr;
    w.moe_hybrid = false;
}

std::unordered_map<std::string, const ggml_tensor *> build_deepseek4_lora_target_map(
        const DeepSeek4Weights & w,
        int layer_begin,
        int layer_end,
        bool include_output) {
    std::unordered_map<std::string, const ggml_tensor *> map;
    auto reg = [&](const std::string & name, const ggml_tensor * t) {
        if (t) map.emplace(name, t);
    };

    if (include_output) {
        reg("output.weight", w.output);
    }

    const int n_layers = (int)w.layers.size();
    const int lo = std::max(0, layer_begin);
    const int hi = (layer_end < 0) ? n_layers : std::min(layer_end, n_layers);
    for (int i = lo; i < hi; ++i) {
        const DeepSeek4Layer & L = w.layers[(size_t)i];
        const std::string p = "blk." + std::to_string(i) + ".";

        // MLA attention projections
        reg(p + "attn_q_a.weight", L.attn_q_a);
        reg(p + "attn_q_b.weight", L.attn_q_b);
        reg(p + "attn_kv.weight", L.attn_kv);
        reg(p + "attn_output_a.weight", L.attn_output_a);
        reg(p + "attn_output_b.weight", L.attn_output_b);

        // Learned KV compressor projections
        reg(p + "attn_compressor_kv.weight", L.attn_compressor_kv);
        reg(p + "attn_compressor_gate.weight", L.attn_compressor_gate);

        // Indexer projections (V4 + V4.1)
        reg(p + "indexer.attn_q_b.weight", L.indexer_attn_q_b);
        reg(p + "indexer.proj.weight", L.indexer_proj);
        reg(p + "indexer_compressor_kv.weight", L.indexer_compressor_kv);
        reg(p + "indexer_compressor_gate.weight", L.indexer_compressor_gate);
        reg(p + "indexer.attn_k.weight", L.indexer_k);

        // Engram (V4.1): accept both llama.cpp and DwarfStar naming conventions;
        // load_lora_adapters deduplicates by base tensor pointer.
        reg(p + "engram_wkv.weight", L.engram_wkv);
        reg(p + "engram_kv.weight", L.engram_wkv);

        // MoE router runs on backend_ in both monolithic and hybrid paths.
        reg(p + "ffn_gate_inp.weight", L.ffn_gate_inp);

        // Shared experts run on backend_ in both monolithic and MoE-hybrid paths.
        reg(p + "ffn_gate_shexp.weight", L.ffn_gate_shexp);
        reg(p + "ffn_up_shexp.weight", L.ffn_up_shexp);
        reg(p + "ffn_down_shexp.weight", L.ffn_down_shexp);

        // Routed 3D experts run through backend_ graphs directly when monolithic;
        // in MoE-hybrid mode they are bound per-owner in DeepSeek4Backend::load_model_weights.
        if (!w.moe_hybrid) {
            reg(p + "ffn_gate_exps.weight", L.ffn_gate_exps);
            reg(p + "ffn_up_exps.weight", L.ffn_up_exps);
            reg(p + "ffn_down_exps.weight", L.ffn_down_exps);
        }
    }
    return map;
}

}  // namespace luce::common
