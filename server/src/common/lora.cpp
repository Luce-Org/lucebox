#include "common/lora.h"

#include "common/backend_precision.h"
#include "common/gguf_bounds.h"
#include "common/gguf_mmap.h"
#include "common/sha1.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace luce::common {

namespace {

bool starts_with(const char * value, const char * prefix) {
    return value && std::strncmp(value, prefix, std::strlen(prefix)) == 0;
}

bool ends_with(const std::string & value, const char * suffix) {
    const size_t n = std::strlen(suffix);
    return value.size() >= n && value.compare(value.size() - n, n, suffix) == 0;
}

bool read_string_kv(const gguf_context * gctx, const char * key,
                    std::string & out, bool & found, std::string & err) {
    found = false;
    out.clear();
    const int64_t id = gguf_find_key(gctx, key);
    if (id < 0) return true;
    found = true;
    if (gguf_get_kv_type(gctx, id) != GGUF_TYPE_STRING) {
        err = std::string("metadata key '") + key + "' must be a string";
        return false;
    }
    const char * val = gguf_get_val_str(gctx, id);
    if (val) out = val;
    return true;
}

bool read_alpha_kv(const gguf_context * gctx, const char * key,
                   double & out, bool & found, std::string & err) {
    found = false;
    out = 0.0;
    const int64_t id = gguf_find_key(gctx, key);
    if (id < 0) return true;
    found = true;
    switch (gguf_get_kv_type(gctx, id)) {
        case GGUF_TYPE_FLOAT32:
            out = static_cast<double>(gguf_get_val_f32(gctx, id));
            break;
        case GGUF_TYPE_FLOAT64:
            out = gguf_get_val_f64(gctx, id);
            break;
        case GGUF_TYPE_UINT32:
            out = static_cast<double>(gguf_get_val_u32(gctx, id));
            break;
        case GGUF_TYPE_INT32:
            out = static_cast<double>(gguf_get_val_i32(gctx, id));
            break;
        case GGUF_TYPE_UINT16:
            out = static_cast<double>(gguf_get_val_u16(gctx, id));
            break;
        case GGUF_TYPE_INT16:
            out = static_cast<double>(gguf_get_val_i16(gctx, id));
            break;
        default:
            err = std::string("metadata key '") + key + "' has unsupported type";
            return false;
    }
    if (!std::isfinite(out) || out < 0.0) {
        err = std::string("metadata key '") + key + "' must be a finite non-negative number";
        return false;
    }
    return true;
}

struct ParsedTensorRef {
    ggml_tensor * meta   = nullptr;
    size_t        offset = 0;
    size_t        size   = 0;
};

struct ParsedLoraPair {
    std::string     base_name;
    ParsedTensorRef a;
    ParsedTensorRef b;
};

struct ParsedLoraFile {
    std::string                 path;
    std::string                 arch;
    bool                        has_alpha  = false;
    double                      alpha      = 0.0;
    size_t                      data_start = 0;
    GgufMmap                    mmap;
    gguf_context *              gctx       = nullptr;
    ggml_context *              meta_ctx   = nullptr;
    std::vector<ParsedLoraPair> pairs;

    ~ParsedLoraFile() {
        if (gctx) gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
    }
};

bool is_supported_lora_src_type(ggml_type t) {
    if (t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16) {
        return true;
    }
    // Codebook-dependent ROCmFPX mix types register an unconditionally aborting
    // generic to_float callback in ggml.c and cannot be row-dequantized on CPU.
    if (t == GGML_TYPE_Q3_1_ROCMFP3_MIX || t == GGML_TYPE_Q2_1_ROCMFP2_MIX ||
        t == GGML_TYPE_LUCE_LUTVQ) {
        return false;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(t);
    return tr != nullptr && tr->to_float != nullptr;
}

bool parse_lora_file(const std::string & path,
                     ParsedLoraFile & out,
                     std::string & err) {
    out.path = path;

    if (!out.mmap.open(path, err)) {
        err = "LoRA adapter '" + path + "': " + err;
        return false;
    }

    gguf_init_params gip{};
    gip.no_alloc = true;
    gip.ctx = &out.meta_ctx;
#if !defined(_WIN32)
    // Parse GGUF header directly from the mapped file bytes so header parsing,
    // SHA-1 hashing, and tensor upload all read the exact same file revision.
    if (out.mmap.size() > 0) {
        FILE * mem_fp = ::fmemopen(const_cast<void *>(out.mmap.data()), out.mmap.size(), "rb");
        if (mem_fp) {
            out.gctx = gguf_init_from_file_ptr(mem_fp, gip);
            std::fclose(mem_fp);
        }
    }
#else
    out.gctx = gguf_init_from_file(path.c_str(), gip);
#endif
    if (!out.gctx || !out.meta_ctx) {
        err = "LoRA adapter '" + path + "': failed to parse GGUF header";
        return false;
    }

    // Validate general.type == "adapter".
    std::string general_type;
    bool has_general_type = false;
    if (!read_string_kv(out.gctx, "general.type", general_type, has_general_type, err)) {
        err = "LoRA adapter '" + path + "': " + err;
        return false;
    }
    if (!has_general_type || general_type != "adapter") {
        err = "LoRA adapter '" + path + "': expected general.type='adapter', got '" +
              (has_general_type ? general_type : std::string("<missing>")) + "'";
        return false;
    }

    // Validate adapter type == "lora". Standard llama.cpp uses "adapter.type",
    // while some tooling emits "general.adapter.type"; accept either and fail
    // if both are present with conflicting values.
    std::string adapter_type;
    bool has_adapter_type = false;
    if (!read_string_kv(out.gctx, "adapter.type", adapter_type, has_adapter_type, err)) {
        err = "LoRA adapter '" + path + "': " + err;
        return false;
    }
    std::string general_adapter_type;
    bool has_general_adapter_type = false;
    if (!read_string_kv(out.gctx, "general.adapter.type",
                        general_adapter_type, has_general_adapter_type, err)) {
        err = "LoRA adapter '" + path + "': " + err;
        return false;
    }
    if (has_adapter_type && has_general_adapter_type &&
        adapter_type != general_adapter_type) {
        err = "LoRA adapter '" + path + "': conflicting adapter.type ('" +
              adapter_type + "') and general.adapter.type ('" +
              general_adapter_type + "')";
        return false;
    }
    const std::string effective_adapter_type =
        has_adapter_type ? adapter_type : general_adapter_type;
    if ((!has_adapter_type && !has_general_adapter_type) ||
        effective_adapter_type != "lora") {
        err = "LoRA adapter '" + path + "': expected adapter.type='lora', got '" +
              ((has_adapter_type || has_general_adapter_type)
                   ? effective_adapter_type
                   : std::string("<missing>")) + "'";
        return false;
    }

    // Reject activated LoRA (aLoRA) adapters that require token-conditional
    // activation (adapter.alora.invocation_tokens / adapter.alora.*). Standard
    // GGUF exporters emit adapter.type="lora" for aLoRA, so silently ignoring
    // invocation metadata would apply the adapter unconditionally.
    const int64_t n_kv = gguf_get_n_kv(out.gctx);
    for (int64_t kid = 0; kid < n_kv; ++kid) {
        const char * kname = gguf_get_key(out.gctx, kid);
        if (starts_with(kname, "adapter.alora.") ||
            starts_with(kname, "general.adapter.alora.")) {
            err = "LoRA adapter '" + path + "': activated LoRA (aLoRA) key '" +
                  kname + "' is not supported";
            return false;
        }
    }

    // Require general.architecture so adapters cannot be silently applied to
    // the wrong model family.
    bool has_arch = false;
    if (!read_string_kv(out.gctx, "general.architecture", out.arch, has_arch, err)) {
        err = "LoRA adapter '" + path + "': " + err;
        return false;
    }
    if (!has_arch || out.arch.empty()) {
        err = "LoRA adapter '" + path + "': missing general.architecture metadata";
        return false;
    }

    // Optional alpha: adapter.lora.alpha (with general.adapter.lora.alpha fallback).
    bool has_alpha_std = false;
    double alpha_std = 0.0;
    if (!read_alpha_kv(out.gctx, "adapter.lora.alpha", alpha_std, has_alpha_std, err)) {
        err = "LoRA adapter '" + path + "': " + err;
        return false;
    }
    bool has_alpha_gen = false;
    double alpha_gen = 0.0;
    if (!read_alpha_kv(out.gctx, "general.adapter.lora.alpha", alpha_gen, has_alpha_gen, err)) {
        err = "LoRA adapter '" + path + "': " + err;
        return false;
    }
    if (has_alpha_std && has_alpha_gen && alpha_std != alpha_gen) {
        err = "LoRA adapter '" + path + "': conflicting adapter.lora.alpha and general.adapter.lora.alpha";
        return false;
    }
    if (has_alpha_std) {
        out.has_alpha = true;
        out.alpha = alpha_std;
    } else if (has_alpha_gen) {
        out.has_alpha = true;
        out.alpha = alpha_gen;
    }

    out.data_start = gguf_get_data_offset(out.gctx);
    const size_t file_size = out.mmap.size();
    if (out.data_start > file_size) {
        err = "LoRA adapter '" + path + "': GGUF data offset exceeds file size";
        return false;
    }

    const int64_t n_tensors = gguf_get_n_tensors(out.gctx);
    std::unordered_map<std::string, size_t> base_to_idx;
    out.pairs.reserve((size_t)std::max<int64_t>(0, n_tensors / 2));

    for (int64_t tid = 0; tid < n_tensors; ++tid) {
        const char * raw_name = gguf_get_tensor_name(out.gctx, tid);
        if (!raw_name || !*raw_name) {
            err = "LoRA adapter '" + path + "': encountered unnamed tensor";
            return false;
        }
        const std::string name(raw_name);
        const bool is_a = ends_with(name, ".lora_a");
        const bool is_b = ends_with(name, ".lora_b");
        if (!is_a && !is_b) {
            err = "LoRA adapter '" + path + "': unsupported tensor '" + name +
                  "' (expected *.lora_a or *.lora_b)";
            return false;
        }

        ggml_tensor * t = ggml_get_tensor(out.meta_ctx, raw_name);
        if (!t) {
            err = "LoRA adapter '" + path + "': missing tensor metadata for '" + name + "'";
            return false;
        }
        if (t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] != 1) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "LoRA adapter '%s': tensor '%s' must be 2D or 3D, got [%lld, %lld, %lld, %lld]",
                path.c_str(), raw_name,
                (long long)t->ne[0], (long long)t->ne[1],
                (long long)t->ne[2], (long long)t->ne[3]);
            err = buf;
            return false;
        }
        if (!is_supported_lora_src_type(t->type)) {
            err = "LoRA adapter '" + path + "': unsupported tensor type " +
                  ggml_type_name(t->type) + " for '" + name + "'";
            return false;
        }

        const size_t rel_off = gguf_get_tensor_offset(out.gctx, tid);
        const size_t sz      = gguf_get_tensor_size(out.gctx, tid);
        if (sz != ggml_nbytes(t)) {
            err = "LoRA adapter '" + path + "': byte size mismatch for '" + name + "'";
            return false;
        }
        if (!gguf_tensor_in_file(out.data_start, rel_off, sz, file_size)) {
            err = gguf_bounds_error(
                "LoRA adapter '" + path + "'",
                raw_name, ggml_type_name(t->type),
                out.data_start, rel_off, sz, file_size);
            return false;
        }

        constexpr size_t kSuffixLen = 7;  // strlen(".lora_a") == strlen(".lora_b")
        const std::string base = name.substr(0, name.size() - kSuffixLen);
        if (base.empty()) {
            err = "LoRA adapter '" + path + "': empty base tensor name for '" + name + "'";
            return false;
        }

        auto [it, inserted] = base_to_idx.emplace(base, out.pairs.size());
        if (inserted) {
            ParsedLoraPair pair;
            pair.base_name = base;
            out.pairs.push_back(std::move(pair));
        }
        ParsedLoraPair & pair = out.pairs[it->second];
        ParsedTensorRef & slot = is_a ? pair.a : pair.b;
        if (slot.meta != nullptr) {
            err = "LoRA adapter '" + path + "': duplicate tensor '" + name + "'";
            return false;
        }
        slot.meta = t;
        slot.offset = rel_off;
        slot.size = sz;
    }

    if (out.pairs.empty()) {
        err = "LoRA adapter '" + path + "': contains no lora_a/lora_b tensor pairs";
        return false;
    }

    for (const ParsedLoraPair & pair : out.pairs) {
        if (!pair.a.meta || !pair.b.meta) {
            err = "LoRA adapter '" + path + "': incomplete LoRA pair for '" +
                  pair.base_name + "' (missing " +
                  (!pair.a.meta ? ".lora_a" : ".lora_b") + ")";
            return false;
        }
        if (pair.a.meta->ne[1] != pair.b.meta->ne[0] ||
            pair.a.meta->ne[2] != pair.b.meta->ne[2]) {
            const char * kind = (pair.a.meta->ne[1] != pair.b.meta->ne[0])
                ? "rank mismatch"
                : "expert count mismatch";
            char buf[352];
            std::snprintf(buf, sizeof(buf),
                "LoRA adapter '%s': %s for '%s' "
                "(lora_a=[%lld,%lld,%lld], lora_b=[%lld,%lld,%lld])",
                path.c_str(), kind, pair.base_name.c_str(),
                (long long)pair.a.meta->ne[0], (long long)pair.a.meta->ne[1],
                (long long)pair.a.meta->ne[2],
                (long long)pair.b.meta->ne[0], (long long)pair.b.meta->ne[1],
                (long long)pair.b.meta->ne[2]);
            err = buf;
            return false;
        }
    }

    return true;
}

ggml_type select_lora_device_type(ggml_type src_type, ggml_backend_t backend) {
    if (src_type == GGML_TYPE_F32 || src_type == GGML_TYPE_F16) {
        return src_type;
    }
    if (src_type == GGML_TYPE_BF16) {
        // Keep BF16 when the backend's drafter precision policy selects BF16
        // (CUDA sm_80+ and HIP); promote to F32 on CPU or older CUDA GPUs
        // (e.g. Turing sm_75) without losing dynamic range.
        if (backend && !ggml_backend_is_cpu(backend) &&
            select_drafter_precision_policy(backend).weight_type == GGML_TYPE_BF16) {
            return GGML_TYPE_BF16;
        }
        return GGML_TYPE_F32;
    }
    // Quantized LoRA tensors (unusual, e.g. Q8_0) are dequantized to F32 so
    // arbitrary small ranks (ne[0] = rank) work without block-alignment errors.
    return GGML_TYPE_F32;
}

bool upload_lora_tensor(const ParsedLoraFile & file,
                        const ParsedTensorRef & src_ref,
                        ggml_tensor * dst,
                        std::string & err,
                        const std::vector<int32_t> * expert_ids = nullptr) {
    const uint8_t * src_bytes =
        static_cast<const uint8_t *>(file.mmap.data()) + file.data_start + src_ref.offset;
    const ggml_type src_type = src_ref.meta->type;
    const ggml_type dst_type = dst->type;

    if (!expert_ids) {
        if (src_type == dst_type) {
            ggml_backend_tensor_set(dst, src_bytes, 0, src_ref.size);
            return true;
        }

        const int64_t n = ggml_nelements(src_ref.meta);
        if (dst_type == GGML_TYPE_F32) {
            std::vector<float> tmp((size_t)n);
            if (src_type == GGML_TYPE_BF16) {
                ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(src_bytes), tmp.data(), n);
            } else if (src_type == GGML_TYPE_F16) {
                ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(src_bytes), tmp.data(), n);
            } else {
                const ggml_type_traits * tr = ggml_get_type_traits(src_type);
                if (!tr || !tr->to_float) {
                    err = "LoRA adapter '" + file.path + "': cannot dequantize type " +
                          ggml_type_name(src_type) + " for '" + src_ref.meta->name + "'";
                    return false;
                }
                const int64_t n_cols = src_ref.meta->ne[0];
                const int64_t n_rows = ggml_nrows(src_ref.meta);
                const size_t row_bytes = ggml_row_size(src_type, n_cols);
                for (int64_t r = 0; r < n_rows; ++r) {
                    tr->to_float(src_bytes + (size_t)r * row_bytes,
                                 tmp.data() + (size_t)r * n_cols,
                                 n_cols);
                }
            }
            ggml_backend_tensor_set(dst, tmp.data(), 0, tmp.size() * sizeof(float));
            return true;
        }

        err = "LoRA adapter '" + file.path + "': unsupported conversion " +
              ggml_type_name(src_type) + " -> " + ggml_type_name(dst_type);
        return false;
    }

    // 3D expert-sliced upload: pack selected global expert slices along ne[2].
    const int64_t n_cols = src_ref.meta->ne[0];
    const int64_t n_rows = src_ref.meta->ne[1];
    const int64_t n_src_exp = src_ref.meta->ne[2];
    const size_t src_row_bytes = ggml_row_size(src_type, n_cols);
    const size_t src_slice_bytes = src_row_bytes * (size_t)n_rows;
    const size_t dst_slice_elems = (size_t)n_cols * (size_t)n_rows;
    const size_t dst_slice_bytes = ggml_row_size(dst_type, n_cols) * (size_t)n_rows;
    const size_t n_local = expert_ids->size();

    if (src_type == dst_type) {
        std::vector<uint8_t> packed(n_local * dst_slice_bytes);
        for (size_t li = 0; li < n_local; ++li) {
            const int32_t gid = (*expert_ids)[li];
            if (gid < 0 || gid >= n_src_exp) {
                err = "LoRA adapter '" + file.path + "': invalid expert slice index " +
                      std::to_string(gid) + " for '" + src_ref.meta->name + "'";
                return false;
            }
            std::memcpy(packed.data() + li * dst_slice_bytes,
                        src_bytes + (size_t)gid * src_slice_bytes,
                        dst_slice_bytes);
        }
        ggml_backend_tensor_set(dst, packed.data(), 0, packed.size());
        return true;
    }

    if (dst_type == GGML_TYPE_F32) {
        std::vector<float> packed(n_local * dst_slice_elems);
        const ggml_type_traits * tr = ggml_get_type_traits(src_type);
        if (src_type != GGML_TYPE_BF16 && src_type != GGML_TYPE_F16 && (!tr || !tr->to_float)) {
            err = "LoRA adapter '" + file.path + "': cannot dequantize type " +
                  ggml_type_name(src_type) + " for '" + src_ref.meta->name + "'";
            return false;
        }
        for (size_t li = 0; li < n_local; ++li) {
            const int32_t gid = (*expert_ids)[li];
            if (gid < 0 || gid >= n_src_exp) {
                err = "LoRA adapter '" + file.path + "': invalid expert slice index " +
                      std::to_string(gid) + " for '" + src_ref.meta->name + "'";
                return false;
            }
            const uint8_t * s = src_bytes + (size_t)gid * src_slice_bytes;
            float * d = packed.data() + li * dst_slice_elems;
            if (src_type == GGML_TYPE_BF16) {
                ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(s), d, (int64_t)dst_slice_elems);
            } else if (src_type == GGML_TYPE_F16) {
                ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(s), d, (int64_t)dst_slice_elems);
            } else {
                for (int64_t r = 0; r < n_rows; ++r) {
                    tr->to_float(s + (size_t)r * src_row_bytes,
                                 d + (size_t)r * n_cols,
                                 n_cols);
                }
            }
        }
        ggml_backend_tensor_set(dst, packed.data(), 0, packed.size() * sizeof(float));
        return true;
    }

    err = "LoRA adapter '" + file.path + "': unsupported sliced conversion " +
          ggml_type_name(src_type) + " -> " + ggml_type_name(dst_type);
    return false;
}

const LoraTargetBinding * resolve_target_binding(
    const std::string & base_name,
    const std::unordered_map<std::string, LoraTargetBinding> & target_bindings) {
    auto it = target_bindings.find(base_name);
    if (it != target_bindings.end()) return &it->second;
    if (!ends_with(base_name, ".weight")) {
        auto it_w = target_bindings.find(base_name + ".weight");
        if (it_w != target_bindings.end()) return &it_w->second;
    }
    return nullptr;
}

const ggml_tensor * resolve_target_tensor(
    const std::string & base_name,
    const std::unordered_map<std::string, const ggml_tensor *> & target_weights) {
    auto it = target_weights.find(base_name);
    if (it != target_weights.end()) return it->second;
    if (!ends_with(base_name, ".weight")) {
        auto it_w = target_weights.find(base_name + ".weight");
        if (it_w != target_weights.end()) return it_w->second;
    }
    return nullptr;
}

}  // namespace

LoraWeights::~LoraWeights() {
    free();
}

void LoraWeights::free() {
    by_tensor.clear();
    content_digests.clear();
    for (ggml_backend_buffer_t buf : bufs) {
        if (buf) ggml_backend_buffer_free(buf);
    }
    bufs.clear();
    for (ggml_context * ctx : ctxs) {
        if (ctx) ggml_free(ctx);
    }
    ctxs.clear();
}

bool compute_lora_file_sha1(const std::string & path,
                            uint8_t out_digest[20],
                            std::string & err) {
    std::memset(out_digest, 0, 20);
    GgufMmap mm;
    if (!mm.open(path, err)) {
        err = "LoRA adapter '" + path + "': " + err;
        return false;
    }
    sha1_hash(mm.data(), mm.size(), out_digest);
    return true;
}

uint64_t estimate_lora_adapters_bytes(
    const std::vector<LoraAdapterSpec> & specs,
    ggml_backend_t backend) {
    uint64_t total = 0;
    for (const LoraAdapterSpec & spec : specs) {
        if (spec.path.empty() || !std::isfinite(spec.scale) || spec.scale == 0.0f) {
            continue;
        }
        LoraGgufInfo info;
        std::string err;
        if (!inspect_lora_gguf(spec.path, info, err)) {
            continue;
        }
        for (const LoraTensorPairInfo & p : info.pairs) {
            // When backend is null (pre-init auto placement), estimate F32 for
            // BF16/quantized tensors as a safe upper bound.
            auto elem_bytes = [&](ggml_type src_type) -> uint64_t {
                ggml_type dst_type = backend
                    ? select_lora_device_type(src_type, backend)
                    : (src_type == GGML_TYPE_F16 ? GGML_TYPE_F16 : GGML_TYPE_F32);
                return static_cast<uint64_t>(ggml_type_size(dst_type));
            };
            const uint64_t n_exp = static_cast<uint64_t>(std::max<int64_t>(1, p.n_expert));
            const uint64_t a_bytes = static_cast<uint64_t>(p.in_dim) *
                                     static_cast<uint64_t>(p.rank) * n_exp * elem_bytes(p.type_a);
            const uint64_t b_bytes = static_cast<uint64_t>(p.rank) *
                                     static_cast<uint64_t>(p.out_dim) * n_exp * elem_bytes(p.type_b);
            total += a_bytes + b_bytes;
        }
    }
    return total;
}

size_t LoraWeights::total_pairs() const {
    size_t n = 0;
    for (const auto & kv : by_tensor) {
        n += kv.second.size();
    }
    return n;
}

size_t LoraWeights::buffer_bytes() const {
    size_t total = 0;
    for (ggml_backend_buffer_t buf : bufs) {
        if (buf) total += ggml_backend_buffer_get_size(buf);
    }
    return total;
}

bool inspect_lora_gguf(const std::string & path,
                       LoraGgufInfo & out,
                       std::string & err) {
    out = LoraGgufInfo{};
    ParsedLoraFile parsed;
    if (!parse_lora_file(path, parsed, err)) {
        return false;
    }
    out.arch      = std::move(parsed.arch);
    out.has_alpha = parsed.has_alpha;
    out.alpha     = parsed.alpha;
    out.pairs.reserve(parsed.pairs.size());
    for (const ParsedLoraPair & pair : parsed.pairs) {
        LoraTensorPairInfo info;
        info.base_name = pair.base_name;
        info.in_dim    = pair.a.meta->ne[0];
        info.rank      = pair.a.meta->ne[1];
        info.out_dim   = pair.b.meta->ne[1];
        info.n_expert  = pair.a.meta->ne[2];
        info.type_a    = pair.a.meta->type;
        info.type_b    = pair.b.meta->type;
        out.pairs.push_back(std::move(info));
    }
    return true;
}

bool validate_lora_adapter_for_arch(const LoraAdapterSpec & spec,
                                    const std::string & expected_arch,
                                    std::string & err) {
    if (spec.path.empty()) {
        err = "LoRA adapter path is empty";
        return false;
    }
    if (!std::isfinite(spec.scale)) {
        err = "LoRA adapter '" + spec.path + "': scale must be finite";
        return false;
    }
    LoraGgufInfo info;
    if (!inspect_lora_gguf(spec.path, info, err)) {
        return false;
    }
    if (!expected_arch.empty() && info.arch != expected_arch) {
        err = "LoRA adapter '" + spec.path + "': general.architecture='" + info.arch +
              "' does not match base model architecture '" + expected_arch + "'";
        return false;
    }
    return true;
}

namespace {

struct ShardTargetView {
    const std::unordered_map<std::string, const ggml_tensor *> * target_weights  = nullptr;
    const std::unordered_map<std::string, LoraTargetBinding> *   target_bindings = nullptr;
    ggml_backend_t                                               backend         = nullptr;
    LoraWeights *                                                out             = nullptr;
};

bool load_lora_adapters_multi(
    const std::vector<LoraAdapterSpec> & specs,
    const std::string & expected_arch,
    const std::vector<ShardTargetView> & shards,
    std::vector<std::array<uint8_t, 20>> & out_digests,
    std::string & err,
    const std::vector<std::array<uint8_t, 20>> * expected_digests) {
    out_digests.clear();
    auto free_all = [&]() {
        for (const ShardTargetView & s : shards) {
            if (s.out) s.out->free();
        }
        out_digests.clear();
    };
    free_all();

    if (specs.empty()) return true;
    if (shards.empty()) {
        err = "LoRA load failed: no target shards";
        return false;
    }
    for (const ShardTargetView & s : shards) {
        if (!s.backend || (!s.target_weights && !s.target_bindings) || !s.out) {
            err = "LoRA load failed: null ggml backend";
            return false;
        }
    }
    if (expected_digests && expected_digests->size() != specs.size()) {
        err = "LoRA reload failed: adapter count changed since startup";
        return false;
    }

    const size_t n_shards = shards.size();
    out_digests.reserve(specs.size());
    for (const ShardTargetView & s : shards) {
        s.out->content_digests.reserve(specs.size());
    }

    for (size_t spec_idx = 0; spec_idx < specs.size(); ++spec_idx) {
        const LoraAdapterSpec & spec = specs[spec_idx];
        if (spec.path.empty()) {
            err = "LoRA adapter path is empty";
            free_all();
            return false;
        }
        if (!std::isfinite(spec.scale)) {
            err = "LoRA adapter '" + spec.path + "': scale must be finite";
            free_all();
            return false;
        }

        ParsedLoraFile parsed;
        if (!parse_lora_file(spec.path, parsed, err)) {
            free_all();
            return false;
        }
        if (!expected_arch.empty() && parsed.arch != expected_arch) {
            err = "LoRA adapter '" + spec.path + "': general.architecture='" + parsed.arch +
                  "' does not match base model architecture '" + expected_arch + "'";
            free_all();
            return false;
        }

        // Compute full-file SHA-1 digest from the already-mapped file so
        // reload/reinstatement cannot silently mix weights across retained
        // prefix snapshots or disk-cache identities.
        std::array<uint8_t, 20> file_digest{};
        sha1_hash(parsed.mmap.data(), parsed.mmap.size(), file_digest.data());
        if (expected_digests && file_digest != (*expected_digests)[spec_idx]) {
            err = "LoRA adapter '" + spec.path +
                  "' changed on disk since startup; restart server to load updated adapter weights";
            free_all();
            return false;
        }
        out_digests.push_back(file_digest);
        for (const ShardTargetView & s : shards) {
            s.out->content_digests.push_back(file_digest);
        }

        // Match upstream llama.cpp: alpha == 0 is treated as unset (fallback to
        // raw adapter_scale without multiplying by 0 / rank).
        const bool use_alpha = parsed.has_alpha && parsed.alpha != 0.0;

        // Resolve, deduplicate, shape-check, and compute finite effective
        // scales for every pair across all shards before allocating VRAM.
        struct ResolvedPair {
            const ParsedLoraPair *       src             = nullptr;
            const ggml_tensor *          base            = nullptr;
            const std::vector<int32_t> * expert_ids      = nullptr;
            float                        effective_scale = 0.0f;
        };
        std::vector<std::vector<ResolvedPair>> shard_resolved(n_shards);
        std::vector<std::unordered_set<const ggml_tensor *>> seen_targets(n_shards);
        for (size_t s = 0; s < n_shards; ++s) {
            seen_targets[s].reserve(parsed.pairs.size());
        }

        size_t active_source_pairs = 0;
        for (const ParsedLoraPair & pair : parsed.pairs) {
            bool matched_any = false;
            bool pair_nonzero = false;
            for (size_t s = 0; s < n_shards; ++s) {
                const ggml_tensor * base = nullptr;
                const std::vector<int32_t> * expert_ids = nullptr;
                int64_t expected_experts = 0;
                if (shards[s].target_bindings) {
                    const LoraTargetBinding * b =
                        resolve_target_binding(pair.base_name, *shards[s].target_bindings);
                    if (b && b->base_weight) {
                        base = b->base_weight;
                        expert_ids = b->expert_ids;
                        expected_experts = b->full_experts;
                    }
                } else {
                    base = resolve_target_tensor(pair.base_name, *shards[s].target_weights);
                }
                if (!base) continue;
                matched_any = true;
                if (!seen_targets[s].insert(base).second) {
                    err = "LoRA adapter '" + spec.path + "': duplicate target weight '" +
                          pair.base_name + "' (resolves to same base tensor as another pair)";
                    free_all();
                    return false;
                }
                if (base->ne[3] != 1) {
                    err = "LoRA adapter '" + spec.path + "': base tensor '" + pair.base_name +
                          "' must be 2D or 3D";
                    free_all();
                    return false;
                }
                const int64_t in_dim   = base->ne[0];
                const int64_t out_dim  = base->ne[1];
                const int64_t n_expert = expert_ids ? expected_experts : base->ne[2];
                if (expert_ids &&
                    (expert_ids->empty() || (int64_t)expert_ids->size() != base->ne[2])) {
                    err = "LoRA adapter '" + spec.path + "': expert slice list (" +
                          std::to_string(expert_ids->size()) +
                          ") must cover exactly the owner stack (" +
                          std::to_string((long long)base->ne[2]) + ") of '" +
                          pair.base_name + "'";
                    free_all();
                    return false;
                }
                if (pair.a.meta->ne[0] != in_dim || pair.b.meta->ne[1] != out_dim ||
                    pair.a.meta->ne[2] != n_expert || pair.b.meta->ne[2] != n_expert) {
                    char buf[416];
                    std::snprintf(buf, sizeof(buf),
                        "LoRA adapter '%s': shape mismatch for '%s' "
                        "(base=[%lld,%lld,%lld], lora_a=[%lld,%lld,%lld], lora_b=[%lld,%lld,%lld])",
                        spec.path.c_str(), pair.base_name.c_str(),
                        (long long)in_dim, (long long)out_dim, (long long)n_expert,
                        (long long)pair.a.meta->ne[0], (long long)pair.a.meta->ne[1],
                        (long long)pair.a.meta->ne[2],
                        (long long)pair.b.meta->ne[0], (long long)pair.b.meta->ne[1],
                        (long long)pair.b.meta->ne[2]);
                    err = buf;
                    free_all();
                    return false;
                }
                const double rank_d = static_cast<double>(pair.b.meta->ne[0]);
                const double eff_d = use_alpha
                    ? (static_cast<double>(spec.scale) * (parsed.alpha / rank_d))
                    : static_cast<double>(spec.scale);
                if (!std::isfinite(eff_d) ||
                    std::fabs(eff_d) > static_cast<double>(std::numeric_limits<float>::max())) {
                    err = "LoRA adapter '" + spec.path +
                          "': effective scale overflows float32 for '" + pair.base_name + "'";
                    free_all();
                    return false;
                }
                const float eff_f = static_cast<float>(eff_d);
                if (eff_f != 0.0f) pair_nonzero = true;
                shard_resolved[s].push_back({&pair, base, expert_ids, eff_f});
            }
            if (!matched_any) {
                err = "LoRA adapter '" + spec.path + "': tensor '" + pair.base_name +
                      "' has no matching LoRA-enabled base weight in architecture '" +
                      expected_arch + "'";
                free_all();
                return false;
            }
            if (pair_nonzero) ++active_source_pairs;
        }

        // Skip device buffer allocation and graph binding for zero-scale
        // adapters (after full validation above) so --lora-scale 0 neither
        // consumes VRAM nor disables fused/stacked base projections.
        if (active_source_pairs == 0) {
            std::fprintf(stderr,
                "[lora] validated %s (arch=%s, pairs=%zu, scale=0 — skipped device upload)\n",
                spec.path.c_str(), parsed.arch.c_str(), parsed.pairs.size());
            continue;
        }

        size_t total_bytes = 0;
        size_t active_shards = 0;
        for (size_t s = 0; s < n_shards; ++s) {
            std::vector<const ResolvedPair *> active_pairs;
            active_pairs.reserve(shard_resolved[s].size());
            for (const ResolvedPair & rp : shard_resolved[s]) {
                if (rp.effective_scale != 0.0f) {
                    active_pairs.push_back(&rp);
                }
            }
            if (active_pairs.empty()) continue;
            ++active_shards;

            ggml_init_params ip{};
            ip.mem_size   = (active_pairs.size() * 2 + 8) * ggml_tensor_overhead();
            ip.mem_buffer = nullptr;
            ip.no_alloc   = true;
            ggml_context * ctx = ggml_init(ip);
            if (!ctx) {
                err = "LoRA adapter '" + spec.path + "': ggml_init failed";
                free_all();
                return false;
            }
            shards[s].out->ctxs.push_back(ctx);

            struct CreatedPair {
                const ResolvedPair * resolved = nullptr;
                ggml_tensor *        a        = nullptr;
                ggml_tensor *        b        = nullptr;
            };
            std::vector<CreatedPair> created;
            created.reserve(active_pairs.size());

            for (const ResolvedPair * rp : active_pairs) {
                const ggml_type type_a = select_lora_device_type(rp->src->a.meta->type, shards[s].backend);
                const ggml_type type_b = select_lora_device_type(rp->src->b.meta->type, shards[s].backend);
                const int64_t dst_ne2 = rp->expert_ids
                    ? (int64_t)rp->expert_ids->size()
                    : rp->src->a.meta->ne[2];
                const bool is_3d = rp->expert_ids != nullptr || dst_ne2 > 1;
                ggml_tensor * a = is_3d
                    ? ggml_new_tensor_3d(ctx, type_a, rp->src->a.meta->ne[0], rp->src->a.meta->ne[1], dst_ne2)
                    : ggml_new_tensor_2d(ctx, type_a, rp->src->a.meta->ne[0], rp->src->a.meta->ne[1]);
                ggml_tensor * b = is_3d
                    ? ggml_new_tensor_3d(ctx, type_b, rp->src->b.meta->ne[0], rp->src->b.meta->ne[1], dst_ne2)
                    : ggml_new_tensor_2d(ctx, type_b, rp->src->b.meta->ne[0], rp->src->b.meta->ne[1]);
                ggml_set_name(a, rp->src->a.meta->name);
                ggml_set_name(b, rp->src->b.meta->name);
                created.push_back({rp, a, b});
            }

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, shards[s].backend);
            if (!buf) {
                err = "LoRA adapter '" + spec.path + "': failed to allocate backend buffer";
                free_all();
                return false;
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            shards[s].out->bufs.push_back(buf);
            total_bytes += ggml_backend_buffer_get_size(buf);

            for (const CreatedPair & cp : created) {
                if (!upload_lora_tensor(parsed, cp.resolved->src->a, cp.a, err, cp.resolved->expert_ids) ||
                    !upload_lora_tensor(parsed, cp.resolved->src->b, cp.b, err, cp.resolved->expert_ids)) {
                    free_all();
                    return false;
                }
                shards[s].out->by_tensor[cp.resolved->base].push_back(
                    {cp.a, cp.b, cp.resolved->effective_scale});
            }
        }

        if (n_shards == 1) {
            std::fprintf(stderr,
                "[lora] loaded %s (arch=%s, pairs=%zu, scale=%.4g, alpha=%s%.4g, %.2f MiB)\n",
                spec.path.c_str(), parsed.arch.c_str(), active_source_pairs, spec.scale,
                use_alpha ? "" : "none/",
                use_alpha ? parsed.alpha : 0.0,
                (double)total_bytes / (1024.0 * 1024.0));
        } else {
            std::fprintf(stderr,
                "[lora] loaded %s (arch=%s, pairs=%zu, shards=%zu/%zu, scale=%.4g, alpha=%s%.4g, %.2f MiB)\n",
                spec.path.c_str(), parsed.arch.c_str(), active_source_pairs,
                active_shards, n_shards, spec.scale,
                use_alpha ? "" : "none/",
                use_alpha ? parsed.alpha : 0.0,
                (double)total_bytes / (1024.0 * 1024.0));
        }
    }

    return true;
}

}  // namespace

bool load_lora_adapters(
    const std::vector<LoraAdapterSpec> & specs,
    const std::string & expected_arch,
    const std::unordered_map<std::string, const ggml_tensor *> & target_weights,
    ggml_backend_t backend,
    LoraWeights & out,
    std::string & err,
    const std::vector<std::array<uint8_t, 20>> * expected_digests) {
    std::vector<std::array<uint8_t, 20>> digests;
    const std::vector<ShardTargetView> views = {
        ShardTargetView{&target_weights, nullptr, backend, &out}
    };
    return load_lora_adapters_multi(specs, expected_arch, views, digests, err, expected_digests);
}

bool load_or_reload_lora_adapters(
    const std::vector<LoraAdapterSpec> & specs,
    const std::string & expected_arch,
    const std::unordered_map<std::string, const ggml_tensor *> & target_weights,
    ggml_backend_t backend,
    std::shared_ptr<LoraWeights> & out,
    std::vector<std::array<uint8_t, 20>> & pinned_digests,
    std::string & err) {
    out.reset();
    if (specs.empty()) return true;
    auto loaded = std::make_shared<LoraWeights>();
    const auto * expected = pinned_digests.empty() ? nullptr : &pinned_digests;
    if (!load_lora_adapters(specs, expected_arch, target_weights, backend,
                            *loaded, err, expected)) {
        return false;
    }
    if (pinned_digests.empty()) {
        pinned_digests = loaded->content_digests;
    }
    out = std::move(loaded);
    return true;
}

bool load_lora_adapters_sharded(
    const std::vector<LoraAdapterSpec> & specs,
    const std::string & expected_arch,
    const std::vector<LoraShardTarget> & shards,
    std::vector<std::array<uint8_t, 20>> & out_digests,
    std::string & err,
    const std::vector<std::array<uint8_t, 20>> * expected_digests) {
    out_digests.clear();
    for (const LoraShardTarget & s : shards) {
        if (s.out) s.out->reset();
    }
    if (specs.empty()) return true;
    if (shards.empty()) {
        err = "LoRA load failed: no target shards";
        return false;
    }

    std::vector<std::shared_ptr<LoraWeights>> built;
    built.reserve(shards.size());
    std::vector<ShardTargetView> views;
    views.reserve(shards.size());
    for (const LoraShardTarget & s : shards) {
        if (!s.out) {
            err = "LoRA load failed: null shard output slot";
            return false;
        }
        built.push_back(std::make_shared<LoraWeights>());
        views.push_back(ShardTargetView{&s.target_weights, nullptr, s.backend, built.back().get()});
    }

    if (!load_lora_adapters_multi(specs, expected_arch, views, out_digests, err,
                                  expected_digests)) {
        return false;
    }
    for (size_t i = 0; i < shards.size(); ++i) {
        *shards[i].out = built[i]->empty() ? nullptr : std::move(built[i]);
    }
    return true;
}

bool load_lora_adapters_bound(
    const std::vector<LoraAdapterSpec> & specs,
    const std::string & expected_arch,
    const std::vector<LoraBoundShardTarget> & shards,
    std::vector<std::array<uint8_t, 20>> & out_digests,
    std::string & err,
    const std::vector<std::array<uint8_t, 20>> * expected_digests) {
    out_digests.clear();
    for (const LoraBoundShardTarget & s : shards) {
        if (s.out) s.out->reset();
    }
    if (specs.empty()) return true;
    if (shards.empty()) {
        err = "LoRA load failed: no target shards";
        return false;
    }

    std::vector<std::shared_ptr<LoraWeights>> built;
    built.reserve(shards.size());
    std::vector<ShardTargetView> views;
    views.reserve(shards.size());
    for (const LoraBoundShardTarget & s : shards) {
        if (!s.out) {
            err = "LoRA load failed: null shard output slot";
            return false;
        }
        built.push_back(std::make_shared<LoraWeights>());
        views.push_back(ShardTargetView{nullptr, &s.target_bindings, s.backend, built.back().get()});
    }

    if (!load_lora_adapters_multi(specs, expected_arch, views, out_digests, err,
                                  expected_digests)) {
        return false;
    }
    for (size_t i = 0; i < shards.size(); ++i) {
        *shards[i].out = built[i]->empty() ? nullptr : std::move(built[i]);
    }
    return true;
}

ggml_tensor * lora_apply(ggml_context * ctx,
                         const LoraWeights * lora,
                         const ggml_tensor * base_weight,
                         ggml_tensor * input,
                         ggml_tensor * base_out,
                         ggml_prec prec,
                         std::vector<ggml_tensor *> * track_nodes) {
    if (!lora || lora->by_tensor.empty() || !base_weight) {
        return base_out;
    }
    auto it = lora->by_tensor.find(base_weight);
    if (it == lora->by_tensor.end()) {
        return base_out;
    }
    auto track = [&](ggml_tensor * t) -> ggml_tensor * {
        if (track_nodes && t) track_nodes->push_back(t);
        return t;
    };
    // ggml_mul_mat supports F32 activations against F32/F16/BF16 adapter
    // weights across CPU, CUDA, and HIP. Cast half-precision inputs to F32
    // once for the adapter branch.
    ggml_tensor * lora_in = (input->type == GGML_TYPE_F32)
        ? input
        : track(ggml_cast(ctx, input, GGML_TYPE_F32));
    ggml_tensor * out = base_out;
    for (const LoraWeightEntry & entry : it->second) {
        if (entry.scale == 0.0f) continue;
        ggml_tensor * cur = track(ggml_mul_mat(ctx, entry.a, lora_in));
        if (prec != GGML_PREC_DEFAULT) {
            ggml_mul_mat_set_prec(cur, prec);
        }
        cur = track(ggml_mul_mat(ctx, entry.b, cur));
        if (prec != GGML_PREC_DEFAULT) {
            ggml_mul_mat_set_prec(cur, prec);
        }
        if (entry.scale != 1.0f) {
            cur = track(ggml_scale(ctx, cur, entry.scale));
        }
        out = track(ggml_add(ctx, out, cur));
    }
    return out;
}

ggml_tensor * lora_apply_id(ggml_context * ctx,
                            const LoraWeights * lora,
                            const ggml_tensor * base_weight,
                            ggml_tensor * input,
                            ggml_tensor * ids,
                            ggml_tensor * base_out,
                            std::vector<ggml_tensor *> * track_nodes) {
    if (!lora || lora->by_tensor.empty() || !base_weight) {
        return base_out;
    }
    auto it = lora->by_tensor.find(base_weight);
    if (it == lora->by_tensor.end()) {
        return base_out;
    }
    auto track = [&](ggml_tensor * t) -> ggml_tensor * {
        if (track_nodes && t) track_nodes->push_back(t);
        return t;
    };
    ggml_tensor * lora_in = (input->type == GGML_TYPE_F32)
        ? input
        : track(ggml_cast(ctx, input, GGML_TYPE_F32));
    ggml_tensor * out = base_out;
    for (const LoraWeightEntry & entry : it->second) {
        if (entry.scale == 0.0f) continue;
        ggml_tensor * cur = track(ggml_mul_mat_id(ctx, entry.a, lora_in, ids));
        cur = track(ggml_mul_mat_id(ctx, entry.b, cur, ids));
        if (entry.scale != 1.0f) {
            cur = track(ggml_scale(ctx, cur, entry.scale));
        }
        out = track(ggml_add(ctx, out, cur));
    }
    return out;
}

ggml_tensor * lora_apply_expert_slice(ggml_context * ctx,
                                      const LoraWeights * lora,
                                      const ggml_tensor * base_weight,
                                      int expert_idx,
                                      ggml_tensor * input,
                                      ggml_tensor * base_out) {
    if (!lora || lora->by_tensor.empty() || !base_weight || expert_idx < 0) {
        return base_out;
    }
    auto it = lora->by_tensor.find(base_weight);
    if (it == lora->by_tensor.end()) {
        return base_out;
    }
    ggml_tensor * lora_in = (input->type == GGML_TYPE_F32)
        ? input
        : ggml_cast(ctx, input, GGML_TYPE_F32);
    ggml_tensor * out = base_out;
    for (const LoraWeightEntry & entry : it->second) {
        if (entry.scale == 0.0f) continue;
        if (expert_idx >= entry.a->ne[2] || expert_idx >= entry.b->ne[2]) continue;
        ggml_tensor * a_e = ggml_view_2d(ctx, entry.a, entry.a->ne[0], entry.a->ne[1],
                                         entry.a->nb[1], (size_t)expert_idx * entry.a->nb[2]);
        ggml_tensor * b_e = ggml_view_2d(ctx, entry.b, entry.b->ne[0], entry.b->ne[1],
                                         entry.b->nb[1], (size_t)expert_idx * entry.b->nb[2]);
        ggml_tensor * cur = ggml_mul_mat(ctx, a_e, lora_in);
        cur = ggml_mul_mat(ctx, b_e, cur);
        if (entry.scale != 1.0f) {
            cur = ggml_scale(ctx, cur, entry.scale);
        }
        out = ggml_add(ctx, out, cur);
    }
    return out;
}

}  // namespace luce::common
