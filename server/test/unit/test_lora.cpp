// Unit tests for GGUF LoRA adapter validation, loading, numerical application,
// and end-to-end synthetic Qwen3.5 forward-pass parity (CPU backend, no GPU).

#include "CppUnitTestFramework.hpp"
#include "common/lora.h"
#include "common/moe_hybrid_storage.h"
#include "common/sha1.h"
#include "placement/device_select.h"
#include "server/http_server.h"
#include "qwen35_tiny_gdn_target.h"
#include "qwen35/graph_builders.h"
#include "common/dflash/dflash_layer_split_runtime.h"
#include "gemma4/gemma4_internal.h"
#include "inkling2/inkling2_internal.h"
#include "qwen4exp/qwen4exp_internal.h"
#include "deepseek4/deepseek4_internal.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

using namespace CppUnitTestFramework;
using namespace luce::common;

namespace luce::common {
bool compute_target_split_projection(
        StepGraph & sg,
        const TargetWeights & w,
        ggml_backend_t backend,
        ggml_tensor * act,
        int token_offset,
        int n_tokens,
        int hidden,
        int vocab,
        std::vector<int32_t> * argmax_out,
        std::vector<float> * logits_out);
}  // namespace luce::common

namespace {

struct TempFile {
    std::string path;

    explicit TempFile(const char * tag) {
        static std::atomic<uint64_t> counter{0};
        const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
#if !defined(_WIN32)
        const unsigned long pid = (unsigned long)getpid();
#else
        const unsigned long pid = 0;
#endif
        path = (std::filesystem::temp_directory_path() /
                ("luce_test_lora_" + std::string(tag) + "_" +
                 std::to_string(pid) + "_" + std::to_string(seq) + ".gguf"))
                   .string();
    }

    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    TempFile(const TempFile &) = delete;
    TempFile & operator=(const TempFile &) = delete;
};

struct TensorSpec {
    std::string        name;
    ggml_type          type = GGML_TYPE_F32;
    int64_t            ne0  = 0;
    int64_t            ne1  = 0;
    std::vector<float> values_f32;
    int64_t            ne2  = 1;
    int64_t            ne3  = 1;
};

struct SyntheticLoraDesc {
    bool        write_general_type         = true;
    std::string general_type               = "adapter";
    bool        write_adapter_type         = true;
    std::string adapter_type               = "lora";
    bool        write_general_adapter_type = false;
    std::string general_adapter_type       = "lora";
    bool        write_arch                 = true;
    std::string arch                       = "qwen35";
    bool        write_alpha                = true;
    bool        alpha_f64                  = false;
    double      alpha                      = 8.0;
    bool        write_alora_invocation     = false;
    std::vector<TensorSpec> tensors;
};

bool write_synthetic_lora_gguf(const std::string & path,
                               const SyntheticLoraDesc & desc) {
    gguf_context * gctx = gguf_init_empty();
    if (!gctx) return false;

    if (desc.write_general_type) {
        gguf_set_val_str(gctx, "general.type", desc.general_type.c_str());
    }
    if (desc.write_adapter_type) {
        gguf_set_val_str(gctx, "adapter.type", desc.adapter_type.c_str());
    }
    if (desc.write_general_adapter_type) {
        gguf_set_val_str(gctx, "general.adapter.type", desc.general_adapter_type.c_str());
    }
    if (desc.write_arch) {
        gguf_set_val_str(gctx, "general.architecture", desc.arch.c_str());
    }
    if (desc.write_alpha) {
        if (desc.alpha_f64) {
            gguf_set_val_f64(gctx, "adapter.lora.alpha", desc.alpha);
        } else {
            gguf_set_val_f32(gctx, "adapter.lora.alpha", static_cast<float>(desc.alpha));
        }
    }
    if (desc.write_alora_invocation) {
        const int32_t inv[] = {1, 2, 3};
        gguf_set_arr_data(gctx, "adapter.alora.invocation_tokens", GGUF_TYPE_INT32, inv, 3);
    }

    // Allocate ggml tensors in a backing host context so gguf_write_to_file
    // serializes their data payload.
    size_t data_bytes = 0;
    for (const TensorSpec & ts : desc.tensors) {
        const size_t nrows = (size_t)ts.ne1 * (size_t)ts.ne2 * (size_t)ts.ne3;
        data_bytes += ggml_row_size(ts.type, ts.ne0) * nrows + 64;
    }
    ggml_init_params ip{};
    ip.mem_size = (desc.tensors.size() + 8) * ggml_tensor_overhead() + data_bytes + 4096;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        gguf_free(gctx);
        return false;
    }

    for (const TensorSpec & ts : desc.tensors) {
        ggml_tensor * t = nullptr;
        if (ts.ne3 > 1) {
            t = ggml_new_tensor_4d(ctx, ts.type, ts.ne0, ts.ne1, ts.ne2, ts.ne3);
        } else if (ts.ne2 > 1) {
            t = ggml_new_tensor_3d(ctx, ts.type, ts.ne0, ts.ne1, ts.ne2);
        } else {
            t = ggml_new_tensor_2d(ctx, ts.type, ts.ne0, ts.ne1);
        }
        ggml_set_name(t, ts.name.c_str());
        const int64_t nrows = ts.ne1 * ts.ne2 * ts.ne3;
        const int64_t n = ts.ne0 * nrows;
        if (ts.type == GGML_TYPE_F32) {
            std::memcpy(t->data, ts.values_f32.data(), (size_t)n * sizeof(float));
        } else if (ts.type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(ts.values_f32.data(),
                                  reinterpret_cast<ggml_fp16_t *>(t->data), n);
        } else if (ts.type == GGML_TYPE_BF16) {
            ggml_fp32_to_bf16_row(ts.values_f32.data(),
                                   reinterpret_cast<ggml_bf16_t *>(t->data), n);
        } else {
            ggml_quantize_chunk(ts.type, ts.values_f32.data(), t->data, 0, nrows, ts.ne0, nullptr);
        }
        gguf_add_tensor(gctx, t);
    }

    const bool ok = gguf_write_to_file(gctx, path.c_str(), /*only_meta=*/false);
    ggml_free(ctx);
    gguf_free(gctx);
    return ok;
}

std::vector<float> make_deterministic(size_t n, uint32_t seed, float scale = 0.25f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float & x : v) x = dist(rng);
    return v;
}

// Compute y = W @ x + sum_k eff_scale_k * (B_k @ (A_k @ x)) in double precision.
// W is [in_dim, out_dim], x is [in_dim, n_tok], out is [out_dim, n_tok].
std::vector<float> ref_linear(
    int64_t in_dim, int64_t out_dim, int64_t n_tok,
    const std::vector<float> & W,
    const std::vector<float> & X) {
    std::vector<float> Y((size_t)(out_dim * n_tok), 0.0f);
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int64_t i = 0; i < in_dim; ++i) {
                acc += (double)W[(size_t)(o * in_dim + i)] *
                       (double)X[(size_t)(t * in_dim + i)];
            }
            Y[(size_t)(t * out_dim + o)] = (float)acc;
        }
    }
    return Y;
}

void ref_add_lora(
    int64_t in_dim, int64_t rank, int64_t out_dim, int64_t n_tok,
    const std::vector<float> & A,
    const std::vector<float> & B,
    float eff_scale,
    const std::vector<float> & X,
    std::vector<float> & Y) {
    for (int64_t t = 0; t < n_tok; ++t) {
        std::vector<double> mid((size_t)rank, 0.0);
        for (int64_t r = 0; r < rank; ++r) {
            double acc = 0.0;
            for (int64_t i = 0; i < in_dim; ++i) {
                acc += (double)A[(size_t)(r * in_dim + i)] *
                       (double)X[(size_t)(t * in_dim + i)];
            }
            mid[(size_t)r] = acc;
        }
        for (int64_t o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int64_t r = 0; r < rank; ++r) {
                acc += (double)B[(size_t)(o * rank + r)] * mid[(size_t)r];
            }
            Y[(size_t)(t * out_dim + o)] += (float)(acc * (double)eff_scale);
        }
    }
}

void merge_lora_into_f32_weight(
    ggml_tensor * base,
    int64_t rank,
    const std::vector<float> & A,
    const std::vector<float> & B,
    float eff_scale) {
    const int64_t in_dim  = base->ne[0];
    const int64_t out_dim = base->ne[1];
    std::vector<float> W((size_t)(in_dim * out_dim));
    ggml_backend_tensor_get(base, W.data(), 0, W.size() * sizeof(float));
    for (int64_t o = 0; o < out_dim; ++o) {
        for (int64_t r = 0; r < rank; ++r) {
            const double br = (double)B[(size_t)(o * rank + r)] * (double)eff_scale;
            for (int64_t i = 0; i < in_dim; ++i) {
                W[(size_t)(o * in_dim + i)] +=
                    (float)(br * (double)A[(size_t)(r * in_dim + i)]);
            }
        }
    }
    ggml_backend_tensor_set(base, W.data(), 0, W.size() * sizeof(float));
}

// Returns max_i |a[i] - b[i]| if all elements are finite and sizes match;
// otherwise returns NaN so both `< tol` and `> threshold` checks fail.
float max_abs_diff_finite(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return std::numeric_limits<float>::quiet_NaN();
    float max_diff = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        const float d = std::fabs(a[i] - b[i]);
        if (!std::isfinite(d)) return std::numeric_limits<float>::quiet_NaN();
        if (d > max_diff) max_diff = d;
    }
    return max_diff;
}

std::string sha1_hex(const void * data, size_t len) {
    uint8_t digest[20] = {};
    sha1_hash(data, len, digest);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(40, '0');
    for (int i = 0; i < 20; ++i) {
        out[(size_t)(2 * i)]     = kHex[(digest[i] >> 4) & 0xF];
        out[(size_t)(2 * i + 1)] = kHex[digest[i] & 0xF];
    }
    return out;
}

template <typename T>
void append_le(std::vector<uint8_t> & buf, T v) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
}

bool write_raw_bytes(const std::string & path, const std::vector<uint8_t> & data) {
    std::ofstream os(path, std::ios::binary | std::ios::trunc);
    if (!os) return false;
    os.write(reinterpret_cast<const char *>(data.data()), (std::streamsize)data.size());
    return static_cast<bool>(os);
}

struct LoraUnitFixture : CommonFixture {
    using CommonFixture::CommonFixture;
};

}  // namespace

TEST_CASE(LoraUnitFixture, test_lora_metadata_and_schema_validation) {
    // 1. Valid adapter using standard adapter.type = "lora".
    {
        TempFile f("valid_std");
        SyntheticLoraDesc d;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 16, 4, make_deterministic(64, 1)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 4, 32, make_deterministic(128, 2)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraGgufInfo info;
        std::string err;
        CHECK(inspect_lora_gguf(f.path, info, err));
        CHECK(err.empty());
        CHECK(info.arch == "qwen35");
        CHECK(info.has_alpha);
        CHECK(info.alpha == 8.0f);
        CHECK(info.pairs.size() == 1);
        CHECK(info.pairs[0].base_name == "blk.0.attn_q.weight");
        CHECK(info.pairs[0].in_dim == 16);
        CHECK(info.pairs[0].rank == 4);
        CHECK(info.pairs[0].out_dim == 32);

        CHECK(validate_lora_adapter_for_arch({f.path, 1.0f}, "qwen35", err));
        CHECK(!validate_lora_adapter_for_arch({f.path, 1.0f}, "qwen3", err));
        CHECK(err.find("does not match base model architecture") != std::string::npos);
    }

    // 2. Valid adapter using general.adapter.type = "lora" (fallback key).
    {
        TempFile f("valid_gen_type");
        SyntheticLoraDesc d;
        d.write_adapter_type = false;
        d.write_general_adapter_type = true;
        d.general_adapter_type = "lora";
        d.write_alpha = false;
        d.tensors.push_back({"blk.0.attn_k.weight.lora_a", GGML_TYPE_F16, 16, 4, make_deterministic(64, 3)});
        d.tensors.push_back({"blk.0.attn_k.weight.lora_b", GGML_TYPE_F16, 4, 8, make_deterministic(32, 4)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraGgufInfo info;
        std::string err;
        CHECK(inspect_lora_gguf(f.path, info, err));
        CHECK(!info.has_alpha);
    }

    // 3. Reject wrong general.type.
    {
        TempFile f("bad_general_type");
        SyntheticLoraDesc d;
        d.general_type = "model";
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 5)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 2, 8, make_deterministic(16, 6)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("general.type") != std::string::npos);
    }

    // 4. Reject missing/conflicting adapter.type.
    {
        TempFile f("conflict_adapter_type");
        SyntheticLoraDesc d;
        d.write_adapter_type = true;
        d.adapter_type = "lora";
        d.write_general_adapter_type = true;
        d.general_adapter_type = "control_vector";
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 7)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 2, 8, make_deterministic(16, 8)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("conflicting") != std::string::npos);
    }

    // 5. Reject missing general.architecture.
    {
        TempFile f("no_arch");
        SyntheticLoraDesc d;
        d.write_arch = false;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 9)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 2, 8, make_deterministic(16, 10)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("general.architecture") != std::string::npos);
    }

    // 6. Reject unpaired lora_a, unknown suffix, empty adapter, and rank mismatch.
    {
        TempFile f("unpaired");
        SyntheticLoraDesc d;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 11)});
        CHECK(write_synthetic_lora_gguf(f.path, d));
        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("incomplete") != std::string::npos);
    }
    {
        TempFile f("bad_suffix");
        SyntheticLoraDesc d;
        d.tensors.push_back({"blk.0.attn_q.weight.dora_m", GGML_TYPE_F32, 8, 2, make_deterministic(16, 12)});
        CHECK(write_synthetic_lora_gguf(f.path, d));
        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("unsupported tensor") != std::string::npos);
    }
    {
        TempFile f("empty");
        SyntheticLoraDesc d;
        CHECK(write_synthetic_lora_gguf(f.path, d));
        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("no lora_a/lora_b") != std::string::npos);
    }
    {
        TempFile f("rank_mismatch");
        SyntheticLoraDesc d;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 13)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 4, 8, make_deterministic(32, 14)});
        CHECK(write_synthetic_lora_gguf(f.path, d));
        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("rank mismatch") != std::string::npos);
    }
    {
        TempFile f("neg_alpha");
        SyntheticLoraDesc d;
        d.alpha = -4.0f;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 15)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 2, 8, make_deterministic(16, 16)});
        CHECK(write_synthetic_lora_gguf(f.path, d));
        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("alpha") != std::string::npos);
    }

    // 7. Reject truncated file.
    {
        TempFile f("truncated");
        SyntheticLoraDesc d;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 32, 4, make_deterministic(128, 17)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 4, 32, make_deterministic(128, 18)});
        CHECK(write_synthetic_lora_gguf(f.path, d));
        const auto sz = std::filesystem::file_size(f.path);
        std::filesystem::resize_file(f.path, sz - 16);

        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("exceeds file size") != std::string::npos);
    }

    // 8. Reject activated LoRA (aLoRA) adapters with invocation tokens.
    {
        TempFile f("alora");
        SyntheticLoraDesc d;
        d.write_alora_invocation = true;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 19)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 2, 8, make_deterministic(16, 20)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("aLoRA") != std::string::npos);
    }

    // 9. FLOAT64 alpha keeps full double precision (negative sub-F32 value must fail,
    //    tiny positive value must not collapse to 0.0).
    {
        TempFile f_neg("neg_alpha_f64");
        SyntheticLoraDesc dn;
        dn.alpha_f64 = true;
        dn.alpha = -1e-50;
        dn.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 21)});
        dn.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 2, 8, make_deterministic(16, 22)});
        CHECK(write_synthetic_lora_gguf(f_neg.path, dn));

        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f_neg.path, info, err));
        CHECK(err.find("alpha") != std::string::npos);

        TempFile f_pos("tiny_alpha_f64");
        SyntheticLoraDesc dp = dn;
        dp.alpha = 1e-50;
        CHECK(write_synthetic_lora_gguf(f_pos.path, dp));
        CHECK(inspect_lora_gguf(f_pos.path, info, err));
        CHECK(info.has_alpha);
        CHECK(info.alpha == 1e-50);
    }

    // 10. Malformed GGUF headers (empty KV key or zero tensor dimension) fail cleanly
    //     without aborting or dividing by zero in gguf_init_from_file_ptr.
    {
        TempFile f_empty_key("empty_kv_key");
        std::vector<uint8_t> raw = {'G', 'G', 'U', 'F'};
        append_le<uint32_t>(raw, 3);
        append_le<int64_t>(raw, 0);   // n_tensors
        append_le<int64_t>(raw, 1);   // n_kv
        append_le<uint64_t>(raw, 0);  // empty key length
        append_le<uint32_t>(raw, GGUF_TYPE_UINT32);
        append_le<uint32_t>(raw, 0);
        CHECK(write_raw_bytes(f_empty_key.path, raw));

        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f_empty_key.path, info, err));
    }
    {
        TempFile f_zero_dim("zero_tensor_dim");
        std::vector<uint8_t> raw = {'G', 'G', 'U', 'F'};
        append_le<uint32_t>(raw, 3);
        append_le<int64_t>(raw, 1);   // n_tensors
        append_le<int64_t>(raw, 0);   // n_kv
        append_le<uint64_t>(raw, 1);  // name length
        raw.push_back('x');
        append_le<uint32_t>(raw, 2);  // n_dims
        append_le<int64_t>(raw, 4);   // ne[0]
        append_le<int64_t>(raw, 0);   // ne[1] == 0
        append_le<uint32_t>(raw, GGML_TYPE_F32);
        append_le<uint64_t>(raw, 0);  // offset
        CHECK(write_raw_bytes(f_zero_dim.path, raw));

        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f_zero_dim.path, info, err));
    }

    // 11. Zero-copy streaming SHA-1 matches NIST/RFC 3174 vectors across block boundaries.
    {
        CHECK(sha1_hex("", 0) == "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        CHECK(sha1_hex("abc", 3) == "a9993e364706816aba3e25717850c26c9cd0d89d");
        const std::string s55(55, 'a');
        const std::string s56(56, 'a');
        const std::string s63(63, 'a');
        const std::string s64(64, 'a');
        const std::string s65(65, 'a');
        const std::string s128(128, 'a');
        CHECK(sha1_hex(s55.data(), s55.size())   == "c1c8bbdc22796e28c0e15163d20899b65621d65a");
        CHECK(sha1_hex(s56.data(), s56.size())   == "c2db330f6083854c99d4b5bfb6e8f29f201be699");
        CHECK(sha1_hex(s63.data(), s63.size())   == "03f09f5b158a7a8cdad920bddc29b81c18a551f5");
        CHECK(sha1_hex(s64.data(), s64.size())   == "0098ba824b5c16427bd7a1122a5a442a25ec644d");
        CHECK(sha1_hex(s65.data(), s65.size())   == "11655326c708d70319be2610e8a57d9a5b959d3b");
        CHECK(sha1_hex(s128.data(), s128.size()) == "ad5b3fdbcb526778c2839d2f151ea753995e26a0");
    }
}

TEST_CASE(LoraUnitFixture, test_lora_load_validation_and_exact_math_cpu) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);

    constexpr int64_t kIn   = 32;
    constexpr int64_t kOut  = 24;
    constexpr int64_t kTok  = 5;
    constexpr int64_t kR1   = 4;
    constexpr int64_t kR2   = 6;

    ggml_init_params wip{};
    wip.mem_size = 16 * ggml_tensor_overhead();
    wip.no_alloc = true;
    ggml_context * wctx = ggml_init(wip);
    ggml_tensor * W = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, kIn, kOut);
    ggml_set_name(W, "blk.0.attn_q.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
    CHECK(wbuf != nullptr);

    const std::vector<float> W_vals = make_deterministic((size_t)(kIn * kOut), 101);
    ggml_backend_tensor_set(W, W_vals.data(), 0, W_vals.size() * sizeof(float));

    const std::unordered_map<std::string, const ggml_tensor *> targets = {
        {"blk.0.attn_q.weight", W},
    };

    // Unmatched tensor name fails fast.
    {
        TempFile f("unmatched");
        SyntheticLoraDesc d;
        d.tensors.push_back({"blk.99.attn_q.weight.lora_a", GGML_TYPE_F32, kIn, kR1, make_deterministic((size_t)(kIn * kR1), 102)});
        d.tensors.push_back({"blk.99.attn_q.weight.lora_b", GGML_TYPE_F32, kR1, kOut, make_deterministic((size_t)(kR1 * kOut), 103)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraWeights loaded;
        std::string err;
        CHECK(!load_lora_adapters({{f.path, 1.0f}}, "qwen35", targets, cpu, loaded, err));
        CHECK(err.find("no matching LoRA-enabled base weight") != std::string::npos);
        CHECK(loaded.empty());
    }

    // Shape mismatch against base tensor fails fast.
    {
        TempFile f("bad_shape");
        SyntheticLoraDesc d;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, kIn + 4, kR1, make_deterministic((size_t)((kIn + 4) * kR1), 104)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, kR1, kOut, make_deterministic((size_t)(kR1 * kOut), 105)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraWeights loaded;
        std::string err;
        CHECK(!load_lora_adapters({{f.path, 1.0f}}, "qwen35", targets, cpu, loaded, err));
        CHECK(err.find("shape mismatch") != std::string::npos);
        CHECK(loaded.empty());
    }

    // Write two valid adapters (F32 with alpha=8, and BF16 without alpha) and
    // verify stacked additive composition against FP64 reference.
    TempFile f1("math_a1");
    TempFile f2("math_a2");
    const std::vector<float> A1 = make_deterministic((size_t)(kIn * kR1), 201);
    const std::vector<float> B1 = make_deterministic((size_t)(kR1 * kOut), 202);
    const std::vector<float> A2 = make_deterministic((size_t)(kIn * kR2), 203);
    const std::vector<float> B2 = make_deterministic((size_t)(kR2 * kOut), 204);

    {
        SyntheticLoraDesc d1;
        d1.alpha = 8.0f;
        d1.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, kIn, kR1, A1});
        d1.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, kR1, kOut, B1});
        CHECK(write_synthetic_lora_gguf(f1.path, d1));

        SyntheticLoraDesc d2;
        d2.write_alpha = false;  // No alpha => scale applied directly without / rank
        d2.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_BF16, kIn, kR2, A2});
        d2.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_BF16, kR2, kOut, B2});
        CHECK(write_synthetic_lora_gguf(f2.path, d2));
    }

    auto run_eval = [&](const LoraWeights * lora, const std::vector<float> & X) {
        ggml_init_params gip{};
        gip.mem_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096;
        gip.no_alloc = true;
        ggml_context * gctx = ggml_init(gip);
        ggml_cgraph * gf = ggml_new_graph(gctx);

        ggml_tensor * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, kIn, kTok);
        ggml_set_input(x);
        ggml_tensor * y = lora_apply(gctx, lora, W, x, ggml_mul_mat(gctx, W, x));
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(alloc, gf));
        ggml_backend_tensor_set(x, X.data(), 0, X.size() * sizeof(float));
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> out((size_t)(kOut * kTok));
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        return out;
    };

    const std::vector<float> X = make_deterministic((size_t)(kIn * kTok), 301, 1.0f);
    const std::vector<float> y_base = run_eval(nullptr, X);

    // Zero scale produces bit-identical output to no-LoRA, allocates zero
    // device bytes, and leaves base weight unregistered so fused paths stay active.
    {
        LoraWeights zero_lora;
        std::string err;
        CHECK(load_lora_adapters({{f1.path, 0.0f}}, "qwen35", targets, cpu, zero_lora, err));
        CHECK(zero_lora.buffer_bytes() == 0);
        CHECK(!zero_lora.has(W));
        CHECK(zero_lora.content_digests.size() == 1);
        const std::vector<float> y_zero = run_eval(&zero_lora, X);
        CHECK(y_zero == y_base);
    }

    // Explicit alpha == 0 matches llama.cpp fallback: scale applied directly (NOT suppressed).
    {
        TempFile f_a0("alpha_zero");
        SyntheticLoraDesc d0;
        d0.write_alpha = true;
        d0.alpha = 0.0f;
        d0.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, kIn, kR1, A1});
        d0.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, kR1, kOut, B1});
        CHECK(write_synthetic_lora_gguf(f_a0.path, d0));

        LoraWeights loaded_a0;
        std::string err;
        CHECK(load_lora_adapters({{f_a0.path, 0.5f}}, "qwen35", targets, cpu, loaded_a0, err));
        CHECK(loaded_a0.has(W));
        const std::vector<float> y_got = run_eval(&loaded_a0, X);
        std::vector<float> y_ref = ref_linear(kIn, kOut, kTok, W_vals, X);
        ref_add_lora(kIn, kR1, kOut, kTok, A1, B1, 0.5f, X, y_ref);
        CHECK(max_abs_diff_finite(y_got, y_ref) < 1e-4f);
    }

    // Tiny positive FLOAT64 alpha must NOT trigger the alpha==0 fallback.
    {
        TempFile f_tiny("alpha_tiny_f64");
        SyntheticLoraDesc dt;
        dt.write_alpha = true;
        dt.alpha_f64 = true;
        dt.alpha = 1e-50;
        dt.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, kIn, kR1, A1});
        dt.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, kR1, kOut, B1});
        CHECK(write_synthetic_lora_gguf(f_tiny.path, dt));

        LoraWeights loaded_tiny;
        std::string err;
        CHECK(load_lora_adapters({{f_tiny.path, 1.0f}}, "qwen35", targets, cpu, loaded_tiny, err));
        const std::vector<float> y_got = run_eval(&loaded_tiny, X);
        CHECK(y_got == y_base);
    }

    // Duplicate alias spellings (with and without .weight) within one adapter fail fast.
    {
        TempFile f_dup("dup_alias");
        SyntheticLoraDesc dd;
        dd.tensors.push_back({"blk.0.attn_q.lora_a",        GGML_TYPE_F32, kIn, kR1, A1});
        dd.tensors.push_back({"blk.0.attn_q.lora_b",        GGML_TYPE_F32, kR1, kOut, B1});
        dd.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, kIn, kR1, A1});
        dd.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, kR1, kOut, B1});
        CHECK(write_synthetic_lora_gguf(f_dup.path, dd));

        LoraWeights loaded_dup;
        std::string err;
        CHECK(!load_lora_adapters({{f_dup.path, 1.0f}}, "qwen35", targets, cpu, loaded_dup, err));
        CHECK(err.find("duplicate target weight") != std::string::npos);
        CHECK(loaded_dup.empty());
    }

    // Effective scale computed in double precision: representable scale*alpha/rank
    // succeeds without intermediate overflow, while true float32 overflow fails fast.
    {
        TempFile f_big("scale_overflow");
        SyntheticLoraDesc db;
        db.alpha = (float)kR1;  // alpha / rank == 1.0
        db.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, kIn, kR1, A1});
        db.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, kR1, kOut, B1});
        CHECK(write_synthetic_lora_gguf(f_big.path, db));

        LoraWeights loaded_ok;
        std::string err;
        CHECK(load_lora_adapters({{f_big.path, 3e38f}}, "qwen35", targets, cpu, loaded_ok, err));

        // alpha=8, rank=4 -> 3e38 * 2 = 6e38 > FLT_MAX -> rejected.
        LoraWeights loaded_ovf;
        CHECK(!load_lora_adapters({{f1.path, 3e38f}}, "qwen35", targets, cpu, loaded_ovf, err));
        CHECK(err.find("overflows float32") != std::string::npos);
    }

    // Reload digest check via load_or_reload_lora_adapters: unchanged file
    // succeeds and pins digests; mutated file fails fast; buffers use WEIGHTS usage.
    {
        TempFile f_mut("digest_check");
        SyntheticLoraDesc dm;
        dm.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, kIn, kR1, A1});
        dm.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, kR1, kOut, B1});
        CHECK(write_synthetic_lora_gguf(f_mut.path, dm));

        std::shared_ptr<LoraWeights> loaded;
        std::vector<std::array<uint8_t, 20>> pinned_digests;
        std::string err;
        CHECK(load_or_reload_lora_adapters({{f_mut.path, 1.0f}}, "qwen35", targets, cpu,
                                           loaded, pinned_digests, err));
        CHECK(loaded != nullptr);
        CHECK(pinned_digests.size() == 1);
        CHECK(loaded->bufs.size() == 1);
        CHECK(ggml_backend_buffer_get_usage(loaded->bufs[0]) ==
              GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        CHECK(load_or_reload_lora_adapters({{f_mut.path, 1.0f}}, "qwen35", targets, cpu,
                                           loaded, pinned_digests, err));
        CHECK(loaded != nullptr);

        // Rewrite with different tensor data (same size) -> digest mismatch.
        dm.tensors[0].values_f32[0] += 1.0f;
        CHECK(write_synthetic_lora_gguf(f_mut.path, dm));
        CHECK(!load_or_reload_lora_adapters({{f_mut.path, 1.0f}}, "qwen35", targets, cpu,
                                            loaded, pinned_digests, err));
        CHECK(loaded == nullptr);
        CHECK(err.find("changed on disk") != std::string::npos);
    }

    // Half-precision (F16) activation input to lora_apply casts cleanly to F32.
    {
        LoraWeights single;
        std::string err;
        CHECK(load_lora_adapters({{f1.path, 0.5f}}, "qwen35", targets, cpu, single, err));

        ggml_init_params gip{};
        gip.mem_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096;
        gip.no_alloc = true;
        ggml_context * gctx = ggml_init(gip);
        ggml_cgraph * gf = ggml_new_graph(gctx);

        ggml_tensor * x_f16 = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, kIn, kTok);
        ggml_set_input(x_f16);
        ggml_tensor * x_f32 = ggml_cast(gctx, x_f16, GGML_TYPE_F32);
        ggml_tensor * base_y = ggml_mul_mat(gctx, W, x_f32);
        ggml_tensor * y = lora_apply(gctx, &single, W, x_f16, base_y);
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(alloc, gf));
        std::vector<ggml_fp16_t> X_f16(X.size());
        ggml_fp32_to_fp16_row(X.data(), X_f16.data(), (int64_t)X.size());
        ggml_backend_tensor_set(x_f16, X_f16.data(), 0, X_f16.size() * sizeof(ggml_fp16_t));
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> y_got((size_t)(kOut * kTok));
        ggml_backend_tensor_get(y, y_got.data(), 0, y_got.size() * sizeof(float));
        ggml_gallocr_free(alloc);
        ggml_free(gctx);

        std::vector<float> y_ref = ref_linear(kIn, kOut, kTok, W_vals, X);
        ref_add_lora(kIn, kR1, kOut, kTok, A1, B1, 0.5f * 8.0f / (float)kR1, X, y_ref);
        CHECK(max_abs_diff_finite(y_got, y_ref) < 5e-3f);
    }

    // Stacked adapters match double-precision reference.
    {
        const float scale1 = 0.6f;
        const float scale2 = -0.35f;
        LoraWeights stacked;
        std::string err;
        CHECK(load_lora_adapters({{f1.path, scale1}, {f2.path, scale2}},
                                 "qwen35", targets, cpu, stacked, err));
        CHECK(stacked.total_pairs() == 2);
        CHECK(stacked.count_for(W) == 2);

        const std::vector<float> y_got = run_eval(&stacked, X);
        std::vector<float> y_ref = ref_linear(kIn, kOut, kTok, W_vals, X);
        ref_add_lora(kIn, kR1, kOut, kTok, A1, B1, scale1 * 8.0f / (float)kR1, X, y_ref);
        ref_add_lora(kIn, kR2, kOut, kTok, A2, B2, scale2, X, y_ref);

        // BF16 rounding tolerance on A2/B2.
        CHECK(max_abs_diff_finite(y_got, y_ref) < 5e-3f);

        // GGML_PREC_F32 propagates onto both LoRA matmuls (used by DeepSeek4.1 Engram).
        ggml_init_params gip{};
        gip.mem_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096;
        gip.no_alloc = true;
        ggml_context * gctx = ggml_init(gip);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, kIn, kTok);
        ggml_tensor * y = lora_mul_mat(gctx, &stacked, W, x, GGML_PREC_F32);
        ggml_build_forward_expand(gf, y);
        int mm_count = 0;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * n = ggml_graph_node(gf, i);
            if (n->op == GGML_OP_MUL_MAT) {
                ++mm_count;
                CHECK(ggml_prec(n->op_params[0]) == GGML_PREC_F32);
            }
        }
        CHECK(mm_count == 5);  // 1 base + 2 adapters * (A + B)
        ggml_free(gctx);
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(cpu);
}

TEST_CASE(LoraUnitFixture, test_qwen35_synthetic_forward_matches_merged_weights) {
    // End-to-end Qwen3.5 (GDN layer 0 + full-attention layer 1 + SwiGLU FFN +
    // lm_head) parity test: graph-side LoRA application on a synthetic GGUF
    // adapter must match explicitly merged base weights to FP32 tolerance, and
    // scale=0 must be bit-identical to unadapted base weights.
    auto make_target = []() {
        return std::make_unique<luce_test::TinyGdnTarget>(
            ggml_backend_cpu_init(), /*state_dim=*/16, /*raw_gates=*/false);
    };
    auto t_base   = make_target();
    auto t_lora   = make_target();
    auto t_merged = make_target();
    CHECK(t_base->ok && t_lora->ok && t_merged->ok);

    constexpr int64_t kRank = 4;
    constexpr float kAlpha  = 8.0f;
    constexpr float kScale  = 0.75f;
    constexpr float kEff    = kScale * kAlpha / (float)kRank;

    struct TargetEntry {
        std::string   name;
        ggml_tensor * merged_w;
        uint32_t      seed;
    };
    std::vector<TargetEntry> adapted = {
        {"blk.0.attn_qkv.weight",    t_merged->w.layers[0].wqkv,      401},
        {"blk.0.attn_gate.weight",   t_merged->w.layers[0].wqkv_gate, 402},
        {"blk.0.ssm_beta.weight",    t_merged->w.layers[0].ssm_beta,  403},
        {"blk.0.ssm_alpha.weight",   t_merged->w.layers[0].ssm_alpha, 404},
        {"blk.0.ssm_out.weight",     t_merged->w.layers[0].ssm_out,   405},
        {"blk.0.ffn_gate.weight",    t_merged->w.layers[0].w_gate,    406},
        {"blk.0.ffn_up.weight",      t_merged->w.layers[0].w_up,      407},
        {"blk.0.ffn_down.weight",    t_merged->w.layers[0].w_down,    408},
        {"blk.1.attn_q.weight",      t_merged->w.layers[1].wq,        409},
        {"blk.1.attn_k.weight",      t_merged->w.layers[1].wk,        410},
        {"blk.1.attn_v.weight",      t_merged->w.layers[1].wv,        411},
        {"blk.1.attn_output.weight", t_merged->w.layers[1].wo,        412},
        {"blk.1.ffn_gate.weight",    t_merged->w.layers[1].w_gate,    413},
        {"blk.1.ffn_up.weight",      t_merged->w.layers[1].w_up,      414},
        {"blk.1.ffn_down.weight",    t_merged->w.layers[1].w_down,    415},
        {"output.weight",            t_merged->w.output,              416},
    };

    TempFile adapter_file("qwen35_e2e");
    SyntheticLoraDesc desc;
    desc.arch  = "qwen35";
    desc.alpha = kAlpha;
    for (const TargetEntry & te : adapted) {
        const int64_t in_dim  = te.merged_w->ne[0];
        const int64_t out_dim = te.merged_w->ne[1];
        std::vector<float> A = make_deterministic((size_t)(in_dim * kRank), te.seed, 0.15f);
        std::vector<float> B = make_deterministic((size_t)(kRank * out_dim), te.seed + 1000u, 0.15f);
        desc.tensors.push_back({te.name + ".lora_a", GGML_TYPE_F32, in_dim, kRank, A});
        desc.tensors.push_back({te.name + ".lora_b", GGML_TYPE_F32, kRank, out_dim, B});
        merge_lora_into_f32_weight(te.merged_w, kRank, A, B, kEff);
    }
    CHECK(write_synthetic_lora_gguf(adapter_file.path, desc));

    auto run_forward = [&](luce_test::TinyGdnTarget & tgt,
                           const std::vector<int32_t> & tokens) {
        const int n_tok = (int)tokens.size();
        const int hidden = tgt.w.n_embd;
        const int vocab  = tgt.w.n_vocab;
        std::vector<float> emb((size_t)(hidden * n_tok));
        CHECK(tgt.w.embedder.embed(tokens.data(), n_tok, emb.data()));

        std::vector<int32_t> pos((size_t)(4 * n_tok), 0);
        for (int i = 0; i < n_tok; ++i) {
            pos[(size_t)i] = i;
            pos[(size_t)(n_tok + i)] = i;
            pos[(size_t)(2 * n_tok + i)] = i;
        }
        std::vector<ggml_fp16_t> mask((size_t)(n_tok * n_tok));
        for (int q = 0; q < n_tok; ++q) {
            for (int k = 0; k < n_tok; ++k) {
                mask[(size_t)(q * n_tok + k)] =
                    ggml_fp32_to_fp16(k <= q ? 0.0f : -INFINITY);
            }
        }

        const size_t lora_extra = tgt.w.lora ? tgt.w.lora->total_pairs() * 4 : 0;
        const size_t n_nodes = 4096 + lora_extra;
        ggml_init_params gip{};
        gip.mem_size = ggml_tensor_overhead() * (2048 + lora_extra) +
                       ggml_graph_overhead_custom(n_nodes, false) + 2 * 1024 * 1024;
        gip.no_alloc = true;
        ggml_context * ctx = ggml_init(gip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes, false);

        ggml_tensor * inp_emb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, n_tok, 1);
        ggml_tensor * pos_t   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n_tok);
        ggml_tensor * mask_t  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_tok, n_tok);
        ggml_set_input(inp_emb);
        ggml_set_input(pos_t);
        ggml_set_input(mask_t);

        QwenGraphInputs gi{};
        gi.inp_embed = inp_emb;
        gi.positions = pos_t;
        gi.attn_mask = mask_t;
        gi.n_tokens  = n_tok;
        gi.kv_start  = 0;
        gi.capture_layers = false;
        gi.logits_tail_rows = 1;

        QwenGraphOutputs go = build_qwen35_graph(ctx, gf, tgt.w, tgt.cache, gi);
        CHECK(go.logits != nullptr);
        ggml_set_output(go.logits);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(tgt.backend));
        CHECK(ggml_gallocr_alloc_graph(alloc, gf));
        ggml_backend_tensor_set(inp_emb, emb.data(), 0, emb.size() * sizeof(float));
        ggml_backend_tensor_set(pos_t, pos.data(), 0, pos.size() * sizeof(int32_t));
        ggml_backend_tensor_set(mask_t, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
        CHECK(ggml_backend_graph_compute(tgt.backend, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> logits((size_t)vocab);
        ggml_backend_tensor_get(go.logits, logits.data(), 0, logits.size() * sizeof(float));
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
        return logits;
    };

    const std::vector<int32_t> prompt = {1, 7, 13, 29};

    // 1. Scale 0.0 -> bit-identical to unadapted base model.
    {
        auto target_map = build_qwen35_lora_target_map(t_lora->w);
        auto zero_lora = std::make_shared<LoraWeights>();
        std::string err;
        CHECK(load_lora_adapters({{adapter_file.path, 0.0f}},
                                 "qwen35", target_map, t_lora->backend, *zero_lora, err));
        t_lora->w.lora = zero_lora;

        const std::vector<float> logits_base = run_forward(*t_base, prompt);
        const std::vector<float> logits_zero = run_forward(*t_lora, prompt);
        CHECK(logits_zero == logits_base);
    }

    // 2. Non-zero scale -> matches merged-weights reference, and clearly differs from base.
    {
        auto t_lora2 = make_target();
        CHECK(t_lora2->ok);
        auto target_map = build_qwen35_lora_target_map(t_lora2->w);
        auto active_lora = std::make_shared<LoraWeights>();
        std::string err;
        CHECK(load_lora_adapters({{adapter_file.path, kScale}},
                                 "qwen35", target_map, t_lora2->backend, *active_lora, err));
        CHECK(active_lora->total_pairs() == adapted.size());
        t_lora2->w.lora = active_lora;

        const std::vector<float> logits_lora   = run_forward(*t_lora2, prompt);
        const std::vector<float> logits_merged = run_forward(*t_merged, prompt);
        CHECK(max_abs_diff_finite(logits_lora, logits_merged) < 1e-4f);

        // Ensure the adapter actually perturbed the outputs meaningfully.
        auto t_base2 = make_target();
        CHECK(t_base2->ok);
        const std::vector<float> logits_base2 = run_forward(*t_base2, prompt);
        CHECK(max_abs_diff_finite(logits_lora, logits_base2) > 1e-2f);
    }

    // 3. MoE target map omits shared-expert gate when shared MLP tensors are absent.
    {
        ggml_tensor dummy_router{}, dummy_sh_gate{}, dummy_sh_up{}, dummy_sh_g{}, dummy_sh_d{};
        TargetWeights mw;
        mw.is_moe = true;
        mw.n_layer = 1;
        mw.layers.resize(1);
        mw.layers[0].ffn_gate_inp = &dummy_router;
        mw.layers[0].ffn_gate_inp_shexp = &dummy_sh_gate;

        auto map_no_shexp = build_qwen35_lora_target_map(mw);
        CHECK(map_no_shexp.count("blk.0.ffn_gate_inp.weight") == 1);
        CHECK(map_no_shexp.count("blk.0.ffn_gate_inp_shexp.weight") == 0);

        mw.layers[0].ffn_up_shexp   = &dummy_sh_up;
        mw.layers[0].ffn_gate_shexp = &dummy_sh_g;
        mw.layers[0].ffn_down_shexp = &dummy_sh_d;
        auto map_with_shexp = build_qwen35_lora_target_map(mw);
        CHECK(map_with_shexp.count("blk.0.ffn_gate_inp_shexp.weight") == 1);
        CHECK(map_with_shexp.count("blk.0.ffn_up_shexp.weight") == 1);
    }
}

TEST_CASE(LoraUnitFixture, test_props_reports_configured_loras) {
    ServerConfig cfg;
    cfg.arch       = "qwen35";
    cfg.model_path = "/tmp/fake/model.gguf";
    cfg.loras.push_back(LoraAdapterSpec{"/tmp/fake/a.gguf", 0.5f});
    cfg.loras.push_back(LoraAdapterSpec{"/tmp/fake/b.gguf", 1.25f});

    Tokenizer tok;
    PrefixCache pc(0, tok);
    ToolMemory tm;
    const json body = build_props_body(cfg, pc, tm);
    CHECK(body["runtime"].contains("loras"));
    CHECK(body["runtime"]["loras"].is_array());
    CHECK(body["runtime"]["loras"].size() == 2);
    CHECK(body["runtime"]["loras"][0]["path"] == "/tmp/fake/a.gguf");
    CHECK(std::fabs(body["runtime"]["loras"][0]["scale"].get<double>() - 0.5) < 1e-6);
    CHECK(body["runtime"]["loras"][1]["path"] == "/tmp/fake/b.gguf");
    CHECK(std::fabs(body["runtime"]["loras"][1]["scale"].get<double>() - 1.25) < 1e-6);

    // Auto placement permits LayerSplit on kBoth arches (qwen35, gemma4) with --lora,
    // while still blocking auto ExpertParallel (moe_hybrid) on deepseek4/deepseek41.
    BackendArgs bargs;
    bargs.loras.push_back(LoraAdapterSpec{"/tmp/fake/a.gguf", 1.0f});
    CHECK(auto_multi_gpu_technique("qwen35", bargs) == MultiGpuTechnique::LayerSplit);
    CHECK(auto_multi_gpu_technique("gemma4", bargs) == MultiGpuTechnique::LayerSplit);
    CHECK(auto_multi_gpu_technique("deepseek4", bargs) == MultiGpuTechnique::None);
    CHECK(auto_multi_gpu_technique("deepseek41", bargs) == MultiGpuTechnique::None);
}

TEST_CASE(LoraUnitFixture, test_3d_moe_expert_lora_validation_and_mul_mat_id_parity) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);

    constexpr int64_t kIn   = 16;
    constexpr int64_t kOut  = 12;
    constexpr int64_t kExp  = 4;
    constexpr int64_t kR1   = 3;  // Odd rank exercises AMD mmvf fallback / unaligned rank math
    constexpr int64_t kR2   = 2;
    constexpr int64_t kTopK = 2;
    constexpr int64_t kTok  = 3;

    // 4D tensor is rejected at parse time.
    {
        TempFile f4d("bad_4d");
        SyntheticLoraDesc d;
        d.arch = "qwen35moe";
        d.tensors.push_back({"blk.0.ffn_gate_exps.weight.lora_a", GGML_TYPE_F32, kIn, kR1,
                             make_deterministic((size_t)(kIn * kR1 * kExp * 2), 501), kExp, 2});
        d.tensors.push_back({"blk.0.ffn_gate_exps.weight.lora_b", GGML_TYPE_F32, kR1, kOut,
                             make_deterministic((size_t)(kR1 * kOut * kExp * 2), 502), kExp, 2});
        CHECK(write_synthetic_lora_gguf(f4d.path, d));
        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f4d.path, info, err));
        CHECK(err.find("2D or 3D") != std::string::npos);
    }

    // Mismatched ne[2] between lora_a and lora_b is rejected.
    {
        TempFile fexp("bad_exp");
        SyntheticLoraDesc d;
        d.arch = "qwen35moe";
        d.tensors.push_back({"blk.0.ffn_gate_exps.weight.lora_a", GGML_TYPE_F32, kIn, kR1,
                             make_deterministic((size_t)(kIn * kR1 * kExp), 503), kExp, 1});
        d.tensors.push_back({"blk.0.ffn_gate_exps.weight.lora_b", GGML_TYPE_F32, kR1, kOut,
                             make_deterministic((size_t)(kR1 * kOut * (kExp - 1)), 504), kExp - 1, 1});
        CHECK(write_synthetic_lora_gguf(fexp.path, d));
        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(fexp.path, info, err));
        CHECK(err.find("expert count mismatch") != std::string::npos);
    }

    // Allocate 3D base expert weight W [kIn, kOut, kExp] on CPU.
    ggml_init_params wip{};
    wip.mem_size = 16 * ggml_tensor_overhead() + 4096;
    wip.no_alloc = true;
    ggml_context * wctx = ggml_init(wip);
    ggml_tensor * W3 = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, kIn, kOut, kExp);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
    CHECK(wbuf != nullptr);
    const std::vector<float> W3_vals = make_deterministic((size_t)(kIn * kOut * kExp), 510, 0.3f);
    ggml_backend_tensor_set(W3, W3_vals.data(), 0, W3_vals.size() * sizeof(float));

    std::unordered_map<std::string, const ggml_tensor *> targets = {
        {"blk.0.ffn_gate_exps.weight", W3},
    };

    const std::vector<float> A1 = make_deterministic((size_t)(kIn * kR1 * kExp), 511, 0.2f);
    const std::vector<float> B1 = make_deterministic((size_t)(kR1 * kOut * kExp), 512, 0.2f);
    const std::vector<float> A2 = make_deterministic((size_t)(kIn * kR2 * kExp), 513, 0.2f);
    const std::vector<float> B2 = make_deterministic((size_t)(kR2 * kOut * kExp), 514, 0.2f);

    TempFile f1("3d_f32");
    TempFile f2("3d_bf16");
    {
        SyntheticLoraDesc d1;
        d1.arch  = "qwen35moe";
        d1.alpha = 6.0f;  // alpha / rank = 6 / 3 = 2.0
        d1.tensors.push_back({"blk.0.ffn_gate_exps.weight.lora_a", GGML_TYPE_F32, kIn, kR1, A1, kExp, 1});
        d1.tensors.push_back({"blk.0.ffn_gate_exps.weight.lora_b", GGML_TYPE_F32, kR1, kOut, B1, kExp, 1});
        CHECK(write_synthetic_lora_gguf(f1.path, d1));

        SyntheticLoraDesc d2;
        d2.arch        = "qwen35moe";
        d2.write_alpha = false;
        d2.tensors.push_back({"blk.0.ffn_gate_exps.weight.lora_a", GGML_TYPE_BF16, kIn, kR2, A2, kExp, 1});
        d2.tensors.push_back({"blk.0.ffn_gate_exps.weight.lora_b", GGML_TYPE_BF16, kR2, kOut, B2, kExp, 1});
        CHECK(write_synthetic_lora_gguf(f2.path, d2));
    }

    // Inspect reports n_expert == kExp and estimate_lora_adapters_bytes scales by n_expert.
    {
        LoraGgufInfo info;
        std::string err;
        CHECK(inspect_lora_gguf(f1.path, info, err));
        CHECK(info.pairs.size() == 1);
        CHECK(info.pairs[0].in_dim == kIn);
        CHECK(info.pairs[0].rank == kR1);
        CHECK(info.pairs[0].out_dim == kOut);
        CHECK(info.pairs[0].n_expert == kExp);

        const uint64_t est = estimate_lora_adapters_bytes({{f1.path, 1.0f}}, cpu);
        const uint64_t expected = (uint64_t)(kIn * kR1 + kR1 * kOut) * (uint64_t)kExp * sizeof(float);
        CHECK(est == expected);
    }

    // 2D LoRA against 3D base tensor fails shape check.
    {
        TempFile f2d("2d_vs_3d");
        SyntheticLoraDesc d;
        d.arch = "qwen35moe";
        d.tensors.push_back({"blk.0.ffn_gate_exps.weight.lora_a", GGML_TYPE_F32, kIn, kR1,
                             make_deterministic((size_t)(kIn * kR1), 515), 1, 1});
        d.tensors.push_back({"blk.0.ffn_gate_exps.weight.lora_b", GGML_TYPE_F32, kR1, kOut,
                             make_deterministic((size_t)(kR1 * kOut), 516), 1, 1});
        CHECK(write_synthetic_lora_gguf(f2d.path, d));
        LoraWeights bad;
        std::string err;
        CHECK(!load_lora_adapters({{f2d.path, 1.0f}}, "qwen35moe", targets, cpu, bad, err));
        CHECK(err.find("shape mismatch") != std::string::npos);
    }

    // Expert routing IDs [kTopK, kTok]
    const std::vector<int32_t> ids_vals = {
        0, 2,   // tok 0 -> experts 0, 2
        3, 1,   // tok 1 -> experts 3, 1
        2, 0,   // tok 2 -> experts 2, 0
    };

    auto eval_mmid = [&](const LoraWeights * lora, const std::vector<float> & X, int64_t x_ne1) {
        ggml_init_params gip{};
        gip.mem_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096;
        gip.no_alloc = true;
        ggml_context * gctx = ggml_init(gip);
        ggml_cgraph * gf = ggml_new_graph(gctx);

        ggml_tensor * x = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, kIn, x_ne1, kTok);
        ggml_tensor * ids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, kTopK, kTok);
        ggml_set_input(x);
        ggml_set_input(ids);
        ggml_tensor * y = lora_mul_mat_id(gctx, lora, W3, x, ids);
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(alloc, gf));
        ggml_backend_tensor_set(x, X.data(), 0, X.size() * sizeof(float));
        ggml_backend_tensor_set(ids, ids_vals.data(), 0, ids_vals.size() * sizeof(int32_t));
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> out((size_t)(kOut * kTopK * kTok));
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        return out;
    };

    auto ref_mmid = [&](const std::vector<float> & X, int64_t x_ne1,
                        float s1, float s2) {
        std::vector<float> out((size_t)(kOut * kTopK * kTok), 0.0f);
        for (int64_t t = 0; t < kTok; ++t) {
            for (int64_t k = 0; k < kTopK; ++k) {
                const int64_t e = ids_vals[(size_t)(t * kTopK + k)];
                const int64_t x_slot = (x_ne1 == 1) ? 0 : k;
                const float * x_row = X.data() + (size_t)((t * x_ne1 + x_slot) * kIn);
                std::vector<float> x_vec(x_row, x_row + kIn);

                const float * w_exp = W3_vals.data() + (size_t)(e * kIn * kOut);
                std::vector<float> w_vec(w_exp, w_exp + kIn * kOut);
                std::vector<float> y = ref_linear(kIn, kOut, 1, w_vec, x_vec);

                if (s1 != 0.0f) {
                    const float * a_exp = A1.data() + (size_t)(e * kIn * kR1);
                    const float * b_exp = B1.data() + (size_t)(e * kR1 * kOut);
                    ref_add_lora(kIn, kR1, kOut, 1,
                                 std::vector<float>(a_exp, a_exp + kIn * kR1),
                                 std::vector<float>(b_exp, b_exp + kR1 * kOut),
                                 s1, x_vec, y);
                }
                if (s2 != 0.0f) {
                    const float * a_exp = A2.data() + (size_t)(e * kIn * kR2);
                    const float * b_exp = B2.data() + (size_t)(e * kR2 * kOut);
                    ref_add_lora(kIn, kR2, kOut, 1,
                                 std::vector<float>(a_exp, a_exp + kIn * kR2),
                                 std::vector<float>(b_exp, b_exp + kR2 * kOut),
                                 s2, x_vec, y);
                }
                std::memcpy(out.data() + (size_t)((t * kTopK + k) * kOut),
                            y.data(), (size_t)kOut * sizeof(float));
            }
        }
        return out;
    };

    const float scale1 = 0.5f;
    const float scale2 = -0.75f;
    LoraWeights stacked;
    std::string err;
    CHECK(load_lora_adapters({{f1.path, scale1}, {f2.path, scale2}},
                             "qwen35moe", targets, cpu, stacked, err));
    CHECK(stacked.total_pairs() == 2);

    // Case A: gate/up shape (X ne[1] == 1 broadcast over top-k experts)
    {
        const std::vector<float> X_bcast = make_deterministic((size_t)(kIn * 1 * kTok), 520, 0.8f);
        const std::vector<float> y_got = eval_mmid(&stacked, X_bcast, 1);
        const std::vector<float> y_ref = ref_mmid(X_bcast, 1, scale1 * 6.0f / (float)kR1, scale2);
        CHECK(max_abs_diff_finite(y_got, y_ref) < 5e-3f);

        LoraWeights zero;
        CHECK(load_lora_adapters({{f1.path, 0.0f}}, "qwen35moe", targets, cpu, zero, err));
        CHECK(eval_mmid(&zero, X_bcast, 1) == eval_mmid(nullptr, X_bcast, 1));
    }

    // Case B: down shape (X ne[1] == kTopK, distinct input per routed expert)
    {
        const std::vector<float> X_down = make_deterministic((size_t)(kIn * kTopK * kTok), 521, 0.8f);
        const std::vector<float> y_got = eval_mmid(&stacked, X_down, kTopK);
        const std::vector<float> y_ref = ref_mmid(X_down, kTopK, scale1 * 6.0f / (float)kR1, scale2);
        CHECK(max_abs_diff_finite(y_got, y_ref) < 5e-3f);
    }

    // Case C: quantized Q8_0 3D LoRA dequantization across all ne[1]*ne[2] rows.
    {
        constexpr int64_t qIn = 32, qR = 32, qOut = 32, qExp = 3;
        ggml_init_params qip{};
        qip.mem_size = 16 * ggml_tensor_overhead() + 4096;
        qip.no_alloc = true;
        ggml_context * qctx = ggml_init(qip);
        ggml_tensor * Wq = ggml_new_tensor_3d(qctx, GGML_TYPE_F32, qIn, qOut, qExp);
        ggml_backend_buffer_t qbuf = ggml_backend_alloc_ctx_tensors(qctx, cpu);
        const std::vector<float> Wq_vals = make_deterministic((size_t)(qIn * qOut * qExp), 530, 0.2f);
        ggml_backend_tensor_set(Wq, Wq_vals.data(), 0, Wq_vals.size() * sizeof(float));

        const std::vector<float> Aq = make_deterministic((size_t)(qIn * qR * qExp), 531, 0.2f);
        const std::vector<float> Bq = make_deterministic((size_t)(qR * qOut * qExp), 532, 0.2f);
        TempFile fq("3d_q8_0");
        SyntheticLoraDesc dq;
        dq.arch = "deepseek4";
        dq.write_alpha = false;
        dq.tensors.push_back({"blk.0.ffn_down_exps.weight.lora_a", GGML_TYPE_Q8_0, qIn, qR, Aq, qExp, 1});
        dq.tensors.push_back({"blk.0.ffn_down_exps.weight.lora_b", GGML_TYPE_Q8_0, qR, qOut, Bq, qExp, 1});
        CHECK(write_synthetic_lora_gguf(fq.path, dq));

        std::unordered_map<std::string, const ggml_tensor *> qtargets = {
            {"blk.0.ffn_down_exps.weight", Wq},
        };
        LoraWeights qloaded;
        CHECK(load_lora_adapters({{fq.path, 0.5f}}, "deepseek4", qtargets, cpu, qloaded, err));
        CHECK(qloaded.has(Wq));

        // Evaluate last expert (e = 2) to prove rows beyond slice 0 were dequantized.
        const std::vector<float> Xq = make_deterministic((size_t)qIn, 533, 0.5f);
        const int32_t qid = 2;
        ggml_init_params gip{};
        gip.mem_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096;
        gip.no_alloc = true;
        ggml_context * gctx = ggml_init(gip);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * x = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, qIn, 1, 1);
        ggml_tensor * ids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, 1, 1);
        ggml_set_input(x);
        ggml_set_input(ids);
        ggml_tensor * y = lora_mul_mat_id(gctx, &qloaded, Wq, x, ids);
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(alloc, gf));
        ggml_backend_tensor_set(x, Xq.data(), 0, Xq.size() * sizeof(float));
        ggml_backend_tensor_set(ids, &qid, 0, sizeof(qid));
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        std::vector<float> y_got((size_t)qOut);
        ggml_backend_tensor_get(y, y_got.data(), 0, y_got.size() * sizeof(float));
        ggml_gallocr_free(alloc);
        ggml_free(gctx);

        const float * w2 = Wq_vals.data() + (size_t)(2 * qIn * qOut);
        const float * a2 = Aq.data() + (size_t)(2 * qIn * qR);
        const float * b2 = Bq.data() + (size_t)(2 * qR * qOut);
        std::vector<float> y_ref = ref_linear(qIn, qOut, 1, std::vector<float>(w2, w2 + qIn * qOut), Xq);
        ref_add_lora(qIn, qR, qOut, 1,
                     std::vector<float>(a2, a2 + qIn * qR),
                     std::vector<float>(b2, b2 + qR * qOut), 0.5f, Xq, y_ref);
        CHECK(max_abs_diff_finite(y_got, y_ref) < 2e-2f);

        ggml_backend_buffer_free(qbuf);
        ggml_free(qctx);
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(cpu);
}

TEST_CASE(LoraUnitFixture, test_deepseek4_grouped_output_a_lora_math) {
    // Verify DeepSeek4's grouped 3D attn_output_a LoRA formulation:
    // base weight is 2D [group_dim, n_lora_o * n_groups] reshaped to 3D
    // [group_dim, n_lora_o, n_groups], and LoRA (A [group_dim, rank],
    // B [rank, n_lora_o * n_groups]) matches explicitly merged (W + scale * B @ A).
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);

    constexpr int64_t kGroupDim = 8;
    constexpr int64_t kLoraO    = 6;
    constexpr int64_t kGroups   = 3;
    constexpr int64_t kRank     = 3;
    constexpr int64_t kTok      = 2;
    constexpr float   kScale    = 0.75f;

    ggml_init_params wip{};
    wip.mem_size = 16 * ggml_tensor_overhead() + 4096;
    wip.no_alloc = true;
    ggml_context * wctx = ggml_init(wip);
    ggml_tensor * W_base   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, kGroupDim, kLoraO * kGroups);
    ggml_tensor * W_merged = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, kGroupDim, kLoraO * kGroups);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
    CHECK(wbuf != nullptr);

    const std::vector<float> W_vals = make_deterministic((size_t)(kGroupDim * kLoraO * kGroups), 601, 0.25f);
    const std::vector<float> A_vals = make_deterministic((size_t)(kGroupDim * kRank), 602, 0.25f);
    const std::vector<float> B_vals = make_deterministic((size_t)(kRank * kLoraO * kGroups), 603, 0.25f);
    ggml_backend_tensor_set(W_base, W_vals.data(), 0, W_vals.size() * sizeof(float));
    ggml_backend_tensor_set(W_merged, W_vals.data(), 0, W_vals.size() * sizeof(float));
    merge_lora_into_f32_weight(W_merged, kRank, A_vals, B_vals, kScale);

    TempFile f("ds4_out_a");
    SyntheticLoraDesc desc;
    desc.arch        = "deepseek4";
    desc.write_alpha = false;
    desc.tensors.push_back({"blk.0.attn_output_a.weight.lora_a", GGML_TYPE_F32, kGroupDim, kRank, A_vals});
    desc.tensors.push_back({"blk.0.attn_output_a.weight.lora_b", GGML_TYPE_F32, kRank, kLoraO * kGroups, B_vals});
    CHECK(write_synthetic_lora_gguf(f.path, desc));

    std::unordered_map<std::string, const ggml_tensor *> targets = {
        {"blk.0.attn_output_a.weight", W_base},
    };
    LoraWeights lora;
    std::string err;
    CHECK(load_lora_adapters({{f.path, kScale}}, "deepseek4", targets, cpu, lora, err));
    auto it = lora.by_tensor.find(W_base);
    CHECK(it != lora.by_tensor.end() && it->second.size() == 1);

    const std::vector<float> X = make_deterministic((size_t)(kGroupDim * kTok * kGroups), 604, 0.6f);
    auto run_grouped = [&](ggml_tensor * W, const LoraWeightEntry * lp) {
        ggml_init_params gip{};
        gip.mem_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096;
        gip.no_alloc = true;
        ggml_context * gctx = ggml_init(gip);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * x = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, kGroupDim, kTok, kGroups);
        ggml_set_input(x);
        ggml_tensor * w3 = ggml_reshape_3d(gctx, W, kGroupDim, kLoraO, kGroups);
        ggml_tensor * y = ggml_mul_mat(gctx, w3, x);
        if (lp) {
            ggml_tensor * cur = ggml_mul_mat(gctx, lp->a, x);
            ggml_tensor * b3 = ggml_reshape_3d(gctx, lp->b, lp->b->ne[0], kLoraO, kGroups);
            cur = ggml_mul_mat(gctx, b3, cur);
            cur = ggml_scale(gctx, cur, lp->scale);
            y = ggml_add(gctx, y, cur);
        }
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(alloc, gf));
        ggml_backend_tensor_set(x, X.data(), 0, X.size() * sizeof(float));
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        std::vector<float> out((size_t)(kLoraO * kTok * kGroups));
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        return out;
    };

    const std::vector<float> y_lora   = run_grouped(W_base, &it->second[0]);
    const std::vector<float> y_merged = run_grouped(W_merged, nullptr);
    const std::vector<float> y_base   = run_grouped(W_base, nullptr);
    CHECK(max_abs_diff_finite(y_lora, y_merged) < 1e-5f);
    CHECK(max_abs_diff_finite(y_lora, y_base) > 1e-2f);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(cpu);
}

TEST_CASE(LoraUnitFixture, test_backend_lora_target_maps) {
    ggml_tensor d[32]{};

    // 1. Qwen3.5 MoE: registers 3D *_exps only when !moe_hybrid.
    {
        TargetWeights mw;
        mw.is_moe = true;
        mw.n_layer = 1;
        mw.layers.resize(1);
        mw.layers[0].ffn_gate_inp     = &d[0];
        mw.layers[0].ffn_gate_up_exps = &d[1];
        mw.layers[0].ffn_down_exps    = &d[2];
        mw.moe_hybrid.reset();
        auto m_hot = build_qwen35_lora_target_map(mw);
        CHECK(m_hot.count("blk.0.ffn_gate_up_exps.weight") == 1);
        CHECK(m_hot.count("blk.0.ffn_down_exps.weight") == 1);

        mw.moe_hybrid = std::make_shared<MoeHybridStorage>();
        auto m_hyb = build_qwen35_lora_target_map(mw);
        CHECK(m_hyb.count("blk.0.ffn_gate_inp.weight") == 0);
        CHECK(m_hyb.count("blk.0.ffn_gate_up_exps.weight") == 0);
        CHECK(m_hyb.count("blk.0.ffn_down_exps.weight") == 0);
    }

    // 2. Gemma4: registers 3D *_exps on MoE layers, omits on dense lead layers.
    {
        Gemma4Weights gw;
        gw.n_layer = 2;
        gw.n_layer_dense_lead = 1;
        gw.n_expert = 8;
        gw.layers.resize(2);
        gw.layers[0].ffn_gate_up_exps = &d[0];
        gw.layers[1].ffn_gate_inp     = &d[1];
        gw.layers[1].ffn_gate_up_exps = &d[2];
        gw.layers[1].ffn_down_exps    = &d[3];
        auto gm = build_gemma4_lora_target_map(gw);
        CHECK(gm.count("blk.0.ffn_gate_up_exps.weight") == 0);
        CHECK(gm.count("blk.1.ffn_gate_inp.weight") == 1);
        CHECK(gm.count("blk.1.ffn_gate_up_exps.weight") == 1);
        CHECK(gm.count("blk.1.ffn_down_exps.weight") == 1);
    }

    // 3. Inkling2 / Inkling2_loop: attention, conv, router, 3D *_exps, loop ctrl.
    {
        Inkling2Weights iw;
        iw.is_loop = true;
        iw.core_start = 1;
        iw.output = &d[0];
        iw.layers.resize(2);
        iw.layers[0].is_swa            = false;
        iw.layers[0].wq                = &d[1];
        iw.layers[0].wo                = &d[2];
        iw.layers[0].attn_k_conv_proj  = &d[3];
        iw.layers[0].ffn_gate_inp      = &d[4];
        iw.layers[0].ffn_gate_up_exps  = &d[5];
        iw.layers[0].ffn_down_exps     = &d[6];
        iw.loop_layers.resize(1);
        iw.loop_layers[0].ctrl_down[0]   = &d[7];
        iw.loop_layers[0].ctrl_gain[0]   = &d[8];
        iw.loop_layers[0].ctrl_forget[0] = &d[9];
        auto im = build_inkling2_lora_target_map(iw);
        CHECK(im.count("output.weight") == 1);
        CHECK(im.count("blk.0.attn_q.weight") == 1);
        CHECK(im.count("blk.0.attn_output.weight") == 1);
        CHECK(im.count("blk.0.attn_k_conv_proj.weight") == 1);
        CHECK(im.count("blk.0.ffn_gate_inp.weight") == 1);
        CHECK(im.count("blk.0.ffn_gate_up_exps.weight") == 1);
        CHECK(im.count("blk.0.ffn_down_exps.weight") == 1);
        CHECK(im.count("blk.1.loop_q_ctrl_down.weight") == 1);
        CHECK(im.count("blk.1.loop_q_ctrl_gain.weight") == 1);
        CHECK(im.count("blk.1.loop_q_ctrl_forget.weight") == 1);
    }

    // 4. Qwen4Exp: HC, full attn, GDN, PLE, MTP, indexer QSA gating, and 3D *_exps omitted when offloaded.
    {
        Qwen4ExpWeights qw;
        qw.n_layer = 1;
        qw.qsa = true;
        qw.output = &d[0];
        qw.output_hc_down = &d[1];
        qw.layers.resize(1);
        qw.layers[0].is_full_attention = true;
        qw.layers[0].is_ple            = true;
        qw.layers[0].wq                = &d[2];
        qw.layers[0].indexer_q_proj    = &d[11];
        qw.layers[0].indexer_k_proj    = &d[12];
        qw.layers[0].ffn_gate_inp      = &d[3];
        qw.layers[0].ffn_gate_exps     = &d[4];
        qw.layers[0].ffn_up_exps       = &d[5];
        qw.layers[0].ffn_down_exps     = &d[6];
        qw.layers[0].ple_key           = &d[7];
        qw.mtp_eh_proj                 = &d[8];
        qw.mtp.is_full_attention       = true;
        qw.mtp.wq                      = &d[9];
        qw.mtp.indexer_q_proj          = &d[13];
        qw.mtp.indexer_k_proj          = &d[14];
        qw.mtp.ffn_gate_exps           = &d[10];

        auto qm_hot = build_qwen4exp_lora_target_map(qw);
        CHECK(qm_hot.count("output.weight") == 1);
        CHECK(qm_hot.count("output_hc_down.weight") == 1);
        CHECK(qm_hot.count("blk.0.attn_q.weight") == 1);
        CHECK(qm_hot.count("blk.0.indexer.q_proj.weight") == 1);
        CHECK(qm_hot.count("blk.0.indexer.k_proj.weight") == 1);
        CHECK(qm_hot.count("blk.0.ffn_gate_exps.weight") == 1);
        CHECK(qm_hot.count("blk.0.ple_key.weight") == 1);
        CHECK(qm_hot.count("blk.1.nextn.eh_proj.weight") == 1);
        CHECK(qm_hot.count("blk.1.attn_q.weight") == 1);
        // MTP always uses dense attention, so its indexer weights are never registered.
        CHECK(qm_hot.count("blk.1.indexer.q_proj.weight") == 0);
        CHECK(qm_hot.count("blk.1.indexer.k_proj.weight") == 0);
        CHECK(qm_hot.count("blk.1.ffn_gate_exps.weight") == 1);

        // Without QSA support (e.g. CUDA), trunk indexer targets are omitted too.
        qw.qsa = false;
        auto qm_no_qsa = build_qwen4exp_lora_target_map(qw);
        CHECK(qm_no_qsa.count("blk.0.indexer.q_proj.weight") == 0);
        CHECK(qm_no_qsa.count("blk.0.indexer.k_proj.weight") == 0);
        qw.qsa = true;

        // Simulated offloaded experts: 3D *_exps on expert_buf omitted so LoRA fails fast.
        auto fake_buf = reinterpret_cast<ggml_backend_buffer_t>(static_cast<uintptr_t>(1));
        auto fake_be  = reinterpret_cast<ggml_backend_t>(static_cast<uintptr_t>(1));
        qw.expert_backend = fake_be;
        qw.expert_buf = fake_buf;
        d[4].buffer = fake_buf;
        d[10].buffer = fake_buf;
        auto qm_off = build_qwen4exp_lora_target_map(qw);
        CHECK(qm_off.count("blk.0.attn_q.weight") == 1);
        CHECK(qm_off.count("blk.0.ffn_gate_inp.weight") == 1);
        CHECK(qm_off.count("blk.0.ffn_gate_exps.weight") == 0);
        CHECK(qm_off.count("blk.1.ffn_gate_exps.weight") == 0);
        d[4].buffer = nullptr;
        d[10].buffer = nullptr;
        qw.expert_buf = nullptr;
        qw.expert_backend = nullptr;
    }

    // 5. DeepSeek4 / DeepSeek4.1: MLA, compressor, indexer, Engram aliases,
    //    HC omitted, *_shexp and 3D *_exps omitted when moe_hybrid.
    {
        DeepSeek4Weights dw;
        dw.output = &d[0];
        dw.output_hc_fn = &d[1];
        dw.layers.resize(1);
        dw.layers[0].attn_q_a          = &d[2];
        dw.layers[0].attn_output_a     = &d[3];
        dw.layers[0].attn_output_b     = &d[4];
        dw.layers[0].indexer_k         = &d[5];
        dw.layers[0].engram_wkv        = &d[6];
        dw.layers[0].hc_attn_fn        = &d[7];
        dw.layers[0].ffn_gate_inp      = &d[8];
        dw.layers[0].ffn_gate_shexp    = &d[9];
        dw.layers[0].ffn_gate_exps     = &d[10];
        dw.layers[0].ffn_down_exps     = &d[11];

        dw.moe_hybrid = false;
        auto dm_mono = build_deepseek4_lora_target_map(dw);
        CHECK(dm_mono.count("output.weight") == 1);
        CHECK(dm_mono.count("output_hc_fn.weight") == 0);
        CHECK(dm_mono.count("blk.0.hc_attn_fn.weight") == 0);
        CHECK(dm_mono.count("blk.0.attn_output_a.weight") == 1);
        CHECK(dm_mono.count("blk.0.indexer.attn_k.weight") == 1);
        CHECK(dm_mono.at("blk.0.engram_wkv.weight") == &d[6]);
        CHECK(dm_mono.at("blk.0.engram_kv.weight") == &d[6]);
        CHECK(dm_mono.count("blk.0.ffn_gate_inp.weight") == 1);
        CHECK(dm_mono.count("blk.0.ffn_gate_shexp.weight") == 1);
        CHECK(dm_mono.count("blk.0.ffn_gate_exps.weight") == 1);
        CHECK(dm_mono.count("blk.0.ffn_down_exps.weight") == 1);

        dw.moe_hybrid = true;
        auto dm_hyb = build_deepseek4_lora_target_map(dw);
        CHECK(dm_hyb.count("blk.0.ffn_gate_inp.weight") == 1);
        CHECK(dm_hyb.count("blk.0.ffn_gate_shexp.weight") == 1);
        CHECK(dm_hyb.count("blk.0.ffn_gate_exps.weight") == 0);
        CHECK(dm_hyb.count("blk.0.ffn_down_exps.weight") == 0);
    }

    // 6. Shard-scoped target maps exclude non-owned layers and non-last output.weight
    //    even when partial loaders retain non-null metadata pointers for all tensors.
    {
        TargetWeights qw;
        qw.n_layer = 2;
        qw.full_attention_interval = 2;
        qw.output = &d[0];
        qw.layers.resize(2);
        qw.layers[0].wqkv = &d[1];
        qw.layers[1].wq   = &d[2];

        auto q_s0 = build_qwen35_lora_target_map(qw, 0, 1, /*include_output=*/false);
        CHECK(q_s0.count("blk.0.attn_qkv.weight") == 1);
        CHECK(q_s0.count("blk.1.attn_q.weight") == 0);
        CHECK(q_s0.count("output.weight") == 0);

        auto q_s1 = build_qwen35_lora_target_map(qw, 1, 2, /*include_output=*/true);
        CHECK(q_s1.count("blk.0.attn_qkv.weight") == 0);
        CHECK(q_s1.count("blk.1.attn_q.weight") == 1);
        CHECK(q_s1.count("output.weight") == 1);

        Gemma4Weights gw;
        gw.n_layer = 2;
        gw.n_embd_per_layer = 8;
        gw.output = &d[0];
        gw.per_layer_tok_embd = &d[1];
        gw.per_layer_model_proj = &d[2];
        gw.per_layer_proj_norm = &d[5];
        gw.has_kv = {true, true};
        gw.layers.resize(2);
        gw.layers[0].wq = &d[3];
        gw.layers[0].per_layer_inp_gate = &d[6];
        gw.layers[0].per_layer_proj = &d[7];
        gw.layers[1].wq = &d[4];

        auto g_s0 = build_gemma4_lora_target_map(gw, 0, 1, /*include_output=*/false);
        CHECK(g_s0.count("blk.0.attn_q.weight") == 1);
        CHECK(g_s0.count("blk.1.attn_q.weight") == 0);
        CHECK(g_s0.count("output.weight") == 0);
        CHECK(g_s0.count("per_layer_model_proj.weight") == 1);
        CHECK(g_s0.count("blk.0.per_layer_inp_gate.weight") == 1);

        // Shard 1 has no PLE consuming layer, so per_layer_model_proj.weight is omitted there.
        auto g_s1 = build_gemma4_lora_target_map(gw, 1, 2, /*include_output=*/true);
        CHECK(g_s1.count("blk.0.attn_q.weight") == 0);
        CHECK(g_s1.count("blk.1.attn_q.weight") == 1);
        CHECK(g_s1.count("output.weight") == 1);
        CHECK(g_s1.count("per_layer_model_proj.weight") == 0);

        // Without per_layer_proj_norm, the graph skips PLE entirely; omit all PLE targets.
        gw.per_layer_proj_norm = nullptr;
        auto g_no_norm = build_gemma4_lora_target_map(gw, 0, 1, /*include_output=*/false);
        CHECK(g_no_norm.count("per_layer_model_proj.weight") == 0);
        CHECK(g_no_norm.count("blk.0.per_layer_inp_gate.weight") == 0);
        CHECK(g_no_norm.count("blk.0.per_layer_proj.weight") == 0);

        DeepSeek4Weights dsw;
        dsw.output = &d[0];
        dsw.layers.resize(2);
        dsw.layers[0].attn_q_a = &d[1];
        dsw.layers[1].attn_q_a = &d[2];

        auto d_s0 = build_deepseek4_lora_target_map(dsw, 0, 1, /*include_output=*/false);
        CHECK(d_s0.count("blk.0.attn_q_a.weight") == 1);
        CHECK(d_s0.count("blk.1.attn_q_a.weight") == 0);
        CHECK(d_s0.count("output.weight") == 0);

        auto d_s1 = build_deepseek4_lora_target_map(dsw, 1, 2, /*include_output=*/true);
        CHECK(d_s1.count("blk.0.attn_q_a.weight") == 0);
        CHECK(d_s1.count("blk.1.attn_q_a.weight") == 1);
        CHECK(d_s1.count("output.weight") == 1);
    }
}

TEST_CASE(LoraUnitFixture, test_sharded_lora_loading_and_layer_split_parity) {
    ggml_backend_t cpu0 = ggml_backend_cpu_init();
    ggml_backend_t cpu1 = ggml_backend_cpu_init();
    CHECK(cpu0 != nullptr && cpu1 != nullptr);

    // 1. Multi-shard loading semantics: per-layer isolation, replicated globals,
    //    unadapted shard skipping allocation, zero-scale digest capture, and
    //    transactional rollback on unknown targets.
    {
        ggml_init_params ip{};
        ip.mem_size = 32 * ggml_tensor_overhead() + 4096;
        ip.no_alloc = true;
        ggml_context * wctx = ggml_init(ip);
        ggml_tensor * w_l0   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 8, 8);
        ggml_tensor * w_l1   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 8, 8);
        ggml_tensor * w_out  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 8, 12);
        ggml_tensor * w_ple0 = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 8, 16);
        ggml_tensor * w_ple1 = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 8, 16);

        TempFile f_all("sharded_all");
        SyntheticLoraDesc d;
        d.arch = "gemma4";
        d.alpha = 4.0f;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 701)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 2, 8, make_deterministic(16, 702)});
        d.tensors.push_back({"blk.1.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 703)});
        d.tensors.push_back({"blk.1.attn_q.weight.lora_b", GGML_TYPE_F32, 2, 8, make_deterministic(16, 704)});
        d.tensors.push_back({"output.weight.lora_a",       GGML_TYPE_F32, 8, 2, make_deterministic(16, 705)});
        d.tensors.push_back({"output.weight.lora_b",       GGML_TYPE_F32, 2, 12, make_deterministic(24, 706)});
        d.tensors.push_back({"per_layer_model_proj.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 707)});
        d.tensors.push_back({"per_layer_model_proj.weight.lora_b", GGML_TYPE_F32, 2, 16, make_deterministic(32, 708)});
        CHECK(write_synthetic_lora_gguf(f_all.path, d));

        std::shared_ptr<LoraWeights> l0, l1;
        std::vector<std::array<uint8_t, 20>> digests;
        std::string err;
        std::vector<LoraShardTarget> shards = {
            {{{"blk.0.attn_q.weight", w_l0}, {"per_layer_model_proj.weight", w_ple0}}, cpu0, &l0},
            {{{"blk.1.attn_q.weight", w_l1}, {"output.weight", w_out}, {"per_layer_model_proj.weight", w_ple1}}, cpu1, &l1},
        };
        CHECK(load_lora_adapters_sharded({{f_all.path, 0.5f}}, "gemma4", shards, digests, err));
        CHECK(l0 != nullptr && l1 != nullptr);
        CHECK(l0->total_pairs() == 2);
        CHECK(l0->has(w_l0) && l0->has(w_ple0) && !l0->has(w_l1) && !l0->has(w_out));
        CHECK(l1->total_pairs() == 3);
        CHECK(l1->has(w_l1) && l1->has(w_out) && l1->has(w_ple1) && !l1->has(w_l0));
        CHECK(digests.size() == 1);
        uint8_t expected_sha1[20]{};
        CHECK(compute_lora_file_sha1(f_all.path, expected_sha1, err));
        CHECK(std::memcmp(digests[0].data(), expected_sha1, 20) == 0);

        // Zero-scale adapter validates all shards, records digest, and skips allocation.
        CHECK(load_lora_adapters_sharded({{f_all.path, 0.0f}}, "gemma4", shards, digests, err));
        CHECK(l0 == nullptr && l1 == nullptr);
        CHECK(digests.size() == 1);
        CHECK(std::memcmp(digests[0].data(), expected_sha1, 20) == 0);

        // Adapter targeting only shard 1 leaves shard 0 null (0 bytes allocated).
        TempFile f_s1("sharded_s1_only");
        SyntheticLoraDesc d1;
        d1.arch = "gemma4";
        d1.tensors.push_back({"blk.1.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 709)});
        d1.tensors.push_back({"blk.1.attn_q.weight.lora_b", GGML_TYPE_F32, 2, 8, make_deterministic(16, 710)});
        CHECK(write_synthetic_lora_gguf(f_s1.path, d1));
        CHECK(load_lora_adapters_sharded({{f_s1.path, 1.0f}}, "gemma4", shards, digests, err));
        CHECK(l0 == nullptr);
        CHECK(l1 != nullptr && l1->total_pairs() == 1 && l1->has(w_l1));

        // Unknown tensor missing from all shards fails transactionally and clears outputs.
        TempFile f_bad("sharded_bad");
        SyntheticLoraDesc dbad = d1;
        dbad.tensors.push_back({"blk.99.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 711)});
        dbad.tensors.push_back({"blk.99.attn_q.weight.lora_b", GGML_TYPE_F32, 2, 8, make_deterministic(16, 712)});
        CHECK(write_synthetic_lora_gguf(f_bad.path, dbad));
        CHECK(!load_lora_adapters_sharded({{f_bad.path, 1.0f}}, "gemma4", shards, digests, err));
        CHECK(err.find("blk.99.attn_q.weight") != std::string::npos);
        CHECK(l0 == nullptr && l1 == nullptr);
        CHECK(digests.empty());

        ggml_free(wctx);
    }

    // 2. Qwen3.5 2-shard layer-split forward (build_layer_step + compute_target_split_projection)
    //    matches merged-weights monolithic forward when LoRA adapts both shards and output.weight.
    {
        auto make_target = []() {
            ggml_backend_t cpu = ggml_backend_cpu_init();
            return std::make_unique<luce_test::TinyGdnTarget>(cpu, /*state_dim=*/16, /*raw_gates=*/true);
        };
        auto t_merged = make_target();
        auto t_s0     = make_target();
        auto t_s1     = make_target();
        CHECK(t_merged->ok && t_s0->ok && t_s1->ok);

        const int hidden = t_merged->w.n_embd;
        const int vocab  = t_merged->w.n_vocab;
        constexpr int64_t kRank = 4;
        constexpr float kAlpha  = 8.0f;
        constexpr float kScale  = 0.6f;
        const float eff_scale   = kScale * kAlpha / (float)kRank;

        TempFile f_qsplit("qwen35_layer_split");
        SyntheticLoraDesc desc;
        desc.arch  = "qwen35";
        desc.alpha = kAlpha;

        auto merged_map = build_qwen35_lora_target_map(t_merged->w);
        int seed = 800;
        for (const auto & kv : merged_map) {
            ggml_tensor * base = const_cast<ggml_tensor *>(kv.second);
            const int64_t in_dim  = base->ne[0];
            const int64_t out_dim = base->ne[1];
            std::vector<float> A = make_deterministic((size_t)(in_dim * kRank), seed++, 0.15f);
            std::vector<float> B = make_deterministic((size_t)(kRank * out_dim), seed++, 0.15f);
            desc.tensors.push_back({kv.first + ".lora_a", GGML_TYPE_F32, in_dim, kRank, A});
            desc.tensors.push_back({kv.first + ".lora_b", GGML_TYPE_F32, kRank, out_dim, B});

            std::vector<float> W((size_t)(in_dim * out_dim));
            ggml_backend_tensor_get(base, W.data(), 0, W.size() * sizeof(float));
            for (int64_t o = 0; o < out_dim; ++o) {
                for (int64_t i = 0; i < in_dim; ++i) {
                    float d_oi = 0.0f;
                    for (int64_t r = 0; r < kRank; ++r) {
                        d_oi += B[(size_t)(o * kRank + r)] * A[(size_t)(r * in_dim + i)];
                    }
                    W[(size_t)(o * in_dim + i)] += eff_scale * d_oi;
                }
            }
            ggml_backend_tensor_set(base, W.data(), 0, W.size() * sizeof(float));
        }
        CHECK(write_synthetic_lora_gguf(f_qsplit.path, desc));

        std::vector<std::array<uint8_t, 20>> digests;
        std::string err;
        std::vector<LoraShardTarget> shards = {
            {build_qwen35_lora_target_map(t_s0->w, 0, 1, /*include_output=*/false), t_s0->backend, &t_s0->w.lora},
            {build_qwen35_lora_target_map(t_s1->w, 1, 2, /*include_output=*/true),  t_s1->backend, &t_s1->w.lora},
        };
        CHECK(load_lora_adapters_sharded({{f_qsplit.path, kScale}}, "qwen35", shards, digests, err));
        CHECK(t_s0->w.lora != nullptr && t_s1->w.lora != nullptr);
        CHECK(!t_s0->w.lora->has(t_s0->w.output));
        CHECK(t_s1->w.lora->has(t_s1->w.output));

        const std::vector<int32_t> prompt = {2, 9, 17, 25};
        const int n_tok = (int)prompt.size();
        std::vector<float> emb((size_t)(hidden * n_tok));
        CHECK(t_s0->w.embedder.embed(prompt.data(), n_tok, emb.data()));

        auto run_split_2shard = [&](luce_test::TinyGdnTarget & s0, luce_test::TinyGdnTarget & s1) {
            ActivationPair a0, a1;
            CHECK(activation_pair_init(a0, s0.backend, hidden, n_tok, GGML_TYPE_F32));
            CHECK(activation_pair_init(a1, s1.backend, hidden, n_tok, GGML_TYPE_F32));
            ggml_backend_tensor_set(a0.a, emb.data(), 0, emb.size() * sizeof(float));

            StepGraph sg0, sg1, proj_sg;
            CHECK(build_layer_step(sg0, s0.w, s0.cache, s0.backend, /*layer_idx=*/0,
                                   a0.a, a0.b, /*chunk_start=*/0, n_tok, /*kv_start=*/0,
                                   /*with_mask=*/true, /*capture=*/false,
                                   /*fa_window=*/0, /*kq_stride_pad=*/32,
                                   /*kvflash=*/false, /*tree_mode=*/false));
            CHECK(ggml_backend_graph_compute(s0.backend, sg0.gf) == GGML_STATUS_SUCCESS);

            ggml_backend_tensor_copy(a0.b, a1.a);
            CHECK(build_layer_step(sg1, s1.w, s1.cache, s1.backend, /*layer_idx=*/1,
                                   a1.a, a1.b, /*chunk_start=*/0, n_tok, /*kv_start=*/0,
                                   /*with_mask=*/true, /*capture=*/false,
                                   /*fa_window=*/0, /*kq_stride_pad=*/32,
                                   /*kvflash=*/false, /*tree_mode=*/false));
            std::vector<int32_t> pos((size_t)(4 * n_tok), 0);
            for (int i = 0; i < n_tok; ++i) {
                pos[(size_t)(0 * n_tok + i)] = i;
                pos[(size_t)(1 * n_tok + i)] = i;
                pos[(size_t)(2 * n_tok + i)] = i;
            }
            ggml_backend_tensor_set(sg1.positions, pos.data(), 0, pos.size() * sizeof(int32_t));
            const int kv_pad = (int)sg1.attn_mask->ne[0];
            const int q_pad  = (int)sg1.attn_mask->ne[1];
            std::vector<ggml_fp16_t> mask((size_t)(kv_pad * q_pad), ggml_fp32_to_fp16(-INFINITY));
            for (int q = 0; q < n_tok; ++q) {
                for (int k = 0; k <= q; ++k) {
                    mask[(size_t)(q * kv_pad + k)] = ggml_fp32_to_fp16(0.0f);
                }
            }
            ggml_backend_tensor_set(sg1.attn_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
            CHECK(ggml_backend_graph_compute(s1.backend, sg1.gf) == GGML_STATUS_SUCCESS);

            std::vector<int32_t> argmax;
            std::vector<float> logits;
            CHECK(compute_target_split_projection(
                proj_sg, s1.w, s1.backend, a1.b, n_tok - 1, 1, hidden, vocab, &argmax, &logits));
            step_graph_destroy(sg0);
            step_graph_destroy(sg1);
            step_graph_destroy(proj_sg);
            activation_pair_free(a0);
            activation_pair_free(a1);
            return logits;
        };

        // Use a non-default rms_eps to verify compute_target_split_projection
        // honors w.rms_eps and matches monolithic build_qwen35_graph.
        t_merged->w.rms_eps = 1e-3f;
        t_s0->w.rms_eps     = 1e-3f;
        t_s1->w.rms_eps     = 1e-3f;

        auto run_monolithic = [&](luce_test::TinyGdnTarget & tgt) {
            const size_t n_nodes = 4096;
            ggml_init_params gip{};
            gip.mem_size = ggml_tensor_overhead() * 2048 +
                           ggml_graph_overhead_custom(n_nodes, false) + 2 * 1024 * 1024;
            gip.no_alloc = true;
            ggml_context * ctx = ggml_init(gip);
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes, false);

            ggml_tensor * inp_emb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, n_tok, 1);
            ggml_tensor * pos_t   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n_tok);
            ggml_tensor * mask_t  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_tok, n_tok);
            ggml_set_input(inp_emb);
            ggml_set_input(pos_t);
            ggml_set_input(mask_t);

            QwenGraphInputs gi{};
            gi.inp_embed = inp_emb;
            gi.positions = pos_t;
            gi.attn_mask = mask_t;
            gi.n_tokens  = n_tok;
            gi.kv_start  = 0;
            gi.capture_layers = false;
            gi.logits_tail_rows = 1;

            QwenGraphOutputs go = build_qwen35_graph(ctx, gf, tgt.w, tgt.cache, gi);
            CHECK(go.logits != nullptr);
            ggml_set_output(go.logits);

            std::vector<int32_t> pos((size_t)(4 * n_tok), 0);
            for (int i = 0; i < n_tok; ++i) {
                pos[(size_t)(0 * n_tok + i)] = i;
                pos[(size_t)(1 * n_tok + i)] = i;
                pos[(size_t)(2 * n_tok + i)] = i;
            }
            std::vector<ggml_fp16_t> mask((size_t)(n_tok * n_tok), ggml_fp32_to_fp16(-INFINITY));
            for (int q = 0; q < n_tok; ++q) {
                for (int k = 0; k <= q; ++k) {
                    mask[(size_t)(q * n_tok + k)] = ggml_fp32_to_fp16(0.0f);
                }
            }

            ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(tgt.backend));
            CHECK(ggml_gallocr_alloc_graph(alloc, gf));
            ggml_backend_tensor_set(inp_emb, emb.data(), 0, emb.size() * sizeof(float));
            ggml_backend_tensor_set(pos_t, pos.data(), 0, pos.size() * sizeof(int32_t));
            ggml_backend_tensor_set(mask_t, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
            CHECK(ggml_backend_graph_compute(tgt.backend, gf) == GGML_STATUS_SUCCESS);

            std::vector<float> logits((size_t)vocab);
            ggml_backend_tensor_get(go.logits, logits.data(), 0, logits.size() * sizeof(float));
            ggml_gallocr_free(alloc);
            ggml_free(ctx);
            return logits;
        };

        const std::vector<float> logits_split  = run_split_2shard(*t_s0, *t_s1);
        const std::vector<float> logits_merged = run_monolithic(*t_merged);
        CHECK(logits_split.size() == (size_t)vocab);
        CHECK(max_abs_diff_finite(logits_split, logits_merged) < 1e-4f);
    }

    // 3. Gemma4 compute_gemma4_split_projection with output.weight LoRA + softcap.
    {
        constexpr int kEmbd = 16, kVocab = 24, kRank = 3;
        constexpr float kEps = 1e-6f, kSoftcap = 30.0f, kScale = 0.75f;
        Gemma4Weights gw;
        gw.n_embd = kEmbd;
        gw.n_vocab = kVocab;
        gw.norm_eps = kEps;
        gw.final_logit_softcap = kSoftcap;

        ggml_init_params ip{};
        ip.mem_size = 16 * ggml_tensor_overhead() + 4096;
        ip.no_alloc = true;
        gw.ctx = ggml_init(ip);
        gw.out_norm = ggml_new_tensor_1d(gw.ctx, GGML_TYPE_F32, kEmbd);
        gw.output   = ggml_new_tensor_2d(gw.ctx, GGML_TYPE_F32, kEmbd, kVocab);
        ggml_tensor * act = ggml_new_tensor_2d(gw.ctx, GGML_TYPE_F32, kEmbd, 2);
        gw.buf = ggml_backend_alloc_ctx_tensors(gw.ctx, cpu1);
        CHECK(gw.buf != nullptr);

        const std::vector<float> norm_w(kEmbd, 1.0f);
        const std::vector<float> W_out = make_deterministic((size_t)(kEmbd * kVocab), 901, 0.3f);
        const std::vector<float> X     = make_deterministic((size_t)(kEmbd * 2), 902, 0.8f);
        const std::vector<float> A     = make_deterministic((size_t)(kEmbd * kRank), 903, 0.4f);
        const std::vector<float> B     = make_deterministic((size_t)(kRank * kVocab), 904, 0.4f);
        ggml_backend_tensor_set(gw.out_norm, norm_w.data(), 0, norm_w.size() * sizeof(float));
        ggml_backend_tensor_set(gw.output, W_out.data(), 0, W_out.size() * sizeof(float));
        ggml_backend_tensor_set(act, X.data(), 0, X.size() * sizeof(float));

        TempFile f_gout("gemma4_split_out");
        SyntheticLoraDesc gd;
        gd.arch = "gemma4";
        gd.write_alpha = false;
        gd.tensors.push_back({"output.weight.lora_a", GGML_TYPE_F32, kEmbd, kRank, A});
        gd.tensors.push_back({"output.weight.lora_b", GGML_TYPE_F32, kRank, kVocab, B});
        CHECK(write_synthetic_lora_gguf(f_gout.path, gd));

        std::vector<std::array<uint8_t, 20>> digests;
        std::string err;
        std::vector<LoraShardTarget> shards = {
            {{}, cpu0, nullptr},
        };
        std::shared_ptr<LoraWeights> l_unused;
        shards[0].out = &l_unused;
        shards.push_back({{{"output.weight", gw.output}}, cpu1, &gw.lora});
        CHECK(load_lora_adapters_sharded({{f_gout.path, kScale}}, "gemma4", shards, digests, err));
        CHECK(l_unused == nullptr && gw.lora != nullptr && gw.lora->has(gw.output));

        std::vector<int32_t> argmax;
        std::vector<float> logits;
        CHECK(compute_gemma4_split_projection(cpu1, gw, act, /*token_offset=*/1, /*n_tokens=*/1, &argmax, &logits));
        CHECK(logits.size() == (size_t)kVocab && argmax.size() == 1);

        // Reference: rms_norm(X[1]) -> (W_out + kScale * B @ A) -> softcap.
        std::vector<float> x1(X.begin() + kEmbd, X.end());
        float ss = 0.0f;
        for (float v : x1) ss += v * v;
        const float inv = 1.0f / std::sqrt(ss / (float)kEmbd + kEps);
        for (float & v : x1) v *= inv;
        std::vector<float> ref = ref_linear(kEmbd, kVocab, 1, W_out, x1);
        ref_add_lora(kEmbd, kRank, kVocab, 1, A, B, kScale, x1, ref);
        for (float & v : ref) v = kSoftcap * std::tanh(v / kSoftcap);
        CHECK(max_abs_diff_finite(logits, ref) < 1e-4f);

        free_gemma4_weights(gw);
    }

    // 4. Gemma4 build_gemma4_layer_step with sliced per_layer_model_proj.weight LoRA
    //    (non-zero layer_idx=1 on shard 1, quantized Q8_0 per_layer_tok_embd,
    //    and F16 orig_embed activation) matches merged weights.
    {
        constexpr int kEmbd = 16, kDpl = 32, kLayers = 2, kVocab = 8, kRank = 3, kMaxCtx = 16;
        constexpr float kScale = 0.8f;

        const std::vector<float> ple_tok_f32 =
            make_deterministic((size_t)(kDpl * kLayers * kVocab), 910, 0.3f);
        std::vector<uint8_t> ple_tok_q8(
            ggml_row_size(GGML_TYPE_Q8_0, kDpl * kLayers) * (size_t)kVocab);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, ple_tok_f32.data(), ple_tok_q8.data(),
                            /*start=*/0, /*nrows=*/kVocab, /*n_per_row=*/kDpl * kLayers, nullptr);

        auto make_ple_gemma4 = [&](ggml_backend_t be, const std::vector<float> & ple_proj_vals) {
            auto gw = std::make_unique<Gemma4Weights>();
            gw->n_layer = kLayers;
            gw->n_embd = kEmbd;
            gw->n_head = 1;
            gw->n_head_kv = 1;
            gw->head_dim = kEmbd;
            gw->head_dim_full = kEmbd;
            gw->n_ff = kEmbd;
            gw->n_vocab = kVocab;
            gw->sliding_window = kMaxCtx;
            gw->n_embd_per_layer = kDpl;
            gw->norm_eps = 1e-6f;
            gw->rope_freq_base_swa = 10000.0f;
            gw->rope_freq_base_full = 10000.0f;
            gw->swa_layers = {false, false};
            gw->has_kv = {true, true};
            gw->layers.resize(kLayers);

            ggml_init_params ip{};
            ip.mem_size = 64 * ggml_tensor_overhead() + 4096;
            ip.no_alloc = true;
            gw->ctx = ggml_init(ip);
            gw->per_layer_tok_embd   = ggml_new_tensor_2d(gw->ctx, GGML_TYPE_Q8_0, kDpl * kLayers, kVocab);
            gw->per_layer_model_proj = ggml_new_tensor_2d(gw->ctx, GGML_TYPE_F32, kEmbd, kDpl * kLayers);
            gw->per_layer_proj_norm  = ggml_new_tensor_1d(gw->ctx, GGML_TYPE_F32, kDpl * kLayers);
            auto & L = gw->layers[1];
            L.attn_norm = ggml_new_tensor_1d(gw->ctx, GGML_TYPE_F32, kEmbd);
            L.wq = ggml_new_tensor_2d(gw->ctx, GGML_TYPE_F32, kEmbd, kEmbd);
            L.wk = ggml_new_tensor_2d(gw->ctx, GGML_TYPE_F32, kEmbd, kEmbd);
            L.wv = ggml_new_tensor_2d(gw->ctx, GGML_TYPE_F32, kEmbd, kEmbd);
            L.wo = ggml_new_tensor_2d(gw->ctx, GGML_TYPE_F32, kEmbd, kEmbd);
            L.ffn_norm = ggml_new_tensor_1d(gw->ctx, GGML_TYPE_F32, kEmbd);
            L.ffn_gate = ggml_new_tensor_2d(gw->ctx, GGML_TYPE_F32, kEmbd, kEmbd);
            L.ffn_up   = ggml_new_tensor_2d(gw->ctx, GGML_TYPE_F32, kEmbd, kEmbd);
            L.ffn_down = ggml_new_tensor_2d(gw->ctx, GGML_TYPE_F32, kEmbd, kEmbd);
            L.per_layer_inp_gate = ggml_new_tensor_2d(gw->ctx, GGML_TYPE_F32, kEmbd, kDpl);
            L.per_layer_proj     = ggml_new_tensor_2d(gw->ctx, GGML_TYPE_F32, kDpl, kEmbd);
            gw->buf = ggml_backend_alloc_ctx_tensors(gw->ctx, be);
            CHECK(gw->buf != nullptr);

            auto fill = [](ggml_tensor * t, const std::vector<float> & v) {
                ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
            };
            ggml_backend_tensor_set(gw->per_layer_tok_embd, ple_tok_q8.data(), 0, ple_tok_q8.size());
            fill(gw->per_layer_model_proj, ple_proj_vals);
            fill(gw->per_layer_proj_norm,  std::vector<float>((size_t)(kDpl * kLayers), 1.0f));
            fill(L.attn_norm, std::vector<float>(kEmbd, 1.0f));
            fill(L.wq, make_deterministic((size_t)(kEmbd * kEmbd), 911, 0.2f));
            fill(L.wk, make_deterministic((size_t)(kEmbd * kEmbd), 912, 0.2f));
            fill(L.wv, make_deterministic((size_t)(kEmbd * kEmbd), 913, 0.2f));
            fill(L.wo, make_deterministic((size_t)(kEmbd * kEmbd), 914, 0.2f));
            fill(L.ffn_norm, std::vector<float>(kEmbd, 1.0f));
            fill(L.ffn_gate, make_deterministic((size_t)(kEmbd * kEmbd), 915, 0.2f));
            fill(L.ffn_up,   make_deterministic((size_t)(kEmbd * kEmbd), 916, 0.2f));
            fill(L.ffn_down, make_deterministic((size_t)(kEmbd * kEmbd), 917, 0.2f));
            fill(L.per_layer_inp_gate, make_deterministic((size_t)(kEmbd * kDpl), 918, 0.3f));
            fill(L.per_layer_proj,     make_deterministic((size_t)(kDpl * kEmbd), 919, 0.3f));
            return gw;
        };

        const std::vector<float> W_ple = make_deterministic((size_t)(kEmbd * kDpl * kLayers), 920, 0.25f);
        const std::vector<float> A_ple = make_deterministic((size_t)(kEmbd * kRank), 921, 0.4f);
        const std::vector<float> B_ple = make_deterministic((size_t)(kRank * kDpl * kLayers), 922, 0.4f);
        std::vector<float> W_ple_merged = W_ple;
        for (int o = 0; o < kDpl * kLayers; ++o) {
            for (int i = 0; i < kEmbd; ++i) {
                float acc = 0.0f;
                for (int r = 0; r < kRank; ++r) {
                    acc += B_ple[(size_t)(o * kRank + r)] * A_ple[(size_t)(r * kEmbd + i)];
                }
                W_ple_merged[(size_t)(o * kEmbd + i)] += kScale * acc;
            }
        }

        auto gw_base   = make_ple_gemma4(cpu1, W_ple);
        auto gw_lora   = make_ple_gemma4(cpu1, W_ple);
        auto gw_merged = make_ple_gemma4(cpu1, W_ple_merged);

        TempFile f_ple("gemma4_split_ple");
        SyntheticLoraDesc pd;
        pd.arch = "gemma4";
        pd.write_alpha = false;
        pd.tensors.push_back({"per_layer_model_proj.weight.lora_a", GGML_TYPE_F32, kEmbd, kRank, A_ple});
        pd.tensors.push_back({"per_layer_model_proj.weight.lora_b", GGML_TYPE_F32, kRank, kDpl * kLayers, B_ple});
        CHECK(write_synthetic_lora_gguf(f_ple.path, pd));

        std::vector<std::array<uint8_t, 20>> digests;
        std::string err;
        std::vector<LoraShardTarget> shards = {
            {build_gemma4_lora_target_map(*gw_lora, 1, 2, /*include_output=*/false), cpu1, &gw_lora->lora},
        };
        CHECK(load_lora_adapters_sharded({{f_ple.path, kScale}}, "gemma4", shards, digests, err));
        CHECK(gw_lora->lora != nullptr && gw_lora->lora->has(gw_lora->per_layer_model_proj));

        const std::vector<float> act_vals = make_deterministic((size_t)kEmbd, 923, 0.7f);
        const std::vector<float> emb_vals = make_deterministic((size_t)kEmbd, 924, 0.7f);
        auto run_layer1 = [&](const Gemma4Weights & gw) {
            Gemma4Cache cache;
            CHECK(create_gemma4_cache_partial(cpu1, gw, kMaxCtx, /*layer_begin=*/1, /*layer_end=*/2, cache));
            ActivationPair acts;
            ActivationBuffer orig;
            CHECK(activation_pair_init(acts, cpu1, kEmbd, 1, GGML_TYPE_F32));
            CHECK(activation_buffer_init(orig, cpu1, kEmbd, 1, GGML_TYPE_F16, "test_ple_orig_f16"));
            CHECK(set_activation_tensor_from_f32(acts.a, act_vals.data(), 0, act_vals.size()));
            CHECK(set_activation_tensor_from_f32(orig.tensor, emb_vals.data(), 0, emb_vals.size()));

            Gemma4LayerStepGraph sg;
            CHECK(build_gemma4_layer_step(sg, gw, cache, cpu1, /*layer_idx=*/1,
                                          acts.a, orig.tensor, acts.b,
                                          /*chunk_start=*/0, /*n_tokens=*/1, /*kv_start=*/0));
            const int32_t pos0 = 0;
            const int32_t tok0 = 3;
            ggml_backend_tensor_set(sg.positions, &pos0, 0, sizeof(pos0));
            ggml_backend_tensor_set(sg.token_ids, &tok0, 0, sizeof(tok0));
            ggml_backend_tensor_set(sg.kv_idx_full, &pos0, 0, sizeof(pos0));
            const int kv_pad = (int)sg.attn_mask_full->ne[0];
            std::vector<float> mfull((size_t)kv_pad, -INFINITY);
            mfull[0] = 0.0f;
            ggml_backend_tensor_set(sg.attn_mask_full, mfull.data(), 0, mfull.size() * sizeof(float));
            CHECK(ggml_backend_graph_compute(cpu1, sg.gf) == GGML_STATUS_SUCCESS);

            std::vector<float> out((size_t)kEmbd);
            ggml_backend_tensor_get(acts.b, out.data(), 0, out.size() * sizeof(float));
            gemma4_layer_step_graph_destroy(sg);
            activation_buffer_free(orig);
            activation_pair_free(acts);
            free_gemma4_cache(cache);
            return out;
        };

        const std::vector<float> y_base   = run_layer1(*gw_base);
        const std::vector<float> y_lora   = run_layer1(*gw_lora);
        const std::vector<float> y_merged = run_layer1(*gw_merged);
        CHECK(max_abs_diff_finite(y_lora, y_merged) < 1e-4f);
        CHECK(max_abs_diff_finite(y_lora, y_base) > 1e-3f);

        free_gemma4_weights(*gw_base);
        free_gemma4_weights(*gw_lora);
        free_gemma4_weights(*gw_merged);
    }

    ggml_backend_free(cpu0);
    ggml_backend_free(cpu1);
}

TEST_CASE(LoraUnitFixture, test_bound_moe_hybrid_expert_slice_lora_parity) {
    // Verify load_lora_adapters_bound splits a 3D MoE expert LoRA across hot
    // and cold owner stacks according to expert_ids and produces exact parity
    // with both lora_apply_id and lora_apply_expert_slice.
    constexpr int kIn = 8;
    constexpr int kOut = 6;
    constexpr int kRank = 1;
    constexpr int kExperts = 5;
    const std::vector<int32_t> hot_ids = {1, 3};
    const std::vector<int32_t> cold_ids = {0, 2, 4};

    const std::vector<float> W_full = make_deterministic((size_t)(kIn * kOut * kExperts), 501, 0.5f);
    const std::vector<float> A_full = make_deterministic((size_t)(kIn * kRank * kExperts), 502, 0.4f);
    const std::vector<float> B_full = make_deterministic((size_t)(kRank * kOut * kExperts), 503, 0.4f);
    const std::vector<float> x_vals = make_deterministic((size_t)kIn, 504, 0.7f);

    TempFile f_moe("bound_moe_lora");
    SyntheticLoraDesc d;
    d.arch = "deepseek41";
    d.write_alpha = true;
    d.alpha = 1.0f;
    d.tensors.push_back({"blk.0.ffn_down_exps.weight.lora_a", GGML_TYPE_F32, kIn, kRank, A_full, kExperts});
    d.tensors.push_back({"blk.0.ffn_down_exps.weight.lora_b", GGML_TYPE_F32, kRank, kOut, B_full, kExperts});
    CHECK(write_synthetic_lora_gguf(f_moe.path, d));

    ggml_backend_t cpu_hot = ggml_backend_cpu_init();
    ggml_backend_t cpu_cold = ggml_backend_cpu_init();
    REQUIRE(cpu_hot != nullptr && cpu_cold != nullptr);

    auto make_stack = [&](ggml_backend_t be, const std::vector<int32_t> & eids,
                          ggml_context *& ctx_out, ggml_backend_buffer_t & buf_out) {
        ggml_init_params ip{};
        ip.mem_size = 4 * ggml_tensor_overhead();
        ip.no_alloc = true;
        ctx_out = ggml_init(ip);
        ggml_tensor * w = ggml_new_tensor_3d(ctx_out, GGML_TYPE_F32, kIn, kOut, (int64_t)eids.size());
        buf_out = ggml_backend_alloc_ctx_tensors(ctx_out, be);
        std::vector<float> packed((size_t)(kIn * kOut) * eids.size());
        for (size_t li = 0; li < eids.size(); ++li) {
            std::memcpy(packed.data() + li * (size_t)(kIn * kOut),
                        W_full.data() + (size_t)eids[li] * (size_t)(kIn * kOut),
                        (size_t)(kIn * kOut) * sizeof(float));
        }
        ggml_backend_tensor_set(w, packed.data(), 0, packed.size() * sizeof(float));
        return w;
    };

    ggml_context * ctx_hot = nullptr, * ctx_cold = nullptr;
    ggml_backend_buffer_t buf_hot = nullptr, buf_cold = nullptr;
    ggml_tensor * down_hot = make_stack(cpu_hot, hot_ids, ctx_hot, buf_hot);
    ggml_tensor * down_cold = make_stack(cpu_cold, cold_ids, ctx_cold, buf_cold);

    std::shared_ptr<LoraWeights> hot_lora, cold_lora;
    LoraBoundShardTarget s0;
    s0.backend = cpu_hot;
    s0.out = &hot_lora;
    s0.target_bindings.emplace("blk.0.ffn_down_exps.weight",
                               LoraTargetBinding{down_hot, &hot_ids, kExperts});
    LoraBoundShardTarget s1;
    s1.backend = cpu_cold;
    s1.out = &cold_lora;
    s1.target_bindings.emplace("blk.0.ffn_down_exps.weight",
                               LoraTargetBinding{down_cold, &cold_ids, kExperts});

    std::vector<std::array<uint8_t, 20>> digests;
    std::string err;
    CHECK(load_lora_adapters_bound({{f_moe.path, 1.0f}}, "deepseek41", {s0, s1}, digests, err));
    REQUIRE(hot_lora != nullptr && cold_lora != nullptr);
    CHECK(hot_lora->has(down_hot));
    CHECK(cold_lora->has(down_cold));

    auto ref_expert = [&](int gid) {
        std::vector<float> y((size_t)kOut, 0.0f);
        for (int o = 0; o < kOut; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < kIn; ++i) {
                acc += W_full[(size_t)((gid * kOut + o) * kIn + i)] * x_vals[(size_t)i];
            }
            float ax = 0.0f;
            for (int i = 0; i < kIn; ++i) {
                ax += A_full[(size_t)(gid * kIn + i)] * x_vals[(size_t)i];
            }
            acc += B_full[(size_t)(gid * kOut + o)] * ax;
            y[(size_t)o] = acc;
        }
        return y;
    };

    auto eval_owner = [&](ggml_backend_t be, ggml_tensor * stack, const LoraWeights * lw,
                          const std::vector<int32_t> & eids) {
        for (int li = 0; li < (int)eids.size(); ++li) {
            ggml_init_params ip{};
            ip.mem_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead();
            ip.no_alloc = true;
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * inp = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kIn, 1, 1);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1);
            ggml_set_input(inp);
            ggml_set_input(ids);
            ggml_tensor * base_id = ggml_mul_mat_id(ctx, stack, inp, ids);
            ggml_tensor * out_id = lora_apply_id(ctx, lw, stack, inp, ids, base_id);

            ggml_tensor * inp2 = ggml_reshape_2d(ctx, inp, kIn, 1);
            ggml_tensor * w_slice = ggml_view_2d(ctx, stack, stack->ne[0], stack->ne[1],
                                                 stack->nb[1], (size_t)li * stack->nb[2]);
            ggml_tensor * base_sl = ggml_mul_mat(ctx, w_slice, inp2);
            ggml_tensor * out_sl = lora_apply_expert_slice(ctx, lw, stack, li, inp2, base_sl);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out_id);
            ggml_build_forward_expand(gf, out_sl);
            ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
            CHECK(ggml_gallocr_alloc_graph(alloc, gf));
            ggml_backend_tensor_set(inp, x_vals.data(), 0, x_vals.size() * sizeof(float));
            int32_t lid = li;
            ggml_backend_tensor_set(ids, &lid, 0, sizeof(lid));
            CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);

            std::vector<float> y_id((size_t)kOut), y_sl((size_t)kOut);
            ggml_backend_tensor_get(out_id, y_id.data(), 0, y_id.size() * sizeof(float));
            ggml_backend_tensor_get(out_sl, y_sl.data(), 0, y_sl.size() * sizeof(float));
            const std::vector<float> y_ref = ref_expert(eids[(size_t)li]);
            CHECK(max_abs_diff_finite(y_id, y_ref) < 1e-5f);
            CHECK(max_abs_diff_finite(y_sl, y_ref) < 1e-5f);
            ggml_gallocr_free(alloc);
            ggml_free(ctx);
        }
    };

    eval_owner(cpu_hot, down_hot, hot_lora.get(), hot_ids);
    eval_owner(cpu_cold, down_cold, cold_lora.get(), cold_ids);

    hot_lora.reset();
    cold_lora.reset();
    ggml_backend_buffer_free(buf_hot);
    ggml_backend_buffer_free(buf_cold);
    ggml_free(ctx_hot);
    ggml_free(ctx_cold);
    ggml_backend_free(cpu_hot);
    ggml_backend_free(cpu_cold);
}
