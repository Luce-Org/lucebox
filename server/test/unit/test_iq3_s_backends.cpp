// IQ3_S on the CPU and the GPU backend: every product a GGUF carries in IQ3_S must produce the same numbers on both,
// and the GPU must not fall through an unsupported-op veto into a CPU copy.
//
// An IQ3_S block holds QK_K=256 values in 110 bytes: an fp16 scale d, a 64-byte code vector qs, an 8-byte high-bit
// plane qh, a 32-byte sign vector and a 4-byte sub-block scale vector, with the codes addressing the shared
// iq3s_grid. Its block size, 110 = 2*5*11, is neither a multiple nor a divisor of the other quantized block sizes,
// so every kernel that reads whole blocks is qualified for it separately: MUL_MAT (MMVQ at decode width, MMQ at
// prefill width), MUL_MAT_ID over routed experts (grouped or not), GET_ROWS over a quantized row (the super-block
// dequant kernel), and CPY (the row dequant, which the GPU backend declines: no IQ-type -> F32 copy kernel, so the
// scheduler keeps it on the CPU). Weights come from the GGML IQ3_S quantizer, so the encodings are real, and each
// case is scored against an F64 product over the same bytes decoded by
// ggml_get_type_traits(IQ3_S)->to_float.
//
//   test_iq3_s_backends     the synthetic cases, plus the real-weight cases if LUCE_TEST_IQ3S_GGUF names a file
//   test_iq3_s_backends --child   one MUL_MAT_ID batch with the environment the parent chose (grouped policy arms)
//
// A real model is never loaded: only the header of the named GGUF file is parsed and only the leading experts of one
// IQ3_S tensor are read (LUCE_TEST_IQ3S_EXPERTS, default 8, at most 32; LUCE_TEST_IQ3S_TENSOR picks the tensor).
// If LUCE_TEST_IQ3S_GGUF is set, a missing or unreadable slice fails the test.
// The Qwen3.8-Flash-Next IQ3_S release keeps gate/up expert weights in IQ3_S, [2560, 640, 512] per layer, which is
// the shape the synthetic cases reproduce.
//
// The grouped MoE kernel for IQ3_S (mask value 512, mmvq.cu mmid_grouped_type_ok) is decided once per process, so
// each arm runs in a child: with the bit set the batch must take the grouped kernel and with LUCE_MMID_GROUPED=0 it
// must not; both arms must produce bit-identical bytes and agree with the F64 reference. LUCE_TEST_IQ3S_TIME=<reps>
// also reports the per-op time of both arms; it is a measurement, not part of the pass criterion.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "gguf.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <utility>
#include <random>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char ** environ;
#endif

namespace {

constexpr double kMaxNmse = 5e-4;
// Both backends quantize the activations (Q8_1 on the GPU, Q8_K on the CPU), so neither matches an exact product
// over the unquantized activations to 5e-4. The GPU and the CPU must match each other to kMaxNmse; both are only
// required to land near the F64 reference of the same IQ3_S bytes, which is what catches a wrong decoder.
constexpr double kOracleNmse = 5e-3;

enum class Op { mul_mat, mul_mat_id, get_rows, cpy_f32 };

struct Case {
    Op op;
    const char * name;
    int k;         // ne00, a whole number of QK_K blocks
    int n;         // weight rows
    int columns;   // activation columns (GET_ROWS: index count)
    int experts;   // MUL_MAT_ID channels
    int used;      // MUL_MAT_ID routes per token
    // A case the GPU backend is expected to decline. Upstream ggml-cuda has no CPY kernel that reads a quantized
    // source into F32 outside the Q4_0..Q8_0 family, so an IQ3_S -> F32 copy stays on the CPU. Asserting the
    // decline is the point: a wrong kernel would silently produce numbers, the scheduler must not pick one.
    bool gpu_supports = true;
};

struct Weights {
    std::vector<uint8_t> bytes;   // IQ3_S: experts (or 1) stacked blocks of n rows of k values
    std::vector<float> x;         // k * columns activations
    std::vector<int32_t> ids;     // used * columns routes
    std::vector<int32_t> rows;    // GET_ROWS indices
};

uint64_t fnv1a(const void * data, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

size_t iq3_s_row_bytes(int k) {
    return ggml_row_size(GGML_TYPE_IQ3_S, k);
}

// The IQ3_S producer, one expert at a time so a routed-expert case never holds more than one expert of f32 source.
std::vector<uint8_t> quantize_iq3_s(int k, int n, int experts, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> gauss(0.0f, 0.02f);
    const size_t row = iq3_s_row_bytes(k);
    std::vector<uint8_t> out(row * (size_t) n * experts);
    std::vector<float> src((size_t) k * n);
    for (int e = 0; e < experts; ++e) {
        for (auto & v : src) v = gauss(rng);
        const size_t written =
            ggml_quantize_chunk(GGML_TYPE_IQ3_S, src.data(), out.data() + (size_t) e * n * row, 0, n, k, nullptr);
        GGML_ASSERT(written == (size_t) n * row);
    }
    return out;
}

// One expert of the bytes (n rows of k values), decoded by GGML's own IQ3_S decoder. A row that is not a whole
// number of blocks decodes to its padded size, so a row of k values stays contiguous.
std::vector<float> decode_expert(const std::vector<uint8_t> & bytes, int k, int n, int e) {
    const ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_IQ3_S);
    const size_t row = iq3_s_row_bytes(k);
    const size_t blocks = (row / tr->type_size) * (size_t) n;
    std::vector<float> out(blocks * tr->blck_size);
    const uint8_t * at = bytes.data() + (size_t) e * n * row;
    for (size_t b = 0; b < blocks; ++b) {
        tr->to_float(at + b * tr->type_size, out.data() + b * tr->blck_size, (int) tr->blck_size);
    }
    return out;
}

// F64 reference for the bytes on the device, produced expert by expert so a wide expert table is never held decoded.
// Output layouts match ggml's: MUL_MAT [n, columns], MUL_MAT_ID [n, used, columns], GET_ROWS [k, indices], CPY [k, n].
std::vector<double> reference(const Weights & t, const Case & c) {
    const int experts = c.op == Op::mul_mat_id ? c.experts : 1;
    std::vector<double> out;
    if (c.op == Op::cpy_f32) {
        out.resize((size_t) c.k * c.n);
        for (int e = 0; e < experts; ++e) {
            const std::vector<float> w = decode_expert(t.bytes, c.k, c.n, e);
            for (size_t i = 0; i < out.size(); ++i) out[i] = w[i];
        }
        return out;
    }
    if (c.op == Op::get_rows) {
        out.resize((size_t) c.k * t.rows.size());
        const std::vector<float> w = decode_expert(t.bytes, c.k, c.n, 0);
        for (size_t col = 0; col < t.rows.size(); ++col) {
            const float * src = w.data() + (size_t) t.rows[col] * c.k;
            double * dst = out.data() + col * c.k;
            for (int i = 0; i < c.k; ++i) dst[i] = src[i];
        }
        return out;
    }
    if (c.op == Op::mul_mat) {
        out.assign((size_t) c.n * c.columns, 0.0);
        const std::vector<float> w = decode_expert(t.bytes, c.k, c.n, 0);
        for (int col = 0; col < c.columns; ++col) {
            const float * xb = t.x.data() + (size_t) col * c.k;
            double * dst = out.data() + (size_t) col * c.n;
            for (int r = 0; r < c.n; ++r) {
                const float * wr = w.data() + (size_t) r * c.k;
                double acc = 0.0;
                for (int i = 0; i < c.k; ++i) acc += (double) wr[i] * (double) xb[i];
                dst[r] = acc;
            }
        }
        return out;
    }
    out.assign((size_t) c.n * c.used * c.columns, 0.0);
    std::map<int, std::vector<std::pair<int, int>>> routes;  // expert -> (token, slot)
    for (int tok = 0; tok < c.columns; ++tok) {
        for (int j = 0; j < c.used; ++j) {
            routes[t.ids[(size_t) tok * c.used + j]].emplace_back(tok, j);
        }
    }
    for (const auto & r : routes) {
        const std::vector<float> w = decode_expert(t.bytes, c.k, c.n, r.first);
        for (const auto & tk : r.second) {
            const float * xb = t.x.data() + (size_t) tk.first * c.k;
            double * dst = out.data() + ((size_t) tk.first * c.used + tk.second) * c.n;
            for (int row = 0; row < c.n; ++row) {
                const float * wr = w.data() + (size_t) row * c.k;
                double acc = 0.0;
                for (int i = 0; i < c.k; ++i) acc += (double) wr[i] * (double) xb[i];
                dst[row] = acc;
            }
        }
    }
    return out;
}

Weights make_inputs(const Case & c, uint32_t seed) {
    Weights t;
    std::mt19937 rng(seed ^ 0x9e3779b9u);
    if (c.op == Op::get_rows) {
        std::uniform_int_distribution<int32_t> row(0, c.n - 1);
        t.rows.resize(c.columns);
        for (auto & r : t.rows) r = row(rng);
        t.rows.front() = 0;
        t.rows.back() = c.n - 1;
    } else if (c.op == Op::mul_mat || c.op == Op::mul_mat_id) {
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        t.x.resize((size_t) c.k * c.columns);
        for (auto & v : t.x) v = gauss(rng) * 8.0f;
    }
    if (c.op == Op::mul_mat_id) {
        std::vector<int32_t> experts(c.experts);
        std::iota(experts.begin(), experts.end(), 0);
        t.ids.reserve((size_t) c.used * c.columns);
        for (int col = 0; col < c.columns; ++col) {
            std::shuffle(experts.begin(), experts.end(), rng);
            t.ids.insert(t.ids.end(), experts.begin(), experts.begin() + c.used);
        }
    }
    return t;
}

Weights make_weights(const Case & c, uint32_t seed) {
    Weights t = make_inputs(c, seed);
    const int experts = c.op == Op::mul_mat_id ? c.experts : 1;
    t.bytes = quantize_iq3_s(c.k, c.n, experts, seed);
    return t;
}

struct Run {
    bool ok = false;
    bool supported = true;
    std::vector<float> out;
    size_t grouped_launches = 0;
    double us_per_op = 0.0;  // set when the case was timed
    std::string err;
};

// One case on one backend, in the smallest graph that reaches the kernel for that op.
Run run_case(ggml_backend_t backend, const Case & c, const Weights & t, int reps = 0) {
    Run r;
    const int experts = c.op == Op::mul_mat_id ? c.experts : 1;
    const size_t want = iq3_s_row_bytes(c.k) * (size_t) c.n * experts;
    if (t.bytes.size() != want) {
        r.err = "weight bytes do not match the case";
        return r;
    }

    ggml_init_params params{};
    params.mem_size = 16 * ggml_tensor_overhead() + ggml_graph_overhead();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        r.err = "ggml_init failed";
        return r;
    }

    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * out = nullptr;
    switch (c.op) {
        case Op::mul_mat:
            a = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ3_S, c.k, c.n);
            b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, c.columns);
            out = ggml_mul_mat(ctx, a, b);
            break;
        case Op::mul_mat_id:
            a = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ3_S, c.k, c.n, c.experts);
            b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.k, 1, c.columns);
            ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.used, c.columns);
            out = ggml_mul_mat_id(ctx, a, b, ids);
            break;
        case Op::get_rows:
            a = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ3_S, c.k, c.n);
            b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int) t.rows.size());
            out = ggml_get_rows(ctx, a, b);
            break;
        case Op::cpy_f32:
            a = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ3_S, c.k, c.n);
            b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, c.n);
            out = ggml_cpy(ctx, a, b);
            break;
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);

    r.supported = ggml_backend_supports_op(backend, out);
    if (!r.supported) {
        ggml_free(ctx);
        return r;
    }

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buffer == nullptr) {
        r.err = "ggml_backend_alloc_ctx_tensors failed";
        ggml_free(ctx);
        return r;
    }
    ggml_backend_tensor_set(a, t.bytes.data(), 0, t.bytes.size());
    if (c.op == Op::get_rows) {
        ggml_backend_tensor_set(b, t.rows.data(), 0, t.rows.size() * sizeof(int32_t));
    } else if (c.op != Op::cpy_f32) {
        ggml_backend_tensor_set(b, t.x.data(), 0, t.x.size() * sizeof(float));
        if (ids != nullptr) ggml_backend_tensor_set(ids, t.ids.data(), 0, t.ids.size() * sizeof(int32_t));
    }

    const size_t grouped_before = ggml_backend_cuda_get_mmvq_mmid_grouped_launch_count();
    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    r.grouped_launches = ggml_backend_cuda_get_mmvq_mmid_grouped_launch_count() - grouped_before;
    ggml_backend_synchronize(backend);
    if (status != GGML_STATUS_SUCCESS) {
        r.err = std::string("graph compute failed: ") + ggml_status_to_string(status);
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return r;
    }

    r.out.assign(ggml_nelements(out), 0.0f);
    ggml_backend_tensor_get(out, r.out.data(), 0, r.out.size() * sizeof(float));
    // The grouped MoE kernel is a policy choice, so the probe batch is timed in both arms, not only compared.
    if (reps > 0) {
        for (int i = 0; i < 5; ++i) {
            ggml_backend_graph_compute(backend, graph);
        }
        ggml_backend_synchronize(backend);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            ggml_backend_graph_compute(backend, graph);
        }
        ggml_backend_synchronize(backend);
        const auto t1 = std::chrono::steady_clock::now();
        r.us_per_op = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double) reps;
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    r.ok = true;
    return r;
}

struct Score {
    bool finite = true;
    double nmse = 0.0;
    double max_abs = 0.0;
};

template <typename Ref>
Score compare(const std::vector<float> & got, const Ref & ref) {
    Score s;
    if (got.size() != ref.size()) {
        s.finite = false;
        s.nmse = 1e30;
        s.max_abs = (double) got.size() - (double) ref.size();
        return s;
    }
    double energy = 0.0, err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            s.finite = false;
            break;
        }
        const double d = (double) got[i] - ref[i];
        err += d * d;
        energy += ref[i] * ref[i];
        s.max_abs = std::max(s.max_abs, std::fabs(d));
    }
    s.nmse = energy > 0.0 ? err / energy : (err > 0.0 ? 1e30 : 0.0);
    return s;
}

void print_case(const char * arm, const Case & c, const Run & r, const Score & vs_ref, bool pass) {
    std::printf("%-10s %-14s k=%-5d n=%-5d cols=%-3d experts=%-3d used=%-3d supported=%-3s grouped=%zu "
                "ref_nmse=%.3e ref_max=%.3e %s\n",
                arm, c.name, c.k, c.n, c.columns, c.experts, c.used, r.supported ? "yes" : "no",
                r.grouped_launches, vs_ref.nmse, vs_ref.max_abs, pass ? "PASS" : "FAIL");
    std::fflush(stdout);
}

// CPU and GPU over the same bytes, both scored against the F64 reference.
bool run_one(ggml_backend_t cpu, ggml_backend_t gpu, const Case & c, const Weights & t, const char * arm) {
    const Run g = run_case(gpu, c, t);
    const Run h = run_case(cpu, c, t);
    if (!g.supported || !h.supported) {
        if (!c.gpu_supports && !g.supported && h.supported && h.ok) {
            const std::vector<double> ref = reference(t, c);
            const Score hs = compare(h.out, ref);
            const bool pass = hs.finite && hs.nmse <= kOracleNmse;
            print_case((std::string(arm) + "/cpu").c_str(), c, h, hs, pass);
            std::printf("%-10s %-14s gpu_declines=yes cpu_nmse_vs_ref=%.3e\n", arm, c.name, hs.nmse);
            std::fflush(stdout);
            return pass;
        }
        std::printf("%-10s %-14s FAIL op unsupported by %s\n", arm, c.name,
                    g.supported ? "the CPU backend" : "the GPU backend");
        std::fflush(stdout);
        return false;
    }
    if (!c.gpu_supports) {
        std::printf("%-10s %-14s FAIL expected GPU backend to decline the op\n", arm, c.name);
        return false;
    }
    if (!g.ok || !h.ok) {
        std::printf("%-10s %-14s FAIL %s\n", arm, c.name, g.ok ? h.err.c_str() : g.err.c_str());
        std::fflush(stdout);
        return false;
    }
    const std::vector<double> ref = reference(t, c);
    const Score gs = compare(g.out, ref);
    const Score hs = compare(h.out, ref);
    const std::vector<double> cpu_as_ref(h.out.begin(), h.out.end());
    const Score cross = compare(g.out, cpu_as_ref);
    if (std::getenv("LUCE_TEST_IQ3S_DEBUG") != nullptr && ref.size() >= 4) {
        std::printf("dbg %-14s ref=%.4f,%.4f,%.4f,%.4f cpu=%.4f,%.4f,%.4f,%.4f gpu=%.4f,%.4f,%.4f,%.4f\n",
                    c.name, ref[0], ref[1], ref[2], ref[3], h.out[0], h.out[1], h.out[2], h.out[3],
                    g.out[0], g.out[1], g.out[2], g.out[3]);
        std::fflush(stdout);
    }
    const bool pass = gs.finite && hs.finite && cross.finite &&
        cross.nmse <= kMaxNmse && gs.nmse <= kOracleNmse && hs.nmse <= kOracleNmse;
    print_case((std::string(arm) + "/gpu").c_str(), c, g, gs, pass);
    print_case((std::string(arm) + "/cpu").c_str(), c, h, hs, pass);
    std::printf("%-10s %-14s gpu_vs_cpu nmse=%.3e max_abs=%.3e\n", arm, c.name, cross.nmse, cross.max_abs);
    std::fflush(stdout);
    return pass;
}

// ─── real IQ3_S weights, read as a slice ──────────────────────────────────────────────────────────────────────

struct Slice {
    std::string tensor;
    int k = 0, n = 0, experts = 0;
    std::vector<uint8_t> bytes;
    std::vector<uint8_t> first;  // one [k, n] expert, for the row and copy cases
};

bool gguf_slice(const char * path, Slice & s, std::string & err) {
    ggml_context * data_ctx = nullptr;
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
        gguf_init_from_file(path, {true, &data_ctx}), gguf_free);
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(data_ctx, ggml_free);
    if (!gguf || !ctx) {
        err = "gguf_init_from_file failed for " + std::string(path);
        return false;
    }
    const char * want = std::getenv("LUCE_TEST_IQ3S_TENSOR");
    const bool named = want && want[0];
    const ggml_tensor * tensor = nullptr;
    int id = -1;
    for (int i = 0; i < gguf_get_n_tensors(gguf.get()); ++i) {
        if (gguf_get_tensor_type(gguf.get(), i) != GGML_TYPE_IQ3_S) continue;
        const char * name = gguf_get_tensor_name(gguf.get(), i);
        if (named && std::strcmp(name, want) != 0) continue;
        const ggml_tensor * candidate = ggml_get_tensor(ctx.get(), name);
        if (!candidate) continue;
        const bool preferred = named || ggml_n_dims(candidate) == 3;
        if (preferred || !tensor) {
            id = i;
            tensor = candidate;
        }
        if (preferred) break;
    }
    if (!tensor) {
        err = named ? "no IQ3_S tensor named " + std::string(want) : "no IQ3_S tensor";
        err += " in " + std::string(path);
        return false;
    }
    s.k = (int) tensor->ne[0];
    s.n = (int) tensor->ne[1];
    int take = 8;
    if (const char * e = std::getenv("LUCE_TEST_IQ3S_EXPERTS")) take = std::atoi(e);
    s.experts = (int) std::min<int64_t>(std::clamp(take, 1, 32), tensor->ne[2]);
    const size_t expert_bytes = iq3_s_row_bytes(s.k) * s.n;
    const size_t slice_bytes = expert_bytes * s.experts;
    if (slice_bytes > gguf_get_tensor_size(gguf.get(), id)) {
        err = "IQ3_S tensor is smaller than the requested slice";
        return false;
    }
    const size_t offset = gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), id);
    std::ifstream input(path, std::ios::binary);
    s.bytes.resize(slice_bytes);
    if (!input.seekg((std::streamoff) offset) ||
            !input.read(reinterpret_cast<char *>(s.bytes.data()), (std::streamsize) slice_bytes)) {
        err = "could not read the IQ3_S tensor bytes from " + std::string(path);
        return false;
    }
    s.tensor = gguf_get_tensor_name(gguf.get(), id);
    s.first.assign(s.bytes.begin(), s.bytes.begin() + expert_bytes);
    return true;
}

// ─── grouped arms ─────────────────────────────────────────────────────────────────────────────────────────────

const Case kProbe{Op::mul_mat_id, "routed_grouped", 2560, 640, 4, 32, 10};

#if !defined(_WIN32)
// The grouped policy is cached per process, so each arm is a child with its own environment.
struct Arm {
    std::vector<std::string> env;
};

struct ArmResult {
    bool ok = false;
    size_t launches = 0;
    uint64_t hash = 0;
    double nmse = 1e30;
    double us_per_op = 0.0;
    std::string err;
};

ArmResult run_arm(const Arm & arm) {
    ArmResult res;
    std::vector<std::string> envp_store;
    for (char ** e = environ; e != nullptr && *e != nullptr; ++e) {
        if (std::strncmp(*e, "LUCE_MMID_GROUPED", 17) != 0 && std::strncmp(*e, "LUCE_TEST_IQ3S_", 15) != 0) {
            envp_store.emplace_back(*e);
        }
    }
    for (const std::string & e : arm.env) envp_store.push_back(e);
    std::vector<char *> envp;
    for (std::string & e : envp_store) envp.push_back(e.data());
    envp.push_back(nullptr);

    int fds[2];
    if (pipe(fds) != 0) {
        res.err = "pipe failed";
        return res;
    }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fds[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&fa, fds[0]);
    char self[] = "/proc/self/exe";
    char flag[] = "--child";
    char * argv[] = {self, flag, nullptr};
    pid_t pid = 0;
    const int err = posix_spawn(&pid, self, &fa, nullptr, argv, envp.data());
    posix_spawn_file_actions_destroy(&fa);
    close(fds[1]);
    if (err != 0) {
        close(fds[0]);
        res.err = "posix_spawn failed";
        return res;
    }
    std::string text;
    char buf[4096];
    ssize_t got;
    while ((got = read(fds[0], buf, sizeof buf)) > 0) text.append(buf, (size_t) got);
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        res.err = std::string("child failed: ") + text;
        return res;
    }
    unsigned long long launches = 0, hash = 0;
    double nmse = 0.0, us_per_op = 0.0;
    const int parsed = std::sscanf(text.c_str(), "arm launches=%llu hash=%llx nmse=%lf us_per_op=%lf",
                                   &launches, &hash, &nmse, &us_per_op);
    if (parsed != 4 && parsed != 3) {
        res.err = "unparsed child output: " + text;
        return res;
    }
    res.ok = true;
    res.launches = (size_t) launches;
    res.hash = (uint64_t) hash;
    res.nmse = nmse;
    res.us_per_op = us_per_op;
    return res;
}

// The child: the probe batch under the environment the parent chose.
int child_main(void) {
    ggml_backend_t gpu = ggml_backend_cuda_init(0);
    if (gpu == nullptr) return 2;
    Weights w = make_weights(kProbe, 0x1c93ed5u);
    // Half the routes use the same experts across tokens to exercise deduplication.
    std::mt19937 rng(0xabcd1234u);
    const int shared = kProbe.used / 2;
    std::vector<int32_t> others(kProbe.experts - shared);
    std::iota(others.begin(), others.end(), shared);
    for (int tok = 0; tok < kProbe.columns; ++tok) {
        auto first = w.ids.begin() + (size_t) tok * kProbe.used;
        std::iota(first, first + shared, 0);
        std::shuffle(others.begin(), others.end(), rng);
        std::copy_n(others.begin(), kProbe.used - shared, first + shared);
    }
    const char * rep_env = std::getenv("LUCE_TEST_IQ3S_TIME");
    const Run r = run_case(gpu, kProbe, w, rep_env != nullptr ? std::atoi(rep_env) : 0);
    if (!r.ok || !r.supported) {
        std::fprintf(stderr, "child: %s\n", r.err.empty() ? "op unsupported" : r.err.c_str());
        return 1;
    }
    const Score s = compare(r.out, reference(w, kProbe));
    std::vector<uint8_t> bytes(r.out.size() * sizeof(float));
    std::memcpy(bytes.data(), r.out.data(), bytes.size());
    std::printf("arm launches=%llu hash=%llx nmse=%.3e us_per_op=%.2f\n", (unsigned long long) r.grouped_launches,
                (unsigned long long) fnv1a(bytes.data(), bytes.size()), s.nmse, r.us_per_op);
    std::fflush(stdout);
    ggml_backend_free(gpu);
    ggml_quantize_free();
    return s.finite && s.nmse <= kOracleNmse ? 0 : 1;
}
#endif

} // namespace

int main(int argc, char ** argv) {
    // The IQ3_S code book the CPU decoder and the quantizer share.
    ggml_quantize_init(GGML_TYPE_IQ3_S);
#if !defined(_WIN32)
    if (argc > 1 && std::strcmp(argv[1], "--child") == 0) {
        return child_main();
    }
#endif
    if (ggml_backend_cuda_get_device_count() == 0) {
        std::printf("test_iq3_s_backends SKIP: no CUDA/HIP device\n");
        return 77;
    }
    ggml_backend_t gpu = ggml_backend_cuda_init(0);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (gpu == nullptr || cpu == nullptr) {
        std::printf("test_iq3_s_backends SKIP: backend init failed\n");
        return 77;
    }
    ggml_backend_cpu_set_n_threads(cpu, 4);
    char desc[256] = {};
    ggml_backend_cuda_get_device_description(0, desc, sizeof desc);
    std::printf("# %s: %s, NMSE limit %.1e\n", ggml_backend_name(gpu), desc, kMaxNmse);

    int failures = 0, cases = 0;
    const Case synth[] = {
        {Op::mul_mat,    "matvec",        2560, 640, 1,  0,  0},
        {Op::mul_mat,    "verify",        2560, 640, 6,  0,  0},
        {Op::mul_mat,    "prefill",       2560, 640, 64, 0,  0},
        {Op::mul_mat_id, "routed_decode", 2560, 640, 1,  32, 10},
        {Op::mul_mat_id, "routed_batch",  2560, 640, 4,  32, 10},
        {Op::get_rows,   "quant_rows",    2560, 512, 16, 0,  0},
        {Op::cpy_f32,    "dequant",       2560, 256, 0,  0,  0, false},
    };
    for (const Case & c : synth) {
        ++cases;
        const uint32_t seed = 0x1234abcdU + (unsigned) c.columns * 7U + (unsigned) c.experts * 131U;
        if (!run_one(cpu, gpu, c, make_weights(c, seed), "synthetic")) ++failures;
    }

    Slice sl;
    std::string gguf_err;
    const char * path = std::getenv("LUCE_TEST_IQ3S_GGUF");
    if (!path || !path[0]) {
        std::printf("# real-weight cases skipped: LUCE_TEST_IQ3S_GGUF is not set\n");
    } else if (!gguf_slice(path, sl, gguf_err)) {
        std::printf("# real-weight cases FAIL: %s\n", gguf_err.c_str());
        ++cases;
        ++failures;
    } else {
        std::printf("# gguf %s [%d, %d, %d], %d experts read (%zu bytes)\n", sl.tensor.c_str(), sl.k, sl.n,
                    sl.experts, sl.experts, sl.bytes.size());
        const Case mmid{Op::mul_mat_id, "gguf_routed", sl.k, sl.n, 4, sl.experts, std::min(10, sl.experts)};
        const Case rows{Op::get_rows, "gguf_rows", sl.k, sl.n, 32, 0, 0};
        Weights a = make_inputs(mmid, 0x77aa55bbU);
        a.bytes = std::move(sl.bytes);
        ++cases;
        if (!run_one(cpu, gpu, mmid, a, "gguf")) ++failures;
        Weights b = make_inputs(rows, 0x77aa55bbU);
        b.bytes = std::move(sl.first);
        ++cases;
        if (!run_one(cpu, gpu, rows, b, "gguf")) ++failures;
    }

    // The grouped MoE kernel for IQ3_S, both arms in children (the policy is read once per process).
    ++cases;
#if defined(_WIN32)
    std::printf("%-10s %-14s SKIP no process spawn on this platform\n", "grouped", kProbe.name);
#else
    std::vector<std::string> off_env{"LUCE_MMID_GROUPED=0"};
    std::vector<std::string> on_env{"LUCE_MMID_GROUPED=1", "LUCE_MMID_GROUPED_TYPES=512"};
    // LUCE_TEST_IQ3S_TIME=<reps> times both arms in the children: the grouped kernel is a policy choice, so the
    // measurement is kept next to the bit-exactness check that qualifies it.
    if (const char * reps = std::getenv("LUCE_TEST_IQ3S_TIME")) {
        off_env.push_back(std::string("LUCE_TEST_IQ3S_TIME=") + reps);
        on_env.push_back(std::string("LUCE_TEST_IQ3S_TIME=") + reps);
    }
    const Arm off{off_env};
    const Arm on{on_env};
    const ArmResult a_off = run_arm(off);
    const ArmResult a_on = run_arm(on);
    if (!a_off.ok || !a_on.ok) {
        std::printf("%-10s %-14s FAIL %s%s\n", "grouped", kProbe.name,
                    a_off.ok ? a_on.err.c_str() : a_off.err.c_str());
        ++failures;
    } else {
        const bool bit_exact = a_off.hash == a_on.hash;
        const bool chose_grouped = a_on.launches > 0 && a_off.launches == 0;
        const bool accurate = a_off.nmse <= kMaxNmse && a_on.nmse <= kMaxNmse;
        const bool pass = bit_exact && chose_grouped && accurate;
        std::printf("%-10s %-14s width=%d used=%d experts=%d off=%llu on=%llu bit_exact=%s nmse=%.3e/%.3e "
                    "us_per_op=%.1f/%.1f %s\n",
                    "grouped", kProbe.name, kProbe.columns, kProbe.used, kProbe.experts,
                    (unsigned long long) a_off.launches, (unsigned long long) a_on.launches,
                    bit_exact ? "yes" : "no", a_off.nmse, a_on.nmse, a_off.us_per_op, a_on.us_per_op,
                    pass ? "PASS" : "FAIL");
        if (!pass) ++failures;
    }
#endif
    std::fflush(stdout);

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    ggml_quantize_free();
    std::printf("%s: %d/%d cases failed\n", failures == 0 ? "ALL PASS" : "FAILED", failures, cases);
    return failures == 0 ? 0 : 1;
}
