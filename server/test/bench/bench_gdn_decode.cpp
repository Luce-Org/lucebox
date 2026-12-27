// Synthetic GDN decode qualification and synchronous operator timing.
// The same harness must be built on baseline and candidate revisions.
// A grouped launch counter is not proof of workgroup geometry: use a separate
// AMD dispatch trace. --cpu-only validates fixture/oracle plumbing, not a GPU.
#include "kernel_qualification.h"
#include "gdn_decode_support.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifndef LUCE_GDN_BENCH_CPU_ONLY
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef LUCE_GDN_BENCH_REVISION
#define LUCE_GDN_BENCH_REVISION "unknown"
#endif
#ifndef LUCE_GDN_BENCH_DIRTY
#define LUCE_GDN_BENCH_DIRTY "unknown"
#endif

namespace {
namespace kq = lucebox::kernel_qualification;
constexpr int S = 128;
constexpr size_t GUARD = 64;

using namespace gdn_decode_bench;

struct Input {
    std::vector<float> q, k, v, g, beta, bias_A;
};

void fill(std::vector<float> & values, size_t n, std::mt19937 & rng, float low, float high) {
    values.resize(n);
    std::uniform_real_distribution<float> distribution(low, high);
    for (float & v : values) v = distribution(rng);
}

std::vector<float> read(const ggml_tensor * t, size_t offset, size_t count) {
    std::vector<float> result(count);
    ggml_backend_tensor_get(t, result.data(), offset, count * sizeof(float));
    return result;
}

struct Fixture {
    const Options & o;
    bool cpu, mapped, inplace;
    int slots;
    ggml_backend_t backend;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr;
    ggml_tensor * g = nullptr, * beta = nullptr, * gate_pair = nullptr, * bias_A = nullptr;
    ggml_tensor * state = nullptr, * seed = nullptr, * result = nullptr;
    ggml_tensor * state_before = nullptr, * state_after = nullptr;
    ggml_tensor * output_before = nullptr, * output_after = nullptr;
    ggml_cgraph * graph = nullptr;
    std::vector<int32_t> slot_ids;

    Fixture(const Options & options, ggml_backend_t b, bool is_cpu)
        : o(options), cpu(is_cpu), mapped(o.mode == "mapped_inplace"),
          inplace(o.mode != "direct_out_of_place"), slots(o.sequences + (mapped ? 1 : 0)), backend(b) {
        try {
            ggml_init_params params{};
            params.mem_size = 4u << 20;
            params.no_alloc = true;
            ctx = ggml_init(params);
            require(ctx != nullptr, "ggml context allocation failed");
            q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, o.key_heads, 1, o.sequences);
            k = ggml_dup_tensor(ctx, q);
            v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, o.heads, 1, o.sequences);
            if (o.shared_gates && !cpu) {
                gate_pair = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * o.heads * o.sequences);
                const size_t h_stride = 2 * sizeof(float), seq_stride = h_stride * o.heads;
                g = ggml_view_4d(ctx, gate_pair, 1, o.heads, 1, o.sequences,
                                 h_stride, seq_stride, seq_stride, 0);
                beta = ggml_view_4d(ctx, gate_pair, 1, o.heads, 1, o.sequences,
                                    h_stride, seq_stride, seq_stride, sizeof(float));
            } else {
                g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, o.heads, 1, o.sequences);
                beta = ggml_dup_tensor(ctx, g);
            }
            if (o.raw && !cpu) bias_A = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * o.heads);
            state_before = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, GUARD);
            state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, o.heads, slots);
            state_after = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, GUARD);
            ggml_tensor * active = mapped ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, o.sequences) : nullptr;
            output_before = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, GUARD);
            if (mapped) {
                result = gate_pair
                    ? ggml_gated_delta_net_active_shared_gates(ctx, q, k, v, g, beta, state, active)
                    : ggml_gated_delta_net_active_inplace(ctx, q, k, v, g, beta, state, active);
            } else if (gate_pair) {
                result = ggml_gated_delta_net_shared_gates(ctx, q, k, v, g, beta, state, inplace);
            } else {
                result = inplace ? ggml_gated_delta_net_inplace(ctx, q, k, v, g, beta, state)
                                 : ggml_gated_delta_net(ctx, q, k, v, g, beta, state);
            }
            ggml_gated_delta_net_set_skip_intermediate(result, true);
            if (bias_A) ggml_gated_delta_net_set_raw_gates(result, bias_A);
            output_after = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, GUARD);
            seed = ggml_dup_tensor(ctx, state);
            ggml_set_output(result);
            graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, result);
            buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            require(buffer != nullptr, "backend tensor allocation failed");
            auto adjacent = [](const ggml_tensor * a, const ggml_tensor * b) {
                const size_t align = ggml_backend_buffer_get_alignment(a->buffer);
                const size_t size = ggml_backend_buffer_get_alloc_size(a->buffer, a);
                const size_t padded = (size + align - 1) / align * align;
                return a->buffer == b->buffer &&
                    reinterpret_cast<uintptr_t>(a->data) + padded == reinterpret_cast<uintptr_t>(b->data);
            };
            require(adjacent(state_before, state) && adjacent(state, state_after) &&
                    adjacent(output_before, result) && adjacent(result, output_after),
                    "allocator did not place state/output guards adjacently");
            const std::vector<float> guards(GUARD, 12345.0f);
            for (auto * t : {state_before, state_after, output_before, output_after})
                ggml_backend_tensor_set(t, guards.data(), 0, guards.size() * sizeof(float));
            if (mapped) {
                for (int i = 0; i < o.sequences; ++i) slot_ids.push_back(o.sequences - i);
                if (o.padding) slot_ids.back() = -1;
                ggml_backend_tensor_set(active, slot_ids.data(), 0, slot_ids.size() * sizeof(int32_t));
            }
        } catch (...) { release(); throw; }
    }
    Fixture(const Fixture &) = delete;
    Fixture & operator=(const Fixture &) = delete;
    void release() { if (buffer) ggml_backend_buffer_free(buffer); if (ctx) ggml_free(ctx); buffer = nullptr; ctx = nullptr; }
    ~Fixture() { release(); }

    size_t output_count() const { return (size_t) S * o.heads * o.sequences; }
    size_t state_count() const { return (size_t) S * S * o.heads * slots; }
    void inputs(const Input & in) {
        ggml_backend_tensor_set(q, in.q.data(), 0, in.q.size() * sizeof(float));
        ggml_backend_tensor_set(k, in.k.data(), 0, in.k.size() * sizeof(float));
        ggml_backend_tensor_set(v, in.v.data(), 0, in.v.size() * sizeof(float));
        std::vector<float> gs = in.g, bs = in.beta;
        if (cpu && o.raw) {
            // CPU raw-gate mode is explicitly unsupported. Its oracle consumes
            // equivalent precomputed gates, while the GPU receives raw inputs.
            for (size_t i = 0; i < gs.size(); ++i) {
                const size_t h = i % o.heads;
                const float a = gs[i] + in.bias_A[h];
                gs[i] = (a > 20.0f ? a : std::log(1.0f + std::exp(a))) * in.bias_A[o.heads + h];
                bs[i] = 1.0f / (1.0f + std::exp(-bs[i]));
            }
        }
        if (gate_pair) {
            std::vector<float> pairs(2 * gs.size());
            for (size_t i = 0; i < gs.size(); ++i) { pairs[2*i] = gs[i]; pairs[2*i+1] = bs[i]; }
            ggml_backend_tensor_set(gate_pair, pairs.data(), 0, pairs.size() * sizeof(float));
        } else {
            ggml_backend_tensor_set(g, gs.data(), 0, gs.size() * sizeof(float));
            ggml_backend_tensor_set(beta, bs.data(), 0, bs.size() * sizeof(float));
        }
        if (bias_A) ggml_backend_tensor_set(bias_A, in.bias_A.data(), 0, in.bias_A.size() * sizeof(float));
    }
    void set_state(const std::vector<float> & values) {
        ggml_backend_tensor_set(state, values.data(), 0, values.size() * sizeof(float));
    }
    void compute() { require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "GDN graph compute failed"); }
    std::vector<float> output() const { return read(result, 0, output_count()); }
    std::vector<float> resulting_state() const {
        return inplace ? read(state, 0, state_count())
                       : read(result, output_count() * sizeof(float), state_count());
    }
    void check_guards() const {
        for (auto * t : {state_before, state_after, output_before, output_after}) {
            for (float value : read(t, 0, GUARD)) require(value == 12345.0f, "state/output guard was modified");
        }
    }
    void check_untouched(const std::vector<float> & before) const {
        const auto after = read(state, 0, state_count());
        if (!inplace) {
            require(std::memcmp(after.data(), before.data(), before.size() * sizeof(float)) == 0,
                    "out-of-place GDN modified its input state");
        } else if (mapped) {
            const size_t slab = (size_t) S * S * o.heads;
            for (int slot = 0; slot < slots; ++slot) {
                if (std::find(slot_ids.begin(), slot_ids.end(), slot) != slot_ids.end()) continue;
                require(std::memcmp(after.data() + slot*slab, before.data() + slot*slab, slab*sizeof(float)) == 0,
                        "inactive state slot was modified");
            }
        }
    }
};

void compare(const std::vector<float> & actual, const std::vector<float> & expected,
             double tolerance, const char * name) {
    require(actual.size() == expected.size(), "comparison size mismatch");
    const auto metric = kq::compare_f32(name, actual, expected, tolerance);
    require(metric.passed, std::string(name) + ": " + metric.reason +
            " (max_abs=" + std::to_string(metric.observed_error) + ")");
}

#ifndef LUCE_GDN_BENCH_CPU_ONLY
struct Route {
    int previous;
    explicit Route(bool grouped) : previous(ggml_backend_cuda_set_gdn_route_override(grouped ? 1 : 0)) {}
    ~Route() { ggml_backend_cuda_set_gdn_route_override(previous); }
};
void compute_gpu(Fixture & fixture, bool grouped) {
    const Route route(grouped);
    const size_t scalar = ggml_backend_cuda_get_gdn_scalar_launch_count();
    const size_t groups = ggml_backend_cuda_get_gdn_grouped_cols_launch_count();
    fixture.compute();
    require(ggml_backend_cuda_get_gdn_scalar_launch_count() - scalar == (grouped ? 0u : 1u) &&
            ggml_backend_cuda_get_gdn_grouped_cols_launch_count() - groups == (grouped ? 1u : 0u),
            "GDN did not execute the required eager scalar/grouped route");
}
#endif

using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;

int run(const Options & o) {
    Backend cpu(ggml_backend_cpu_init(), ggml_backend_free);
    require(cpu != nullptr, "CPU backend initialization failed");
    ggml_backend_cpu_set_n_threads(cpu.get(), 1);
    Backend gpu(nullptr, ggml_backend_free);
    std::string device = "CPU fixture validation only";
#ifndef LUCE_GDN_BENCH_CPU_ONLY
    struct GraphMode {
        bool previous;
        GraphMode() : previous(ggml_backend_cuda_set_graphs_disabled_override(true)) {}
        ~GraphMode() { ggml_backend_cuda_set_graphs_disabled_override(previous); }
    } graph_mode;
    if (!o.cpu_only) {
        if (ggml_backend_cuda_get_device_count() == 0) {
            std::cout << "{\"status\":\"unsupported\",\"reason\":\"no GPU device\"}\n";
            return 77;
        }
        gpu.reset(ggml_backend_cuda_init(0));
        require(gpu != nullptr, "GPU device exists but backend initialization failed");
        if (!ggml_backend_cuda_supports_gdn_grouped_cols(0)) {
            std::cout << "{\"status\":\"unsupported\",\"reason\":\"grouped route unsupported\"}\n";
            return 77;
        }
        char description[256] = {};
        ggml_backend_cuda_get_device_description(0, description, sizeof(description));
        device = description;
    }
#else
    require(o.cpu_only, "this host build requires --cpu-only; no GPU validation is available");
#endif
    Fixture oracle(o, cpu.get(), true);
    std::unique_ptr<Fixture> scalar, grouped;
    if (!o.cpu_only) {
        scalar = std::make_unique<Fixture>(o, gpu.get(), false);
        grouped = std::make_unique<Fixture>(o, gpu.get(), false);
    }
    std::mt19937 rng(o.seed);
    std::vector<float> initial;
    fill(initial, oracle.state_count(), rng, -0.1f, 0.1f);
    std::vector<Input> inputs((size_t) o.steps);
    for (auto & in : inputs) {
        fill(in.q, (size_t) S * o.key_heads * o.sequences, rng, -0.08f, 0.08f);
        fill(in.k, in.q.size(), rng, -0.08f, 0.08f);
        fill(in.v, oracle.output_count(), rng, -0.25f, 0.25f);
        fill(in.g, (size_t) o.heads * o.sequences, rng, o.raw ? -2.0f : -1.0f, o.raw ? 2.0f : -0.02f);
        fill(in.beta, in.g.size(), rng, o.raw ? -2.0f : 0.05f, o.raw ? 2.0f : 0.95f);
        in.bias_A.resize(2 * o.heads);
        for (int h = 0; h < o.heads; ++h) { in.bias_A[h] = 0.1f * (h % 7); in.bias_A[o.heads+h] = -1.0f - 0.05f * (h % 11); }
    }
    Reference reference(o);
    reference.floats(initial);
    auto cpu_state = initial, scalar_state = initial, grouped_state = initial;
    for (const auto & in : inputs) {
        // Bind exact inputs, not just a PR label or seed, across binaries.
        for (auto * values : {&in.q, &in.k, &in.v, &in.g, &in.beta, &in.bias_A}) reference.floats(*values);
        oracle.inputs(in); oracle.set_state(cpu_state); oracle.compute();
        oracle.check_guards(); oracle.check_untouched(cpu_state);
        cpu_state = oracle.resulting_state();
        const auto expected_output = oracle.output();
        compare(cpu_state, cpu_state, 0, "finite CPU state");
        compare(expected_output, expected_output, 0, "finite CPU output");
        std::vector<float> output = expected_output, state = cpu_state;
#ifndef LUCE_GDN_BENCH_CPU_ONLY
        if (grouped) {
            scalar->inputs(in); scalar->set_state(scalar_state); compute_gpu(*scalar, false);
            scalar->check_guards(); scalar->check_untouched(scalar_state);
            scalar_state = scalar->resulting_state();
            compare(scalar->output(), expected_output, 5e-5, "scalar output vs CPU");
            compare(scalar_state, cpu_state, 2e-4, "scalar state vs CPU");
            grouped->inputs(in); grouped->set_state(grouped_state); compute_gpu(*grouped, true);
            grouped->check_guards(); grouped->check_untouched(grouped_state);
            grouped_state = grouped->resulting_state();
            output = grouped->output(); state = grouped_state;
            compare(output, expected_output, 5e-5, "grouped output vs CPU");
            compare(state, cpu_state, 2e-4, "grouped state vs CPU");
        }
#endif
        reference.floats(output); reference.floats(state);
    }
    reference.finish();

    std::vector<double> samples;
#ifndef LUCE_GDN_BENCH_CPU_ONLY
    if (grouped && !o.check_only) {
        grouped->inputs(inputs.front());
        ggml_backend_tensor_set(grouped->seed, initial.data(), 0, initial.size() * sizeof(float));
        const Route route(true);
        for (int i = -o.warmups; i < o.samples; ++i) {
            ggml_backend_tensor_copy(grouped->seed, grouped->state);
            ggml_backend_synchronize(gpu.get());
            const auto start = std::chrono::steady_clock::now();
            grouped->compute();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            require(std::isfinite(us) && us > 0, "invalid timing sample");
            if (i >= 0) samples.push_back(us);
        }
        grouped->check_guards();
    }
#endif
    std::cout << std::setprecision(17)
        << "{\"schema\":\"lucebox.gdn_decode.v1\",\"status\":"
        << kq::json_string(o.cpu_only ? "cpu_checked_not_gpu_validation" : "checked")
        << ",\"case\":" << kq::json_string(o.identity())
        << ",\"revision\":" << kq::json_string(LUCE_GDN_BENCH_REVISION)
        << ",\"source_dirty\":" << kq::json_string(LUCE_GDN_BENCH_DIRTY)
        << ",\"device\":" << kq::json_string(device)
        << ",\"gpu_executed\":" << (o.cpu_only ? "false" : "true")
        << ",\"geometry_verified\":false,\"graph_mode\":\"eager\""
        << ",\"reference_compared\":" << (o.read_reference.empty() ? "false" : "true")
        << ",\"metric\":\"operator_host_compute_plus_sync_us\",\"raw_samples_us\":[";
    for (size_t i = 0; i < samples.size(); ++i) { if (i) std::cout << ','; std::cout << samples[i]; }
    std::cout << "]";
    if (!samples.empty()) {
        auto sorted = samples;
        std::sort(sorted.begin(), sorted.end());
        const size_t n = sorted.size();
        const double median = n % 2 ? sorted[n/2] : (sorted[n/2-1] + sorted[n/2]) / 2;
        std::cout << ",\"median_us\":" << median
                  << ",\"p95_us\":" << sorted[(size_t) std::ceil(0.95 * n) - 1];
    }
    std::cout << "}\n";
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "bench_gdn_decode [--heads N] [--key-heads N] [--sequences N] "
                     "[--gates raw|plain] [--state-mode direct_inplace|direct_out_of_place|mapped_inplace] "
                     "[--seed N] [--steps N] [--warmups N] [--samples N] [--check-only] "
                     "[--cpu-only] [--shared-gates] [--padding] "
                     "[--write-reference FILE | --compare-reference FILE]\n";
        return 0;
    }
    try { return run(parse(argc, argv)); }
    catch (const std::exception & e) {
        std::cout << "{\"status\":\"fail\",\"reason\":" << kq::json_string(e.what()) << "}\n";
        return 1;
    }
}
