// Exact integer comparisons: fused CPU/GPU ids vs a scalar reference.
// --cpu runs without a GPU; otherwise exit 77 when no CUDA/HIP device is available.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifndef QSA_IDS_CPU_ONLY
#include "ggml-cuda.h"
#endif
#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstdio>
#include <cstring>
#include <vector>

struct Result {
    bool ok = false;
    std::vector<int32_t> selected, ids;
};

static std::vector<int32_t> reference(const std::vector<int32_t> & blocks, int T, int budget, int pos0, int r) {
    std::vector<int32_t> out;
    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> row(blocks.begin() + (std::ptrdiff_t) t * budget, blocks.begin() + (std::ptrdiff_t) (t + 1) * budget);
        std::sort(row.begin(), row.end());
        const int64_t pos = (int64_t) pos0 + t;
        for (int32_t b : row) {
            for (int i = 0; i < r; ++i) out.push_back((int64_t) r * b + r - 1 <= pos ? r * b + i : -1);
        }
        const int64_t br = (pos + 1) / r * r;
        for (int i = 0; i < r - 1; ++i) out.push_back(br + i <= pos ? (int32_t) (br + i) : -1);
    }
    return out;
}

static Result run(ggml_backend_t be, int T, int budget, int pos0, int r,
                  const std::vector<int32_t> & blocks, const std::vector<float> & scores = {}, bool enumerate = false) {
    ggml_context * c = ggml_init({8 * 1024 * 1024, nullptr, true});
    Result result;
    const int n_comp = scores.empty() ? 0 : (int) scores.size() / T;
    ggml_tensor * input = scores.empty() ? ggml_new_tensor_2d(c, GGML_TYPE_I32, budget + 7, T)
                                        : ggml_new_tensor_2d(c, GGML_TYPE_F32, n_comp, T);
    // Exercise both nonzero view offsets and a non-contiguous row stride.
    ggml_tensor * selected = scores.empty() ? ggml_view_2d(c, input, budget, T, input->nb[1], 3 * sizeof(int32_t))
                                           : ggml_top_k(c, input, budget);
    if (enumerate) {
        selected = ggml_cast(c, ggml_repeat_4d(c, ggml_arange(c, 0.0f, (float) budget, 1.0f),
            budget, T, 1, 1), GGML_TYPE_I32);
    }
    ggml_tensor * positions = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * T);
    ggml_tensor * fused = ggml_qsa_decode_ids(c, selected, ggml_view_1d(c, positions, T, 0), r);
    ggml_cgraph * gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, fused);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    if (!buf) { ggml_free(c); return result; }
    if (scores.empty()) {
        std::vector<int32_t> padded((size_t) (budget + 7) * T, -999);
        for (int t = 0; t < T; ++t) {
            std::copy_n(blocks.data() + (size_t) t * budget, budget, padded.data() + (size_t) t * (budget + 7) + 3);
        }
        ggml_backend_tensor_set(input, padded.data(), 0, ggml_nbytes(input));
    } else {
        ggml_backend_tensor_set(input, scores.data(), 0, ggml_nbytes(input));
    }
    std::vector<int32_t> pos((size_t) 4 * T, -999);
    for (int t = 0; t < T; ++t) pos[t] = pos0 + t;
    ggml_backend_tensor_set(positions, pos.data(), 0, ggml_nbytes(positions));
    if (ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS) {
        result.ids.resize((size_t) fused->ne[0] * T);
        result.selected.resize((size_t) budget * T);
        ggml_backend_tensor_get(fused, result.ids.data(), 0, ggml_nbytes(fused));
        for (int t = 0; t < T; ++t) {
            ggml_backend_tensor_get(selected, result.selected.data() + (size_t) t * budget,
                                    t * selected->nb[1], budget * sizeof(int32_t));
        }
        result.ok = result.ids == reference(result.selected, T, budget, pos0, r);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(c);
    return result;
}

// A KVFlash pool keeps K/V rows in slot order: the paged ids are the position ids mapped through the chunk table
// (chunk c's first arena row, -1 when not resident), after the sort, so the attention order stays the position order.
static bool run_paged(ggml_backend_t be, int T, int budget, int pos0, int r, const std::vector<int32_t> & blocks,
                      const std::vector<int32_t> & chunk_rows, int chunk, std::vector<int32_t> * got) {
    ggml_context * c = ggml_init({1024 * 1024, nullptr, true});
    ggml_tensor * selected = ggml_new_tensor_2d(c, GGML_TYPE_I32, budget, T);
    ggml_tensor * positions = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * T);
    ggml_tensor * map = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t) chunk_rows.size());
    ggml_tensor * ids = ggml_qsa_decode_ids_paged(c, selected, ggml_view_1d(c, positions, T, 0), r, map, chunk);
    ggml_cgraph * gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, ids);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    bool ok = buf != nullptr;
    if (ok) {
        std::vector<int32_t> pos((size_t) 4 * T, -999);
        for (int t = 0; t < T; ++t) pos[t] = pos0 + t;
        ggml_backend_tensor_set(selected, blocks.data(), 0, ggml_nbytes(selected));
        ggml_backend_tensor_set(positions, pos.data(), 0, ggml_nbytes(positions));
        ggml_backend_tensor_set(map, chunk_rows.data(), 0, ggml_nbytes(map));
        ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
        got->resize((size_t) ids->ne[0] * T);
        if (ok) ggml_backend_tensor_get(ids, got->data(), 0, ggml_nbytes(ids));
    }
    if (buf) ggml_backend_buffer_free(buf);
    ggml_free(c);
    if (!ok) return false;
    std::vector<int32_t> want = reference(blocks, T, budget, pos0, r);
    for (int32_t & id : want) {
        const int32_t base = id < 0 || id / chunk >= (int) chunk_rows.size() ? -1 : chunk_rows[(size_t) (id / chunk)];
        id = base < 0 ? -1 : base + id % chunk;
    }
    return *got == want;
}

// Replay one fixed graph through every logical width in buckets around every
// selection-route boundary. Compare the ordered 512 IDs, not just score values.
static bool check_runtime_topk(ggml_backend_t be) {
    bool ok = true;
    int cases = 0;
    for (int capacity : {576, 640, 704, 768, 832, 896, 960, 1024, 1088,
                         2048, 2112, 3072, 3136, 4096, 4160, 5120, 5184,
                         8192, 8256, 12288, 12352, 16384, 16448, 24576, 24640,
                         32768, 32832, 65536}) {
        const int lo = std::max(513, capacity - 64);
        ggml_context * c = ggml_init({2 * 1024 * 1024, nullptr, true});
        ggml_tensor * scores = ggml_new_tensor_1d(c, GGML_TYPE_F32, capacity);
        ggml_tensor * valid = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
        ggml_set_input(scores);
        ggml_set_input(valid);
        ggml_tensor * selected = ggml_top_k_qsa(c, scores, valid, lo);
        if (!ggml_backend_supports_op(be, selected)) { ggml_free(c); continue; }
        ggml_cgraph * stable = ggml_new_graph(c);
        ggml_build_forward_expand(stable, selected);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        if (!buf) { ggml_free(c); return false; }
        std::vector<float> data(capacity);
        std::vector<int32_t> actual(512), expected(512);
        // Descending counts also catch stale validity/captured input values.
        for (int n = capacity; ok && n >= lo; --n) {
            ggml_context * ec = ggml_init({1024 * 1024, nullptr, true});
            ggml_tensor * exact = ggml_top_k(ec, ggml_view_1d(ec, scores, n, 0), 512);
            ggml_cgraph * eg = ggml_new_graph(ec);
            ggml_build_forward_expand(eg, exact);
            ggml_backend_buffer_t eb = ggml_backend_alloc_ctx_tensors(ec, be);
            if (!eb) { ggml_free(ec); ok = false; break; }
            const int32_t count = n;
            ggml_backend_tensor_set(valid, &count, 0, sizeof(count));
            for (int pattern = 0; ok && pattern < 5; ++pattern) {
                for (int i = 0; i < capacity; ++i) {
                    data[i] = i >= n ? -1.0e30f : pattern == 0 ? 0.0f : pattern == 1 ? 1.0f :
                        pattern == 2 ? float((i * 37) % 7) : pattern == 3 ? (i < 511 ? 2.0f : 1.0f) :
                        float((i * 5171) % 65537);
                }
                ggml_backend_tensor_set(scores, data.data(), 0, ggml_nbytes(scores));
                ok = ggml_backend_graph_compute(be, eg) == GGML_STATUS_SUCCESS &&
                     ggml_backend_graph_compute(be, stable) == GGML_STATUS_SUCCESS;
                if (ok) {
                    ggml_backend_tensor_get(selected, actual.data(), 0, ggml_nbytes(selected));
                    ggml_backend_tensor_get(exact, expected.data(), 0, ggml_nbytes(exact));
                    ok = actual == expected;
                }
                if (!ok) std::fprintf(stderr, "runtime top-k mismatch capacity=%d valid=%d pattern=%d\n",
                                      capacity, n, pattern);
                ++cases;
            }
#ifndef QSA_IDS_CPU_ONLY
            if (ggml_backend_is_cuda(be)) ggml_backend_cuda_graph_invalidate_range(
                be, ggml_get_mem_buffer(ec), ggml_get_mem_size(ec));
#endif
            ggml_backend_buffer_free(eb);
            ggml_free(ec);
        }
#ifndef QSA_IDS_CPU_ONLY
        if (ggml_backend_is_cuda(be)) ggml_backend_cuda_graph_invalidate_range(
            be, ggml_get_mem_buffer(c), ggml_get_mem_size(c));
#endif
        ggml_backend_buffer_free(buf);
        ggml_free(c);
        if (!ok) break;
    }
    std::printf("qsa runtime top-k: %d ordered tie/replay cases %s\n", cases,
                !ok ? "FAIL" : cases ? "PASS" : "SKIP (backend lacks exact runtime top-k)");
    return ok;
}

// Several rows in one ggml_top_k_qsa (stable verify, one count per row read through a strided view) against each
// row's one-row call on the same backend: the ordered 512 IDs per row, on tie-heavy rows across the routes.
static bool check_runtime_topk_rows(ggml_backend_t be) {
    bool ok = true;
    int cases = 0;
    for (int capacity : {1088, 4160, 8256, 16448, 32832}) {
        const int lo = std::max(513, capacity - 64);
        for (int T : {2, 4, 8}) {
            ggml_context * c = ggml_init({4 * 1024 * 1024, nullptr, true});
            ggml_tensor * scores = ggml_new_tensor_2d(c, GGML_TYPE_F32, capacity, T);
            ggml_tensor * params = ggml_new_tensor_1d(c, GGML_TYPE_I32, 10 * T);
            ggml_tensor * one_scores = ggml_new_tensor_1d(c, GGML_TYPE_F32, capacity);
            ggml_tensor * one_valid = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
            ggml_tensor * rows = ggml_top_k_qsa(c, scores, ggml_view_2d(c, params, 1, T, 10 * sizeof(int32_t), 0), lo);
            ggml_tensor * one = ggml_top_k_qsa(c, one_scores, one_valid, lo);
            if (!ggml_backend_supports_op(be, rows) || !ggml_backend_supports_op(be, one)) { ggml_free(c); continue; }
            ggml_cgraph * gr = ggml_new_graph(c);
            ggml_build_forward_expand(gr, rows);
            ggml_cgraph * g1 = ggml_new_graph(c);
            ggml_build_forward_expand(g1, one);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
            if (!buf) { ggml_free(c); return false; }
            for (int pattern = 0; ok && pattern < 4; ++pattern) {
                std::vector<float> data((size_t) capacity * T);
                std::vector<int32_t> p((size_t) 10 * T, 0);
                for (int t = 0; t < T; ++t) {
                    const int n = std::max(lo, capacity - 3 * t);
                    p[(size_t) 10 * t] = n;
                    for (int i = 0; i < capacity; ++i) {
                        data[(size_t) t * capacity + i] = i >= n ? -1.0e30f : pattern == 0 ? 0.0f :
                            pattern == 1 ? float((i * 37 + t) % 7) : pattern == 2 ? (i < 511 + t ? 2.0f : 1.0f) :
                            float((i * 5171 + t * 13) % 65537);
                    }
                }
                ggml_backend_tensor_set(scores, data.data(), 0, ggml_nbytes(scores));
                ggml_backend_tensor_set(params, p.data(), 0, ggml_nbytes(params));
                ok = ggml_backend_graph_compute(be, gr) == GGML_STATUS_SUCCESS;
                std::vector<int32_t> got((size_t) 512 * T), want(512);
                if (ok) ggml_backend_tensor_get(rows, got.data(), 0, ggml_nbytes(rows));
                for (int t = 0; ok && t < T; ++t) {
                    ggml_backend_tensor_set(one_scores, data.data() + (size_t) t * capacity, 0, ggml_nbytes(one_scores));
                    ggml_backend_tensor_set(one_valid, &p[(size_t) 10 * t], 0, sizeof(int32_t));
                    ok = ggml_backend_graph_compute(be, g1) == GGML_STATUS_SUCCESS;
                    if (ok) {
                        ggml_backend_tensor_get(one, want.data(), 0, ggml_nbytes(one));
                        ok = std::equal(want.begin(), want.end(), got.begin() + (size_t) t * 512);
                    }
                    if (!ok) std::fprintf(stderr, "top-k rows mismatch capacity=%d T=%d row=%d pattern=%d\n",
                                          capacity, T, t, pattern);
                }
                ++cases;
            }
#ifndef QSA_IDS_CPU_ONLY
            if (ggml_backend_is_cuda(be)) ggml_backend_cuda_graph_invalidate_range(
                be, ggml_get_mem_buffer(c), ggml_get_mem_size(c));
#endif
            ggml_backend_buffer_free(buf);
            ggml_free(c);
            if (!ok) break;
        }
        if (!ok) break;
    }
    std::printf("qsa runtime top-k rows: %d multi-row cases %s\n", cases,
                !ok ? "FAIL" : cases ? "PASS" : "SKIP (backend lacks exact runtime top-k)");
    return ok;
}

#ifndef QSA_IDS_CPU_ONLY
static bool check_dsa_topk_membership(ggml_backend_t gpu) {
    constexpr int k = 2048, n_patterns = 5;
    for (const int width : {8195, 49025, 65536}) {
        ggml_context * c = ggml_init({2 * 1024 * 1024, nullptr, true});
        ggml_tensor * scores = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, n_patterns);
        ggml_tensor * selected = ggml_top_k(c, scores, k);
        selected->op_params[1] = 1; // DSA consumes unordered IDs.
        ggml_cgraph * graph = ggml_new_graph(c);
        ggml_build_forward_expand(graph, selected);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, gpu);
        if (!buf) { ggml_free(c); return false; }
        std::vector<float> data((size_t) width * n_patterns);
        for (int i = 0; i < width; ++i) {
            data[i] = -INFINITY;
            data[width + i] = i % 2 == 0 ? 0.0f : -0.0f;
            data[2 * width + i] = i < 800 ? float(i) : -INFINITY;
            data[3 * width + i] = float((i * 37) % 11 - 5);
            data[4 * width + i] = float((i * 5171) % 65537 - 32768);
        }
        ggml_backend_tensor_set(scores, data.data(), 0, ggml_nbytes(scores));
        bool ok = ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS;
        std::vector<int32_t> actual(k), expected(width);
        for (int row = 0; ok && row < n_patterns; ++row) {
            const float * values = data.data() + (size_t) row * width;
            std::iota(expected.begin(), expected.end(), 0);
            std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) {
                return values[a] > values[b];
            });
            std::sort(expected.begin(), expected.begin() + k);
            ggml_backend_tensor_get(selected, actual.data(), row * selected->nb[1], selected->nb[1]);
            std::sort(actual.begin(), actual.end());
            ok = std::equal(actual.begin(), actual.end(), expected.begin());
        }
        ggml_backend_cuda_graph_invalidate_range(gpu, ggml_get_mem_buffer(c), ggml_get_mem_size(c));
        ggml_backend_buffer_free(buf);
        ggml_free(c);
        std::printf("DSA top-k membership width=%d %s\n", width, ok ? "PASS" : "FAIL");
        if (!ok) return false;
    }
    return true;
}
#endif

int main(int argc, char ** argv) {
    const bool cpu_only = argc == 2 && std::strcmp(argv[1], "--cpu") == 0;
    ggml_backend_t gpu = nullptr;
#ifndef QSA_IDS_CPU_ONLY
    if (!cpu_only) gpu = ggml_backend_cuda_init(0);
#endif
    if (!cpu_only && !gpu) return 77;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) return 1;
    ggml_backend_cpu_set_n_threads(cpu, 4);
    bool ok = check_runtime_topk(gpu ? gpu : cpu);
    ok = check_runtime_topk_rows(gpu ? gpu : cpu) && ok;
#ifndef QSA_IDS_CPU_ONLY
    if (gpu && ggml_backend_cuda_qwen4exp_supported(gpu)) {
        ok = check_dsa_topk_membership(gpu) && ok;
    }
#endif
    int cases = 0;
    // Every tail residue, the dense/QSA transition, and context/block boundaries.
    for (int T : {1, 2, 8, 129}) {
        for (int pos0 : {0, 1, 2, 3, 2047, 2048, 2049, 2050, 2051, 4095, 4096, 5996}) {
            const int budget = 512, r = 4;
            std::vector<int32_t> blocks((size_t) budget * T);
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < budget; ++j) blocks[(size_t) t * budget + j] = (j * 137 + t * 17) % 2048;
                const int edge = (pos0 + t + 1) / r;
                blocks[(size_t) t * budget] = std::max(0, edge - 1);
                blocks[(size_t) t * budget + 1] = edge;
                blocks[(size_t) t * budget + 2] = edge + 1;
            }
            const Result want = run(cpu, T, budget, pos0, r, blocks);
            const Result got = gpu ? run(gpu, T, budget, pos0, r, blocks) : want;
            const bool pass = want.ok && got.ok && want.ids == got.ids;
            std::printf("qsa-ids T=%-3d pos=%-5d %s\n", T, pos0, pass ? "OK" : "FAIL");
            ok &= pass; ++cases;
        }
    }
    // Dense-regime IDs must enumerate EXACTLY [0, absolute_query], including
    // the <4-token dummy block and the last all-keys query at position 2050.
    for (int T : {1, 2, 3, 4, 127, 128, 2048}) {
        for (int pos0 : {0, 1, 3, 1024, 2047}) {
            if (pos0 + T > 2051) continue;
            const int budget = std::max(1, (pos0 + T) / 4);
            std::vector<int32_t> blocks((size_t) budget * T);
            for (int t = 0; t < T; ++t) for (int b = 0; b < budget; ++b) blocks[(size_t) t * budget + b] = b;
            const Result got = run(gpu ? gpu : cpu, T, budget, pos0, 4, blocks, {}, true);
            bool pass = got.ok;
            for (int t = 0; pass && t < T; ++t) {
                int next = 0;
                for (int j = 0; j < budget * 4 + 3; ++j) {
                    const int id = got.ids[(size_t) t * (budget * 4 + 3) + j];
                    if (id >= 0) pass &= id == next++;
                }
                pass &= next == pos0 + t + 1;
            }
            std::printf("qsa-ids dense T=%-4d pos=%-4d %s\n", T, pos0, pass ? "OK" : "FAIL");
            ok &= pass; ++cases;
        }
    }
    // Bitonic padding, the maximum budget, other ratios, duplicate ids, and the float-exact range edge.
    for (int budget : {1, 5, 511, 513, 1024}) {
        for (int r : {2, 3, 4, 8}) {
            const int T = 4, pos0 = r == 4 ? (1 << 24) - 8 : 1000;
            std::vector<int32_t> blocks((size_t) budget * T);
            for (size_t i = 0; i < blocks.size(); ++i) blocks[i] = (int32_t) ((blocks.size() - i) % budget);
            blocks[0] = pos0 / r;
            const Result want = run(cpu, T, budget, pos0, r, blocks);
            const Result got = gpu ? run(gpu, T, budget, pos0, r, blocks) : want;
            const bool pass = want.ok && got.ok && want.ids == got.ids;
            std::printf("qsa-ids budget=%-4d ratio=%d %s\n", budget, r, pass ? "OK" : "FAIL");
            ok &= pass; ++cases;
        }
    }
    // Preserve EACH backend's existing top-k tie membership: read back the selected tensor its fused graph used,
    // then feed precisely those selected ids to the CPU reference. CPU/GPU top-k ties may differ.
    for (int n_comp : {513, 1024, 1025, 1500, 4096, 5120, 5121}) {
        for (int pattern = 0; pattern < 3; ++pattern) {
            const int T = 4, budget = 512, pos0 = 2048;
            std::vector<float> scores((size_t) n_comp * T);
            for (int t = 0; t < T; ++t) {
                for (int b = 0; b < n_comp; ++b) {
                    scores[(size_t) t * n_comp + b] = pattern == 0 ? 1.0f :
                        b >= (pos0 + t + 1) / 4 ? -1.0e30f : pattern == 1 ? (float) (b % 7) : 0.0f;
                }
            }
            const Result got = run(gpu ? gpu : cpu, T, budget, pos0, 4, {}, scores);
            const Result want = got.ok ? run(cpu, T, budget, pos0, 4, got.selected) : Result{};
            const bool pass = got.ok && want.ok && got.ids == want.ids;
            std::printf("qsa-ids top-k n=%-4d ties=%d %s\n", n_comp, pattern, pass ? "OK" : "FAIL");
            ok &= pass; ++cases;
        }
    }
    // Paged ids: chunks scattered over the pool in reverse order, every third one not resident (its ids drop to -1),
    // the trailing partial block included; CPU and GPU agree with the mapped reference.
    for (int T : {1, 5}) {
        for (int pos0 : {700, 4095, 70001}) {
            const int budget = 64, r = 4, chunk = 64, n_chunks = (pos0 + T) / chunk + 1;
            std::vector<int32_t> chunk_rows((size_t) n_chunks);
            for (int ci = 0; ci < n_chunks; ++ci) chunk_rows[(size_t) ci] = ci % 3 == 1 ? -1 : (n_chunks - 1 - ci) * chunk;
            chunk_rows.back() = 0;   // the newest chunk is always resident
            std::vector<int32_t> blocks((size_t) budget * T);
            for (size_t i = 0; i < blocks.size(); ++i) blocks[i] = (int32_t) ((i * 7919) % (size_t) ((pos0 + 1) / r));
            std::vector<int32_t> a, b;
            const bool pass = run_paged(cpu, T, budget, pos0, r, blocks, chunk_rows, chunk, &a) &&
                              (!gpu || (run_paged(gpu, T, budget, pos0, r, blocks, chunk_rows, chunk, &b) && a == b));
            std::printf("qsa-ids paged T=%d pos=%-5d %s\n", T, pos0, pass ? "OK" : "FAIL");
            ok &= pass; ++cases;
        }
    }
    ggml_backend_free(cpu);
    if (gpu) ggml_backend_free(gpu);
    std::printf("qsa-ids: %d cases, %s (%s)\n", cases, ok ? "PASS" : "FAIL", gpu ? "GPU + CPU" : "CPU only");
    return ok ? 0 : 1;
}
