#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "CppUnitTestFramework.hpp"
#include "scoped_env.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

using namespace CppUnitTestFramework;

namespace {

constexpr int D = 256;
constexpr int N_HEAD = 24;
constexpr int N_HEAD_KV = 4;
constexpr int BLOCK_SIZE = 16;
constexpr float MAX_ABS_ERROR = 5.0e-4f;

struct TestCase {
    const char * name;
    int max_blocks;
    std::vector<int32_t> kv_seq_lens;
    bool corrupt_blocks;
};

struct TreeMetadata {
    int width;
    int scratch_stride;
    std::vector<int32_t> parent_ids;
    std::vector<int32_t> tree_sizes;
    int ar_rows = 0;
};

int clamped_seq_len(const TestCase & test_case, int seq) {
    return std::max(
        0, std::min(
               test_case.kv_seq_lens[seq],
               test_case.max_blocks * BLOCK_SIZE));
}

int count_physical_blocks(const TestCase & test_case) {
    int result = 0;
    for (size_t seq = 0; seq < test_case.kv_seq_lens.size(); ++seq) {
        const int kv_seq_len =
            clamped_seq_len(test_case, static_cast<int>(seq));
        result += (kv_seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    }
    return result;
}

bool block_is_valid(int32_t block, int physical_blocks) {
    return block >= 0 && block < physical_blocks;
}

bool tree_visible(
        const TreeMetadata & tree,
        int tree_seq,
        int query_node,
        int candidate) {
    const int tree_size = tree.tree_sizes[tree_seq];
    if (tree_size < 0 || tree_size > tree.width ||
        query_node < 0 || query_node >= tree_size ||
        candidate < 0 || candidate >= tree_size) {
        return false;
    }

    bool visible = false;
    int current = query_node;
    for (int depth = 0; depth < tree_size; ++depth) {
        if (current == candidate) {
            visible = true;
        }
        if (current < 0 || current >= tree_size) {
            return false;
        }
        const int parent =
            tree.parent_ids[tree_seq * tree.width + current];
        if (parent == -1) {
            return visible;
        }
        if (parent < 0 || parent >= current) {
            return false;
        }
        current = parent;
    }
    return false;
}

std::vector<int32_t> make_block_table(
        const TestCase & test_case,
        int physical_blocks) {
    const int n_seq = static_cast<int>(test_case.kv_seq_lens.size());
    std::vector<int32_t> result(
        static_cast<size_t>(test_case.max_blocks) * n_seq, -1);

    // 37 is coprime with the test cases' live-block counts, so this maps every
    // logical page to a unique shuffled physical page.
    int ordinal = 0;
    for (int seq = 0; seq < n_seq; ++seq) {
        const int kv_seq_len = clamped_seq_len(test_case, seq);
        const int n_blocks =
            (kv_seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
        for (int logical = 0; logical < n_blocks; ++logical) {
            result[seq * test_case.max_blocks + logical] =
                (ordinal * 37 + 11) % physical_blocks;
            ++ordinal;
        }
    }

    std::set<int32_t> assigned(result.begin(), result.end());
    assigned.erase(-1);
    GGML_ASSERT(static_cast<int>(assigned.size()) == physical_blocks);

    if (test_case.corrupt_blocks) {
        // Two in-range entries are deliberately invalid — one negative, one
        // past the physical pool — to pin down the physical-block bounds
        // guard. Sequence 9 spans 65 blocks, so its corrupt page also
        // exercises the partitioned long-context variant.
        result[4 * test_case.max_blocks + 1] = -1;
        result[9 * test_case.max_blocks + 7] = physical_blocks + 9;
    }
    return result;
}

std::vector<uint8_t> quantize_rows(ggml_type type,
                                   const std::vector<float> & values,
                                   int64_t rows) {
    std::vector<uint8_t> result(
        ggml_row_size(type, D) * static_cast<size_t>(rows));
    const size_t written = ggml_quantize_chunk(
        type, values.data(), result.data(), 0, rows, D, nullptr);
    if (written != result.size()) {
        std::fprintf(stderr,
            "quantize size mismatch for %s: %zu != %zu\n",
            ggml_type_name(type), written, result.size());
        return {};
    }
    return result;
}

std::vector<float> dequantize_rows(ggml_type type,
                                   const std::vector<uint8_t> & values,
                                   int64_t rows) {
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    if (!traits || !traits->to_float) return {};

    const size_t row_bytes = ggml_row_size(type, D);
    std::vector<float> result(static_cast<size_t>(rows) * D);
    for (int64_t row = 0; row < rows; ++row) {
        traits->to_float(values.data() + row * row_bytes,
                         result.data() + row * D, D);
    }
    return result;
}

std::vector<float> reference_attention(
        const TestCase & test_case,
        const std::vector<int32_t> & block_table,
        int pool_tokens,
        int physical_blocks,
        const std::vector<float> & q,
        const std::vector<float> & k,
        const std::vector<float> & v,
        const std::vector<int32_t> * active_slot_ids = nullptr,
        const std::vector<int32_t> * query_positions = nullptr,
        const TreeMetadata * tree = nullptr,
        int tree_scratch_base = 0) {
    std::vector<float> output(q.size(), 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int q_per_kv = N_HEAD / N_HEAD_KV;
    const int physical_n_seq = static_cast<int>(test_case.kv_seq_lens.size());
    const int n_seq = active_slot_ids
        ? static_cast<int>(active_slot_ids->size())
        : physical_n_seq;

    for (int seq = 0; seq < n_seq; ++seq) {
        const int physical_seq = active_slot_ids ? (*active_slot_ids)[seq] : seq;
        // Mirrors the kernel: out-of-range slot ids and negative positions
        // are padding rows and leave zero output.
        if (physical_seq < 0 || physical_seq >= physical_n_seq) continue;
        const bool tree_query = tree && seq >= tree->ar_rows;
        const int tree_seq = tree_query
            ? (seq - tree->ar_rows) / tree->width : 0;
        const int query_node = tree_query
            ? (seq - tree->ar_rows) % tree->width : -1;
        int kv_seq_len = clamped_seq_len(test_case, physical_seq);
        if (query_positions && !tree_query) {
            const int32_t query_position = (*query_positions)[seq];
            if (query_position < 0) continue;
            // The inclusive causal clamp: row seq attends its sequence's
            // cached tokens [0, position].
            if (query_position < kv_seq_len) {
                kv_seq_len = query_position + 1;
            }
        }
        const int tree_size = tree_query ? tree->tree_sizes[tree_seq] : 0;
        if (tree_query &&
            (tree_size < 0 || tree_size > tree->width ||
             query_node >= tree_size)) {
            continue;
        }

        std::vector<int32_t> physical_rows;
        physical_rows.reserve(
            kv_seq_len + (tree_query ? tree->width : 0));
        for (int token = 0; token < kv_seq_len; ++token) {
            const int block =
                block_table[
                    physical_seq * test_case.max_blocks +
                    token / BLOCK_SIZE];
            physical_rows.push_back(
                block_is_valid(block, physical_blocks)
                    ? block * BLOCK_SIZE + token % BLOCK_SIZE
                    : -1);
        }
        if (tree_query) {
            for (int candidate = 0; candidate < tree->width; ++candidate) {
                physical_rows.push_back(
                    tree_visible(*tree, tree_seq, query_node, candidate)
                        ? tree_scratch_base +
                              physical_seq * tree->scratch_stride + candidate
                        : -1);
            }
        }
        for (int head = 0; head < N_HEAD; ++head) {
            const int kv_head = head / q_per_kv;
            const float * q_row =
                q.data() + (static_cast<size_t>(head) * n_seq + seq) * D;

            std::vector<float> scores(physical_rows.size(), -INFINITY);
            float max_score = -INFINITY;
            for (size_t row = 0; row < physical_rows.size(); ++row) {
                const int physical = physical_rows[row];
                if (physical < 0) continue;
                const float * k_row =
                    k.data() +
                    (static_cast<size_t>(kv_head) * pool_tokens + physical) * D;
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += q_row[d] * k_row[d];
                scores[row] = dot * scale;
                max_score = std::max(max_score, scores[row]);
            }

            float denominator = 0.0f;
            for (float & score : scores) {
                if (!std::isfinite(score)) {
                    score = 0.0f;
                    continue;
                }
                score = std::exp(score - max_score);
                denominator += score;
            }

            float * out_row =
                output.data() + (static_cast<size_t>(head) * n_seq + seq) * D;
            for (size_t row = 0; row < physical_rows.size(); ++row) {
                const int physical = physical_rows[row];
                if (physical < 0 || denominator == 0.0f) continue;
                const float * v_row =
                    v.data() +
                    (static_cast<size_t>(kv_head) * pool_tokens + physical) * D;
                const float probability = scores[row] / denominator;
                for (int d = 0; d < D; ++d) {
                    out_row[d] += probability * v_row[d];
                }
            }
        }
    }
    return output;
}

bool run_case(ggml_backend_t backend,
              const TestCase & test_case,
              ggml_type k_type,
              ggml_type v_type,
              const std::vector<int32_t> * active_slot_ids = nullptr,
              const std::vector<int32_t> * query_positions = nullptr,
              const TreeMetadata * tree = nullptr) {
    const int physical_n_seq = static_cast<int>(test_case.kv_seq_lens.size());
    const int n_seq = active_slot_ids
        ? static_cast<int>(active_slot_ids->size())
        : physical_n_seq;
    // Ragged causal positions ride on the compact row -> slot mapping.
    GGML_ASSERT(!query_positions ||
                (active_slot_ids &&
                 query_positions->size() == active_slot_ids->size()));
    GGML_ASSERT(!tree || active_slot_ids);
    if (tree) {
        GGML_ASSERT(tree->width > 0);
        GGML_ASSERT(tree->scratch_stride >= tree->width);
        GGML_ASSERT(tree->ar_rows >= 0);
        GGML_ASSERT(tree->ar_rows == 0 || query_positions);
        GGML_ASSERT(
            tree->parent_ids.size() ==
            static_cast<size_t>(tree->width) * tree->tree_sizes.size());
        GGML_ASSERT(
            n_seq == tree->ar_rows +
            tree->width * static_cast<int>(tree->tree_sizes.size()));
    }
    const int physical_blocks = count_physical_blocks(test_case);
    const int tree_scratch_base = physical_blocks * BLOCK_SIZE;
    const int pool_tokens = tree
        ? tree_scratch_base + physical_n_seq * tree->scratch_stride
        : tree_scratch_base;
    GGML_ASSERT(pool_tokens % BLOCK_SIZE == 0);
    const std::vector<int32_t> block_table =
        make_block_table(test_case, physical_blocks);

    ggml_init_params params{};
    params.mem_size = 8 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;

    ggml_tensor * q =
        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_seq, N_HEAD);
    ggml_tensor * k =
        ggml_new_tensor_3d(ctx, k_type, D, pool_tokens, N_HEAD_KV);
    ggml_tensor * v =
        ggml_new_tensor_3d(ctx, v_type, D, pool_tokens, N_HEAD_KV);
    ggml_tensor * table =
        ggml_new_tensor_2d(
            ctx, GGML_TYPE_I32, test_case.max_blocks, physical_n_seq);
    ggml_tensor * kv_seq_lens =
        ggml_new_tensor_1d(ctx, GGML_TYPE_I32, physical_n_seq);
    for (ggml_tensor * input : {q, k, v, table, kv_seq_lens}) {
        ggml_set_input(input);
    }

    ggml_tensor * active = nullptr;
    if (active_slot_ids) {
        active = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seq);
        ggml_set_input(active);
    }
    ggml_tensor * positions = nullptr;
    if (query_positions) {
        positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seq);
        ggml_set_input(positions);
    }
    ggml_tensor * parents = nullptr;
    ggml_tensor * sizes = nullptr;
    if (tree) {
        parents = ggml_new_tensor_2d(
            ctx, GGML_TYPE_I32, tree->width, tree->tree_sizes.size());
        sizes = ggml_new_tensor_1d(
            ctx, GGML_TYPE_I32, tree->tree_sizes.size());
        ggml_set_input(parents);
        ggml_set_input(sizes);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int max_kv_seq_len = *std::max_element(
        test_case.kv_seq_lens.begin(), test_case.kv_seq_lens.end());
    ggml_tensor * output = tree
        ? ggml_paged_attn_ext_tree(
            ctx, q, k, v, table, kv_seq_lens, active,
            positions, scale, BLOCK_SIZE, max_kv_seq_len, parents, sizes,
            tree_scratch_base, tree->scratch_stride)
        : ggml_paged_attn_ext(
            ctx, q, k, v, table, kv_seq_lens, active, positions,
            scale, BLOCK_SIZE, max_kv_seq_len);
    ggml_set_output(output);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);

    ggml_gallocr_t allocator =
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(allocator, graph)) {
        ggml_gallocr_free(allocator);
        ggml_free(ctx);
        return false;
    }

    std::vector<float> q_data(static_cast<size_t>(D) * n_seq * N_HEAD);
    std::vector<float> k_source(
        static_cast<size_t>(D) * pool_tokens * N_HEAD_KV);
    std::vector<float> v_source(k_source.size());
    for (size_t i = 0; i < q_data.size(); ++i) {
        q_data[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.25f;
    }
    for (size_t i = 0; i < k_source.size(); ++i) {
        k_source[i] = std::cos(static_cast<float>(i) * 0.007f) * 0.20f;
        v_source[i] = std::sin(static_cast<float>(i) * 0.011f + 0.3f) * 0.30f;
    }

    const int64_t cache_rows = static_cast<int64_t>(pool_tokens) * N_HEAD_KV;
    const std::vector<uint8_t> k_data =
        quantize_rows(k_type, k_source, cache_rows);
    const std::vector<uint8_t> v_data =
        quantize_rows(v_type, v_source, cache_rows);
    const std::vector<float> k_reference =
        dequantize_rows(k_type, k_data, cache_rows);
    const std::vector<float> v_reference =
        dequantize_rows(v_type, v_data, cache_rows);
    bool ok = !k_data.empty() && !v_data.empty() &&
              !k_reference.empty() && !v_reference.empty();

    size_t wmma_launches = 0;
    if (ok) {
        ggml_backend_tensor_set(q, q_data.data(), 0,
                                q_data.size() * sizeof(q_data[0]));
        ggml_backend_tensor_set(k, k_data.data(), 0, k_data.size());
        ggml_backend_tensor_set(v, v_data.data(), 0, v_data.size());
        ggml_backend_tensor_set(
            table, block_table.data(), 0,
            block_table.size() * sizeof(block_table[0]));
        ggml_backend_tensor_set(
            kv_seq_lens, test_case.kv_seq_lens.data(), 0,
            test_case.kv_seq_lens.size() *
                sizeof(test_case.kv_seq_lens[0]));
        if (active_slot_ids) {
            ggml_backend_tensor_set(
                active, active_slot_ids->data(), 0,
                active_slot_ids->size() * sizeof((*active_slot_ids)[0]));
        }
        if (query_positions) {
            ggml_backend_tensor_set(
                positions, query_positions->data(), 0,
                query_positions->size() * sizeof((*query_positions)[0]));
        }
        if (tree) {
            ggml_backend_tensor_set(
                parents, tree->parent_ids.data(), 0,
                tree->parent_ids.size() * sizeof(tree->parent_ids[0]));
            ggml_backend_tensor_set(
                sizes, tree->tree_sizes.data(), 0,
                tree->tree_sizes.size() * sizeof(tree->tree_sizes[0]));
        }
        // Poison the output first, so a row the kernel fails to write shows
        // up as a mismatch instead of whatever the allocator left there.
        const std::vector<float> poison(ggml_nelements(output), 1.0e30f);
        ggml_backend_tensor_set(output, poison.data(), 0, ggml_nbytes(output));
        const size_t wmma_before = ggml_backend_cuda_get_paged_attn_wmma256_launch_count();
        ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        wmma_launches = ggml_backend_cuda_get_paged_attn_wmma256_launch_count() - wmma_before;
    }

    float max_abs_error = INFINITY;
    if (ok) {
        std::vector<float> actual(ggml_nelements(output));
        ggml_backend_tensor_get(output, actual.data(), 0,
                                actual.size() * sizeof(actual[0]));
        const std::vector<float> expected =
            reference_attention(
                test_case, block_table, pool_tokens, physical_blocks,
                q_data, k_reference, v_reference, active_slot_ids,
                query_positions, tree, tree ? tree_scratch_base : 0);
        max_abs_error = 0.0f;
        for (size_t i = 0; i < actual.size(); ++i) {
            if (!std::isfinite(actual[i])) {
                ok = false;
                break;
            }
            max_abs_error =
                std::max(max_abs_error, std::fabs(actual[i] - expected[i]));
        }
        // The WMMA route accumulates the VKQ output in f16 (design: mirrors
        // the contiguous fattn-mma kernel), so long-context rows carry ~1e-3
        // absolute noise against the f32 reference; the decode route
        // accumulates in f32 (~1e-5). Keyed on the launch counter rather than
        // the env, so cases that fall back to V_DOT2 (tree mode, ineligible
        // shapes) keep the strict bound.
        const float tol = wmma_launches > 0 ? 2.0e-3f : MAX_ABS_ERROR;
        ok = ok && max_abs_error < tol;
    }

    std::printf("paged attention %-11s K=%-4s V=%-4s active=%s pos=%s tree=%s max_abs=%.6g %s\n",
                test_case.name, ggml_type_name(k_type), ggml_type_name(v_type),
                active_slot_ids ? "yes" : "no",
                query_positions ? "yes" : "no",
                tree ? "yes" : "no",
                max_abs_error, ok ? "PASS" : "FAIL");
    ggml_gallocr_free(allocator);
    ggml_free(ctx);
    return ok;
}

bool rejects_unlaunchable_gqa(ggml_backend_t backend) {
    ggml_init_params params{};
    params.mem_size = 2 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;

    // Ratio 34 cannot fit the one-head-per-warp fallback in a CUDA block and
    // is not divisible by either wider specialization (3 or 6 heads/warp).
    // The support query must reject it before dispatch indexes the occupancy
    // cache or attempts an oversized launch.
    ggml_tensor * q =
        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, 34);
    ggml_tensor * k =
        ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, BLOCK_SIZE, 1);
    ggml_tensor * v =
        ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, BLOCK_SIZE, 1);
    ggml_tensor * table =
        ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1);
    ggml_tensor * kv_seq_lens =
        ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_tensor * output = ggml_paged_attn_ext(
        ctx, q, k, v, table, kv_seq_lens, nullptr, nullptr,
        1.0f / std::sqrt(static_cast<float>(D)), BLOCK_SIZE, 1);

    const bool rejected = !ggml_backend_supports_op(backend, output);
    std::printf("paged attention unlaunchable GQA support %s\n",
                rejected ? "PASS" : "FAIL");
    ggml_free(ctx);
    return rejected;
}

}  // namespace

struct PagedAttention : CommonFixture {
    using CommonFixture::CommonFixture;

void run_paged_attention_case(const TestCase & test_case) {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    REQUIRE_NOT_NULL(backend);

    const ggml_type types[] = {
        GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0,
    };
    CHECK(rejects_unlaunchable_gqa(backend));
    for (ggml_type k_type : types) {
        for (ggml_type v_type : types) {
            CHECK(run_case(backend, test_case, k_type, v_type));
        }
    }

    ggml_backend_free(backend);
}

void run_tree_case() {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    REQUIRE_NOT_NULL(backend);
    const TestCase tree_case{"tree", 65, {1025, 17, 257}, false};
    const TreeMetadata tree_metadata{
        16, 16,
        {
            -1, 0, 1, 2, 3, 4, 5, 6,
            7, 8, 9, 10, 11, 12, 13, 14,
            -1, 0, 1, 2, 3, 4, 5, 6,
            7, -1, -1, -1, -1, -1, -1, -1,
        },
        {16, 9},
    };
    const std::vector<int32_t> tree_slot_ids{
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        2, 2, 2, 2, 2, 2, 2, 2,
        2, 2, 2, 2, 2, 2, 2, 2,
    };
    CHECK(run_case(backend, tree_case, GGML_TYPE_F16, GGML_TYPE_F16,
                   &tree_slot_ids, nullptr, &tree_metadata));
    CHECK(run_case(backend, tree_case, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0,
                   &tree_slot_ids, nullptr, &tree_metadata));
    CHECK(run_case(backend, tree_case, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0,
                   &tree_slot_ids, nullptr, &tree_metadata));
    ggml_backend_free(backend);
}

void run_mixed_tree_case() {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    REQUIRE_NOT_NULL(backend);
    const TestCase mixed_case{"mixed-tree", 8, {33, 65, 17}, false};
    const TreeMetadata tree_metadata{
        16, 16,
        {
            -1, 0, 1, 2, 3, 4, 5, 6,
            7, 8, 9, 10, 11, 12, 13, 14,
        },
        {16},
        2,
    };
    std::vector<int32_t> query_slots{1, 0};
    query_slots.insert(query_slots.end(), 16, 2);
    std::vector<int32_t> query_positions{7, 15};
    query_positions.insert(query_positions.end(), 16, -1);
    CHECK(run_case(backend, mixed_case, GGML_TYPE_F16, GGML_TYPE_F16,
                   &query_slots, &query_positions, &tree_metadata));
    ggml_backend_free(backend);
}

void run_cyclic_tree_case() {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    REQUIRE_NOT_NULL(backend);
    const TestCase tree_case{"cyclic-tree", 4, {17}, false};
    const TreeMetadata tree_metadata{
        4, 16,
        {-1, 2, 1, -1},
        {3},
    };
    const std::vector<int32_t> tree_slot_ids{0, 0, 0, 0};
    CHECK(run_case(backend, tree_case, GGML_TYPE_F16, GGML_TYPE_F16,
                   &tree_slot_ids, nullptr, &tree_metadata));
    ggml_backend_free(backend);
}

void run_active_slot_case(const TestCase & test_case,
                          const std::vector<int32_t> & active_slot_ids) {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    REQUIRE_NOT_NULL(backend);
    CHECK(run_case(backend, test_case, GGML_TYPE_F16, GGML_TYPE_F16,
                   &active_slot_ids));
    ggml_backend_free(backend);
}

void run_ragged_case(const TestCase & test_case,
                     const std::vector<int32_t> & active_slot_ids,
                     const std::vector<int32_t> & query_positions) {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    REQUIRE_NOT_NULL(backend);
    CHECK(run_case(backend, test_case, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0,
                   &active_slot_ids, &query_positions));
    ggml_backend_free(backend);
}

};
TEST_CASE(PagedAttention, PartitionedPathMatchesReference) {
    run_paged_attention_case({
        "partitioned",
        65,
        {-7, 1, 15, 16, 17, 31, 33, 257, 511, 1025, 2000},
        true,
    });
}

TEST_CASE(PagedAttention, DirectPathMatchesReference) {
    luce_test::ScopedEnvVar force_partitions(
        "GGML_CUDA_PAGED_ATTN_FORCE_PARTITIONS",
        "1"
    );
    run_paged_attention_case({
        "direct",
        64,
        {0, 1, 15, 16, 17, 257, 511},
        false,
    });
}

TEST_CASE(PagedAttention, ActiveSlotsMatchReference) {
    run_active_slot_case({
        "active-slots",
        65,
        {-7, 1, 15, 16, 17, 31, 33, 257, 511, 1025, 2000},
        true,
    }, {10, 9, -1, 4});
}

TEST_CASE(PagedAttention, CompactThreeSlotBucketDirectPathMatchesReference) {
    // Same padded bucket with one partition: the direct path must zero the
    // padding row itself. The variable is read once per process, so this
    // holds when ctest runs the case alone.
    luce_test::ScopedEnvVar force_partitions(
        "GGML_CUDA_PAGED_ATTN_FORCE_PARTITIONS",
        "1"
    );
    run_active_slot_case({
        "compact-3-direct",
        2,
        {1, 17, 31},
        false,
    }, {2, 1, 0, -1});
}

TEST_CASE(PagedAttention, CompactThreeSlotBucketMatchesReference) {
    // Three physical slots round up to a four-row graph bucket. The final row
    // is padding and maps to no physical block-table column.
    run_active_slot_case({
        "compact-3",
        2,
        {1, 17, 31},
        false,
    }, {2, 1, 0, -1});
}

TEST_CASE(PagedAttention, PackedTreesMatchReference) {
    run_tree_case();
}

TEST_CASE(PagedAttention, CompactArAndFixedChainMatchReference) {
    run_mixed_tree_case();
}

TEST_CASE(PagedAttention, CyclicParentMetadataIsMasked) {
    run_cyclic_tree_case();
}

TEST_CASE(PagedAttention, RaggedCausalPositionsMatchReference) {
    // Interleaved query rows from two sequences attend the paged pool causally
    // through per-row positions. Sequence 1 spans 65 logical blocks, so its
    // full-prefix row also exercises the partitioned path.
    const std::vector<int32_t> active_slot_ids{1, 0, 1, 0, 0, -1};
    // First token, short prefix, multi-partition full prefix, block-aligned
    // prefix, an over-range clamp, and a padding row.
    const std::vector<int32_t> query_positions{
        0, 4, 1024, 31, INT32_MAX, -1,
    };
    run_ragged_case({
        "ragged",
        65,
        {33, 1025},
        false,
    }, active_slot_ids, query_positions);
}

TEST_CASE(PagedAttention, MuseD128FullAndSwaRingMatchReference) {
    // Muse Glimmer exact geometry: D=128, n_head=32, n_head_kv=2 (GQA=16),
    // testing both full attention and ring-wrapped SWA (window=64, ring=128
    // tokens = 8 blocks/slot, kv_seq_len=210 > 128!) across ragged prefill +
    // decode and 16-node speculative tree verify, for both F16 and Q8_0 KV.
    constexpr int MD = 128;
    constexpr int MH = 32;
    constexpr int MHK = 2;
    constexpr int MBLK = 16;
    constexpr int N_SLOTS = 3;
    constexpr int RING_BLOCKS = 8; // 128 tokens per slot ring
    constexpr int RING_TOKS = RING_BLOCKS * MBLK;
    constexpr int SWA_WIN = 64;
    constexpr int TREE_W = 16;
    constexpr int TREE_STRIDE = 16;

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    REQUIRE_NOT_NULL(backend);

    auto run_muse_case = [&](ggml_type kv_type, int swa_window, bool tree_mode) {
        const std::vector<int32_t> kv_lens = {210, 45, 129};
        const int prefix_pool_toks = N_SLOTS * (swa_window > 0 ? RING_TOKS : 256);
        const int max_blocks = swa_window > 0 ? RING_BLOCKS : 16;
        const int tree_base = tree_mode ? prefix_pool_toks : 0;
        const int pool_toks = prefix_pool_toks + (tree_mode ? N_SLOTS * TREE_STRIDE : 0);
        const int n_rows = tree_mode ? (2 * TREE_W) : 20;

        std::vector<int32_t> bt((size_t) max_blocks * N_SLOTS, -1);
        for (int s = 0; s < N_SLOTS; ++s) {
            for (int b = 0; b < max_blocks; ++b) {
                bt[(size_t) s * max_blocks + b] = s * max_blocks + b;
            }
        }

        std::vector<int32_t> slot_ids(n_rows, -1);
        std::vector<int32_t> qpos(n_rows, -1);
        std::vector<int32_t> parents;
        std::vector<int32_t> tree_sizes;
        if (tree_mode) {
            parents.assign((size_t) 2 * TREE_W, -1);
            tree_sizes = {16, 11};
            for (int ts = 0; ts < 2; ++ts) {
                const int slot = (ts == 0) ? 0 : 2;
                for (int i = 0; i < TREE_W; ++i) {
                    slot_ids[(size_t) ts * TREE_W + i] = slot;
                    // Branching tree: 0<-1<-2<-3<-4, 0<-5<-6, 2<-7<-8, ...
                    if (i == 0) parents[(size_t) ts * TREE_W + i] = -1;
                    else if (i == 5) parents[(size_t) ts * TREE_W + i] = 0;
                    else if (i == 7) parents[(size_t) ts * TREE_W + i] = 2;
                    else parents[(size_t) ts * TREE_W + i] = i - 1;
                }
            }
        } else {
            // Mix of wrapped slot 0 (rows at 195..209), slot 1 (rows at 0, 44), slot 2 (128), and padding
            for (int i = 0; i < 15; ++i) {
                slot_ids[i] = 0;
                qpos[i] = 195 + i;
            }
            slot_ids[15] = 1; qpos[15] = 0;
            slot_ids[16] = 1; qpos[16] = 44;
            slot_ids[17] = 2; qpos[17] = 128;
            slot_ids[18] = 0; qpos[18] = 209;
            slot_ids[19] = -1; qpos[19] = -1;
        }

        // Deterministic synthetic Q, K, V
        std::vector<float> q_f32((size_t) MD * n_rows * MH);
        std::vector<float> k_f32((size_t) MD * pool_toks * MHK);
        std::vector<float> v_f32((size_t) MD * pool_toks * MHK);
        for (size_t i = 0; i < q_f32.size(); ++i) q_f32[i] = std::sin((float) (i * 13 + 3) * 0.017f) * 0.6f;
        for (size_t i = 0; i < k_f32.size(); ++i) k_f32[i] = std::cos((float) (i * 7 + 5) * 0.013f) * 0.6f;
        for (size_t i = 0; i < v_f32.size(); ++i) v_f32[i] = std::sin((float) (i * 11 + 1) * 0.019f) * 0.5f;

        // Quantize K/V to kv_type and dequantize back for exact reference match
        const size_t kv_row_bytes = ggml_row_size(kv_type, MD);
        const size_t kv_total_rows = (size_t) pool_toks * MHK;
        std::vector<uint8_t> k_raw(kv_total_rows * kv_row_bytes);
        std::vector<uint8_t> v_raw(kv_total_rows * kv_row_bytes);
        std::vector<float> k_ref(k_f32.size());
        std::vector<float> v_ref(v_f32.size());
        const auto * traits = ggml_get_type_traits(kv_type);
        for (size_t r = 0; r < kv_total_rows; ++r) {
            traits->from_float_ref(k_f32.data() + r * MD, k_raw.data() + r * kv_row_bytes, MD);
            traits->to_float(k_raw.data() + r * kv_row_bytes, k_ref.data() + r * MD, MD);
            traits->from_float_ref(v_f32.data() + r * MD, v_raw.data() + r * kv_row_bytes, MD);
            traits->to_float(v_raw.data() + r * kv_row_bytes, v_ref.data() + r * MD, MD);
        }

        const float scale = 1.0f / std::sqrt((float) MD);

        // Compute exact CPU reference
        std::vector<float> ref((size_t) MD * n_rows * MH, 0.0f);
        const int gqa = MH / MHK;
        for (int row = 0; row < n_rows; ++row) {
            const int s = slot_ids[row];
            if (s < 0 || s >= N_SLOTS) continue;
            int kv_len = kv_lens[s];
            int win_start = 0;
            int tree_seq = 0, qnode = -1, tsz = 0;
            if (tree_mode) {
                tree_seq = row / TREE_W;
                qnode = row % TREE_W;
                tsz = tree_sizes[tree_seq];
                if (qnode >= tsz) continue;
                int depth = 0, cur = qnode;
                while (cur >= 0) {
                    int par = parents[(size_t) tree_seq * TREE_W + cur];
                    if (par < 0) break;
                    cur = par;
                    ++depth;
                }
                if (swa_window > 0 && kv_len + depth >= swa_window) {
                    win_start = kv_len + depth - swa_window + 1;
                }
            } else {
                if (qpos[row] < 0) continue;
                kv_len = std::min(kv_len, qpos[row] + 1);
                if (swa_window > 0 && kv_len - 1 >= swa_window) {
                    win_start = kv_len - swa_window;
                }
            }

            std::vector<int> phys_rows;
            for (int t = win_start; t < kv_len; ++t) {
                int lb = t / MBLK;
                int bc = (swa_window > 0) ? (lb % max_blocks) : lb;
                int pb = bt[(size_t) s * max_blocks + bc];
                phys_rows.push_back(pb * MBLK + (t % MBLK));
            }
            if (tree_mode) {
                for (int cand = 0; cand < tsz; ++cand) {
                    int cur = qnode;
                    bool vis = false;
                    while (cur >= 0) {
                        if (cur == cand) { vis = true; break; }
                        cur = parents[(size_t) tree_seq * TREE_W + cur];
                    }
                    if (vis) {
                        phys_rows.push_back(tree_base + s * TREE_STRIDE + cand);
                    }
                }
            }

            for (int h = 0; h < MH; ++h) {
                const int hk = h / gqa;
                const float * qv = q_f32.data() + ((size_t) h * n_rows + row) * MD;
                std::vector<float> scores(phys_rows.size());
                float max_s = -INFINITY;
                for (size_t i = 0; i < phys_rows.size(); ++i) {
                    const float * kv = k_ref.data() + ((size_t) hk * pool_toks + phys_rows[i]) * MD;
                    double dot = 0.0;
                    for (int d = 0; d < MD; ++d) dot += (double) qv[d] * (double) kv[d];
                    scores[i] = (float) (dot * scale);
                    if (scores[i] > max_s) max_s = scores[i];
                }
                double sum_w = 0.0;
                std::vector<double> acc(MD, 0.0);
                for (size_t i = 0; i < phys_rows.size(); ++i) {
                    const double w = std::exp((double) (scores[i] - max_s));
                    sum_w += w;
                    const float * vv = v_ref.data() + ((size_t) hk * pool_toks + phys_rows[i]) * MD;
                    for (int d = 0; d < MD; ++d) acc[d] += w * (double) vv[d];
                }
                float * ov = ref.data() + ((size_t) h * n_rows + row) * MD;
                for (int d = 0; d < MD; ++d) ov[d] = sum_w > 0.0 ? (float) (acc[d] / sum_w) : 0.0f;
            }
        }

        // Run GPU graph
        const size_t ctx_sz = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
        std::vector<uint8_t> arena(ctx_sz);
        ggml_init_params gp{arena.size(), arena.data(), true};
        ggml_context * gctx = ggml_init(gp);
        REQUIRE_NOT_NULL(gctx);

        ggml_tensor * tq  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, MD, n_rows, MH);
        ggml_tensor * tk  = ggml_new_tensor_3d(gctx, kv_type, MD, pool_toks, MHK);
        ggml_tensor * tv  = ggml_new_tensor_3d(gctx, kv_type, MD, pool_toks, MHK);
        ggml_tensor * tbt = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, max_blocks, N_SLOTS);
        ggml_tensor * tkl = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, N_SLOTS);
        ggml_tensor * tas = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_rows);
        ggml_tensor * tqp = tree_mode ? nullptr : ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_rows);
        ggml_tensor * tpa = tree_mode ? ggml_new_tensor_2d(gctx, GGML_TYPE_I32, TREE_W, 2) : nullptr;
        ggml_tensor * tts = tree_mode ? ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 2) : nullptr;

        ggml_tensor * out = tree_mode
            ? ggml_paged_attn_ext_tree(gctx, tq, tk, tv, tbt, tkl, tas, nullptr,
                                       scale, MBLK, 210, tpa, tts, tree_base, TREE_STRIDE)
            : ggml_paged_attn_ext(gctx, tq, tk, tv, tbt, tkl, tas, tqp, scale, MBLK, 210);
        if (swa_window > 0) {
            ggml_paged_attn_set_swa_window(out, swa_window);
        }

        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, backend);
        REQUIRE_NOT_NULL(buf);

        ggml_backend_tensor_set(tq, q_f32.data(), 0, ggml_nbytes(tq));
        ggml_backend_tensor_set(tk, k_raw.data(), 0, ggml_nbytes(tk));
        ggml_backend_tensor_set(tv, v_raw.data(), 0, ggml_nbytes(tv));
        ggml_backend_tensor_set(tbt, bt.data(), 0, ggml_nbytes(tbt));
        ggml_backend_tensor_set(tkl, kv_lens.data(), 0, ggml_nbytes(tkl));
        ggml_backend_tensor_set(tas, slot_ids.data(), 0, ggml_nbytes(tas));
        if (tqp) ggml_backend_tensor_set(tqp, qpos.data(), 0, ggml_nbytes(tqp));
        if (tpa) ggml_backend_tensor_set(tpa, parents.data(), 0, ggml_nbytes(tpa));
        if (tts) ggml_backend_tensor_set(tts, tree_sizes.data(), 0, ggml_nbytes(tts));

        CHECK_EQUAL(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);

        std::vector<float> got(ref.size());
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));

        float max_err = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
        }
        std::printf("[test_paged_attn_d128] kv=%s swa=%d tree=%d max_err=%.6g\n",
                    ggml_type_name(kv_type), swa_window, (int) tree_mode, max_err);
        CHECK(max_err < 2.0e-3f);

        ggml_backend_buffer_free(buf);
        ggml_free(gctx);
    };

    run_muse_case(GGML_TYPE_F16,  0,       false);
    run_muse_case(GGML_TYPE_Q8_0, 0,       false);
    run_muse_case(GGML_TYPE_F16,  SWA_WIN, false);
    run_muse_case(GGML_TYPE_Q8_0, SWA_WIN, false);
    run_muse_case(GGML_TYPE_F16,  0,       true);
    run_muse_case(GGML_TYPE_Q8_0, 0,       true);
    run_muse_case(GGML_TYPE_F16,  SWA_WIN, true);
    run_muse_case(GGML_TYPE_Q8_0, SWA_WIN, true);

    ggml_backend_free(backend);
}
