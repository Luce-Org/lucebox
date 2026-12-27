#include "CppUnitTestFramework.hpp"
#include "ggml-cuda/gdn-decode-launch.h"

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
struct GdnDecodeLaunch {};
using ggml_cuda_gdn_decode::Facts;
using ggml_cuda_gdn_decode::waves_per_block;

Facts eligible() {
    Facts f;
    f.hip = f.target_rdna = f.grouped = true;
    f.wave_size = 32;
    f.state_width = 128;
    f.heads = 48;
    f.tokens = 1;
    f.sequences = 1;
    f.state_destination = f.consistent_gate_pair = true;
    return f;
}
}

TEST_CASE(GdnDecodeLaunch, defaults_keep_original_geometry) {
    static_assert(waves_per_block(Facts{}) == 8);
    CHECK(waves_per_block(Facts{}) == 8);
    CHECK(waves_per_block(eligible()) == 4);
}

TEST_CASE(GdnDecodeLaunch, requires_hip_target_grouped_and_stateful_call) {
    const std::array<bool Facts::*, 5> required{
        &Facts::hip, &Facts::target_rdna, &Facts::grouped,
        &Facts::state_destination, &Facts::consistent_gate_pair};
    for (auto member : required) {
        auto f = eligible();
        f.*member = false;
        CHECK(waves_per_block(f) == 8);
    }
    for (int wave : {0, 16, 64}) {
        auto f = eligible(); f.wave_size = wave;
        CHECK(waves_per_block(f) == 8);
    }
}

TEST_CASE(GdnDecodeLaunch, capture_and_verification_modes_keep_original_geometry) {
    const std::array<bool Facts::*, 5> excluded{
        &Facts::kda, &Facts::tree, &Facts::write_intermediate,
        &Facts::persistent_checkpoint, &Facts::replay_log};
    for (auto member : excluded) {
        auto f = eligible(); f.*member = true;
        CHECK(waves_per_block(f) == 8);
    }
    auto readonly_verify = eligible();
    readonly_verify.state_destination = false;
    CHECK(waves_per_block(readonly_verify) == 8);
}

TEST_CASE(GdnDecodeLaunch, shape_and_sequence_boundaries_are_conservative) {
    for (int64_t width : {0, 16, 32, 64, 256}) {
        auto f = eligible(); f.state_width = width;
        CHECK(waves_per_block(f) == 8);
    }
    for (int64_t tokens : {-1, 0, 2, 5, 16, 64}) {
        auto f = eligible(); f.tokens = tokens;
        CHECK(waves_per_block(f) == 8);
    }
    for (int64_t n = 1; n <= 10; ++n) {
        auto f = eligible(); f.sequences = n;
        CHECK(waves_per_block(f) == 4);
    }
    for (int64_t n : {int64_t(-1), int64_t(0), int64_t(11), (std::numeric_limits<int64_t>::max)()}) {
        auto f = eligible(); f.sequences = n;
        CHECK(waves_per_block(f) == 8);
    }
    for (int64_t heads : {-1, 0}) {
        auto f = eligible(); f.heads = heads;
        CHECK(waves_per_block(f) == 8);
    }
    auto odd_heads = eligible(); odd_heads.heads = 3;
    CHECK(waves_per_block(odd_heads) == 4);
}

TEST_CASE(GdnDecodeLaunch, baseline_and_candidate_own_each_state_cell_once) {
    for (bool target : {false, true}) {
        auto f = eligible(); f.target_rdna = target;
        const int waves = waves_per_block(f);
        const int blocks_z = (32 + waves * 2 - 1) / (waves * 2);
        std::vector<int> owners(128 * 128, 0);
        int threads = 0;
        for (int z = 0; z < blocks_z; ++z) {
            for (int y = 0; y < waves; ++y) {
                for (int x = 0; x < 32; ++x) {
                    const int subgroup = x / 16;
                    const int lane = x % 16;
                    const int col_base = ((z * waves + y) * 2 + subgroup) * 4;
                    if (col_base >= 128) continue;
                    ++threads;
                    for (int c = 0; c < 4; ++c)
                        for (int r = 0; r < 8; ++r)
                            ++owners[(r * 16 + lane) * 128 + col_base + c];
                }
            }
        }
        CHECK(threads == 512);
        CHECK(32 * waves <= 256);
        for (int count : owners) CHECK(count == 1);
    }
}
