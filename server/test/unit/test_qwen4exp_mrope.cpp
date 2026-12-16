// CPU unit tests for Qwen4Exp multimodal M-RoPE position mapping, QSA pooled
// block coordinates, post-image decode delta, and chunk-straddling image rows.
#include "qwen4exp/qwen4exp_mrope.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace luce::common;

static void check_range_matches_one(const Qwen4ExpRopeState & rope, int first, int count) {
    std::vector<int32_t> range(static_cast<size_t>(4 * count), -999);
    rope.fill_range(range.data(), first, count);
    for (int i = 0; i < count; ++i) {
        int32_t one[4] = {-1, -1, -1, -1};
        rope.fill_one(one, first + i);
        assert(range[static_cast<size_t>(0 * count + i)] == one[0]);
        assert(range[static_cast<size_t>(1 * count + i)] == one[1]);
        assert(range[static_cast<size_t>(2 * count + i)] == one[2]);
        assert(range[static_cast<size_t>(3 * count + i)] == one[3]);
        assert(one[3] == 0);
    }
}

static void test_text_only_identity() {
    Qwen4ExpRopeState rope;
    assert(!rope.has_images());
    assert(!rope.active());
    assert(rope.delta == 0);
    assert(rope.first_image_begin == -1);

    std::vector<int32_t> pos(4 * 5, -1);
    rope.fill_range(pos.data(), 10, 5);
    for (int i = 0; i < 5; ++i) {
        assert(pos[static_cast<size_t>(0 * 5 + i)] == 10 + i);
        assert(pos[static_cast<size_t>(1 * 5 + i)] == 10 + i);
        assert(pos[static_cast<size_t>(2 * 5 + i)] == 10 + i);
        assert(pos[static_cast<size_t>(3 * 5 + i)] == 0);
    }
    check_range_matches_one(rope, 0, 20);

    std::vector<int32_t> bpos(4 * 3, -1);
    rope.fill_qsa_blocks(bpos.data(), 5, 3, 4);
    for (int i = 0; i < 3; ++i) {
        const int32_t expected = (5 + i) * 4;
        assert(bpos[static_cast<size_t>(0 * 3 + i)] == expected);
        assert(bpos[static_cast<size_t>(1 * 3 + i)] == expected);
        assert(bpos[static_cast<size_t>(2 * 3 + i)] == expected);
        assert(bpos[static_cast<size_t>(3 * 3 + i)] == 0);
    }
}

static void test_single_image_prompt_and_decode_delta() {
    // 3 text tokens, then a 3-wide x 2-tall image (6 tokens), then 3 text tokens = 12 prompt tokens.
    // M-RoPE advances by max(3, 2) = 3 across the image, so prompt.next = 3 + 3 + 3 = 9, delta = -3.
    const int32_t kPad = 248056;
    std::vector<int32_t> tokens = {10, 11, 12, kPad, 13, 14, 15};
    std::vector<Qwen35ImageSlot> slots = {{0, /*columns=*/3, /*rows=*/2}};
    std::string error;
    assert(qwen35_expand_image_tokens(tokens, kPad, slots, 1024, error));
    assert(tokens.size() == 12);
    assert(slots[0].begin == 3);

    Qwen4ExpRopeState rope;
    rope.set_prompt(qwen35_image_rope_positions(static_cast<int>(tokens.size()), slots), slots[0].begin);
    assert(rope.has_images());
    assert(rope.active());
    assert(rope.first_image_begin == 3);
    assert(rope.prompt.next == 9);
    assert(rope.delta == -3);

    // Pre-image text tokens [0, 3): 1D identity.
    for (int p = 0; p < 3; ++p) {
        int32_t one[4];
        rope.fill_one(one, p);
        assert(one[0] == p && one[1] == p && one[2] == p && one[3] == 0);
    }
    // Image tokens [3, 9): temporal fixed at 3, row in {3,4}, col in {3,4,5}.
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 3; ++c) {
            const int idx = 3 + r * 3 + c;
            int32_t one[4];
            rope.fill_one(one, idx);
            assert(one[0] == 3);
            assert(one[1] == 3 + r);
            assert(one[2] == 3 + c);
            assert(one[3] == 0);
        }
    }
    // Post-image prompt text [9, 12) and decode tokens [12, 18): logical index + delta (-3).
    for (int p = 9; p < 18; ++p) {
        int32_t one[4];
        rope.fill_one(one, p);
        assert(one[0] == p - 3);
        assert(one[1] == p - 3);
        assert(one[2] == p - 3);
        assert(one[3] == 0);
    }

    // Chunks straddling text->image, image->text, and prompt->decode boundaries.
    check_range_matches_one(rope, 0, 12);
    check_range_matches_one(rope, 1, 6);
    check_range_matches_one(rope, 5, 9);
    check_range_matches_one(rope, 10, 6);
    check_range_matches_one(rope, 12, 4);

    // Clear restores text-only identity.
    rope.clear();
    assert(!rope.has_images());
    assert(!rope.active());
    assert(rope.delta == 0);
    assert(rope.first_image_begin == -1);
    check_range_matches_one(rope, 0, 16);
}

static void test_multi_image_qsa_blocks_diverge_from_logical_index() {
    // Two images with different aspect ratios separated by text:
    // [0..2) text (2)
    // [2..10) image 0: 4 cols x 2 rows = 8 tokens -> M-RoPE starts at 2, advances by max(4,2)=4 to 6
    // [10..13) text (3) -> M-RoPE 6, 7, 8
    // [13..23) image 1: 2 cols x 5 rows = 10 tokens -> M-RoPE starts at 9, advances by max(2,5)=5 to 14
    // [23..26) text (3) -> M-RoPE 14, 15, 16
    // prompt_len = 26, prompt.next = 17, delta = -9.
    const std::vector<Qwen35ImageSlot> slots = {
        {2, /*columns=*/4, /*rows=*/2},
        {13, /*columns=*/2, /*rows=*/5},
    };
    Qwen4ExpRopeState rope;
    rope.set_prompt(qwen35_image_rope_positions(26, slots), slots[0].begin);
    assert(rope.prompt.next == 17);
    assert(rope.delta == -9);

    // QSA ratio=4 pools blocks starting at logical positions 0, 4, 8, 12, 16, 20, 24, 28, 32.
    constexpr int kBlocks = 9;
    std::vector<int32_t> bpos(4 * kBlocks, -1);
    rope.fill_qsa_blocks(bpos.data(), 0, kBlocks, 4);
    for (int b = 0; b < kBlocks; ++b) {
        int32_t expected[4];
        rope.fill_one(expected, b * 4);
        assert(bpos[static_cast<size_t>(0 * kBlocks + b)] == expected[0]);
        assert(bpos[static_cast<size_t>(1 * kBlocks + b)] == expected[1]);
        assert(bpos[static_cast<size_t>(2 * kBlocks + b)] == expected[2]);
        assert(bpos[static_cast<size_t>(3 * kBlocks + b)] == 0);
    }

    // Specifically verify:
    // - Block 1 (logical token 4, inside image 0 row 0 col 2): T=2, H=2, W=4 (NOT 4,4,4!)
    assert(bpos[0 * kBlocks + 1] == 2);
    assert(bpos[1 * kBlocks + 1] == 2);
    assert(bpos[2 * kBlocks + 1] == 4);
    // - Block 4 (logical token 16, inside image 1 row 1 col 1): T=9, H=10, W=10
    assert(bpos[0 * kBlocks + 4] == 9);
    assert(bpos[1 * kBlocks + 4] == 10);
    assert(bpos[2 * kBlocks + 4] == 10);
    // - Block 7 (logical token 28, decode): 28 - 9 = 19 (NOT 28 — proves logical_pos != M-RoPE section 0!)
    assert(bpos[0 * kBlocks + 7] == 19);
    assert(bpos[1 * kBlocks + 7] == 19);
    assert(bpos[2 * kBlocks + 7] == 19);

    // Non-zero first_block offset matches slicing from 0.
    std::vector<int32_t> tail_bpos(4 * 4, -1);
    rope.fill_qsa_blocks(tail_bpos.data(), 5, 4, 4);
    for (int i = 0; i < 4; ++i) {
        for (int axis = 0; axis < 4; ++axis) {
            assert(tail_bpos[static_cast<size_t>(axis * 4 + i)] ==
                   bpos[static_cast<size_t>(axis * kBlocks + (5 + i))]);
        }
    }
}

static void test_chunk_and_single_token_embedding_overwrite() {
    // Verify image row overwrite handles multi-token chunks straddling an image
    // as well as a 1-token chunk (the n == 1 MTP catch-up path) landing inside an image.
    constexpr int kHidden = 4;
    const Qwen35ImageSlot slot{/*begin=*/3, /*columns=*/2, /*rows=*/2};  // 4 image tokens at [3..7)
    std::vector<float> img_rows(static_cast<size_t>(slot.tokens() * kHidden));
    for (int t = 0; t < slot.tokens(); ++t) {
        for (int d = 0; d < kHidden; ++d) {
            img_rows[static_cast<size_t>(t * kHidden + d)] = 100.0f + float(t * 10 + d);
        }
    }

    // Chunk [1, 5): tokens 1, 2 stay text (-1.0f); tokens 3, 4 take image rows 0, 1.
    std::vector<float> emb1(4 * kHidden, -1.0f);
    qwen35_overwrite_image_rows(slot, img_rows.data(), kHidden, emb1.data(), 1, 4);
    for (int d = 0; d < kHidden; ++d) {
        assert(emb1[static_cast<size_t>(0 * kHidden + d)] == -1.0f);
        assert(emb1[static_cast<size_t>(1 * kHidden + d)] == -1.0f);
        assert(emb1[static_cast<size_t>(2 * kHidden + d)] == 100.0f + float(0 * 10 + d));
        assert(emb1[static_cast<size_t>(3 * kHidden + d)] == 100.0f + float(1 * 10 + d));
    }

    // Single-token chunk [5, 6): token 5 takes image row 2.
    std::vector<float> emb_single(1 * kHidden, -2.0f);
    qwen35_overwrite_image_rows(slot, img_rows.data(), kHidden, emb_single.data(), 5, 1);
    for (int d = 0; d < kHidden; ++d) {
        assert(emb_single[static_cast<size_t>(d)] == 100.0f + float(2 * 10 + d));
    }

    // Disjoint post-image chunk [7, 10): untouched.
    std::vector<float> emb_after(3 * kHidden, -3.0f);
    qwen35_overwrite_image_rows(slot, img_rows.data(), kHidden, emb_after.data(), 7, 3);
    for (float v : emb_after) {
        assert(v == -3.0f);
    }
}

int main() {
    test_text_only_identity();
    test_single_image_prompt_and_decode_delta();
    test_multi_image_qsa_blocks_diverge_from_logical_index();
    test_chunk_and_single_token_embedding_overwrite();
    std::printf("test_qwen4exp_mrope: PASS\n");
    return 0;
}
