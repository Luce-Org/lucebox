// Muse Glimmer 1.5 image input unit tests (no GPU required): target size,
// Lanczos preprocessing, <|patch|> prompt expansion, payload matching, and
// chunk-spanning embedding overwrites.
#include "common/suffix_match.h"
#include "muse_glimmer/muse_glimmer_image_prompt.h"
#include "muse_glimmer/muse_glimmer_vision.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace luce::common;
using namespace luce::vision;

static int failures = 0;
static void check(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

static MuseGlimmerVisionConfig default_config() {
    MuseGlimmerVisionConfig c;
    c.layers = 50;
    c.dimension = 1536;
    c.heads = 16;
    c.intermediate = 8960;
    c.patch_size = 14;
    c.merge = 2;              // patch_hw = 28
    c.sparse_factor = 4;
    c.language_dimension = 6656;
    c.image_size = 896;
    c.min_image_tokens = 1;
    c.max_image_tokens = 1024;
    return c;
}

static void test_target_size() {
    const MuseGlimmerVisionConfig c = default_config();
    int w = 0, h = 0;
    std::string error;

    // Exact aligned size stays exact.
    check(muse_glimmer_vision_target_size(c, 560, 280, w, h, error) && w == 560 && h == 280,
          "aligned image within cap stays exact");
    // Oversized landscape shrinks under max_image_tokens and stays multiple of 28.
    check(muse_glimmer_vision_target_size(c, 4000, 2000, w, h, error) &&
          w % 28 == 0 && h % 28 == 0 && (w / 28) * (h / 28) <= c.max_image_tokens && w > h,
          "oversized landscape image shrinks under cap");
    // Oversized portrait preserves orientation.
    check(muse_glimmer_vision_target_size(c, 1500, 3000, w, h, error) &&
          w % 28 == 0 && h % 28 == 0 && (w / 28) * (h / 28) <= c.max_image_tokens && h > w,
          "oversized portrait image shrinks under cap");
    // Extreme aspect ratios still respect max_image_tokens.
    for (const auto & size : std::vector<std::pair<int, int>>{
             {1, 65535}, {65535, 1}, {28, 65535}, {65535, 28}, {7, 65535}}) {
        check(muse_glimmer_vision_target_size(c, size.first, size.second, w, h, error),
              "extreme aspect ratio target size succeeds");
        check(w % 28 == 0 && h % 28 == 0 && (w / 28) * (h / 28) <= c.max_image_tokens,
              "extreme aspect ratio target size stays within token cap");
    }
    // Invalid inputs rejected.
    check(!muse_glimmer_vision_target_size(c, 0, 100, w, h, error), "zero width rejected");
    check(!muse_glimmer_vision_target_size(c, 100, -5, w, h, error), "negative height rejected");
}

static void test_preprocess() {
    const MuseGlimmerVisionConfig c = default_config();
    DecodedRgb img;
    img.width = 56;
    img.height = 28;
    img.pixels.resize((size_t) img.width * img.height * 3);
    for (size_t i = 0; i < (size_t) img.width * img.height; ++i) {
        img.pixels[3 * i + 0] = 255;
        img.pixels[3 * i + 1] = 128;
        img.pixels[3 * i + 2] = 0;
    }
    MuseGlimmerPixels out;
    std::string error;
    check(muse_glimmer_vision_preprocess(c, img, out, error), "preprocess succeeds");
    check(out.width == 56 && out.height == 28, "dimensions preserved");
    check(out.grid_columns == 2 && out.grid_rows == 1, "merged grid is 2x1");
    check(out.image_tokens() == 2, "2x1 grid produces 2 tokens");
    const size_t plane = 56 * 28;
    check(out.planar.size() == 3 * plane, "planar size matches 3*W*H");
    check(std::fabs(out.planar[0] - 1.0f) < 1e-4f, "red channel normalized to 1.0");
    check(std::fabs(out.planar[2 * plane] - (-1.0f)) < 1e-4f, "blue channel normalized to -1.0");

    // Non-multiple size triggers Lanczos resize.
    DecodedRgb img2;
    img2.width = 100;
    img2.height = 70;
    img2.pixels.assign((size_t) img2.width * img2.height * 3, 128);
    MuseGlimmerPixels out2;
    check(muse_glimmer_vision_preprocess(c, img2, out2, error), "lanczos preprocess succeeds");
    check(out2.width % 28 == 0 && out2.height % 28 == 0 && out2.image_tokens() > 0,
          "lanczos output aligned to 28");
}

static void test_prompt_expansion_and_overwrite() {
    constexpr int32_t PATCH = 200092;
    std::vector<int32_t> tokens = {1, 2, 200080, PATCH, 200081, 3, 200080, PATCH, 200081, 4};
    std::vector<MuseGlimmerImageSlot> slots = {{0, 2, 1}, {0, 2, 2}};
    std::string error;
    check(muse_glimmer_expand_image_tokens(tokens, PATCH, slots, 100, error),
          "expand two images succeeds");
    check(slots[0].begin == 3 && slots[1].begin == 8, "slot offsets match");
    check(tokens.size() == 14, "expanded length matches");

    MuseGlimmerImagePrompt prompt;
    prompt.expanded_tokens = tokens;
    prompt.slots = slots;
    check(prompt.matches(tokens), "matches expanded tokens");
    check(prompt.first_image_begin() == 3, "first_image_begin matches");

    // Chunk-spanning overwrite.
    MuseGlimmerImageRows rows;
    rows.prompt = &prompt;
    rows.rows.resize(2);
    rows.rows[0] = {10.0f, 11.0f, 20.0f, 21.0f};
    rows.rows[1] = {30.0f, 31.0f, 40.0f, 41.0f, 50.0f, 51.0f, 60.0f, 61.0f};
    std::vector<float> emb(8, -1.0f);  // 4 tokens x hidden=2, covering [2, 6)
    rows.overwrite(emb.data(), 2, 4, 2);
    check(emb[0] == -1.0f && emb[2] == 10.0f && emb[4] == 20.0f && emb[6] == -1.0f,
          "chunk overwrite writes exact image slice");

    // Marker mismatch rejected.
    std::vector<int32_t> bad = {1, 2, 3};
    check(!muse_glimmer_expand_image_tokens(bad, PATCH, slots, 100, error),
          "marker mismatch rejected");
}

void test_cache_key_and_suffix_guard() {
    const int32_t PATCH = 200092;
    std::vector<int32_t> tokens = {10, 11, PATCH, PATCH, 12, 13, PATCH, PATCH, PATCH, 14};
    MuseGlimmerImagePrompt prompt;
    prompt.expanded_tokens = tokens;
    prompt.slots = {{2, 2, 1}, {6, 3, 1}};
    const uint8_t img_a[] = {1, 2, 3, 4};
    const uint8_t img_b[] = {5, 6, 7, 8};
    const uint8_t img_a2[] = {1, 2, 3, 9};
    prompt.image_keys = {
        muse_glimmer_hash_image_key(img_a, sizeof(img_a), 2, 1),
        muse_glimmer_hash_image_key(img_b, sizeof(img_b), 3, 1),
    };

    auto k1 = prompt.cache_key(tokens);
    auto k2 = prompt.cache_key(tokens);
    check(k1 == k2 && k1.size() == tokens.size(), "cache_key is deterministic");
    check(k1[0] == 10 && k1[1] == 11 && k1[4] == 12 && k1[5] == 13 && k1[9] == 14,
          "cache_key preserves text tokens");
    check(k1[2] < 0 && k1[3] < 0 && k1[6] < 0 && k1[7] < 0 && k1[8] < 0,
          "cache_key assigns negative synthetic ids to patch spans");

    auto p_diff = prompt;
    p_diff.image_keys[0] = muse_glimmer_hash_image_key(img_a2, sizeof(img_a2), 2, 1);
    auto k_diff = p_diff.cache_key(tokens);
    check(k_diff[2] != k1[2] && k_diff[6] == k1[6],
          "cache_key changes only modified image span");

    auto p_grid = prompt;
    p_grid.image_keys[0] = muse_glimmer_hash_image_key(img_a, sizeof(img_a), 1, 2);
    check(p_grid.cache_key(tokens)[2] != k1[2], "cache_key sensitive to grid dims");

    check(!prompt.splits_image(2) && prompt.splits_image(3) && !prompt.splits_image(4),
          "splits_image boundaries");
    check(prompt.has_image_from(0) && prompt.has_image_from(8) && !prompt.has_image_from(9),
          "has_image_from boundaries");

    // Partial overwrite skips empty prefix rows.
    MuseGlimmerImageRows rows;
    rows.prompt = &prompt;
    rows.rows.resize(2);
    rows.rows[1] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    std::vector<float> emb(tokens.size() * 2, -9.0f);
    rows.overwrite(emb.data(), 0, (int) tokens.size(), 2);
    check(emb[2 * 2] == -9.0f && emb[6 * 2] == 1.0f && emb[8 * 2 + 1] == 6.0f,
          "partial overwrite skips empty prefix rows and writes suffix rows");

    // SuffixMatchIndex stops before negative synthetic image-key tokens.
    SuffixMatchIndex idx;
    std::vector<int32_t> ctx = {10, 11, 12, 13, -100, -101, 20, 10, 11, 12};
    idx.sync(ctx);
    std::vector<int32_t> chain;
    int ml = idx.lookup(ctx, 13, 8, chain);
    check(ml == 0 && chain.empty(), "suffix match does not emit negative image ids");
}

int main() {
    test_target_size();
    test_preprocess();
    test_prompt_expansion_and_overwrite();
    test_cache_key_and_suffix_guard();
    if (failures > 0) {
        std::fprintf(stderr, "%d test(s) failed\n", failures);
        return 1;
    }
    std::printf("test_muse_glimmer_image: all tests passed\n");
    return 0;
}
