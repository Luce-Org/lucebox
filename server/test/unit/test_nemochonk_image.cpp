// NemoChonk (Pixtral) image input, the parts that need no GPU: target size,
// preprocessing, [IMG]/[IMG_BREAK]/[IMG_END] prompt expansion, prompt payload
// matching/first_image_begin, and chunk-spanning embedding overwrites.
#include "nemochonk/nemochonk_image_prompt.h"
#include "nemochonk/nemochonk_vision.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace luce::common;
using namespace luce::vision;

static int failures = 0;
static void check(bool condition, const char * message) {
    if (!condition) { std::fprintf(stderr, "FAIL: %s\n", message); ++failures; }
}

static PixtralVisionConfig longest_edge_config() {
    PixtralVisionConfig c;
    c.patch_size = 14;
    c.merge = 2;              // align = 28
    c.image_longest_edge = 1288;  // 46 * 28
    c.image_max_pixels = 1288 * 1288;
    c.floor_before_align = true;
    c.mean[0] = 0.48145466f; c.mean[1] = 0.4578275f; c.mean[2] = 0.40821073f;
    c.deviation[0] = 0.26862954f; c.deviation[1] = 0.26130258f; c.deviation[2] = 0.27577711f;
    return c;
}

static PixtralVisionConfig dynamic_config() {
    PixtralVisionConfig c;
    c.patch_size = 14;
    c.merge = 2;              // align = 28
    c.image_longest_edge = 0;
    c.image_min_pixels = 8 * 28 * 28;
    c.image_max_pixels = 1024 * 28 * 28;
    c.mean[0] = 0.5f; c.mean[1] = 0.5f; c.mean[2] = 0.5f;
    c.deviation[0] = 0.5f; c.deviation[1] = 0.5f; c.deviation[2] = 0.5f;
    return c;
}

static void test_target_size() {
    const PixtralVisionConfig le = longest_edge_config();
    int w = 0, h = 0;
    std::string error;

    // Aligned image under longest edge stays exact.
    check(pixtral_vision_target_size(le, 560, 280, w, h, error) && w == 560 && h == 280,
          "longest-edge keeps aligned image within cap");
    // Oversized image shrinks under longest edge and aligns to patch*merge (28).
    check(pixtral_vision_target_size(le, 4000, 2000, w, h, error) &&
          w > 0 && h > 0 && w % 28 == 0 && h % 28 == 0 &&
          w <= 1288 && h <= 1288 && (int64_t) w * h <= le.image_max_pixels && w > h,
          "longest-edge shrinks oversized landscape image");
    // Extreme aspect ratio that floors an edge to 0 is rejected.
    check(!pixtral_vision_target_size(le, 100000, 1, w, h, error) && !error.empty(),
          "longest-edge rejects image collapsing to zero height");
    // Zero/negative dimensions rejected.
    check(!pixtral_vision_target_size(le, 0, 100, w, h, error), "zero width rejected");
    check(!pixtral_vision_target_size(le, 100, -5, w, h, error), "negative height rejected");

    // Dynamic-size path: upscales tiny images to min_pixels and shrinks huge ones under max_pixels.
    const PixtralVisionConfig dyn = dynamic_config();
    check(pixtral_vision_target_size(dyn, 28, 28, w, h, error) &&
          w % 28 == 0 && h % 28 == 0 && (int64_t) w * h >= dyn.image_min_pixels,
          "dynamic mode upscales tiny image to min_pixels");
    check(pixtral_vision_target_size(dyn, 3000, 2000, w, h, error) &&
          w % 28 == 0 && h % 28 == 0 && (int64_t) w * h <= dyn.image_max_pixels && w > h,
          "dynamic mode downscales large image under max_pixels");
    // Invalid alignment (patch_size == 0) rejected.
    PixtralVisionConfig bad = dyn;
    bad.patch_size = 0;
    check(!pixtral_vision_target_size(bad, 56, 56, w, h, error), "zero patch_size rejected");
}

static void test_preprocess() {
    // 56x28 solid color image (2 cols x 1 row of 28x28 merged patches) on longest-edge config.
    const PixtralVisionConfig le = longest_edge_config();
    DecodedRgb img;
    img.width = 56;
    img.height = 28;
    img.pixels.resize((size_t) img.width * img.height * 3);
    for (size_t i = 0; i < (size_t) img.width * img.height; ++i) {
        img.pixels[3 * i + 0] = 255;
        img.pixels[3 * i + 1] = 128;
        img.pixels[3 * i + 2] = 0;
    }
    PixtralPixels out;
    std::string error;
    check(pixtral_vision_preprocess(le, img, out, error), "longest-edge preprocess succeeds");
    check(out.width == 56 && out.height == 28, "aligned image dimensions preserved");
    check(out.grid_columns == 2 && out.grid_rows == 1, "merged grid is 2x1");
    check(out.image_tokens() == 2, "2x1 grid produces 2 image tokens (no IMG_BREAK)");
    const size_t plane = 56 * 28;
    check(out.planar.size() == 3 * plane, "planar buffer holds 3 * H * W floats");
    const float exp_r = (1.0f - le.mean[0]) / le.deviation[0];
    const float exp_g = (128.0f / 255.0f - le.mean[1]) / le.deviation[1];
    const float exp_b = (0.0f - le.mean[2]) / le.deviation[2];
    check(std::fabs(out.planar[0] - exp_r) < 1e-5f &&
          std::fabs(out.planar[plane - 1] - exp_r) < 1e-5f &&
          std::fabs(out.planar[plane] - exp_g) < 1e-5f &&
          std::fabs(out.planar[2 * plane] - exp_b) < 1e-5f,
          "planar channels normalized as (px/255 - mean)/deviation");

    // Multi-row grid (2x3): 2*3 + 2 = 8 vision rows.
    DecodedRgb img2;
    img2.width = 56;
    img2.height = 84;
    img2.pixels.assign((size_t) img2.width * img2.height * 3, 255);
    const PixtralVisionConfig dyn = dynamic_config();
    PixtralPixels out2;
    check(pixtral_vision_preprocess(dyn, img2, out2, error), "dynamic preprocess succeeds");
    check(out2.grid_columns >= 2 && out2.grid_rows >= 3, "dynamic preprocess produces aligned grid");
    check(out2.image_tokens() == out2.grid_columns * out2.grid_rows + out2.grid_rows - 1,
          "image_tokens includes IMG_BREAK between rows");
}

static void test_prompt_expansion() {
    constexpr int32_t IMG = 10;
    constexpr int32_t BRK = 12;
    constexpr int32_t END = 13;
    std::string error;

    // 1x1 grid: [IMG][IMG_END] (no IMG_BREAK).
    {
        std::vector<int32_t> tokens = {1, IMG, 2};
        std::vector<NemochonkImageSlot> slots(1);
        slots[0].columns = 1; slots[0].rows = 1;
        check(slots[0].embed_tokens() == 1 && slots[0].prompt_tokens() == 2, "1x1 slot token counts");
        check(nemochonk_expand_image_tokens(tokens, IMG, BRK, END, slots, 32, error), "1x1 expansion");
        check(tokens == std::vector<int32_t>({1, IMG, END, 2}), "1x1 layout has no IMG_BREAK");
        check(slots[0].begin == 1, "1x1 slot begin");
    }

    // 1 row x 3 cols: [IMG][IMG][IMG][IMG_END].
    {
        std::vector<int32_t> tokens = {IMG};
        std::vector<NemochonkImageSlot> slots(1);
        slots[0].columns = 3; slots[0].rows = 1;
        check(slots[0].embed_tokens() == 3 && slots[0].prompt_tokens() == 4, "3x1 slot token counts");
        check(nemochonk_expand_image_tokens(tokens, IMG, BRK, END, slots, 32, error), "3x1 expansion");
        check(tokens == std::vector<int32_t>({IMG, IMG, IMG, END}), "3x1 layout");
        check(slots[0].begin == 0, "3x1 slot begin");
    }

    // 3 rows x 1 col: [IMG][BRK][IMG][BRK][IMG][END].
    {
        std::vector<int32_t> tokens = {5, IMG, 6};
        std::vector<NemochonkImageSlot> slots(1);
        slots[0].columns = 1; slots[0].rows = 3;
        check(slots[0].embed_tokens() == 5 && slots[0].prompt_tokens() == 6, "1x3 slot token counts");
        check(nemochonk_expand_image_tokens(tokens, IMG, BRK, END, slots, 32, error), "1x3 expansion");
        check(tokens == std::vector<int32_t>({5, IMG, BRK, IMG, BRK, IMG, END, 6}), "1x3 layout");
        check(slots[0].begin == 1, "1x3 slot begin");
    }

    // Multi-image (2x2 and 3x2): checks inter-image text and slot.begin offsets.
    {
        std::vector<int32_t> tokens = {1, 2, IMG, 3, IMG, 4};
        std::vector<NemochonkImageSlot> slots(2);
        slots[0].columns = 2; slots[0].rows = 2;  // 2*2 + 2 = 6 tokens: IMG IMG BRK IMG IMG END
        slots[1].columns = 3; slots[1].rows = 2;  // 3*2 + 2 = 8 tokens: IMG IMG IMG BRK IMG IMG IMG END
        check(nemochonk_expand_image_tokens(tokens, IMG, BRK, END, slots, 64, error), "multi-image expansion");
        const std::vector<int32_t> expected = {
            1, 2,
            IMG, IMG, BRK, IMG, IMG, END,
            3,
            IMG, IMG, IMG, BRK, IMG, IMG, IMG, END,
            4,
        };
        check(tokens == expected, "multi-image [IMG]/[IMG_BREAK]/[IMG_END] layout");
        check(slots[0].begin == 2 && slots[1].begin == 9, "multi-image slot begin offsets");

        NemochonkImagePrompt prompt;
        prompt.expanded_tokens = tokens;
        prompt.slots = slots;
        check(prompt.matches(tokens), "NemochonkImagePrompt::matches accepts identical tokens");
        std::vector<int32_t> altered = tokens;
        altered.back() = 99;
        check(!prompt.matches(altered), "NemochonkImagePrompt::matches rejects modified tokens");
        check(prompt.first_image_begin() == 2, "first_image_begin returns first slot offset");

        NemochonkImagePrompt empty_prompt;
        check(empty_prompt.first_image_begin() == -1, "empty NemochonkImagePrompt returns -1");
    }

    // Failure cases leave `tokens` untouched.
    {
        std::vector<NemochonkImageSlot> slots(2);
        slots[0].columns = 2; slots[0].rows = 2;
        slots[1].columns = 2; slots[1].rows = 2;

        std::vector<int32_t> too_few = {1, IMG, 2};
        check(!nemochonk_expand_image_tokens(too_few, IMG, BRK, END, slots, 64, error),
              "too few markers rejected");
        check(too_few == std::vector<int32_t>({1, IMG, 2}), "too few leaves tokens unchanged");

        std::vector<int32_t> too_many = {IMG, IMG, IMG};
        check(!nemochonk_expand_image_tokens(too_many, IMG, BRK, END, slots, 64, error),
              "too many markers rejected");
        check(too_many == std::vector<int32_t>({IMG, IMG, IMG}), "too many leaves tokens unchanged");

        std::vector<NemochonkImageSlot> bad_slot(1);
        bad_slot[0].columns = 0; bad_slot[0].rows = 2;
        std::vector<int32_t> one = {1, IMG};
        check(!nemochonk_expand_image_tokens(one, IMG, BRK, END, bad_slot, 64, error),
              "zero-column slot rejected");
        check(one == std::vector<int32_t>({1, IMG}), "invalid slot leaves tokens unchanged");

        std::vector<int32_t> capped = {1, IMG, IMG};  // needs 1 + 6 + 6 = 13 tokens
        check(!nemochonk_expand_image_tokens(capped, IMG, BRK, END, slots, 12, error),
              "max_tokens cap enforced");
        check(capped == std::vector<int32_t>({1, IMG, IMG}), "capped prompt left unchanged");
        check(nemochonk_expand_image_tokens(capped, IMG, BRK, END, slots, 13, error),
              "exact max_tokens boundary accepted");
    }
}

static void test_overwrite_chunks() {
    // Slot at token 3..8: 2x2 grid -> 5 embed_tokens (positions 3,4,5,6,7),
    // position 8 is [IMG_END] and must NOT be overwritten.
    NemochonkImagePrompt prompt;
    NemochonkImageSlot slot;
    slot.begin = 3;
    slot.columns = 2;
    slot.rows = 2;
    prompt.slots.push_back(slot);

    NemochonkImageRows rows;
    rows.prompt = &prompt;
    // hidden = 2, 5 embed rows -> 10 floats.
    rows.rows.push_back({10, 11, 20, 21, 30, 31, 40, 41, 50, 51});

    // Chunk 0..2: entirely before image.
    std::vector<float> chunk(3 * 2, -1.0f);
    rows.overwrite(chunk.data(), 0, 3, 2);
    check(chunk == std::vector<float>(6, -1.0f), "chunk before image untouched");

    // Chunk 2..5 (tokens 2, 3, 4): head of image lands at offset 1.
    chunk.assign(6, -1.0f);
    rows.overwrite(chunk.data(), 2, 3, 2);
    check(chunk == std::vector<float>({-1, -1, 10, 11, 20, 21}), "image head copied at offset");

    // Chunk 5..9 (tokens 5, 6, 7, 8): rows 2..4 overwritten, token 8 ([IMG_END]) untouched!
    chunk.assign(8, -1.0f);
    rows.overwrite(chunk.data(), 5, 4, 2);
    check(chunk == std::vector<float>({30, 31, 40, 41, 50, 51, -1, -1}),
          "image tail copied and [IMG_END] preserved as text embedding");
}

int main() {
    test_target_size();
    test_preprocess();
    test_prompt_expansion();
    test_overwrite_chunks();
    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::printf("OK\n");
    return 0;
}
