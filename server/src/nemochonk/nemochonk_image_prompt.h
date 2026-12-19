// Prompt-side half of NemoChonk image input: the media marker expands into the
// Pixtral token layout llama.cpp's mtmd produces for this projector:
//
//   [IMG] * columns            (patch row)
//   [IMG_BREAK]                (between rows only)
//   ...
//   [IMG] * columns            (last patch row)
//   [IMG_END]
//
// The embeddings at the [IMG] and [IMG_BREAK] positions are overwritten with
// the vision tower rows; [IMG_END] remains an ordinary text token.
#pragma once

#include "common/image_prompt.h"
#include "nemochonk_vision.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace luce::common {

inline constexpr const char * NEMOCHONK_IMAGE_PLACEHOLDER = "[IMG]";

struct NemochonkImageSlot {
    int begin = 0;              // first image-row token in the expanded prompt
    int columns = 0, rows = 0;  // merged token grid across and down

    // Vision rows written at this slot ([IMG] patches and [IMG_BREAK] rows).
    int embed_tokens() const {
        return (int) ((int64_t) columns * rows + rows - 1);
    }
    // Prompt tokens the slot occupies, including the trailing [IMG_END].
    int prompt_tokens() const {
        return (int) ((int64_t) columns * rows + rows);
    }
    uint64_t prompt_tokens_u64() const {
        return (uint64_t) columns * (uint64_t) rows + (uint64_t) rows;
    }
};

// `tokens` holds one [IMG] marker per image, in order. Each marker expands to
// slot.prompt_tokens() tokens and slot.begin is filled in. Fails when the
// marker count differs from the number of slots or the result exceeds
// `max_tokens`.
bool nemochonk_expand_image_tokens(std::vector<int32_t> & tokens,
                                   int32_t img_id, int32_t img_break_id, int32_t img_end_id,
                                   std::vector<NemochonkImageSlot> & slots,
                                   uint64_t max_tokens, std::string & error);

class NemochonkImagePrompt final : public ImagePromptPayload {
public:
    bool matches(const std::vector<int32_t> & tokens) const override {
        return tokens == expanded_tokens;
    }
    int first_image_begin() const override {
        return slots.empty() ? -1 : slots.front().begin;
    }

    const void * owner = nullptr;
    std::vector<int32_t> expanded_tokens;
    std::vector<NemochonkImageSlot> slots;
    std::vector<vision::PixtralPixels> pixels;
};

struct NemochonkImageRows {
    const NemochonkImagePrompt * prompt = nullptr;
    std::vector<std::vector<float>> rows;  // per image: embed_tokens() x hidden

    // Writes the image rows that fall inside prompt tokens [first, first +
    // count) over `embeddings` (count rows of `hidden` floats). Prefill runs
    // in chunks, so an image can straddle several calls.
    void overwrite(float * embeddings, int first, int count, int hidden) const {
        if (!prompt) return;
        for (size_t i = 0; i < prompt->slots.size() && i < rows.size(); ++i) {
            const NemochonkImageSlot & slot = prompt->slots[i];
            const int begin = std::max(first, slot.begin);
            const int end = std::min(first + count, slot.begin + slot.embed_tokens());
            if (begin >= end) continue;
            std::memcpy(embeddings + (size_t) (begin - first) * hidden,
                        rows[i].data() + (size_t) (begin - slot.begin) * hidden,
                        sizeof(float) * (size_t) (end - begin) * hidden);
        }
    }
};

}  // namespace luce::common
