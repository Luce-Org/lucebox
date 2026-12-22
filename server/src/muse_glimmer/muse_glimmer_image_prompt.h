// Prompt-side half of Muse Glimmer 1.5 image input: the media marker expands
// into the token layout llama.cpp-nemo's mtmd produces for this projector:
//
//   <|image_start|> <|patch|> * (columns * rows) <|image_end|>
//
// The embeddings at the <|patch|> positions are overwritten with the vision
// tower rows; <|image_start|> and <|image_end|> remain ordinary text tokens.
#pragma once

#include "common/image_prompt.h"
#include "muse_glimmer_vision.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace luce::common {

inline constexpr const char * MUSE_GLIMMER_IMAGE_PAD_TOKEN = "<|patch|>";
inline constexpr const char * MUSE_GLIMMER_IMAGE_PLACEHOLDER = "<|image_start|><|patch|><|image_end|>";

struct MuseGlimmerImageSlot {
    int begin = 0;              // first <|patch|> token in the expanded prompt
    int columns = 0, rows = 0;  // merged token grid across and down

    int tokens() const { return (int) ((int64_t) columns * rows); }
    uint64_t tokens_u64() const { return (uint64_t) columns * (uint64_t) rows; }
};

// `tokens` holds one `image_pad_id` per image, in order. Each becomes
// slot.tokens() copies of `image_pad_id` and slot.begin is filled in. Fails
// when the marker count differs from the number of slots or the result exceeds
// `max_tokens`.
bool muse_glimmer_expand_image_tokens(std::vector<int32_t> & tokens,
                                      int32_t image_pad_id,
                                      std::vector<MuseGlimmerImageSlot> & slots,
                                      uint64_t max_tokens,
                                      std::string & error);

class MuseGlimmerImagePrompt final : public ImagePromptPayload {
public:
    bool matches(const std::vector<int32_t> & tokens) const override {
        return tokens == expanded_tokens;
    }
    int first_image_begin() const override {
        return slots.empty() ? -1 : slots.front().begin;
    }

    const void * owner = nullptr;
    std::vector<int32_t> expanded_tokens;
    std::vector<MuseGlimmerImageSlot> slots;
    std::vector<vision::MuseGlimmerPixels> pixels;
};

struct MuseGlimmerImageRows {
    const MuseGlimmerImagePrompt * prompt = nullptr;
    std::vector<std::vector<float>> rows;  // per image: tokens() x hidden

    // Writes the image rows that fall inside prompt tokens [first, first +
    // count) over `embeddings` (count rows of `hidden` floats). Prefill runs
    // in chunks, so an image can straddle several calls.
    void overwrite(float * embeddings, int first, int count, int hidden) const {
        if (!prompt) return;
        for (size_t i = 0; i < prompt->slots.size() && i < rows.size(); ++i) {
            const MuseGlimmerImageSlot & slot = prompt->slots[i];
            const int begin = std::max(first, slot.begin);
            const int end = std::min(first + count, slot.begin + slot.tokens());
            if (begin >= end) continue;
            std::memcpy(embeddings + (size_t) (begin - first) * hidden,
                        rows[i].data() + (size_t) (begin - slot.begin) * hidden,
                        sizeof(float) * (size_t) (end - begin) * hidden);
        }
    }
};

}  // namespace luce::common
