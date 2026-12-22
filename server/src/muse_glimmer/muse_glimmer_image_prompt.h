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

struct MuseGlimmerImageKey {
    uint64_t h1 = 0;
    uint64_t h2 = 0;
    size_t   bytes = 0;
    int      columns = 0;
    int      rows = 0;

    bool operator==(const MuseGlimmerImageKey & o) const {
        return h1 == o.h1 && h2 == o.h2 && bytes == o.bytes &&
               columns == o.columns && rows == o.rows;
    }
};

struct MuseGlimmerImageKeyHash {
    size_t operator()(const MuseGlimmerImageKey & k) const noexcept {
        uint64_t x = k.h1 ^ (k.h2 * 0x9E3779B97F4A7C15ull);
        x ^= (uint64_t) k.bytes * 0xBF58476D1CE4E5B9ull;
        x ^= ((uint64_t)(uint32_t) k.columns << 32) | (uint32_t) k.rows;
        x ^= x >> 33;
        x *= 0xFF51AFD7ED558CCDull;
        x ^= x >> 33;
        return (size_t) x;
    }
};

inline MuseGlimmerImageKey muse_glimmer_hash_image_key(const uint8_t * data,
                                                       size_t len,
                                                       int columns,
                                                       int rows) {
    uint64_t h1 = 0xCBF29CE484222325ull;
    uint64_t h2 = 0x243F6A8885A308D3ull;
    for (size_t i = 0; i < len; ++i) {
        const uint64_t b = data[i];
        h1 = (h1 ^ b) * 0x100000001B3ull;
        h2 ^= b + 0x9E3779B97F4A7C15ull + (h2 << 6) + (h2 >> 2);
    }
    h2 ^= (uint64_t) len;
    h2 *= 0x94D049BB133111EBull;
    h2 ^= h2 >> 31;
    return {h1, h2, len, columns, rows};
}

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
    std::vector<int32_t> cache_key(const std::vector<int32_t> & tokens) const override {
        if (!matches(tokens) || image_keys.size() != slots.size()) return {};
        std::vector<int32_t> key = tokens;
        for (size_t i = 0; i < slots.size(); ++i) {
            const MuseGlimmerImageSlot & slot = slots[i];
            const int end = slot.begin + slot.tokens();
            const uint64_t base = image_keys[i].h1 ^ (image_keys[i].h2 * 0x9E3779B97F4A7C15ull) ^ ((((uint64_t)(uint32_t) image_keys[i].columns << 32) | (uint32_t) image_keys[i].rows) * 0xBF58476D1CE4E5B9ull);
            for (int p = slot.begin; p < end; ++p) {
                uint64_t h = base ^ ((uint64_t)(p - slot.begin + 1) * 0x9E3779B97F4A7C15ull);
                h ^= h >> 33;
                h *= 0xFF51AFD7ED558CCDull;
                h ^= h >> 33;
                key[(size_t) p] = -1 - int32_t(h & 0x3FFFFFFF);
            }
        }
        return key;
    }
    bool splits_image(int pos) const {
        for (const MuseGlimmerImageSlot & slot : slots) {
            if (slot.begin < pos && pos < slot.begin + slot.tokens()) return true;
        }
        return false;
    }
    bool has_image_from(int pos) const {
        for (const MuseGlimmerImageSlot & slot : slots) {
            if (slot.begin + slot.tokens() > pos) return true;
        }
        return false;
    }

    const void * owner = nullptr;
    std::vector<int32_t> expanded_tokens;
    std::vector<MuseGlimmerImageSlot> slots;
    std::vector<MuseGlimmerImageKey> image_keys;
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
            if (rows[i].empty()) continue;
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
