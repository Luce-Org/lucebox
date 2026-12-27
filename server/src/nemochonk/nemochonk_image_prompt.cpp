#include "nemochonk_image_prompt.h"

#include <limits>

namespace luce::common {

bool nemochonk_expand_image_tokens(std::vector<int32_t> & tokens,
                                   int32_t img_id, int32_t img_break_id, int32_t img_end_id,
                                   std::vector<NemochonkImageSlot> & slots,
                                   uint64_t max_tokens, std::string & error) {
    const size_t markers = (size_t) std::count(tokens.begin(), tokens.end(), img_id);
    if (markers != slots.size()) {
        error = "prompt has " + std::to_string(markers) + " image markers for " +
                std::to_string(slots.size()) + " images";
        return false;
    }
    uint64_t total = tokens.size() - markers;
    for (const NemochonkImageSlot & slot : slots) {
        if (slot.columns <= 0 || slot.rows <= 0) {
            error = "image has no tokens";
            return false;
        }
        const uint64_t cols = (uint64_t) slot.columns;
        const uint64_t rows = (uint64_t) slot.rows;
        if (cols > (uint64_t) std::numeric_limits<int>::max() / rows) {
            error = "image token grid overflows limit";
            return false;
        }
        const uint64_t slot_tokens = cols * rows + rows;
        if (slot_tokens > (uint64_t) std::numeric_limits<int>::max() ||
            slot_tokens > std::numeric_limits<uint64_t>::max() - total) {
            error = "prompt with images exceeds token limit";
            return false;
        }
        total += slot_tokens;
    }
    if (total > max_tokens) {
        error = "prompt with images needs " + std::to_string(total) + " tokens, the limit is " +
                std::to_string(max_tokens);
        return false;
    }
    std::vector<int32_t> expanded;
    expanded.reserve((size_t) total);
    size_t next_slot = 0;
    for (int32_t token : tokens) {
        if (token != img_id) {
            expanded.push_back(token);
            continue;
        }
        NemochonkImageSlot & slot = slots[next_slot++];
        slot.begin = (int) expanded.size();
        for (int row = 0; row < slot.rows; ++row) {
            for (int column = 0; column < slot.columns; ++column) expanded.push_back(img_id);
            if (row + 1 < slot.rows) expanded.push_back(img_break_id);
        }
        expanded.push_back(img_end_id);
    }
    tokens.swap(expanded);
    return true;
}

}  // namespace luce::common
