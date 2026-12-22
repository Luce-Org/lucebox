#include "muse_glimmer_image_prompt.h"

#include <limits>

namespace luce::common {

bool muse_glimmer_expand_image_tokens(std::vector<int32_t> & tokens,
                                      int32_t image_pad_id,
                                      std::vector<MuseGlimmerImageSlot> & slots,
                                      uint64_t max_tokens,
                                      std::string & error) {
    error.clear();
    const size_t markers = (size_t) std::count(tokens.begin(), tokens.end(), image_pad_id);
    if (markers != slots.size()) {
        error = "prompt has " + std::to_string(markers) + " image markers for " +
                std::to_string(slots.size()) + " images";
        return false;
    }
    uint64_t total = tokens.size() - markers;
    for (const MuseGlimmerImageSlot & slot : slots) {
        if (slot.columns <= 0 || slot.rows <= 0) {
            error = "image has no tokens";
            return false;
        }
        const uint64_t slot_tokens = slot.tokens_u64();
        if (slot_tokens > (uint64_t) std::numeric_limits<int>::max() ||
            total > std::numeric_limits<uint64_t>::max() - slot_tokens) {
            error = "prompt with images exceeds token limit";
            return false;
        }
        total += slot_tokens;
    }
    if (total > max_tokens) {
        error = "prompt with images needs " + std::to_string(total) +
                " tokens, the limit is " + std::to_string(max_tokens);
        return false;
    }
    std::vector<int32_t> expanded;
    expanded.reserve((size_t) total);
    size_t next_slot = 0;
    for (int32_t token : tokens) {
        if (token != image_pad_id) {
            expanded.push_back(token);
            continue;
        }
        MuseGlimmerImageSlot & slot = slots[next_slot++];
        slot.begin = (int) expanded.size();
        expanded.insert(expanded.end(), (size_t) slot.tokens(), image_pad_id);
    }
    tokens.swap(expanded);
    return true;
}

}  // namespace luce::common
