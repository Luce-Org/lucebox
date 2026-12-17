#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace luce::common {

inline constexpr size_t MAX_REQUEST_IMAGES = 16;

inline constexpr bool image_count_allowed(size_t count, size_t limit) {
    return limit == 0 || count <= limit;
}

inline bool image_token_budget(const std::vector<int32_t> & tokens, int32_t marker,
                               size_t image_count, uint64_t limit, uint64_t & remaining,
                               std::string & error) {
    if (tokens.size() > limit) {
        error = "rendered prompt exceeds context capacity";
        return false;
    }
    const size_t markers = std::count(tokens.begin(), tokens.end(), marker);
    if (markers != image_count) {
        error = "prompt has " + std::to_string(markers) + " image markers for " +
                std::to_string(image_count) + " images";
        return false;
    }
    remaining = limit - (tokens.size() - markers);
    return true;
}

// Outcome of binding a request's images to its prompt. `busy` means the
// request is valid but the backend already holds as many image requests as it
// serves at once; the server answers 503 so the client retries.
enum class ImagePrepareStatus { ok, invalid, busy };

struct EncodedImage {
    std::string mime_type;
    std::vector<uint8_t> bytes;
};

class ImagePromptPayload {
public:
    virtual ~ImagePromptPayload() = default;
    virtual bool matches(const std::vector<int32_t> & tokens) const = 0;
    // Token offset of the first image span in the expanded prompt, or -1 if
    // unknown/unavailable. Tokens strictly before this offset are pure text
    // and safe to match/capture in the text prefix cache without pixel aliasing.
    virtual int first_image_begin() const { return -1; }
};

using ImagePromptHandle = std::shared_ptr<const ImagePromptPayload>;

} // namespace luce::common
