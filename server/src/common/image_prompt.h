#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace luce::common {

// Default per-request image cap for every vision backend and the HTTP
// transport. Configurable at startup (--max-request-images N); 0 disables the
// count cap. Per-image/per-request byte and context limits still apply.
inline constexpr size_t MAX_REQUEST_IMAGES = 16;

inline constexpr bool exceeds_request_image_limit(size_t count, size_t max_images) {
    return max_images > 0 && count > max_images;
}

inline bool parse_max_request_images(std::string_view value, size_t & out) {
    if (value.empty()) return false;
    size_t parsed_value = 0;
    const char * begin = value.data();
    const char * end = begin + value.size();
    const auto parsed = std::from_chars(begin, end, parsed_value);
    if (parsed.ec != std::errc{} || parsed.ptr != end) return false;
    out = parsed_value;
    return true;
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
    // `tokens` with every image block's ids replaced by negative ids derived
    // from that image's bytes, so prefix-cache keys tell different images
    // apart and never equal a text prompt. Empty when the backend cannot
    // restore image prompts from a checkpoint.
    virtual std::vector<int32_t> cache_key(const std::vector<int32_t> & tokens) const {
        (void) tokens;
        return {};
    }
};

using ImagePromptHandle = std::shared_ptr<const ImagePromptPayload>;

} // namespace luce::common
