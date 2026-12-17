#pragma once

#include <charconv>
#include <cstddef>
#include <string_view>

namespace luce::common {

enum class ImageLimitParse { unmatched, invalid, parsed };

inline ImageLimitParse parse_max_request_images(int argc, const char * const * argv,
                                                int & index, size_t & limit) {
    const std::string_view option = argv[index];
    const auto separator = option.find('=');
    if (option.substr(0, separator) != "--max-request-images") return ImageLimitParse::unmatched;

    const bool separate = separator == std::string_view::npos;
    if (separate && index + 1 >= argc) return ImageLimitParse::invalid;
    const std::string_view value = separate ? std::string_view(argv[index + 1]) : option.substr(separator + 1);
    if (value.empty()) return ImageLimitParse::invalid;

    size_t count;
    const char * end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, count);
    if (parsed.ec != std::errc{} || parsed.ptr != end) return ImageLimitParse::invalid;

    limit = count;
    if (separate) ++index;
    return ImageLimitParse::parsed;
}

} // namespace luce::common
