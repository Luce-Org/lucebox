#include "image_input.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>

namespace luce::common {
namespace {
int base64_value(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}
void require(bool valid, const char * message) {
    if (!valid) throw std::invalid_argument(message);
}
// Null unless `object` is one and has a string there.
const std::string * string_field(const nlohmann::json & object, const char * key) {
    if (!object.is_object()) return nullptr;
    const auto field = object.find(key);
    return field != object.end() && field->is_string() ? &field->get_ref<const std::string &>() : nullptr;
}
std::string part_type(const nlohmann::json & part) {
    const std::string * type = string_field(part, "type");
    return type ? *type : std::string();
}
void validate_message_structure(const nlohmann::json & messages) {
    std::vector<std::pair<const nlohmann::json *, size_t>> pending{{&messages, 0}};
    while (!pending.empty()) {
        const auto [value, depth] = pending.back();
        pending.pop_back();
        require(depth <= 64, "image message nesting exceeds 64 levels");
        if (value->is_structured()) {
            for (const auto & child : *value) pending.emplace_back(&child, depth + 1);
        }
    }
}
// A model's image placeholder (e.g. Qwen's <|vision_start|><|image_pad|><|vision_end|>
// or NemoChonk's [IMG]) can legitimately appear in conversation history
// (assistant text, tool output, code samples). The chat codec treats the exact
// marker as a control-token image slot, so neutralize occurrences in client
// text with a zero-width space after the first byte instead of rejecting the
// whole request. Image parts inserted by the server later carry the exact
// marker and become control tokens as usual.
void neutralize_placeholders(nlohmann::json & value, std::string_view placeholder, size_t depth = 0) {
    require(depth <= 64, "image message nesting exceeds 64 levels");
    if (value.is_string()) {
        std::string & text = value.get_ref<std::string &>();
        size_t pos = 0;
        while ((pos = text.find(placeholder, pos)) != std::string::npos) {
            if (placeholder.size() < 2) {
                throw std::invalid_argument("text contains the reserved image placeholder");
            }
            text.insert(pos + 1, "\xe2\x80\x8b");
            pos += placeholder.size() + 3;
        }
    } else if (value.is_structured()) {
        for (auto & child : value) neutralize_placeholders(child, placeholder, depth + 1);
    }
}
// A placeholder can be split across text parts of one content array when the
// parts are joined with no separator — including across ignored non-text parts
// (e.g. input_audio) that normalize_chat_messages drops before concatenating
// the remaining text parts. Merge any text-part sequence between image parts
// whose effective concatenation contains the placeholder so neutralization
// catches it.
void merge_placeholder_text_runs(nlohmann::json & messages, std::string_view placeholder) {
    if (!messages.is_array()) return;
    for (auto & message : messages) {
        if (!message.is_object() || !message.contains("content")) continue;
        auto & content = message["content"];
        if (!content.is_array()) continue;
        nlohmann::json rebuilt = nlohmann::json::array();
        size_t i = 0;
        while (i < content.size()) {
            if (is_image_part(content[i])) {
                rebuilt.push_back(content[i]);
                ++i;
                continue;
            }
            // Gather the segment up to the next image part (or end of array).
            size_t j = i;
            size_t first_text = std::string::npos;
            size_t text_count = 0;
            std::string combined;
            while (j < content.size() && !is_image_part(content[j])) {
                if (is_text_part(content[j])) {
                    if (first_text == std::string::npos) first_text = j;
                    combined += content[j].value("text", std::string());
                    ++text_count;
                }
                ++j;
            }
            if (text_count > 1 && combined.find(placeholder) != std::string::npos) {
                for (size_t k = i; k < j; ++k) {
                    if (k == first_text) {
                        nlohmann::json merged = content[k];
                        merged["text"] = std::move(combined);
                        rebuilt.push_back(std::move(merged));
                    } else if (!is_text_part(content[k])) {
                        rebuilt.push_back(content[k]);
                    }
                }
            } else {
                for (size_t k = i; k < j; ++k) rebuilt.push_back(content[k]);
            }
            i = j;
        }
        content = std::move(rebuilt);
    }
}

EncodedImage decode_base64_image(std::string_view mime_type, std::string_view data, size_t max_bytes) {
    EncodedImage image;
    image.mime_type = std::string(mime_type);
    const bool jpeg = mime_type == "image/jpeg";
    require(jpeg || mime_type == "image/png", "images must be base64 JPEG or PNG data");
    require(!data.empty() && data.size() % 4 == 0, "invalid image base64 length");
    size_t padding = data.back() == '=' ? 1 : 0;
    if (data[data.size() - 2] == '=') ++padding;
    const size_t decoded_bytes = data.size() / 4 * 3 - padding;
    require(decoded_bytes > 0 && decoded_bytes <= max_bytes, "image exceeds encoded byte limit");
    for (size_t i = 0; i < data.size() - padding; ++i) {
        require(base64_value(data[i]) >= 0, "invalid image base64 alphabet or padding");
    }
    for (size_t i = data.size() - padding; i < data.size(); ++i) {
        require(data[i] == '=', "invalid image base64 padding");
    }
    if (padding == 1) require((base64_value(data[data.size() - 2]) & 3) == 0, "noncanonical image base64 padding");
    if (padding == 2) require((base64_value(data[data.size() - 3]) & 15) == 0, "noncanonical image base64 padding");
    image.bytes.reserve(decoded_bytes);
    for (size_t i = 0; i < data.size(); i += 4) {
        uint32_t value = 0;
        for (size_t j = 0; j < 4; ++j) {
            value = value << 6 | uint32_t(data[i+j] == '=' ? 0 : base64_value(data[i+j]));
        }
        for (int shift : {16, 8, 0}) {
            if (image.bytes.size() < decoded_bytes) image.bytes.push_back(uint8_t(value >> shift));
        }
    }
    constexpr std::array<uint8_t, 3> jpeg_signature{255, 216, 255};
    constexpr std::array<uint8_t, 8> png_signature{137, 80, 78, 71, 13, 10, 26, 10};
    if (jpeg) {
        require(image.bytes.size() >= jpeg_signature.size() &&
                std::equal(jpeg_signature.begin(), jpeg_signature.end(), image.bytes.begin()),
                "image bytes do not match JPEG media type");
    } else {
        require(image.bytes.size() >= png_signature.size() &&
                std::equal(png_signature.begin(), png_signature.end(), image.bytes.begin()),
                "image bytes do not match PNG media type");
    }
    return image;
}

EncodedImage decode_data_url(std::string_view url, size_t max_bytes) {
    constexpr std::string_view scheme = "data:", encoding = ";base64,";
    const size_t type_end = url.find(encoding);
    require(url.substr(0, scheme.size()) == scheme && type_end != std::string_view::npos,
            "images must be base64 JPEG or PNG data");
    return decode_base64_image(url.substr(scheme.size(), type_end - scheme.size()),
                               url.substr(type_end + encoding.size()), max_bytes);
}

// The image of a part, which each API writes in its own way:
//   Chat Completions: {"type": "image_url", "image_url": {"url": "data:..."}}
//   Responses:        {"type": "input_image", "image_url": "data:..."}
//   Messages:         {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "..."}}
EncodedImage decode_image_part(const nlohmann::json & part, size_t max_bytes) {
    const std::string type = part_type(part);
    if (type == "image") {
        const auto source = part.find("source");
        require(source != part.end() && part_type(*source) == "base64", "image source must be base64 data");
        const std::string * mime_type = string_field(*source, "media_type");
        const std::string * data = string_field(*source, "data");
        require(mime_type && data, "image source must be base64 data");
        return decode_base64_image(*mime_type, *data, max_bytes);
    }
    if (type == "input_image") {
        const std::string * url = string_field(part, "image_url");
        require(url != nullptr, "input_image must have a string image_url");
        return decode_data_url(*url, max_bytes);
    }
    const auto descriptor = part.find("image_url");
    const std::string * url = descriptor == part.end() ? nullptr : string_field(*descriptor, "url");
    require(url != nullptr, "image_url must contain a string url");
    if (descriptor->contains("detail")) {
        const std::string * detail = string_field(*descriptor, "detail");
        require(detail && (*detail == "auto" || *detail == "low" || *detail == "high"),
                "image detail must be auto, low, or high");
    }
    return decode_data_url(*url, max_bytes);
}
}

bool is_text_part(const nlohmann::json & part) {
    const std::string type = part_type(part);
    return type == "text" || type == "input_text" || type == "output_text";
}

bool is_image_part(const nlohmann::json & part) {
    const std::string type = part_type(part);
    return type == "image_url" || type == "input_image" || type == "image";
}

bool parse_image_data_url(std::string_view url, EncodedImage & image,
                          std::string & error, size_t max_bytes) {
    image = {};
    error.clear();
    try {
        image = decode_data_url(url, max_bytes);
        return true;
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
}

bool extract_chat_images(const nlohmann::json & messages, std::string_view placeholder,
                         nlohmann::json & normalized,
                         std::vector<EncodedImage> & images,
                         std::string & error, const ImageInputLimits & limits,
                         std::string_view part_separator) {
    normalized = nullptr;
    images.clear();
    error.clear();
    try {
        require(!placeholder.empty(), "the backend names no image placeholder");
        require(messages.is_array(), "image messages must be an array");
        validate_message_structure(messages);
        nlohmann::json result = messages;
        merge_placeholder_text_runs(result, placeholder);
        neutralize_placeholders(result, placeholder);
        std::vector<EncodedImage> collected;
        size_t total_bytes = 0;
        const auto extract = [&](nlohmann::json & content, bool allowed, bool tool_result) {
            if (!content.is_array()) return;
            const size_t images_before = collected.size();
            for (auto & part : content) {
                require(part.is_object() || tool_result, "each content part must be an object");
                if (!is_image_part(part)) continue;
                require(allowed, "images are supported only in user messages and tool results");
                std::string text(placeholder);
                try {
                    require(!exceeds_request_image_limit(collected.size() + 1, limits.image_count), "too many images in request");
                    require(total_bytes <= limits.request_bytes, "images exceed request byte limit");
                    collected.push_back(decode_image_part(part, std::min(limits.image_bytes, limits.request_bytes - total_bytes)));
                    total_bytes += collected.back().bytes.size();
                } catch (const std::invalid_argument & e) {
                    // An agent sends a tool's result again with every later
                    // request: an error would end its session. The model gets
                    // the reason, and can convert a file or do without it.
                    if (!tool_result) throw;
                    text = std::string("[image omitted: ") + e.what() + "]";
                    std::fprintf(stderr, "[server] image omitted from a tool result: %s\n", e.what());
                }
                part = {{"type", "text"}, {"text", std::move(text)}};
            }
            if (!part_separator.empty() && collected.size() > images_before) {
                // The model's encoder renders a message with images as its
                // text parts, the image placeholders among them, joined by the
                // separator (DeepSeek encoding.py process_image_messages).
                std::string joined;
                bool first = true;
                nlohmann::json results = nlohmann::json::array();
                for (auto & part : content) {
                    if (part_type(part) == "tool_result") results.push_back(std::move(part));
                    if (!is_text_part(part)) continue;
                    if (!first) joined += part_separator;
                    joined += part.value("text", std::string());
                    first = false;
                }
                if (results.empty()) {
                    content = std::move(joined);
                } else {
                    results.push_back({{"type", "text"}, {"text", std::move(joined)}});
                    content = std::move(results);
                }
            }
        };
        for (auto & message : result) {
            require(message.is_object(), "each image message must be an object");
            const std::string * sent_role = string_field(message, "role");
            const std::string role = sent_role ? *sent_role : "user";
            // A tool's result is an item of its own (Responses), a block of a
            // user message (Messages) or a message (Chat Completions). The
            // blocks go first: normalize_chat_messages puts them ahead of the
            // text of their message, and the images follow the prompt's order.
            if (part_type(message) == "function_call_output" && message.contains("output")) {
                extract(message["output"], true, true);
            }
            if (!message.contains("content")) continue;
            auto & content = message["content"];
            if (role == "user" && content.is_array()) {
                for (auto & part : content) {
                    if (part_type(part) == "tool_result" && part.contains("content")) extract(part["content"], true, true);
                }
            }
            extract(content, role == "user" || role == "tool", role == "tool");
        }
        normalized = std::move(result);
        images = std::move(collected);
        return true;
    } catch (const nlohmann::json::exception &) {
        error = "invalid image content field type";
        return false;
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
}

static bool contains_image_content(const nlohmann::json & value) {
    std::vector<const nlohmann::json *> pending{&value};
    while (!pending.empty()) {
        const auto & current = *pending.back();
        pending.pop_back();
        if (current.is_object()) {
            if (is_image_part(current)) return true;
            for (const auto & item : current.items()) {
                if (item.key() == "image_url") return true;
                pending.push_back(&item.value());
            }
        } else if (current.is_array()) {
            for (const auto & item : current) pending.push_back(&item);
        }
    }
    return false;
}

bool prepare_request_images(const nlohmann::json & messages,
                            const ImageRequestPolicy & policy,
                            nlohmann::json & normalized,
                            std::vector<EncodedImage> & images,
                            std::string & error, const ImageInputLimits & limits) {
    normalized = nullptr;
    images.clear();
    error.clear();
    // A backend without image input keeps its existing handling of image
    // parts: a client whose history holds an image must not start failing.
    if (!policy.image_capable) {
        normalized = messages;
        return true;
    }
    nlohmann::json prepared;
    std::vector<EncodedImage> extracted;
    if (!extract_chat_images(messages, policy.placeholder, prepared, extracted, error, limits,
                             policy.part_separator)) return false;
    if (contains_image_content(prepared)) {
        error = "images must be content parts of a user message or a tool result";
        return false;
    }
    normalized = std::move(prepared);
    images = std::move(extracted);
    return true;
}

void redact_image_urls(nlohmann::json & value) {
    std::vector<nlohmann::json *> pending{&value};
    while (!pending.empty()) {
        auto * current = pending.back();
        pending.pop_back();
        if (current->is_object()) {
            const bool image = is_image_part(*current);
            for (auto & item : current->items()) {
                if (item.key() == "image_url" || (image && item.key() == "source")) item.value() = "[image omitted]";
                else pending.push_back(&item.value());
            }
        } else if (current->is_array()) {
            for (auto & item : *current) pending.push_back(&item);
        }
    }
}
} // namespace luce::common
