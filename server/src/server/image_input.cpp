#include "image_input.h"

#include <algorithm>
#include <array>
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
    auto is_text = [](const nlohmann::json & p) {
        if (!p.is_object() || !p.contains("type") || !p["type"].is_string()) return false;
        const auto & t = p["type"].get_ref<const std::string &>();
        return t == "text" || t == "input_text" || t == "output_text";
    };
    auto is_image = [](const nlohmann::json & p) {
        if (!p.is_object() || !p.contains("type") || !p["type"].is_string()) return false;
        const auto & t = p["type"].get_ref<const std::string &>();
        return t == "image_url" || t == "image" || t == "input_image";
    };
    for (auto & message : messages) {
        if (!message.is_object() || !message.contains("content")) continue;
        auto & content = message["content"];
        if (!content.is_array()) continue;
        nlohmann::json rebuilt = nlohmann::json::array();
        size_t i = 0;
        while (i < content.size()) {
            if (is_image(content[i])) {
                rebuilt.push_back(content[i]);
                ++i;
                continue;
            }
            // Gather the segment up to the next image part (or end of array).
            size_t j = i;
            size_t first_text = std::string::npos;
            size_t text_count = 0;
            std::string combined;
            while (j < content.size() && !is_image(content[j])) {
                if (is_text(content[j])) {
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
                    } else if (!is_text(content[k])) {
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
}

bool parse_image_data_url(std::string_view url, EncodedImage & image,
                          std::string & error, size_t max_bytes) {
    image = {};
    error.clear();
    try {
        EncodedImage parsed;
        constexpr std::string_view jpeg = "data:image/jpeg;base64,";
        constexpr std::string_view png = "data:image/png;base64,";
        if (url.substr(0, jpeg.size()) == jpeg) {
            parsed.mime_type = "image/jpeg";
            url.remove_prefix(jpeg.size());
        } else if (url.substr(0, png.size()) == png) {
            parsed.mime_type = "image/png";
            url.remove_prefix(png.size());
        } else {
            throw std::invalid_argument("image_url must be a JPEG or PNG base64 data URL");
        }
        require(!url.empty() && url.size() % 4 == 0, "invalid image base64 length");
        size_t padding = url.back() == '=' ? 1 : 0;
        if (url[url.size() - 2] == '=') ++padding;
        const size_t decoded_bytes = url.size() / 4 * 3 - padding;
        require(decoded_bytes > 0 && decoded_bytes <= max_bytes, "image exceeds encoded byte limit");
        for (size_t i = 0; i < url.size() - padding; ++i) {
            require(base64_value(url[i]) >= 0, "invalid image base64 alphabet or padding");
        }
        for (size_t i = url.size() - padding; i < url.size(); ++i) {
            require(url[i] == '=', "invalid image base64 padding");
        }
        if (padding == 1) require((base64_value(url[url.size() - 2]) & 3) == 0, "noncanonical image base64 padding");
        if (padding == 2) require((base64_value(url[url.size() - 3]) & 15) == 0, "noncanonical image base64 padding");
        parsed.bytes.reserve(decoded_bytes);
        for (size_t i = 0; i < url.size(); i += 4) {
            uint32_t value = 0;
            for (size_t j = 0; j < 4; ++j) {
                value = value << 6 | uint32_t(url[i+j] == '=' ? 0 : base64_value(url[i+j]));
            }
            for (int shift : {16, 8, 0}) {
                if (parsed.bytes.size() < decoded_bytes) parsed.bytes.push_back(uint8_t(value >> shift));
            }
        }
        constexpr std::array<uint8_t, 3> jpeg_signature{255, 216, 255};
        constexpr std::array<uint8_t, 8> png_signature{137, 80, 78, 71, 13, 10, 26, 10};
        if (parsed.mime_type == "image/jpeg") {
            require(parsed.bytes.size() >= jpeg_signature.size() &&
                    std::equal(jpeg_signature.begin(), jpeg_signature.end(), parsed.bytes.begin()),
                    "image bytes do not match JPEG media type");
        } else {
            require(parsed.bytes.size() >= png_signature.size() &&
                    std::equal(png_signature.begin(), png_signature.end(), parsed.bytes.begin()),
                    "image bytes do not match PNG media type");
        }
        image = std::move(parsed);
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
        if (part_separator.empty()) merge_placeholder_text_runs(result, placeholder);
        neutralize_placeholders(result, placeholder);
        std::vector<EncodedImage> collected;
        size_t total_bytes = 0;
        for (auto & message : result) {
            require(message.is_object(), "each image message must be an object");
            if (!message.contains("content")) continue;
            auto & content = message["content"];
            if (!content.is_array()) continue;
            const size_t images_before = collected.size();
            for (auto & part : content) {
                require(part.is_object(), "each content part must be an object");
                const auto type = part.value("type", std::string());
                if (type == "text" || type == "input_text" || type == "output_text") {
                    continue;
                }
                require(type != "image" && type != "input_image", "use image_url content parts for images");
                if (type != "image_url") continue;
                require(message.value("role", std::string("user")) == "user", "images are supported only in user messages");
                require(!exceeds_request_image_limit(collected.size() + 1, limits.image_count), "too many images in request");
                require(part.contains("image_url") && part["image_url"].is_object() &&
                        part["image_url"].contains("url") && part["image_url"]["url"].is_string(),
                        "image_url must contain a string url");
                const auto & descriptor = part["image_url"];
                if (descriptor.contains("detail")) {
                    require(descriptor["detail"].is_string(), "image detail must be auto, low, or high");
                    const auto detail = descriptor["detail"].get<std::string>();
                    require(detail == "auto" || detail == "low" || detail == "high", "image detail must be auto, low, or high");
                }
                require(total_bytes <= limits.request_bytes, "images exceed request byte limit");
                EncodedImage decoded;
                std::string decode_error;
                const size_t remaining = std::min(limits.image_bytes, limits.request_bytes - total_bytes);
                if (!parse_image_data_url(descriptor["url"].get_ref<const std::string &>(), decoded, decode_error, remaining)) {
                    error = std::move(decode_error);
                    return false;
                }
                total_bytes += decoded.bytes.size();
                collected.push_back(std::move(decoded));
                part = {{"type", "text"}, {"text", std::string(placeholder)}};
            }
            if (!part_separator.empty() && collected.size() > images_before) {
                // The model's encoder renders a message with images as its
                // text parts, the image placeholders among them, joined by the
                // separator (DeepSeek encoding.py process_image_messages).
                std::string joined;
                bool first = true;
                for (const auto & part : content) {
                    const auto type = part.value("type", std::string());
                    if (type != "text" && type != "input_text" && type != "output_text") continue;
                    if (!first) joined += part_separator;
                    joined += part.value("text", std::string());
                    first = false;
                }
                content = std::move(joined);
            }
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
            auto type = current.find("type");
            if (type != current.end() && type->is_string() &&
                (*type == "image" || *type == "input_image" || *type == "image_url")) return true;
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
    const bool has_images = contains_image_content(messages);
    if (has_images && !policy.chat_completions) {
        error = "image input is supported only through /v1/chat/completions image_url parts";
        return false;
    }
    if (policy.chat_completions) {
        nlohmann::json prepared;
        std::vector<EncodedImage> extracted;
        if (!extract_chat_images(messages, policy.placeholder, prepared, extracted, error, limits,
                                 policy.part_separator)) return false;
        if (contains_image_content(prepared)) {
            error = "images must be user content-array image_url parts";
            return false;
        }
        normalized = std::move(prepared);
        images = std::move(extracted);
    } else {
        // No image part can come in here, but the text goes through the same
        // chat codec: a marker left in it becomes an image slot the request
        // has no image for, and the backend refuses the prompt.
        nlohmann::json prepared = messages;
        try {
            if (!policy.placeholder.empty()) neutralize_placeholders(prepared, policy.placeholder);
        } catch (const std::exception & e) {
            error = e.what();
            return false;
        }
        normalized = std::move(prepared);
    }
    return true;
}

void redact_image_urls(nlohmann::json & value) {
    std::vector<nlohmann::json *> pending{&value};
    while (!pending.empty()) {
        auto * current = pending.back();
        pending.pop_back();
        if (current->is_object()) {
            for (auto & item : current->items()) {
                if (item.key() == "image_url") item.value() = "[image omitted]";
                else pending.push_back(&item.value());
            }
        } else if (current->is_array()) {
            for (auto & item : *current) pending.push_back(&item);
        }
    }
}
} // namespace luce::common
