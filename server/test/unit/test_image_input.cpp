#include "server/image_input.h"
#include "server/image_options.h"

#include <iostream>
#include <limits>
#include <stdexcept>

using namespace luce::common;
using json = nlohmann::json;

// Any text works; the transport must not know a model's marker.
static constexpr char IMAGE_PLACEHOLDER[] = "<image>";

static void check(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}
static json image_part(const std::string & url) {
    return {{"type", "image_url"}, {"image_url", {{"url", url}}}};
}
static json text_part(const std::string & text) {
    return {{"type", "text"}, {"text", text}};
}

static void test_image_limit_option() {
    auto parse = [](const char * option, const char * next, ImageLimitParse expected,
                    int expected_index, size_t expected_limit) {
        const char * args[] = {"model.gguf", option, next};
        int index = 1;
        size_t limit = MAX_REQUEST_IMAGES;
        check(parse_max_request_images(next ? 3 : 2, args, index, limit) == expected, "wrong parse result");
        check(index == expected_index, "image limit consumed the wrong argument");
        check(limit == expected_limit, "wrong image limit after parsing");
    };
    const char * flag = "--max-request-images";
    parse(flag, "32", ImageLimitParse::parsed, 2, 32);
    parse("--max-request-images=32", "--port", ImageLimitParse::parsed, 1, 32);
    parse(flag, "0", ImageLimitParse::parsed, 2, 0);
    parse("--max-request-images=0", nullptr, ImageLimitParse::parsed, 1, 0);
    const size_t largest = std::numeric_limits<size_t>::max();
    parse(flag, std::to_string(largest).c_str(), ImageLimitParse::parsed, 2, largest);
    parse(flag, nullptr, ImageLimitParse::invalid, 1, MAX_REQUEST_IMAGES);
    parse("--max-request-images-extra=2", nullptr, ImageLimitParse::unmatched, 1, MAX_REQUEST_IMAGES);
    parse("--port", "8080", ImageLimitParse::unmatched, 1, MAX_REQUEST_IMAGES);
    for (const char * bad : {"", "-1", "+1", " 2", "2 ", "1.5", "7x", "3=4", "--port", "18446744073709551616"}) {
        parse(flag, bad, ImageLimitParse::invalid, 1, MAX_REQUEST_IMAGES);
        const std::string joined = std::string(flag) + "=" + bad;
        parse(joined.c_str(), "32", ImageLimitParse::invalid, 1, MAX_REQUEST_IMAGES);
    }
}

int main() {
    try {
        test_image_limit_option();
        const std::string jpeg = "data:image/jpeg;base64,/9j/";
        const std::string png = "data:image/png;base64,iVBORw0KGgo=";
        EncodedImage image;
        std::string error;
        check(parse_image_data_url(jpeg, image, error), "valid JPEG transport rejected");
        check(image.mime_type == "image/jpeg" && image.bytes == std::vector<uint8_t>({255,216,255}), "JPEG bytes differ");
        check(parse_image_data_url(png, image, error), "valid PNG transport rejected");
        check(image.mime_type == "image/png" && image.bytes == std::vector<uint8_t>({137,80,78,71,13,10,26,10}), "PNG bytes differ");
        for (const auto & bad : std::vector<std::string>{
                "https://example.com/a.png", "file:///etc/passwd", "data:image/gif;base64,R0lG",
                "data:image/png,iVBORw0KGgo=", "data:image/png;base64,", "data:image/png;base64,AAA",
                "data:image/png;base64,AAAA====", "data:image/png;base64,AA=A", "data:image/png;base64,AA!A",
                "data:image/png;base64,iVBORw0KGgo=\n", "data:image/png;base64,iVBORw0KGgp=",
                "data:image/png;base64,AB==", "data:image/png;base64,/9j/"}) {
            check(!parse_image_data_url(bad, image, error), "invalid data URL accepted");
            check(image.bytes.empty() && image.mime_type.empty(), "failed parse retained image");
            check(!error.empty() && error.find(bad) == std::string::npos, "parse error leaks URL");
        }
        check(!parse_image_data_url(png, image, error, 7), "image byte cap ignored");
        check(parse_image_data_url(png, image, error, 8), "exact byte cap rejected");

        json messages = json::array({{{"role", "user"}, {"content", json::array({
            text_part("before"), image_part(jpeg), text_part("between"), image_part(png), text_part("after")})}}});
        json normalized;
        std::vector<EncodedImage> images;
        check(extract_chat_images(messages, IMAGE_PLACEHOLDER, normalized, images, error), "ordered images rejected");
        check(images.size() == 2 && images[0].mime_type == "image/jpeg" && images[1].mime_type == "image/png", "image order differs");
        std::string text;
        for (const auto & part : normalized[0]["content"]) text += part.at("text").get<std::string>();
        check(text == "before" + std::string(IMAGE_PLACEHOLDER) + "between" + IMAGE_PLACEHOLDER + "after", "text/image placement differs");
        check(messages[0]["content"][1]["image_url"]["url"] == jpeg, "input JSON mutated");
        check(normalized.dump().find("base64") == std::string::npos, "normalized messages retain bytes");

        // A model whose encoder joins a message's text parts (DeepSeek: a blank
        // line) gets one string, placeholders included; other messages stay.
        json mixed = messages;
        mixed.push_back({{"role", "user"}, {"content", json::array({text_part("no"), text_part("image")})}});
        check(extract_chat_images(mixed, IMAGE_PLACEHOLDER, normalized, images, error, {}, "\n\n"),
              "separator request rejected");
        check(normalized[0]["content"] == "before\n\n" + std::string(IMAGE_PLACEHOLDER) + "\n\nbetween\n\n" +
              IMAGE_PLACEHOLDER + "\n\nafter", "image message parts not joined by the separator");
        check(normalized[1]["content"] == mixed[1]["content"], "a message without images was joined");
        check(images.size() == 2, "separator changed the images");

        const json plain = json::array({{{"role", "user"}, {"content", "hello"}},
                                       {{"role", "assistant"}, {"content", "hi"}, {"tool_calls", json::array()}}});
        check(extract_chat_images(plain, IMAGE_PLACEHOLDER, normalized, images, error) && normalized == plain && images.empty(), "text-only request changed");

        for (const auto & bad : std::vector<json>{
                json::array({{{"role", "user"}, {"content", IMAGE_PLACEHOLDER}}}),
                json::array({{{"role", "user"}, {"content", json::array({text_part("<ima"), text_part("ge>")})}}}),
                json::array({{{"role", "assistant"}, {"reasoning_content", IMAGE_PLACEHOLDER}, {"content", "hi"}}}),
                json::array({{{"type", "function_call_output"}, {"output", IMAGE_PLACEHOLDER}}}),
                json::array({{{"type", "function_call"}, {"arguments", IMAGE_PLACEHOLDER}}}),
                json::array({{{"role", "assistant"}, {"tool_calls", json::array({{{"function", {{"arguments", IMAGE_PLACEHOLDER}}}}})}}}),
                json::array({{{"role", "assistant"}, {"content", json::array({image_part(png)})}}}),
                json::array({{{"role", "user"}, {"content", json::array({{{"type", "image_url"}, {"image_url", 42}}})}}}),
                json::array({{{"role", "user"}, {"content", json::array({{{"type", "image_url"}, {"image_url", {{"url", 42}}}}})}}}),
                json::array({{{"role", "user"}, {"content", json::array({{{"type", "image_url"}}})}}})}) {
            check(!extract_chat_images(bad, IMAGE_PLACEHOLDER, normalized, images, error), "invalid image message accepted");
            check(images.empty() && normalized.is_null(), "failed extraction retains partial state");
        }
        ImageInputLimits limits;
        json history = json::array();
        const ImageRequestPolicy policy{true, true, IMAGE_PLACEHOLDER, ""};
        for (size_t i = 0; i < 16; ++i)
            history.push_back({{"role", "user"}, {"content", json::array({image_part(png)})}});
        auto accepts = [&] {
            return prepare_request_images(history, policy, normalized, images, error, limits);
        };
        check(accepts() && images.size() == 16, "default rejected 16 images");
        const auto turn = history.front();
        history.push_back(turn);
        check(!accepts() && error == "too many images in request" && images.empty() && normalized.is_null(),
              "default did not reject 17 images cleanly");
        limits.image_count = 17;
        check(accepts() && images.size() == 17, "configured limit rejected 17 images");
        history.push_back(turn);
        check(!accepts(), "configured limit accepted 18 images");
        limits.image_count = 0;
        check(accepts() && images.size() == 18, "zero still limits the image count");
        limits.request_bytes = 18 * 8 - 1;
        check(!accepts(), "zero bypassed the aggregate byte limit");
        limits.request_bytes = 18 * 8;
        limits.image_bytes = 7;
        check(!accepts(), "zero bypassed the per-image byte limit");
        limits = {};
        limits.image_count = 1;
        check(!extract_chat_images(messages, IMAGE_PLACEHOLDER, normalized, images, error, limits), "image count cap ignored");
        check(images.empty() && normalized.is_null(), "count cap published partial images");
        limits.image_count = 4;
        limits.request_bytes = 10;
        check(!extract_chat_images(messages, IMAGE_PLACEHOLDER, normalized, images, error, limits), "aggregate byte cap ignored");
        limits.request_bytes = 11;
        check(extract_chat_images(messages, IMAGE_PLACEHOLDER, normalized, images, error, limits), "exact aggregate cap rejected");

        json deep = plain;
        json * nested = &deep[0]["metadata"];
        for (int i = 0; i < 72; ++i) {
            *nested = json::object();
            nested = &(*nested)["nested"];
        }
        *nested = image_part(png);
        check(!extract_chat_images(deep, IMAGE_PLACEHOLDER, normalized, images, error), "deep metadata accepted before copy");
        check(error == "image message nesting exceeds 64 levels", "unexpected depth rejection");
        redact_image_urls(deep);
        check((*nested)["image_url"] == "[image omitted]", "deep redaction failed");

        json status = {{"messages", messages}, {"raw_body", {{"nested", image_part(png)}}}};
        redact_image_urls(status);
        check(status.dump().find("base64") == std::string::npos, "status leaks image data URL");
        check(status["messages"][0]["content"][0]["text"] == "before", "redaction alters ordinary text");
        std::cout << "PASS: strict bounded data URLs, ordered content, placeholder rejection, transactional failures, redaction\n";
    } catch (const std::exception & e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
