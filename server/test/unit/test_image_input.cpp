#include "server/image_input.h"

#include <iostream>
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

int main() {
    try {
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

        // The Responses and Messages APIs' image parts, and the images in the
        // results of tools: an item, blocks of a user message, a message.
        const auto input_image = [](const std::string & url) {
            return json{{"type", "input_image"}, {"image_url", url}};
        };
        const auto image_block = [](const std::string & type, const std::string & data) {
            return json{{"type", "image"}, {"source", {{"type", "base64"}, {"media_type", type}, {"data", data}}}};
        };
        const auto result_block = [](const json & content) {
            return json{{"type", "tool_result"}, {"tool_use_id", "c1"}, {"content", content}};
        };
        const json agent = json::array({
            {{"role", "user"}, {"content", json::array({text_part("look"), input_image(jpeg)})}},
            {{"type", "function_call_output"}, {"call_id", "c1"}, {"output", json::array({input_image(png)})}},
            {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", json::array({image_part(jpeg)})}},
            {{"role", "user"}, {"content", json::array({text_part("now"), image_block("image/jpeg", "/9j/"),
                result_block(json::array({text_part("page"), image_block("image/png", "iVBORw0KGgo=")}))})}}});
        for (const char * separator : {"", "\n\n"}) {
            check(extract_chat_images(agent, IMAGE_PLACEHOLDER, normalized, images, error, {}, separator),
                  "an API's images rejected");
            // A result goes ahead of the text of its message in the prompt.
            std::string types;
            for (const auto & taken : images) types += taken.mime_type.substr(6) + " ";
            check(types == "jpeg png jpeg png jpeg ", "images out of the prompt's order");
            check(normalized.dump().find("iVBOR") == std::string::npos, "an API's image stayed in the messages");
            check(normalized[3].dump().find("\"tool_use_id\":\"c1\"") != std::string::npos, "tool result lost");
        }
        check(normalized[1]["output"] == IMAGE_PLACEHOLDER, "call output differs");
        check(normalized[3]["content"][0]["content"] == "page\n\n" + std::string(IMAGE_PLACEHOLDER), "tool result differs");
        check(normalized[3]["content"][1]["text"] == "now\n\n" + std::string(IMAGE_PLACEHOLDER), "user text differs");
        json kept = agent;
        redact_image_urls(kept);
        check(kept.dump().find("iVBOR") == std::string::npos && kept.dump().find("/9j/") == std::string::npos,
              "redaction leaves an API's image data");
        check(kept[3]["content"][2]["content"][0]["text"] == "page", "redaction alters a tool result");

        // An image that cannot be taken is an error in the user's message. In
        // a tool's result the model reads why, and the request goes on.
        ImageInputLimits two;
        two.image_count = 2;
        const std::pair<json, std::string> unusable[] = {
            {json::array({image_block("image/gif", "R0lG")}), "images must be base64 JPEG or PNG data"},
            {json::array({image_block("image/png", "/9j/")}), "image bytes do not match PNG media type"},
            {json::array({{{"type", "image"}, {"source", {{"type", "url"}, {"url", "https://example.com/a.png"}}}}}),
             "image source must be base64 data"},
            {json::array({{{"type", "input_image"}, {"file_id", "file-1"}}}), "input_image must have a string image_url"},
            {json::array({input_image("https://example.com/a.png")}), "images must be base64 JPEG or PNG data"},
            {json::array({input_image(png), input_image(png)}), "too many images in request"}};
        for (const auto & [parts, reason] : unusable) {
            json content = json::array({input_image(png)});
            for (const auto & part : parts) content.push_back(part);
            check(!extract_chat_images(json::array({{{"role", "user"}, {"content", content}}}), IMAGE_PLACEHOLDER,
                                       normalized, images, error, two), "an unusable image accepted");
            check(error == reason, "unexpected error for an unusable image");
            check(extract_chat_images(json::array({{{"role", "user"}, {"content", json::array({result_block(content)})}}}),
                                      IMAGE_PLACEHOLDER, normalized, images, error, two), "a tool result's image is an error");
            const json & shown = normalized[0]["content"][0]["content"];
            check(images.size() == parts.size() && shown[0]["text"] == IMAGE_PLACEHOLDER,
                  "an unusable image took another with it");
            check(shown.back()["text"] == "[image omitted: " + reason + "]", "no reason for the model");
        }

        const json plain = json::array({{{"role", "user"}, {"content", "hello"}},
                                       {{"role", "assistant"}, {"content", "hi"}, {"tool_calls", json::array()}}});
        check(extract_chat_images(plain, IMAGE_PLACEHOLDER, normalized, images, error) && normalized == plain && images.empty(), "text-only request changed");

        // A model's image placeholder in client text (history, tool output, a code
        // sample, or split across adjacent text parts) is neutralized, not rejected.
        const std::string neutralized_marker = std::string("<\xe2\x80\x8b") + "image>";
        json marked = json::array({{{"role", "user"},
            {"content", std::string("the marker is ") + IMAGE_PLACEHOLDER + " and stays text"}}});
        check(extract_chat_images(marked, IMAGE_PLACEHOLDER, normalized, images, error),
              "history placeholder rejected");
        check(images.empty(), "history placeholder became an image");
        check(normalized.dump().find(IMAGE_PLACEHOLDER) == std::string::npos,
              "history placeholder not neutralized");
        check(normalized[0]["content"] == "the marker is " + neutralized_marker + " and stays text",
              "history placeholder neutralization altered surrounding text");
        json split_marker = json::array({{{"role", "user"},
            {"content", json::array({text_part("<ima"), text_part("ge>")})}}});
        check(extract_chat_images(split_marker, IMAGE_PLACEHOLDER, normalized, images, error),
              "split placeholder rejected");
        check(images.empty(), "split placeholder became an image");
        check(normalized.dump().find(IMAGE_PLACEHOLDER) == std::string::npos,
              "split placeholder not neutralized");
        check(normalized[0]["content"].size() == 1 &&
              normalized[0]["content"][0]["text"] == neutralized_marker,
              "split placeholder did not neutralize to exact expected text");
        // Split placeholder across a skipped non-text part (e.g., input_audio) when
        // part_separator is empty must still be neutralized so downstream text concatenation
        // cannot reconstruct the placeholder.
        json split_across_non_text = json::array({{{"role", "user"},
            {"content", json::array({text_part("<ima"), {{"type", "input_audio"}, {"id", "a1"}}, text_part("ge>")})}}});
        check(extract_chat_images(split_across_non_text, IMAGE_PLACEHOLDER, normalized, images, error),
              "split placeholder across non-text part rejected");
        check(images.empty(), "split placeholder across non-text part became an image");
        {
            std::string joined;
            for (const auto & part : normalized[0]["content"]) {
                if (part.is_object() && part.value("type", "") == "text") {
                    joined += part.value("text", "");
                }
            }
            check(joined.find(IMAGE_PLACEHOLDER) == std::string::npos,
                  "split placeholder across non-text part reconstructed placeholder");
            check(joined == neutralized_marker,
                  "split placeholder across non-text part did not preserve neutralized text");
        }
        json nested_marker = json::array({{{"role", "assistant"}, {"reasoning_content", IMAGE_PLACEHOLDER}, {"content", "hi"},
            {"tool_calls", json::array({{{"function", {{"arguments", IMAGE_PLACEHOLDER}}}}})}}});
        check(extract_chat_images(nested_marker, IMAGE_PLACEHOLDER, normalized, images, error),
              "nested placeholder rejected");
        check(images.empty(), "nested placeholder became an image");
        check(normalized.dump().find(IMAGE_PLACEHOLDER) == std::string::npos,
              "nested placeholder not neutralized");
        check(normalized[0]["reasoning_content"] == neutralized_marker &&
              normalized[0]["content"] == "hi" &&
              normalized[0]["tool_calls"][0]["function"]["arguments"] == neutralized_marker,
              "nested placeholder neutralization mismatched");
        // Top-level Responses API function_call / function_call_output items with
        // literal placeholders are also accepted and neutralized.
        json responses_tool_items = json::array({
            {{"type", "function_call"}, {"name", "bash"}, {"arguments", IMAGE_PLACEHOLDER}},
            {{"type", "function_call_output"}, {"call_id", "c1"}, {"output", IMAGE_PLACEHOLDER}},
        });
        check(extract_chat_images(responses_tool_items, IMAGE_PLACEHOLDER, normalized, images, error),
              "top-level function_call / function_call_output placeholder rejected");
        check(images.empty(), "top-level function_call / function_call_output became an image");
        check(normalized.dump().find(IMAGE_PLACEHOLDER) == std::string::npos,
              "top-level function_call / function_call_output placeholder not neutralized");
        check(normalized[0]["arguments"] == neutralized_marker &&
              normalized[1]["output"] == neutralized_marker,
              "top-level function_call / function_call_output neutralized text mismatch");
        json mixed_marker = json::array({{{"role", "assistant"}, {"content", IMAGE_PLACEHOLDER}},
            {{"role", "user"}, {"content", json::array({text_part("describe"), image_part(jpeg)})}}});
        check(extract_chat_images(mixed_marker, IMAGE_PLACEHOLDER, normalized, images, error),
              "image with placeholder history rejected");
        check(images.size() == 1, "real image lost next to history placeholder");
        check(normalized[0]["content"] == neutralized_marker,
              "assistant history placeholder next to real image not neutralized");
        check(normalized[1]["content"][1]["text"] == IMAGE_PLACEHOLDER,
              "server image marker was neutralized");

        for (const auto & bad : std::vector<json>{
                json::array({{{"role", "assistant"}, {"content", json::array({image_part(png)})}}}),
                json::array({{{"role", "user"}, {"content", json::array({{{"type", "image_url"}, {"image_url", 42}}})}}}),
                json::array({{{"role", "user"}, {"content", json::array({{{"type", "image_url"}, {"image_url", {{"url", 42}}}}})}}}),
                json::array({{{"role", "user"}, {"content", json::array({{{"type", "image_url"}}})}}})}) {
            check(!extract_chat_images(bad, IMAGE_PLACEHOLDER, normalized, images, error), "invalid image message accepted");
            check(images.empty() && normalized.is_null(), "failed extraction retains partial state");
        }
        ImageInputLimits limits;
        limits.image_count = 1;
        check(!extract_chat_images(messages, IMAGE_PLACEHOLDER, normalized, images, error, limits), "image count cap ignored");
        check(images.empty() && normalized.is_null(), "count cap published partial images");
        limits.image_count = 4;
        limits.request_bytes = 10;
        check(!extract_chat_images(messages, IMAGE_PLACEHOLDER, normalized, images, error, limits), "aggregate byte cap ignored");
        limits.request_bytes = 11;
        check(extract_chat_images(messages, IMAGE_PLACEHOLDER, normalized, images, error, limits), "exact aggregate cap rejected");

        // Configurable and unlimited (0) per-request image counts; byte caps stay enforced.
        const size_t many_count = MAX_REQUEST_IMAGES + 4;
        json many_content = json::array();
        for (size_t i = 0; i < many_count; ++i) many_content.push_back(image_part(png));
        const json many_messages = json::array({{{"role", "user"}, {"content", many_content}}});
        check(!extract_chat_images(many_messages, IMAGE_PLACEHOLDER, normalized, images, error), "default image cap ignored");
        check(error == "too many images in request", "unexpected default image cap error");
        ImageInputLimits raised_limits;
        raised_limits.image_count = many_count - 1;
        check(!extract_chat_images(many_messages, IMAGE_PLACEHOLDER, normalized, images, error, raised_limits), "raised cap boundary ignored");
        raised_limits.image_count = many_count;
        check(extract_chat_images(many_messages, IMAGE_PLACEHOLDER, normalized, images, error, raised_limits) &&
              images.size() == many_count, "raised image count cap rejected valid request");
        ImageInputLimits unlimited_limits;
        unlimited_limits.image_count = 0;
        check(extract_chat_images(many_messages, IMAGE_PLACEHOLDER, normalized, images, error, unlimited_limits) &&
              images.size() == many_count, "unlimited image count rejected valid request");
        unlimited_limits.request_bytes = many_count * 8 - 1;
        check(!extract_chat_images(many_messages, IMAGE_PLACEHOLDER, normalized, images, error, unlimited_limits),
              "request byte cap ignored when image count is unlimited");
        unlimited_limits.request_bytes = many_count * 8;
        check(extract_chat_images(many_messages, IMAGE_PLACEHOLDER, normalized, images, error, unlimited_limits) &&
              images.size() == many_count, "exact byte cap rejected when image count is unlimited");

        // CLI parser helper for --max-request-images.
        size_t parsed_limit = 99;
        check(parse_max_request_images("0", parsed_limit) && parsed_limit == 0, "failed to parse 0");
        check(parse_max_request_images("1", parsed_limit) && parsed_limit == 1, "failed to parse 1");
        check(parse_max_request_images("64", parsed_limit) && parsed_limit == 64, "failed to parse 64");
        for (const char * bad_limit : {"", "-1", "+1", "16x", "abc", " 16", "16 ", "99999999999999999999999999999"}) {
            parsed_limit = 77;
            check(!parse_max_request_images(bad_limit, parsed_limit) && parsed_limit == 77,
                  "invalid --max-request-images value accepted or mutated output");
        }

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
        std::cout << "PASS: strict bounded data URLs, ordered content, placeholder neutralization, transactional failures, redaction\n";
    } catch (const std::exception & e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
