#include "chat_codec.h"

#include <map>
#include <ctime>
#include <cctype>
#include <cstdio>

#include "tokenizer.h"
#include "common/sha256.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <optional>
#include <string_view>

namespace luce::common {

std::string RenderedPrompt::text() const {
    std::string out;
    for (const auto & piece : pieces) out += piece.text;
    return out;
}

namespace {

std::vector<int32_t> ids_of(const Tokenizer & tokenizer, const std::vector<std::string> & tokens) {
    std::vector<int32_t> out;
    for (const auto & token : tokens) {
        const int32_t id = tokenizer.token_to_id(token);
        if (id >= 0) out.push_back(id);
    }
    return out;
}

}  // namespace

std::vector<int32_t> RenderedPrompt::encode_data(const Tokenizer & tokenizer, const std::string & text) const {
    return tokenizer.encode(text, /*match_control=*/false, ids_of(tokenizer, literal), {{0, text.size()}},
                            ids_of(tokenizer, markup));
}

std::vector<int32_t> RenderedPrompt::tokens(const Tokenizer & tokenizer) const {
    std::vector<int32_t> ids;
    const std::vector<int32_t> literal_ids = ids_of(tokenizer, literal), markup_ids = ids_of(tokenizer, markup);
    std::string run;
    std::vector<std::pair<size_t, size_t>> spans;  // the data pieces in the run
    const auto flush = [&]() {
        if (run.empty()) return;
        const auto run_ids = tokenizer.encode(run, /*match_control=*/false, literal_ids, spans, markup_ids);
        ids.insert(ids.end(), run_ids.begin(), run_ids.end());
        run.clear();
        spans.clear();
    };
    for (const auto & piece : pieces) {
        if (!piece.control && piece.ids.empty()) {
            if (piece.data) spans.emplace_back(run.size(), run.size() + piece.text.size());
            run += piece.text;
            continue;
        }
        flush();
        const auto piece_ids = piece.ids.empty() ? tokenizer.encode(piece.text) : piece.ids;
        ids.insert(ids.end(), piece_ids.begin(), piece_ids.end());
    }
    flush();
    return ids;
}

// The code points Python's str.isspace() accepts, as UTF-8.
static size_t python_space_at(const std::string & text, size_t pos) {
    const unsigned char c = (unsigned char) text[pos];
    if ((c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x20)) return 1;
    static const char * const kSpaces[] = {
        "\xc2\x85", "\xc2\xa0", "\xe1\x9a\x80",
        "\xe2\x80\x80", "\xe2\x80\x81", "\xe2\x80\x82", "\xe2\x80\x83", "\xe2\x80\x84", "\xe2\x80\x85",
        "\xe2\x80\x86", "\xe2\x80\x87", "\xe2\x80\x88", "\xe2\x80\x89", "\xe2\x80\x8a",
        "\xe2\x80\xa8", "\xe2\x80\xa9", "\xe2\x80\xaf", "\xe2\x81\x9f", "\xe3\x80\x80",
    };
    for (const char * space : kSpaces) {
        const size_t n = std::strlen(space);
        if (text.compare(pos, n, space) == 0) return n;
    }
    return 0;
}

std::string python_strip(const std::string & text) {
    size_t begin = 0;
    while (begin < text.size()) {
        const size_t n = python_space_at(text, begin);
        if (n == 0) break;
        begin += n;
    }
    size_t end = text.size();
    while (end > begin) {
        // Step back to the start of the last code point.
        size_t start = end - 1;
        while (start > begin && ((unsigned char) text[start] & 0xc0) == 0x80) --start;
        if (python_space_at(text, start) != end - start) break;
        end = start;
    }
    return text.substr(begin, end - begin);
}

std::string TurnMemory::key(const ChatMessage & turn, const std::string & context) {
    // What the template shows of the turn besides its reasoning; each field
    // length-prefixed, so no content can spell another turn's calls.
    std::string key;
    const auto field = [&key](const std::string & value) {
        key += std::to_string(value.size());
        key += ':';
        key += value;
    };
    field(context);
    field(python_strip(turn.content));
    for (const auto & call : turn.tool_calls) {
        field(call.name);
        field(call.arguments.dump());
    }
    return key;
}

void TurnMemory::remember(const ChatMessage & turn, Turn generated) {
    if (disabled()) return;
    generated.reasoning = python_strip(generated.reasoning);
    std::string k = key(turn, generated.context);
    std::lock_guard<std::mutex> lock(mu_);
    if (const auto it = entries_.find(k); it != entries_.end()) {
        bytes_ -= it->first.size() + it->second.turn.text.size() + it->second.turn.reasoning.size() +
                  it->second.turn.tokens.size() * sizeof(int32_t);
        lru_.erase(it->second.lru);
        entries_.erase(it);
    }
    bytes_ += k.size() + generated.text.size() + generated.reasoning.size() +
              generated.tokens.size() * sizeof(int32_t);
    lru_.push_back(k);
    entries_.emplace(std::move(k), Entry{std::move(generated), std::prev(lru_.end())});
    prune();
}

bool TurnMemory::lookup(const ChatMessage & turn, const std::string & context, Turn & out) {
    if (disabled()) return false;
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = entries_.find(key(turn, context));
    if (it == entries_.end()) return false;
    if (turn.reasoning_sent && python_strip(turn.reasoning_content) != it->second.turn.reasoning) return false;
    lru_.splice(lru_.end(), lru_, it->second.lru);
    out = it->second.turn;
    return true;
}

void TurnMemory::prune() {
    while (bytes_ > max_bytes_ && !lru_.empty()) {
        const auto it = entries_.find(lru_.front());
        bytes_ -= it->first.size() + it->second.turn.text.size() + it->second.turn.reasoning.size() +
                  it->second.turn.tokens.size() * sizeof(int32_t);
        entries_.erase(it);
        lru_.pop_front();
    }
}

namespace {

class PromptWriter {
public:
    explicit PromptWriter(RenderedPrompt & out) : out_(out) {
        for (const auto & piece : out_.pieces) {
            at_ += piece.text.size();
            if (!piece.ids.empty()) hash_ids(piece.ids);
            else hash(piece.text, piece.control ? Kind::control : piece.data ? Kind::data : Kind::text);
        }
    }

    // The length of the text written so far: where the next piece begins.
    size_t at() const { return at_; }
    // The identity of the prompt written so far (TurnMemory::Turn::context).
    std::string context() const { return hash_.hex(); }

    void control(const char * token) {
        out_.pieces.push_back({token, true, {}});
        at_ += std::strlen(token);
        hash(token, Kind::control);
    }
    // The template's own text.
    void text(const std::string & text) { append(text, Kind::text); }
    // Text taken from the request: the template's tags spelled in it stay text
    // (RenderedPrompt::markup).
    void data(const std::string & text) { append(text, Kind::data); }
    void tokens(const std::string & text, const std::vector<int32_t> & ids) {
        out_.pieces.push_back({text, false, ids});
        at_ += text.size();
        hash_ids(ids);
    }
    // Message text, as data: each image marker the server put there becomes
    // control tokens.
    void content(const std::string & text, const std::string & image_marker) {
        if (image_marker.empty()) return data(text);
        size_t pos = 0;
        for (size_t found; (found = text.find(image_marker, pos)) != std::string::npos;
             pos = found + image_marker.size()) {
            data(text.substr(pos, found - pos));
            out_.pieces.push_back({image_marker, true, {}});
            at_ += image_marker.size();
            hash(image_marker, Kind::control);
        }
        data(text.substr(pos));
    }
    // Writes message content and records where it landed.
    void content(const std::string & text, const std::string & image_marker, PromptSpan & span) {
        span.begin = at_;
        content(text, image_marker);
        span.end = at_;
    }
    // A turn the model generated, as template text: its tags are its own.
    void generated_text(const std::string & text, PromptSpan & span) {
        span.begin = at_;
        this->text(text);
        span.end = at_;
    }
    // A remembered turn in place of the message's render. Its content span is
    // the client's content inside it, after the role line (`skip`) and the
    // reasoning, if the turn holds one, and empty where the model's text does
    // not hold it as sent.
    void generated(const TurnMemory::Turn & turn, const std::string & content, size_t skip, bool reasoning,
                   PromptSpan & span) {
        const size_t at = at_;
        tokens(turn.text, turn.tokens);
        const size_t think = reasoning ? turn.think_end : std::string::npos;
        const size_t from = (std::min)(think == std::string::npos ? skip : think + std::strlen("</think>"),
                                       turn.text.size());
        const std::string shown = python_strip(content);
        const size_t found = shown.empty() ? std::string::npos : turn.text.find(shown, from);
        span = found == std::string::npos ? PromptSpan{at + from, at + from}
                                          : PromptSpan{at + found, at + found + shown.size()};
    }

private:
    enum class Kind { text, data, control, ids };

    void append(const std::string & text, Kind kind) {
        if (text.empty()) return;
        at_ += text.size();
        hash(text, kind);
        const bool data = kind == Kind::data;
        auto * last = out_.pieces.empty() ? nullptr : &out_.pieces.back();
        if (last && !last->control && last->ids.empty() && last->data == data) last->text += text;
        else out_.pieces.push_back({text, false, {}, data});
    }

    // The template's text, the request's text, control tokens and token IDs
    // hash apart, so a message that spells a control token or a tag is not the
    // prompt with that token: "\0t", "\0d", "\0c" and "\0i" switch between
    // them, and a NUL in any is "\0\0".
    void hash(std::string_view bytes, Kind kind) {
        if (kind != kind_) {
            static const char * const kMarks[] = {"\0t", "\0d", "\0c", "\0i"};
            hash_.update(std::string_view(kMarks[(int) kind], 2));
            kind_ = kind;
        }
        for (size_t pos = 0; pos < bytes.size();) {
            const size_t nul = bytes.find('\0', pos);
            if (nul == std::string_view::npos) {
                hash_.update(bytes.substr(pos));
                break;
            }
            hash_.update(bytes.substr(pos, nul + 1 - pos));
            hash_.update(std::string_view("\0", 1));
            pos = nul + 1;
        }
    }

    // A remembered turn hashes as its token IDs: two turns with the same text
    // can differ in which "</think>" is the token.
    void hash_ids(const std::vector<int32_t> & ids) {
        hash(std::string_view(reinterpret_cast<const char *>(ids.data()), ids.size() * sizeof(int32_t)), Kind::ids);
    }

    RenderedPrompt & out_;
    size_t at_ = 0;
    Sha256 hash_;
    Kind kind_ = Kind::text;
};

bool starts_with(const std::string & text, const char * prefix) {
    return text.rfind(prefix, 0) == 0;
}

bool ends_with(const std::string & text, const char * suffix) {
    const size_t n = std::strlen(suffix);
    return text.size() >= n && text.compare(text.size() - n, n, suffix) == 0;
}

// Where the thinking closes in `text`, the decoding of `tokens`. With a
// think_close_token in the vocabulary only that token closes it, as in the
// emitter: a "</think>" spelled in ordinary pieces is still thinking, and npos
// means the thinking never closed. Without one, at the first "</think>".
size_t think_close_at(const std::string & text, const std::vector<int32_t> & tokens,
                      const Tokenizer & tokenizer) {
    const int32_t id = think_close_token(tokenizer);
    if (id < 0) return text.find("</think>");
    const auto it = std::find(tokens.begin(), tokens.end(), id);
    if (it == tokens.end()) return std::string::npos;
    return tokenizer.decode(std::vector<int32_t>(tokens.begin(), it)).size();
}

// Collect byte offsets (relative to `from_byte`) of every structural "<tool_call>"
// added token at or after `from_byte` in `text`, the decoding of `tokens`, in O(N).
// Returns false when "<tool_call>" is not an added/control token in the vocabulary
// (caller falls back to text scanning).
bool collect_tool_call_openers(const std::vector<int32_t> & tokens,
                               const Tokenizer & tokenizer, size_t from_byte,
                               size_t close_byte, std::vector<size_t> & rel_openers) {
    rel_openers.clear();
    const int32_t id = tokenizer.token_to_id("<tool_call>");
    if (id < 0 || !tokenizer.is_added_token(id)) return false;
    auto prev = tokens.begin();
    size_t byte_pos = 0;
    if (close_byte != std::string::npos) {
        const int32_t close_id = think_close_token(tokenizer);
        if (close_id >= 0) {
            const auto close_it = std::find(tokens.begin(), tokens.end(), close_id);
            if (close_it != tokens.end()) {
                prev = close_it + 1;
                byte_pos = close_byte + std::strlen("</think>");
            }
        }
    }
    const size_t tag_len = std::strlen("<tool_call>");
    for (auto it = prev; (it = std::find(it, tokens.end(), id)) != tokens.end(); ++it) {
        if (it > prev) {
            byte_pos += tokenizer.decode(std::vector<int32_t>(prev, it)).size();
        }
        if (byte_pos >= from_byte) {
            rel_openers.push_back(byte_pos - from_byte);
        }
        byte_pos += tag_len;
        prev = it + 1;
    }
    return true;
}

// Qwen3.8 (27B and Flash-Next ship the same template): Qwen/Qwen3.8-27B
// tokenizer_config.json at 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0. Qwen3.6
// (27B and 35B-A3B ship the same template): Qwen/Qwen3.6-27B at
// 6a9e13bd6fc8f0983b9b99948120bc37f49c13e9. Qwen3.6 has no reasoning-effort
// line, shows earlier thinking only when preserve_thinking is true, and reads
// thinking out of content ("...</think>") when a turn sends no reasoning.
// Qwen3.5 (27B and 35B-A3B ship the same template): Qwen/Qwen3.5-27B at
// fc05daec18b0a78c049392ed2e771dde82bdf654. As Qwen3.6, except that it writes
// a scalar argument with Python's str() (True, False, None), and that its
// template never shows earlier thinking. The codec keeps it unless the request
// sends preserve_thinking false (the official prompt): dropping it rewrites the
// turns after the previous question at each new one, so the prefix cache and
// PFlash views could not continue (vLLM, SGLang, llama.cpp and Ollama drop it).
enum class QwenVersion { k35, k36, k38 };

class QwenCodec final : public ChatCodec {
public:
    explicit QwenCodec(QwenVersion version)
        : version_(version),
          id_(version == QwenVersion::k38 ? "qwen3.8/1"
            : version == QwenVersion::k36 ? "qwen3.6/1"
                                          : "qwen3.5/1") {}
    const std::string & id() const override { return id_; }
    bool qwen_python_literals() const override { return version_ == QwenVersion::k35; }
    // The template trims content and reasoning.
    std::vector<std::string> tool_call_openers() const override { return {"<tool_call>"}; }

    bool render(const ChatCodecInput & input, RenderedPrompt & out,
                std::string & error) const override;
    bool parse_tool_calls(const std::string & block, const nlohmann::json & tools,
                          ToolParseResult & out) const override;
    bool parse_turn(const std::string & turn, const nlohmann::json & tools,
                    ChatMessage & out) const override;
    bool generated_turn(const std::string & rendered, const std::vector<int32_t> & prompt_tokens,
                        const std::vector<int32_t> & generated, const Tokenizer & tokenizer,
                        const nlohmann::json & tools, ChatMessage & message,
                        TurnMemory::Turn & turn) const override;

private:
    // parse_turn with the thinking closing at byte `close` of `turn`.
    bool parse_turn(const std::string & turn, size_t close, const nlohmann::json & tools,
                    ChatMessage & out) const;

    QwenVersion version_;
    std::string id_;
};

const char kQwenToolsHeader[] = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const char kQwenToolsFooter[] =
    "\n</tools>"
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be "
    "nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function "
    "call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge "
    "and do not tell the user about function calls\n</IMPORTANT>";
const char kQwenEffortXhigh[] =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
    "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const char kQwenEffortLow[] =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion "
    "without unnecessary elaboration.";

bool QwenCodec::render(const ChatCodecInput & input, RenderedPrompt & out,
                         std::string & error) const {
    out = RenderedPrompt();
    if (!input.messages || input.messages->empty()) {
        error = "No messages provided.";
        return false;
    }
    const auto & messages = *input.messages;
    out.messages.assign(messages.size(), MessageLayout());
    out.markup = {"<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"};
    PromptWriter w(out);
    const auto open = [&](const std::string & role) {
        w.control("<|im_start|>");
        w.text(role);
    };
    const auto close = [&]() {
        w.control("<|im_end|>");
        w.text("\n");
    };

    std::string instructions;
    if (version_ == QwenVersion::k38 && input.enable_thinking) {
        const std::string effort = input.reasoning_effort.empty()
            ? std::string("xhigh") : qwen4exp_template_effort(input.reasoning_effort);
        if (effort == "xhigh") instructions = kQwenEffortXhigh;
        else if (effort == "low") instructions = kQwenEffortLow;
        else if (effort != "medium") {
            error = "Unexpected reasoning effort " + input.reasoning_effort +
                    ". Supported types are xhigh (default), medium, and low.";
            return false;
        }
    }

    // A system (or developer) message is the system prompt only first. Later
    // ones read as user turns in place (Claude Code sends its environment
    // that way), so the prompt before them stays the same and cached.
    const auto role = [&](size_t i) -> const std::string & {
        static const std::string kSystem = "system", kUser = "user";
        const std::string & given = messages[i].role;
        if (given != "system" && given != "developer") return given;
        return i == 0 ? kSystem : kUser;
    };
    const bool has_system = role(0) == "system";
    const std::string system = has_system ? python_strip(messages[0].content) : std::string();
    const bool has_tools = input.tools && input.tools->is_array() && !input.tools->empty();
    MessageLayout * system_layout = has_system ? &out.messages[0] : nullptr;
    if (has_tools) {
        // The tools hold the system turn up to the system message's part,
        // which runs to the turn's end.
        out.tools.begin = w.at();
        open("system\n");
        if (!instructions.empty()) w.text(instructions + "\n\n");
        w.text(kQwenToolsHeader);
        for (const auto & tool : openai_tool_definitions(*input.tools)) {
            w.text("\n");
            w.data(python_json_dumps(tool));
        }
        w.text(kQwenToolsFooter);
        out.tools.end = w.at();
        if (!system.empty()) {
            system_layout->turn.begin = w.at();
            w.text("\n\n");
            w.content(system, input.image_marker, system_layout->content);
        }
        close();
        if (system.empty()) out.tools.end = w.at();
        else system_layout->turn.end = w.at();
    } else if (!system.empty() || !instructions.empty()) {
        const size_t begin = w.at();
        open("system\n");
        if (!instructions.empty()) w.text(system.empty() ? instructions : instructions + "\n\n");
        if (system_layout) {
            w.content(system, input.image_marker, system_layout->content);
        } else {
            w.content(system, input.image_marker);
        }
        close();
        if (system_layout) system_layout->turn = {begin, w.at()};
    }

    // A user message that is only a tool response, which the template reads
    // as one: its outer tags are the template's.
    const auto wrapped_tool_response = [](const std::string & content) {
        return starts_with(content, "<tool_response>") && ends_with(content, "</tool_response>");
    };
    // The last user message that is not only a wrapped tool response.
    size_t last_query = messages.size();
    for (size_t i = messages.size(); i-- > 0;) {
        if (role(i) != "user") continue;
        const std::string content = python_strip(messages[i].content);
        if (!wrapped_tool_response(content)) {
            last_query = i;
            break;
        }
    }
    if (last_query == messages.size()) {
        error = "No user query found in messages.";
        return false;
    }

    for (size_t i = 0; i < messages.size(); ++i) {
        const ChatMessage & message = messages[i];
        MessageLayout & layout = out.messages[i];
        if (role(i) == "system") continue;  // rendered above
        layout.turn.begin = w.at();
        if (role(i) == "user") {
            open("user\n");
            const std::string content = python_strip(message.content);
            if (wrapped_tool_response(content)) {
                const size_t open_tag = std::strlen("<tool_response>"), close_tag = std::strlen("</tool_response>");
                layout.content.begin = w.at();
                w.text("<tool_response>");
                w.content(content.substr(open_tag, content.size() - open_tag - close_tag), input.image_marker);
                w.text("</tool_response>");
                layout.content.end = w.at();
            } else {
                w.content(content, input.image_marker, layout.content);
            }
            close();
        } else if (message.role == "assistant" && message.tool_calls_replayed) {
            // Tool memory: the turn exactly as the model generated it.
            open("assistant\n");
            w.generated_text(message.content, layout.content);
            close();
        } else if (message.role == "assistant") {
            // Qwen3.8 and Qwen3.5 keep earlier thinking unless the request turns it off; Qwen3.6
            // only when asked.
            const bool keeps_earlier = version_ == QwenVersion::k36 ? input.preserve_thinking == 1
                                                                    : input.preserve_thinking != 0;
            const bool shows_thinking = keeps_earlier || i > last_query;
            TurnMemory::Turn generated;
            if (shows_thinking && input.memory && input.memory->lookup(message, w.context(), generated)) {
                // The turn exactly as the model generated it, from the role line on.
                w.control("<|im_start|>");
                const size_t role_line = generated.text.find('\n') + 1;
                w.generated(generated, message.content, role_line,
                            generated.text.compare(role_line, std::strlen("<think>"), "<think>") == 0, layout.content);
                close();
                layout.turn.end = w.at();
                continue;
            }
            std::string content = python_strip(message.content);
            std::string reasoning = message.reasoning_content;
            const size_t think_end = content.find("</think>");
            if (version_ != QwenVersion::k38 && !message.reasoning_sent && think_end != std::string::npos) {
                // content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n'), and the rest.
                std::string before = content.substr(0, think_end);
                before.erase(before.find_last_not_of('\n') + 1);
                const size_t think_open = before.rfind("<think>");
                if (think_open != std::string::npos) before = before.substr(think_open + std::strlen("<think>"));
                reasoning = before.substr(std::min(before.find_first_not_of('\n'), before.size()));
                content = content.substr(content.rfind("</think>") + std::strlen("</think>"));
                content = content.substr(std::min(content.find_first_not_of('\n'), content.size()));
            }
            open("assistant\n");
            if (shows_thinking) {
                w.text("<think>\n");
                w.data(python_strip(reasoning));
                w.text("\n</think>\n\n");
            }
            w.content(content, input.image_marker, layout.content);
            for (size_t c = 0; c < message.tool_calls.size(); ++c) {
                const auto & call = message.tool_calls[c];
                w.text(c != 0 ? "\n<tool_call>\n<function=" :
                       !python_strip(content).empty() ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=");
                w.data(call.name);
                w.text(">\n");
                if (call.arguments.is_object()) {
                    for (auto it = call.arguments.begin(); it != call.arguments.end(); ++it) {
                        w.text("<parameter=");
                        w.data(it.key());
                        w.text(">\n");
                        const auto & value = it.value();
                        if (value.is_string()) {
                            w.data(value.get<std::string>());
                        } else if (version_ == QwenVersion::k35 && value.is_boolean()) {
                            w.text(value.get<bool>() ? "True" : "False");  // str(True)
                        } else if (version_ == QwenVersion::k35 && value.is_null()) {
                            w.text("None");
                        } else {
                            w.data(python_json_dumps(value));  // str() of a number is its JSON
                        }
                        w.text("\n</parameter>\n");
                    }
                }
                w.text("</function>\n</tool_call>");
            }
            close();
        } else if (message.role == "tool") {
            if (i != 0 && role(i - 1) != "tool") open("user");
            w.text("\n<tool_response>\n");
            w.content(python_strip(message.content), input.image_marker, layout.content);
            w.text("\n</tool_response>");
            if (i + 1 == messages.size() || role(i + 1) != "tool") close();
        } else {
            error = "Unexpected message role.";
            return false;
        }
        layout.turn.end = w.at();
    }

    if (input.add_generation_prompt) {
        // The generated turn opens at the generation prompt's role line.
        out.context = w.context();
        open("assistant\n");
        w.text(input.enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
    }
    return true;
}

// qwen_parameter_value lives in tool_parser.{h,cpp} so ChatCodec and SseEmitter
// share one canonical parameter coercion rule.

bool tool_declared(const nlohmann::json & tools, const std::string & name) {
    if (name.empty() || !tools.is_array()) return false;
    for (const auto & tool : tools) {
        const std::string declared = tool_definition_name(tool);
        if (!declared.empty() && declared == name) return true;
    }
    return false;
}

// Where a raw value from `pos` ends: at the first `close` that `next` or
// `last` follows. With `quoted`, the first such close outside a call the
// value quotes, or the first one when every one is inside (a value that
// quotes an opener alone). npos: none.
size_t raw_value_end(const std::string & text, size_t pos, const std::string & close, const std::string & next,
                     const std::string & last, QuotedCall * quoted) {
    size_t plain = std::string::npos;
    for (size_t end = text.find(close, pos); end != std::string::npos; end = text.find(close, end + 1)) {
        const size_t after = end + close.size();
        if (text.compare(after, next.size(), next) != 0 && text.compare(after, last.size(), last) != 0) continue;
        if (!quoted || !quoted->open_before(end)) return end;
        if (plain == std::string::npos) plain = end;
    }
    return plain;
}

// Calls in the template's format from `pos`: "<tool_call>\n<function=NAME>\n",
// then "<parameter=KEY>\nVALUE\n</parameter>\n" per argument, then
// "</function>\n</tool_call>", calls joined by "\n". Whitespace may follow.
// A value ends at the first "\n</parameter>\n" the next argument or the end
// of the call follows. A value is raw text and may hold these tags itself (a
// command that writes a test of this reader): when that reading fails, a
// second one skips the closes inside a call the value quotes (more
// "<function=" than "</function>" before them), and takes the first close for
// a value that quotes an opener alone. Both readings take the first close
// they accept and never look back, so a value cannot stretch over the next
// call, and a reply neither reads goes to the heuristic reader.
bool parse_qwen_calls(const std::string & text, size_t start, const nlohmann::json & tools,
                      bool python, std::vector<ChatToolCall> & calls, bool allow_adjacent = false,
                      const std::vector<size_t> * structural_openers = nullptr) {
    static const std::string kOpen = "<tool_call>\n<function=", kParam = "<parameter=",
                             kParamEnd = "\n</parameter>\n", kClose = "</function>\n</tool_call>";
    const auto opener_ok = [&](size_t p) {
        return structural_openers == nullptr ||
               std::binary_search(structural_openers->begin(), structural_openers->end(), p);
    };
    const auto read = [&](bool skip_quoted) {
        size_t pos = start;
        const auto at = [&](size_t p, const std::string & token) { return text.compare(p, token.size(), token) == 0; };
        // A function name or argument key: the text up to ">\n", on one line.
        const auto read_name = [&](std::string & name) {
            const size_t end = text.find(">\n", pos);
            if (end == std::string::npos || end == pos) return false;
            name = text.substr(pos, end - pos);
            if (name.find('\n') != std::string::npos) return false;
            pos = end + 2;
            return true;
        };
        calls.clear();
        std::optional<QuotedCall> quoted;
        if (skip_quoted) quoted.emplace(text, pos, "<function=", "</function>");
        while (true) {
            if (!opener_ok(pos) || !at(pos, kOpen)) return false;
            pos += kOpen.size();
            ChatToolCall call;
            if (!read_name(call.name) || !tool_declared(tools, call.name)) return false;
            const nlohmann::json properties = tool_parameter_properties(tools, call.name);
            call.arguments = nlohmann::ordered_json::object();
            while (at(pos, kParam)) {
                pos += kParam.size();
                std::string key;
                if (!read_name(key) || call.arguments.contains(key)) return false;
                if (quoted) quoted->reset(pos);
                const size_t end = raw_value_end(text, pos, kParamEnd, kParam, kClose, quoted ? &*quoted : nullptr);
                if (end == std::string::npos) return false;
                call.arguments[key] = qwen_parameter_value(text.substr(pos, end - pos), properties, key, python);
                pos = end + kParamEnd.size();
            }
            if (!at(pos, kClose)) return false;
            pos += kClose.size();
            calls.push_back(std::move(call));
            if (at(pos, "\n<tool_call>") && opener_ok(pos + 1)) {
                ++pos;
                continue;
            }
            if (allow_adjacent && at(pos, "<tool_call>") && opener_ok(pos)) {
                continue;
            }
            return python_strip(text.substr(pos)).empty();
        }
    };
    if (read(false) || read(true)) return true;
    calls.clear();
    return false;
}

bool QwenCodec::parse_tool_calls(const std::string & block, const nlohmann::json & tools,
                                   ToolParseResult & out) const {
    std::vector<ChatToolCall> calls;
    if (!parse_qwen_calls(block, 0, tools, version_ == QwenVersion::k35, calls)) return false;
    out = {};
    for (auto & call : calls) {
        out.tool_calls.push_back({new_tool_call_id(), std::move(call.name), call.arguments.dump()});
    }
    return true;
}

bool QwenCodec::generated_turn(const std::string & rendered, const std::vector<int32_t> & prompt_tokens,
                                 const std::vector<int32_t> & generated, const Tokenizer & tokenizer,
                                 const nlohmann::json & tools, ChatMessage & message,
                                 TurnMemory::Turn & turn) const {
    // The generation prompt's role line and what the template put after it
    // (the opened or closed think block), then the reply.
    static const std::string kRole = "<|im_start|>assistant\n";
    const size_t role = rendered.rfind(kRole);
    const int32_t im_start = tokenizer.token_to_id("<|im_start|>");
    const auto start = std::find(prompt_tokens.rbegin(), prompt_tokens.rend(), im_start);
    if (role == std::string::npos || im_start < 0 || start == prompt_tokens.rend()) return false;
    turn.tokens.assign(start.base(), prompt_tokens.end());
    turn.tokens.insert(turn.tokens.end(), generated.begin(), generated.end());
    turn.text = rendered.substr(role + std::strlen("<|im_start|>")) + tokenizer.decode(generated);
    if (tokenizer.decode(turn.tokens) != turn.text) return false;
    const size_t role_line = std::strlen("assistant\n");
    const size_t close = think_close_at(turn.text, turn.tokens, tokenizer);
    turn.think_end = close;
    if (!parse_turn(turn.text.substr(role_line), close == std::string::npos ? close : close - role_line, tools,
                    message)) {
        return false;
    }
    turn.reasoning = message.reasoning_content;
    return true;
}

bool QwenCodec::parse_turn(const std::string & turn, const nlohmann::json & tools,
                             ChatMessage & out) const {
    return parse_turn(turn, turn.find("</think>"), tools, out);
}

bool QwenCodec::parse_turn(const std::string & turn, size_t close, const nlohmann::json & tools,
                             ChatMessage & out) const {
    out = {};
    out.role = "assistant";
    std::string rest = turn;
    if (starts_with(turn, "<think>\n")) {
        if (close == std::string::npos) return false;
        out.reasoning_content = python_strip(turn.substr(8, close - 8));
        rest = turn.substr(close + 8);
        if (starts_with(rest, "\n\n")) rest.erase(0, 2);
    }
    const size_t call = rest.find("<tool_call>");
    out.content = python_strip(rest.substr(0, call));
    return call == std::string::npos ||
           parse_qwen_calls(rest, call, tools, version_ == QwenVersion::k35, out.tool_calls);
}

// Qwen4 (`qwen4/1`): separate from Qwen3.5/3.6/3.8. Emits a dedicated leading system turn with
// `Reasoning effort is set to <effort>.` (xhigh / high / low / off), compact `<think>...</think>`
// and `<tool_call>...</tool_call>` control tokens (type=3 in Qwen4 GGUFs), and `<|im_start|>tool\n` turns.
const char kQwen4ToolsHeader[] =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const char kQwen4ToolsFooterBefore[] =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const char kQwen4ToolsFooterMiddle[] =
    "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
    "</parameter>\n</function>\n";

class Qwen4Codec final : public ChatCodec {
public:
    const std::string & id() const override {
        static const std::string kId = "qwen4/1";
        return kId;
    }
    std::vector<std::string> tool_call_openers() const override { return {"<tool_call>"}; }
    std::string template_effort(const std::string & tier) const override {
        if (tier == "low" || tier == "minimal") return "low";
        if (tier == "x-high" || tier == "xhigh" || tier == "max") return "xhigh";
        return "high";
    }
    std::string default_effort() const override { return "high"; }
    bool off_disables_thinking() const override { return true; }
    std::vector<std::string> effort_tiers() const override { return {"low", "high", "xhigh"}; }

    bool render(const ChatCodecInput & input, RenderedPrompt & out, std::string & error) const override {
        out = RenderedPrompt();
        if (!input.messages || input.messages->empty()) {
            error = "No messages provided.";
            return false;
        }
        const auto & messages = *input.messages;
        out.messages.assign(messages.size(), MessageLayout());
        out.markup = {"<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"};
        PromptWriter w(out);
        const auto open = [&](const std::string & role) {
            w.control("<|im_start|>");
            w.text(role);
        };
        const auto close = [&]() {
            w.control("<|im_end|>");
            w.text("\n");
        };

        const std::string effort = !input.enable_thinking
            ? std::string("off")
            : (input.reasoning_effort.empty() ? std::string("high") : template_effort(input.reasoning_effort));
        const bool has_tools = input.tools && input.tools->is_array() && !input.tools->empty();
        if (has_tools) out.tools.begin = w.at();
        open("system\n");
        w.text("Reasoning effort is set to " + effort + ".");
        if (has_tools) {
            w.text("\n\n");
            w.text(kQwen4ToolsHeader);
            for (const auto & tool : openai_tool_definitions(*input.tools)) {
                w.data(python_json_dumps(tool));
                w.text("\n");
            }
            w.text(kQwen4ToolsFooterBefore);
            w.control("<tool_call>");
            w.text(kQwen4ToolsFooterMiddle);
            w.control("</tool_call>");
        }
        close();
        if (has_tools) out.tools.end = w.at();

        size_t last_user = messages.size();
        for (size_t i = messages.size(); i-- > 0;) {
            if (messages[i].role == "user") { last_user = i; break; }
        }
        const bool preserve = input.preserve_thinking != 0;

        for (size_t i = 0; i < messages.size(); ++i) {
            const ChatMessage & message = messages[i];
            MessageLayout & layout = out.messages[i];
            const std::string role_name = message.role == "developer" ? std::string("system") : message.role;
            layout.turn.begin = w.at();
            if (role_name == "system" || role_name == "user") {
                open(role_name + "\n");
                w.content(message.content, input.image_marker, layout.content);
                close();
            } else if (role_name == "assistant" && message.tool_calls_replayed) {
                open("assistant\n");
                w.generated_text(message.content, layout.content);
                close();
            } else if (role_name == "assistant") {
                const bool shows_thinking = preserve || (last_user < messages.size() && i >= last_user);
                TurnMemory::Turn generated;
                if (shows_thinking && input.memory && input.memory->lookup(message, w.context(), generated)) {
                    w.control("<|im_start|>");
                    const size_t role_line = generated.text.find('\n') + 1;
                    w.generated(generated, message.content, role_line,
                                generated.text.compare(role_line, std::strlen("<think>"), "<think>") == 0,
                                layout.content);
                    close();
                    layout.turn.end = w.at();
                    continue;
                }
                const std::string reasoning = shows_thinking ? python_strip(message.reasoning_content) : std::string();
                const std::string content = python_strip(message.content);
                open("assistant\n");
                w.control("<think>");
                w.data(reasoning);
                w.control("</think>");
                w.content(content, input.image_marker, layout.content);
                for (const auto & call : message.tool_calls) {
                    w.control("<tool_call>");
                    w.text("\n<function=");
                    w.data(call.name);
                    w.text(">\n");
                    if (call.arguments.is_object()) {
                        for (auto it = call.arguments.begin(); it != call.arguments.end(); ++it) {
                            w.text("<parameter=");
                            w.data(it.key());
                            w.text(">\n");
                            const auto & value = it.value();
                            if (value.is_string()) w.data(value.get<std::string>());
                            else w.data(python_json_dumps(value));
                            w.text("\n</parameter>\n");
                        }
                    }
                    w.text("</function>\n");
                    w.control("</tool_call>");
                }
                close();
            } else if (role_name == "tool") {
                open("tool\n");
                w.content(message.content, input.image_marker, layout.content);
                w.text("\n");
                close();
            } else {
                error = "Unexpected message role.";
                return false;
            }
            layout.turn.end = w.at();
        }

        if (input.add_generation_prompt) {
            out.context = w.context();
            open("assistant\n");
            w.control("<think>");
            if (!input.enable_thinking) w.control("</think>");
        }
        return true;
    }

    bool parse_tool_calls(const std::string & block, const nlohmann::json & tools,
                          ToolParseResult & out) const override {
        std::vector<ChatToolCall> calls;
        if (!parse_qwen_calls(block, 0, tools, /*python=*/false, calls, /*allow_adjacent=*/true)) return false;
        out = {};
        for (auto & call : calls) {
            out.tool_calls.push_back({new_tool_call_id(), std::move(call.name), call.arguments.dump()});
        }
        return true;
    }

    bool parse_turn(const std::string & turn, const nlohmann::json & tools,
                    ChatMessage & out) const override {
        const size_t close = turn.find("</think>");
        const size_t rest_from = (starts_with(turn, "<think>") && close != std::string::npos) ? close + 8 : 0;
        const size_t call = turn.find("<tool_call>", rest_from);
        const size_t call_rel = call == std::string::npos ? std::string::npos : call - rest_from;
        return parse_turn(turn, close, call_rel, tools, out);
    }

    bool generated_turn(const std::string & rendered, const std::vector<int32_t> & prompt_tokens,
                        const std::vector<int32_t> & generated, const Tokenizer & tokenizer,
                        const nlohmann::json & tools, ChatMessage & message,
                        TurnMemory::Turn & turn) const override {
        static const std::string kRole = "<|im_start|>assistant\n";
        const size_t role = rendered.rfind(kRole);
        const int32_t im_start = tokenizer.token_to_id("<|im_start|>");
        const auto start = std::find(prompt_tokens.rbegin(), prompt_tokens.rend(), im_start);
        if (role == std::string::npos || im_start < 0 || start == prompt_tokens.rend()) return false;
        turn.tokens.assign(start.base(), prompt_tokens.end());
        turn.tokens.insert(turn.tokens.end(), generated.begin(), generated.end());
        turn.text = rendered.substr(role + std::strlen("<|im_start|>")) + tokenizer.decode(generated);
        if (tokenizer.decode(turn.tokens) != turn.text) return false;
        const size_t role_line = std::strlen("assistant\n");
        const size_t close = think_close_at(turn.text, turn.tokens, tokenizer);
        turn.think_end = close;
        const bool has_think = turn.text.compare(role_line, 7, "<think>") == 0 && close != std::string::npos;
        const size_t rest_from = has_think ? close + 8 : role_line;
        std::vector<size_t> openers;
        const bool by_token = collect_tool_call_openers(
            turn.tokens, tokenizer, rest_from, has_think ? close : std::string::npos, openers);
        const size_t call_rel = by_token
            ? (openers.empty() ? std::string::npos : openers.front())
            : [&]() {
                const size_t c = turn.text.find("<tool_call>", rest_from);
                return c == std::string::npos ? std::string::npos : c - rest_from;
            }();
        if (!parse_turn(turn.text.substr(role_line), close == std::string::npos ? close : close - role_line,
                        call_rel, tools, message, by_token ? &openers : nullptr)) {
            return false;
        }
        turn.reasoning = message.reasoning_content;
        return true;
    }

private:
    bool parse_turn(const std::string & turn, size_t close, size_t call, const nlohmann::json & tools,
                    ChatMessage & out, const std::vector<size_t> * structural_openers = nullptr) const {
        out = {};
        out.role = "assistant";
        std::string rest = turn;
        if (starts_with(turn, "<think>")) {
            if (close == std::string::npos) return false;
            out.reasoning_content = python_strip(turn.substr(7, close - 7));
            rest = turn.substr(close + 8);
        }
        out.content = python_strip(rest.substr(0, call));
        return call == std::string::npos ||
               parse_qwen_calls(rest, call, tools, /*python=*/false, out.tool_calls,
                                /*allow_adjacent=*/true, structural_openers);
    }
};


// DeepSeek V4 and V4.1: encoding/encoding_dsv4.py in deepseek-ai/DeepSeek-V4-Flash-0731
// and encoding/encoding.py in deepseek-ai/DeepSeek-V4.1-Flash-1017 at
// 1bae0e1088993b9b82de08f59de5be5a34e42170 (the models ship no Jinja
// template), with a Chat Completions request prepared as vLLM's V4 and V4.1
// tokenizers prepare it: the tools go on the first system message (an empty
// one is added first when there is none), and a developer message is a user turn.
const char kDsBos[] = "<｜begin▁of▁sentence｜>";
const char kDsEos[] = "<｜end▁of▁sentence｜>";
const char kDsUser[] = "<｜User｜>";
const char kDsAssistant[] = "<｜Assistant｜>";
const char kDsSystem[] = "<｜System｜>";

// Google's canonical template (google/gemma-4-26B-A4B-it/chat_template.jinja)
// uses special string delimiters and bare keys recursively for calls and
// responses, not JSON or Python repr().

// What differs between DeepSeek V4's encoder (encoding/encoding_dsv4.py in
// deepseek-ai/DeepSeek-V4-Flash-0731 at 7872f01b1d1fe23eabc4c98b48bffcef5a386062)
// and V4.1's: the DSML tag names, V4.1's <｜System｜> turns and numeric effort.
struct DeepSeekDialect {
    const char * id;
    bool v41;
    // V4: vLLM's generic renderer joins text parts with "\n"; V4.1's
    // _normalize_messages and content blocks with "\n\n".
    const char * text_part_separator;
    const char * calls_open;
    const char * calls_close;
    const char * invoke_open;
    const char * invoke_close;
    const char * param_open;
    const char * param_close;
};
const DeepSeekDialect kDeepSeek4 = {
    "deepseek4/2", false, "\n",
    "<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>",
    "<｜DSML｜invoke name=\"", "</｜DSML｜invoke>",
    "<｜DSML｜parameter name=\"", "</｜DSML｜parameter>",
};
const DeepSeekDialect kDeepSeek41 = {
    "deepseek4.1/2", true, "\n\n",
    "<｜DSML｜ calls>", "</｜DSML｜ calls>",
    "<｜DSML｜ invoke name=\"", "</｜DSML｜ invoke>",
    "<｜DSML｜ parameter name=\"", "</｜DSML｜ parameter>",
};
// V4's REASONING_EFFORT_PROMPTS, at the start of the prompt in thinking mode.
const char kDs4EffortHigh[] =
    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
    "You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root "
    "cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial "
    "scenarios.\n"
    "Explicitly write out your entire deliberation process, documenting every intermediate step, considered "
    "alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n";
const char kDs4EffortMax[] =
    "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\n"
    "You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively "
    "decompose the problem into its most fundamental components, trace every causal chain to its root, and "
    "resolve the underlying cause rather than any surface symptom.\n"
    "Do not stop reasoning until you have independently verified the solution from multiple angles and are "
    "certain that no assumption remains unchecked and no error remains undiscovered.\n\n";

class DeepSeekCodec final : public ChatCodec {
public:
    explicit DeepSeekCodec(const DeepSeekDialect & dialect) : d(dialect), id_(dialect.id) {}
    const std::string & id() const override { return id_; }
    const char * text_part_separator() const override { return d.text_part_separator; }
    // The encoder puts the calls block after the content and "\n\n", even when the content is empty.
    std::vector<std::string> tool_call_openers() const override { return {std::string("\n\n") + d.calls_open}; }

    // DeepSeek's API takes low, high and max; xhigh is high, as its
    // OpenAI-compatible APIs read it. Lucebox's medium is high, x-high max.
    std::string effort_tier(const std::string & word) const override {
        return word == "xhigh" ? "high" : ChatCodec::effort_tier(word);
    }
    std::string template_effort(const std::string & tier) const override {
        if (tier == "medium") return "high";
        if (tier == "x-high") return "max";
        return tier;
    }
    // Thinking without an effort is high, as in vLLM and the V4.1 encoder.
    std::string default_effort() const override { return "high"; }
    // V4.1's encoder also takes an integer effort in [1, 100] (vLLM and SGLang pass it through).
    bool integer_effort() const override { return d.v41; }
    bool drop_thinking_kwarg() const override { return true; }
    std::vector<std::string> effort_tiers() const override { return {"low", "high", "max"}; }

    bool render(const ChatCodecInput & input, RenderedPrompt & out,
                std::string & error) const override;
    bool parse_tool_calls(const std::string & block, const nlohmann::json & tools,
                          ToolParseResult & out) const override;
    // `turn` is the assistant message as rendered where its thinking shows:
    // "REASONING</think>CONTENT", calls after "\n\n". Without "</think>" it
    // is read as a turn without thinking.
    bool parse_turn(const std::string & turn, const nlohmann::json & tools,
                    ChatMessage & out) const override;
    bool generated_turn(const std::string & rendered, const std::vector<int32_t> & prompt_tokens,
                        const std::vector<int32_t> & generated, const Tokenizer & tokenizer,
                        const nlohmann::json & tools, ChatMessage & message,
                        TurnMemory::Turn & turn) const override;

private:
    // parse_turn with the thinking closing at byte `close` of `turn`.
    bool parse_turn(const std::string & turn, size_t close, const nlohmann::json & tools,
                    ChatMessage & out) const;

    const DeepSeekDialect & d;
    std::string id_;
};


// encoding.py's REASONING_EFFORT_MAPPINGS (default "high"), or an integer 1-100.
int deepseek41_effort_budget(const std::string & effort) {
    if (effort.empty() || effort == "high") return 75;
    if (effort == "low") return 50;
    if (effort == "max") return 100;
    if (effort.size() <= 3 && effort.find_first_not_of("0123456789") == std::string::npos) {
        const int budget = std::stoi(effort);
        if (budget >= 1 && budget <= 100) return budget;
    }
    return -1;
}

// render_tools: the instructions in the dialect's tags, then each tool's
// function object on its own line in the client's key order.
std::string deepseek_tool_block(const DeepSeekDialect & d, const nlohmann::ordered_json & tools) {
    const std::string calls = d.calls_open, calls_end = d.calls_close;
    std::string out = "## Tools\n\nYou have access to a set of tools to help answer the user's question. "
                      "You can invoke tools by writing a \"" + calls + "\" block like the following:\n\n" +
                      calls + "\n" +
                      d.invoke_open + "$TOOL_NAME\">\n" +
                      d.param_open + "$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE" + d.param_close + "\n" +
                      "...\n" + d.invoke_close + "\n" +
                      d.invoke_open + "$TOOL_NAME2\">\n...\n" + d.invoke_close + "\n" +
                      calls_end + "\n\n"
                      "String parameters should be specified as is and set `string=\"true\"`. For all other types "
                      "(numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
                      "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning "
                      "inside <think>...</think> BEFORE any tool calls or final response.\n\n"
                      "Otherwise, output directly after </think> with tool calls or final response.\n\n"
                      "### Available Tool Schemas\n\n";
    bool first = true;
    for (const auto & tool : openai_tool_definitions(tools)) {
        if (!first) out += "\n";
        first = false;
        out += python_json_dumps(
            tool.is_object() && tool.contains("function") ? tool["function"] : tool);
    }
    out += "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
    return out;
}

// encode_arguments_to_dsml: one parameter line per argument, in the call's
// order; strings as they are, other values as JSON.
std::string deepseek_call(const DeepSeekDialect & d, const ChatToolCall & call) {
    nlohmann::ordered_json arguments = call.arguments;
    if (!arguments.is_object()) {
        // The reference tolerates JSON text, then wraps anything else.
        if (arguments.is_string()) {
            const auto parsed = nlohmann::ordered_json::parse(arguments.get<std::string>(), nullptr, false);
            if (!parsed.is_discarded() && parsed.is_object()) arguments = parsed;
        }
        if (!arguments.is_object()) arguments = {{"arguments", call.arguments}};
    }
    std::string out = std::string(d.invoke_open) + call.name + "\">\n";
    bool first = true;
    for (auto it = arguments.begin(); it != arguments.end(); ++it) {
        if (!first) out += "\n";
        first = false;
        const bool is_string = it.value().is_string();
        out += std::string(d.param_open) + it.key() + "\" string=\"" + (is_string ? "true" : "false") + "\">";
        out += is_string ? it.value().get<std::string>() : python_json_dumps(it.value());
        out += d.param_close;
    }
    return out + "\n" + d.invoke_close;
}

bool DeepSeekCodec::render(const ChatCodecInput & input, RenderedPrompt & out,
                             std::string & error) const {
    out = RenderedPrompt();
    // The turn markers are user-defined tokens in the V4 and V4.1 vocabularies: typed
    // in a message they stay text, as control tokens do.
    out.literal = {kDsUser, kDsAssistant, kDsSystem, "<｜latest_reminder｜>"};
    out.markup = {"<think>", "</think>", "<tool_result>", "</tool_result>"};
    if (!input.messages || input.messages->empty()) {
        error = "No messages provided.";
        return false;
    }
    // The effort line in thinking mode. V4: none for low; vLLM's default is high, as V4.1's encoder's.
    std::string effort_line;
    if (d.v41) {
        const int budget = deepseek41_effort_budget(input.reasoning_effort);
        if (budget < 0) {
            error = "Invalid reasoning effort " + input.reasoning_effort +
                    " for DeepSeek V4.1: low, high, max or an integer within [1, 100].";
            return false;
        }
        effort_line = "Reasoning Effort: " + std::to_string(budget) +
                      " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    } else if (input.reasoning_effort.empty() || input.reasoning_effort == "high") {
        effort_line = kDs4EffortHigh;
    } else if (input.reasoning_effort == "max") {
        effort_line = kDs4EffortMax;
    } else if (input.reasoning_effort != "low") {
        error = "Invalid reasoning effort " + input.reasoning_effort + " for DeepSeek V4: low, high or max.";
        return false;
    }

    // merge_tool_messages: tool results become blocks of a user message, and
    // consecutive user messages (results included) are one user turn.
    // `index`: the input message a block or turn renders (npos for the
    // empty system turn that holds the tools).
    struct Block {
        bool tool_result = false;
        std::string text;
        std::string call_id;
        size_t index = std::string::npos;
    };
    struct Turn {
        std::string role;
        const ChatMessage * message = nullptr;
        std::vector<Block> blocks;
        bool tools = false;
        size_t index = std::string::npos;
    };
    std::vector<Turn> turns;
    out.messages.assign(input.messages->size(), MessageLayout());
    for (size_t m = 0; m < input.messages->size(); ++m) {
        const ChatMessage & message = (*input.messages)[m];
        const bool tool = message.role == "tool";
        if (tool || message.role == "user" || message.role == "developer") {
            Block block{tool, message.content, message.tool_call_id, m};
            if (!turns.empty() && turns.back().role == "user") {
                turns.back().blocks.push_back(std::move(block));
            } else {
                turns.push_back({"user", &message, {std::move(block)}, false, m});
            }
        } else if (message.role == "system" || message.role == "assistant") {
            turns.push_back({message.role, &message, {}, false, m});
        } else {
            error = "Invalid role: " + message.role;
            return false;
        }
    }
    static const ChatMessage kEmptySystem{"system"};
    const bool has_tools = input.tools && input.tools->is_array() && !input.tools->empty();
    if (has_tools) {
        auto system = std::find_if(turns.begin(), turns.end(),
                                   [](const Turn & t) { return t.role == "system"; });
        if (system == turns.end()) system = turns.insert(turns.begin(), {"system", &kEmptySystem, {}, false});
        system->tools = true;
    }
    // sort_tool_results_by_call_order: a turn's results in the order of the
    // calls of the assistant turn before it.
    std::map<std::string, size_t> call_order;
    for (Turn & turn : turns) {
        if (turn.role == "assistant" && !turn.message->tool_calls.empty()) {
            call_order.clear();
            for (size_t c = 0; c < turn.message->tool_calls.size(); ++c) {
                const auto & id = turn.message->tool_calls[c].id;
                if (!id.empty()) call_order[id] = c;
            }
        } else if (turn.role == "user" && !call_order.empty()) {
            std::vector<Block> results;
            for (const Block & block : turn.blocks) {
                if (block.tool_result) results.push_back(block);
            }
            if (results.size() < 2) continue;
            const auto order = [&](const Block & b) {
                const auto it = call_order.find(b.call_id);
                return it == call_order.end() ? size_t(0) : it->second;
            };
            std::stable_sort(results.begin(), results.end(),
                             [&](const Block & a, const Block & b) { return order(a) < order(b); });
            size_t next = 0;
            for (Block & block : turn.blocks) {
                if (block.tool_result) block = results[next++];
            }
        }
    }
    // find_last_user_index: a user turn; V4.1 also counts a system message
    // after the first, and skips a user turn that holds only tool results.
    size_t last_user = std::string::npos;
    for (size_t i = turns.size(); i-- > 0;) {
        const Turn & turn = turns[i];
        const bool user = turn.role == "user" || (d.v41 && turn.role == "system" && i > 0);
        if (!user) continue;
        if (d.v41 && turn.role == "user" &&
            std::none_of(turn.blocks.begin(), turn.blocks.end(),
                         [](const Block & b) { return !b.tool_result; })) {
            continue;
        }
        last_user = i;
        break;
    }
    // With no user turn the reference's index is -1: every turn is after it.
    const auto after_last_user = [&](size_t i, bool or_at) {
        return last_user == std::string::npos || (or_at ? i >= last_user : i > last_user);
    };
    const bool thinking = input.enable_thinking;
    // Earlier thinking is dropped unless the request keeps it, and never
    // when the conversation declares tools.
    const bool drop_thinking = input.preserve_thinking != 1 && !has_tools;

    PromptWriter w(out);
    w.control(kDsBos);
    MessageLayout scratch;
    const auto layout_of = [&](size_t index) -> MessageLayout & {
        return index == std::string::npos ? scratch : out.messages[index];
    };
    for (size_t i = 0; i < turns.size(); ++i) {
        const Turn & turn = turns[i];
        const ChatMessage & message = *turn.message;
        // A first system turn holds the system marker and effort line before it.
        const size_t turn_begin = w.at();
        if (i == 0 && d.v41 && (thinking || turn.role == "system")) w.control(kDsSystem);
        if (i == 0 && thinking) w.text(effort_line);
        if (turn.role == "system") {
            MessageLayout & layout = layout_of(turn.index);
            layout.turn.begin = turn_begin;
            // V4 has no system marker: a later system message is its text in place.
            if (i > 0 && d.v41) w.control(kDsSystem);
            w.content(message.content, input.image_marker, layout.content);
            layout.turn.end = w.at();
            if (turn.tools) {
                // The tools' own system turn, when no system message has one, is theirs.
                out.tools.begin = turn.index == std::string::npos ? turn_begin : w.at();
                w.text("\n\n" + deepseek_tool_block(d, *input.tools));
                out.tools.end = w.at();
            }
        } else if (turn.role == "user") {
            // Each message is its own block of the merged user turn; the
            // first block's part holds the turn marker.
            const size_t marker = w.at();
            w.control(kDsUser);
            for (size_t b = 0; b < turn.blocks.size(); ++b) {
                if (b != 0) w.text("\n\n");
                const Block & block = turn.blocks[b];
                MessageLayout & layout = layout_of(block.index);
                layout.turn.begin = b == 0 ? marker : w.at();
                if (block.tool_result) w.text("<tool_result>");
                w.content(block.text, input.image_marker, layout.content);
                if (block.tool_result) w.text("</tool_result>");
                layout.turn.end = w.at();
            }
        } else {
            MessageLayout & layout = layout_of(turn.index);
            layout.turn.begin = w.at();
            const bool shows_thinking = thinking && (!drop_thinking || after_last_user(i, false));
            TurnMemory::Turn generated;
            if (message.tool_calls_replayed) {
                w.generated_text(message.content, layout.content);
            } else if (input.memory && input.memory->lookup(message, w.context(), generated) &&
                       generated.thinking == shows_thinking) {
                // The turn exactly as the model generated it.
                w.generated(generated, message.content, 0, generated.thinking, layout.content);
            } else {
                if (shows_thinking) {
                    w.data(message.reasoning_content);
                    w.text("</think>");
                }
                w.content(message.content, input.image_marker, layout.content);
                if (!message.tool_calls.empty()) {
                    std::string calls;
                    for (const auto & call : message.tool_calls) {
                        calls += (calls.empty() ? "" : "\n") + deepseek_call(d, call);
                    }
                    w.text(std::string("\n\n") + d.calls_open + "\n" + calls + "\n" + d.calls_close);
                }
            }
            w.control(kDsEos);
            layout.turn.end = w.at();
        }
        // The assistant header follows a user turn (or, V4.1, a later system
        // message) that an assistant turn, or the generation, follows. A
        // final assistant message (prefill) is closed and the generation
        // opens a new turn, as on the other codecs: the encoder would leave
        // the generation after its end-of-sentence.
        const bool last = i + 1 == turns.size();
        if (!last && turns[i + 1].role != "assistant") continue;
        if (last && !input.add_generation_prompt) continue;
        if (turn.role == "user" || (d.v41 && turn.role == "system" && i > 0) ||
            (last && turn.role == "assistant")) {
            w.control(kDsAssistant);
            w.text(thinking && (!drop_thinking || after_last_user(i, true)) ? "<think>" : "</think>");
        }
    }
    // The generated turn opens after the generation prompt's assistant header.
    if (input.add_generation_prompt) out.context = w.context();
    return true;
}

// The calls block from `pos`: "<｜DSML｜ calls>\n", invokes joined by "\n",
// each "<｜DSML｜ invoke name=\"NAME\">\n" + parameters joined by "\n" +
// "\n</｜DSML｜ invoke>", then "\n</｜DSML｜ calls>". Whitespace may follow.
// A value ends at the first close the next parameter or the end of the
// invoke follows; when that reading fails, a second one skips the closes
// inside an invoke the value quotes, as in parse_qwen_calls.
bool parse_deepseek_calls(const DeepSeekDialect & d, const std::string & text, size_t start,
                         const nlohmann::json & tools, std::vector<ChatToolCall> & calls) {
    const std::string invoke_end = std::string("\n") + d.invoke_close, next_param = std::string("\n") + d.param_open,
                      close = d.param_close;
    const auto read = [&](bool skip_quoted) {
        size_t pos = start;
        const auto at = [&](size_t p, const std::string & token) { return text.compare(p, token.size(), token) == 0; };
        const auto take = [&](const std::string & token) {
            if (!at(pos, token)) return false;
            pos += token.size();
            return true;
        };
        // An attribute value: the text up to the closing quote, on one line.
        const auto read_quoted = [&](std::string & value) {
            const size_t end = text.find('"', pos);
            if (end == std::string::npos || end == pos) return false;
            value = text.substr(pos, end - pos);
            if (value.find('\n') != std::string::npos) return false;
            pos = end + 1;
            return true;
        };
        calls.clear();
        if (!take(std::string(d.calls_open) + "\n")) return false;
        while (true) {
            ChatToolCall call;
            if (!take(d.invoke_open) || !read_quoted(call.name) || !take(">\n") ||
                !tool_declared(tools, call.name)) {
                return false;
            }
            call.arguments = nlohmann::ordered_json::object();
            for (bool first = true; !at(pos, invoke_end); first = false) {
                if (!first && !take("\n")) return false;
                std::string key, is_string;
                if (!take(d.param_open) || !read_quoted(key) || !take(" string=\"") ||
                    !read_quoted(is_string) || !take(">") || call.arguments.contains(key)) {
                    return false;
                }
                QuotedCall quoted(text, pos, d.invoke_open, d.invoke_close);
                const size_t end = raw_value_end(text, pos, close, next_param, invoke_end, skip_quoted ? &quoted : nullptr);
                if (end == std::string::npos) return false;
                const std::string value = text.substr(pos, end - pos);
                if (is_string == "true") {
                    call.arguments[key] = value;
                } else if (is_string == "false") {
                    const auto parsed = nlohmann::ordered_json::parse(value, nullptr, false);
                    if (parsed.is_discarded()) return false;
                    call.arguments[key] = parsed;
                } else {
                    return false;
                }
                pos = end + close.size();
            }
            if (!take(invoke_end)) return false;
            calls.push_back(std::move(call));
            if (take(std::string("\n") + d.calls_close)) break;
            if (!take("\n")) return false;
        }
        return python_strip(text.substr(pos)).empty();
    };
    if (read(false) || read(true)) return true;
    calls.clear();
    return false;
}

bool DeepSeekCodec::parse_tool_calls(const std::string & block, const nlohmann::json & tools,
                                       ToolParseResult & out) const {
    std::vector<ChatToolCall> calls;
    if (!parse_deepseek_calls(d, block, 0, tools, calls)) return false;
    out = {};
    for (auto & call : calls) {
        out.tool_calls.push_back({new_tool_call_id(), std::move(call.name), call.arguments.dump()});
    }
    return true;
}

bool DeepSeekCodec::parse_turn(const std::string & turn, const nlohmann::json & tools,
                                 ChatMessage & out) const {
    return parse_turn(turn, turn.find("</think>"), tools, out);
}

bool DeepSeekCodec::parse_turn(const std::string & turn, size_t close, const nlohmann::json & tools,
                                 ChatMessage & out) const {
    out = {};
    out.role = "assistant";
    std::string rest = turn;
    if (close != std::string::npos) {
        out.reasoning_content = turn.substr(0, close);
        rest = turn.substr(close + std::strlen("</think>"));
    }
    const size_t calls = rest.find(std::string("\n\n") + d.calls_open);
    out.content = rest.substr(0, calls);
    return calls == std::string::npos || parse_deepseek_calls(d, rest, calls + 2, tools, out.tool_calls);
}

bool DeepSeekCodec::generated_turn(const std::string & rendered, const std::vector<int32_t> & prompt_tokens,
                                     const std::vector<int32_t> & generated, const Tokenizer & tokenizer,
                                     const nlohmann::json & tools, ChatMessage & message,
                                     TurnMemory::Turn & turn) const {
    (void) prompt_tokens;
    // The generation prompt opened the thinking ("<think>") or closed it.
    const bool thinking = ends_with(rendered, "<｜Assistant｜><think>");
    if (!thinking && !ends_with(rendered, "<｜Assistant｜></think>")) return false;
    turn.tokens = generated;
    turn.text = tokenizer.decode(generated);
    turn.thinking = thinking;
    const size_t think_end = think_close_at(turn.text, turn.tokens, tokenizer);
    if (thinking && think_end == std::string::npos) return false;
    if (thinking) turn.think_end = think_end;
    if (!thinking) {
        // Read without thinking: "</think>" in the reply is content.
        message = {};
        message.role = "assistant";
        const size_t calls = turn.text.find(std::string("\n\n") + d.calls_open);
        message.content = turn.text.substr(0, calls);
        if (calls != std::string::npos &&
            !parse_deepseek_calls(d, turn.text, calls + 2, tools, message.tool_calls)) {
            return false;
        }
    } else if (!parse_turn(turn.text, think_end, tools, message)) {
        return false;
    }
    turn.reasoning = message.reasoning_content;
    return true;
}

// ─── Inkling 2 / Inkling 2 Mini Codec ────────────────────────────────────
// Reproduces the official Thinking Machines Lab Inkling 2 Mini GGUF Jinja
// template byte-for-byte:
//   - Tool declarations:
//       <|message_system|>tool_declare<|content_xml|>[...]<|end_message|>
//   - Thinking effort (emitted before the first non-system message):
//       <|message_system|><|content_text|>Thinking effort level: <num><|end_message|>
//   - Messages:
//       <|message_system|><|content_text|>...<|end_message|>
//       <|message_user|><|content_text|>...<|end_message|>
//       <|message_tool|><name><|content_text|>...<|end_message|>
//       <|message_model|><|content_thinking|>...<|end_message|>
//       <|message_model|><|content_text|>...<|end_message|>
//       <|message_model|><name><|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>
//       <|content_model_end_sampling|>
class Inkling2Codec final : public ChatCodec {
public:
    Inkling2Codec() : id_("inkling2/1") {}
    const std::string & id() const override { return id_; }
    std::vector<std::string> tool_call_openers() const override {
        return {"<|content_invoke_tool_json|>"};
    }
    std::string answer_header() const override { return "<|message_model|><|content_text|>"; }
    std::string call_header(const std::string & tool) const override { return "<|message_model|>" + tool; }
    std::string default_effort() const override { return "high"; }
    std::string template_effort(const std::string & tier) const override {
        if (!tier.empty() && (tier[0] >= '0' && tier[0] <= '9')) return tier;
        if (tier == "none") return "0";
        if (tier == "minimal") return "0.1";
        if (tier == "low") return "0.2";
        if (tier == "medium") return "0.7";
        if (tier == "x-high" || tier == "xhigh" || tier == "max") return "0.99";
        return "0.9";
    }

    bool render(const ChatCodecInput & input, RenderedPrompt & out,
                std::string & error) const override;
    bool parse_tool_calls(const std::string & block, const nlohmann::json & tools,
                          ToolParseResult & out) const override;
    bool parse_turn(const std::string & turn, const nlohmann::json & tools,
                    ChatMessage & out) const override;
    bool generated_turn(const std::string & rendered, const std::vector<int32_t> & prompt_tokens,
                        const std::vector<int32_t> & generated, const Tokenizer & tokenizer,
                        const nlohmann::json & tools, ChatMessage & message,
                        TurnMemory::Turn & turn) const override;

private:
    static bool tool_allowed_name(const nlohmann::json & tools, const std::string & name) {
        if (!tools.is_array() || tools.empty()) return true;
        if (name.empty()) return false;
        for (const auto & t : tools) {
            const std::string declared = tool_definition_name(t);
            if (!declared.empty() && declared == name) return true;
        }
        return false;
    }

    static bool parse_call_json(const std::string & json_str, const nlohmann::json & tools,
                                ChatToolCall & out_call) {
        const auto parsed = nlohmann::ordered_json::parse(json_str, nullptr, false);
        if (parsed.is_discarded() || !parsed.is_object()) return false;
        if (!parsed.contains("name") || !parsed["name"].is_string()) return false;
        const std::string name = parsed["name"].get<std::string>();
        if (name.empty() || !tool_allowed_name(tools, name)) return false;
        nlohmann::ordered_json args = nlohmann::ordered_json::object();
        if (parsed.contains("args")) {
            if (!parsed["args"].is_object()) return false;
            args = parsed["args"];
        } else if (parsed.contains("arguments")) {
            if (parsed["arguments"].is_object()) {
                args = parsed["arguments"];
            } else if (parsed["arguments"].is_string()) {
                const auto a = nlohmann::ordered_json::parse(
                    parsed["arguments"].get<std::string>(), nullptr, false);
                if (a.is_discarded() || !a.is_object()) return false;
                args = a;
            } else {
                return false;
            }
        }
        out_call = {};
        out_call.name = name;
        out_call.arguments = std::move(args);
        return true;
    }

    std::string id_;
};

bool Inkling2Codec::render(const ChatCodecInput & input, RenderedPrompt & out,
                           std::string & error) const {
    out = RenderedPrompt();
    if (!input.messages || input.messages->empty()) {
        error = "No messages provided.";
        return false;
    }
    const auto & messages = *input.messages;
    out.messages.assign(messages.size(), MessageLayout());
    out.literal = {
        "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>",
        "<|content_text|>", "<|content_thinking|>", "<|content_xml|>", "<|content_image|>",
        "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>", "<|content_tool_error|>",
        "<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>", "<|begin_of_text|>",
    };
    PromptWriter w(out);

    // 1. Tool declarations (sorted keys, compact JSON, matching official Jinja).
    if (input.tools && input.tools->is_array() && !input.tools->empty()) {
        nlohmann::json specs = nlohmann::json::array();
        for (const auto & tool : openai_tool_definitions(*input.tools)) {
            const auto * fn_ptr = tool_function_object(tool);
            if (!fn_ptr) continue;
            const auto & fn = *fn_ptr;
            nlohmann::json spec = nlohmann::json::object();
            spec["description"] = tool_json_string(fn, "description");
            spec["name"] = tool_json_string(fn, "name");
            if (fn.contains("parameters") && fn["parameters"].is_object()) {
                spec["parameters"] = nlohmann::json::parse(fn["parameters"].dump());
            } else {
                spec["parameters"] = nlohmann::json::object();
            }
            const std::string type = tool_json_string(tool, "type");
            spec["type"] = type.empty() ? std::string("function") : type;
            specs.push_back(std::move(spec));
        }
        out.tools.begin = w.at();
        w.control("<|message_system|>");
        w.text("tool_declare");
        w.control("<|content_xml|>");
        w.data(specs.dump());
        w.control("<|end_message|>");
        out.tools.end = w.at();
    }

    auto emit_effort = [&]() {
        const std::string eff = !input.enable_thinking
            ? std::string("0")
            : template_effort(input.reasoning_effort.empty() ? default_effort() : input.reasoning_effort);
        w.control("<|message_system|>");
        w.control("<|content_text|>");
        w.text("Thinking effort level: " + eff);
        w.control("<|end_message|>");
    };

    auto resolve_tool_name = [&](const ChatMessage & msg) -> std::string {
        if (!msg.tool_name.empty()) return msg.tool_name;
        if (!msg.tool_call_id.empty()) {
            for (const auto & prev : messages) {
                if (prev.role == "assistant") {
                    for (const auto & tc : prev.tool_calls) {
                        if (tc.id == msg.tool_call_id && !tc.name.empty()) return tc.name;
                    }
                }
            }
        }
        return {};
    };

    bool effort_emitted = false;
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto & msg = messages[i];
        const bool is_system = (msg.role == "system" || msg.role == "developer");
        if (!effort_emitted && !is_system) {
            emit_effort();
            effort_emitted = true;
        }

        auto & layout = out.messages[i];
        layout.turn.begin = w.at();

        if (is_system) {
            w.control("<|message_system|>");
            w.control("<|content_text|>");
            w.content(msg.content, input.image_marker, layout.content);
            w.control("<|end_message|>");
        } else if (msg.role == "user") {
            w.control("<|message_user|>");
            w.control("<|content_text|>");
            w.content(msg.content, input.image_marker, layout.content);
            w.control("<|end_message|>");
        } else if (msg.role == "tool") {
            w.control("<|message_tool|>");
            const std::string tname = resolve_tool_name(msg);
            if (!tname.empty()) w.data(tname);
            w.control("<|content_text|>");
            w.content(msg.content, input.image_marker, layout.content);
            w.control("<|end_message|>");
        } else if (msg.role == "assistant") {
            TurnMemory::Turn remembered;
            const bool hit = input.memory && input.memory->lookup(msg, w.context(), remembered);
            if (hit) {
                w.generated(remembered, msg.content, 0, true, layout.content);
            } else {
                if (!msg.reasoning_content.empty()) {
                    w.control("<|message_model|>");
                    w.control("<|content_thinking|>");
                    w.data(msg.reasoning_content);
                    w.control("<|end_message|>");
                }
                if (!msg.content.empty() || (msg.tool_calls.empty() && msg.reasoning_content.empty())) {
                    w.control("<|message_model|>");
                    w.control("<|content_text|>");
                    w.content(msg.content, input.image_marker, layout.content);
                    w.control("<|end_message|>");
                }
                for (const auto & tc : msg.tool_calls) {
                    if (tc.name.empty()) {
                        error = "tool call function name must be non-empty";
                        return false;
                    }
                    nlohmann::json sorted_args = nlohmann::json::object();
                    if (tc.arguments.is_object()) {
                        for (const auto & [k, v] : tc.arguments.items()) {
                            sorted_args[k] = nlohmann::json::parse(v.dump());
                        }
                    }
                    const std::string payload =
                        "{\"name\":" + nlohmann::json(tc.name).dump() +
                        ",\"args\":" + sorted_args.dump() + "}";
                    w.control("<|message_model|>");
                    w.data(tc.name);
                    w.control("<|content_invoke_tool_json|>");
                    w.data(payload);
                    w.control("<|end_message|>");
                }
            }
            w.control("<|content_model_end_sampling|>");
        } else {
            error = "Unknown message role: " + msg.role;
            return false;
        }
        layout.turn.end = w.at();
    }

    if (!effort_emitted) {
        emit_effort();
    }

    if (input.add_generation_prompt) {
        out.context = w.context();
    }
    return true;
}

bool Inkling2Codec::parse_tool_calls(const std::string & block, const nlohmann::json & tools,
                                     ToolParseResult & out) const {
    static const std::string kOpen = "<|content_invoke_tool_json|>";
    static const std::string kEnd  = "<|end_message|>";
    std::vector<ToolCall> calls;
    std::string cleaned;
    size_t pos = 0;
    while (pos < block.size()) {
        const size_t open = block.find(kOpen, pos);
        if (open == std::string::npos) {
            const std::string tail = python_strip(block.substr(pos));
            if (!tail.empty() && tail != kEnd) {
                if (!cleaned.empty()) cleaned += "\n";
                cleaned += tail;
            }
            break;
        }
        if (open > pos) {
            const std::string pre = python_strip(block.substr(pos, open - pos));
            // Ignore inter-call delimiters or model header prefixes.
            if (!pre.empty() && pre != kEnd && !starts_with(pre, "<|message_model|>")) {
                if (!cleaned.empty()) cleaned += "\n";
                cleaned += pre;
            }
        }
        const size_t body_start = open + kOpen.size();
        const size_t end_msg = block.find(kEnd, body_start);
        const size_t next_open = block.find(kOpen, body_start);
        size_t body_end = std::min(end_msg, next_open);
        if (body_end == std::string::npos) body_end = block.size();

        const std::string payload = python_strip(block.substr(body_start, body_end - body_start));
        ChatToolCall call;
        if (!parse_call_json(payload, tools, call)) return false;
        calls.push_back({new_tool_call_id(), std::move(call.name), call.arguments.dump()});

        if (end_msg != std::string::npos && end_msg == body_end) {
            pos = end_msg + kEnd.size();
        } else {
            pos = body_end;
        }
    }
    if (calls.empty()) return false;
    out = {};
    out.tool_calls = std::move(calls);
    out.cleaned_text = std::move(cleaned);
    return true;
}

bool Inkling2Codec::parse_turn(const std::string & turn, const nlohmann::json & tools,
                               ChatMessage & out) const {
    static const std::string kModel  = "<|message_model|>";
    static const std::string kThink  = "<|content_thinking|>";
    static const std::string kText   = "<|content_text|>";
    static const std::string kTool   = "<|content_invoke_tool_json|>";
    static const std::string kEnd    = "<|end_message|>";
    static const std::string kEos    = "<|content_model_end_sampling|>";

    out = {};
    out.role = "assistant";
    size_t pos = 0;
    bool parsed_any = false;
    while (pos < turn.size()) {
        if (turn.compare(pos, kEos.size(), kEos) == 0) {
            pos += kEos.size();
            continue;
        }
        if (turn.compare(pos, kModel.size(), kModel) != 0) {
            // Skip stray whitespace between messages; reject arbitrary garbage.
            if (turn[pos] == ' ' || turn[pos] == '\n' || turn[pos] == '\r' || turn[pos] == '\t') {
                ++pos;
                continue;
            }
            return false;
        }
        pos += kModel.size();

        const size_t p_think = turn.find(kThink, pos);
        const size_t p_text  = turn.find(kText, pos);
        const size_t p_tool  = turn.find(kTool, pos);
        const size_t p_end_h = turn.find(kEnd, pos);
        const size_t p_next  = std::min({p_think, p_text, p_tool});
        if (p_next == std::string::npos || (p_end_h != std::string::npos && p_end_h < p_next)) {
            return false;
        }
        const size_t kind = (p_next == p_think) ? 0 : (p_next == p_text ? 1 : 2);
        const size_t tag_len = (kind == 0) ? kThink.size() : (kind == 1 ? kText.size() : kTool.size());
        const size_t body_start = p_next + tag_len;
        const size_t body_end = turn.find(kEnd, body_start);
        const std::string body = (body_end == std::string::npos)
            ? turn.substr(body_start)
            : turn.substr(body_start, body_end - body_start);

        if (kind == 0) {
            if (!out.reasoning_content.empty()) out.reasoning_content += "\n";
            out.reasoning_content += body;
        } else if (kind == 1) {
            out.content += body;
        } else {
            ChatToolCall call;
            if (!parse_call_json(python_strip(body), tools, call)) return false;
            call.id = new_tool_call_id();
            out.tool_calls.push_back(std::move(call));
        }
        parsed_any = true;
        if (body_end == std::string::npos) break;
        pos = body_end + kEnd.size();
    }
    return parsed_any;
}

bool Inkling2Codec::generated_turn(const std::string & rendered, const std::vector<int32_t> & prompt_tokens,
                                   const std::vector<int32_t> & generated, const Tokenizer & tokenizer,
                                   const nlohmann::json & tools, ChatMessage & message,
                                   TurnMemory::Turn & turn) const {
    (void) rendered;
    (void) prompt_tokens;
    if (generated.empty()) return false;
    turn.tokens = generated;
    turn.text = tokenizer.decode(generated);
    if (!parse_turn(turn.text, tools, message)) return false;
    turn.thinking = !message.reasoning_content.empty();
    turn.reasoning = message.reasoning_content;
    return true;
}

// ─── NemoChonk (Mistral 5 Nano / Flash) Codec ────────────────────────────
// Reproduces the Mistral chat template generated by mistral-common for the
// v15 Tekken tokenizer (model_settings_builder: reasoning_effort in
// low/high/max, default high). The GGUF's embedded Jinja template predates
// tools; this codec renders the complete format, including
// [AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS], [TOOL_CALLS]name[ARGS]{json},
// [TOOL_RESULTS]...[/TOOL_RESULTS] and the [THINK]/[/THINK] reasoning
// boundaries.
struct MistralCall {
    std::string id;
    std::string name;
    std::string raw_args;
    nlohmann::ordered_json args;
};

bool mistral_json_object_end(const std::string & text, size_t start, size_t & end) {
    if (start >= text.size() || text[start] != '{') return false;
    int depth = 0;
    bool in_string = false, escape = false;
    for (size_t i = start; i < text.size(); ++i) {
        const char c = text[i];
        if (in_string) {
            if (escape) escape = false;
            else if (c == '\\') escape = true;
            else if (c == '"') in_string = false;
            continue;
        }
        if (c == '"') in_string = true;
        else if (c == '{') ++depth;
        else if (c == '}') {
            if (--depth == 0) { end = i + 1; return true; }
        }
    }
    return false;
}

// Parse the v11+ Mistral format: `[TOOL_CALLS]name[ARGS]{json}` repeated,
// with an optional `name[CALL_ID]id[ARGS]{json}` spelling. Between calls only
// whitespace may follow. Calls naming an undeclared tool are collected in
// `undeclared`; `calls` holds the declared ones in generation order.
bool parse_mistral_calls(const std::string & text, size_t start, const nlohmann::json & tools,
                         std::vector<MistralCall> & calls, std::vector<std::string> & undeclared) {
    static const std::string kCalls = "[TOOL_CALLS]";
    static const std::string kArgs = "[ARGS]";
    static const std::string kCallId = "[CALL_ID]";
    calls.clear();
    const auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    size_t pos = start;
    while (pos < text.size() && is_ws(text[pos])) ++pos;
    if (text.compare(pos, kCalls.size(), kCalls) != 0) return false;
    while (true) {
        if (text.compare(pos, kCalls.size(), kCalls) != 0) return false;
        pos += kCalls.size();
        const size_t name_end = [&]() -> size_t {
            const size_t a = text.find(kArgs, pos);
            const size_t c = text.find(kCallId, pos);
            if (a == std::string::npos) return c;
            if (c == std::string::npos) return a;
            return (std::min)(a, c);
        }();
        if (name_end == std::string::npos) return false;
        MistralCall call;
        call.name = python_strip(text.substr(pos, name_end - pos));
        if (call.name.empty() || call.name.size() > 64) return false;
        for (char c : call.name) {
            if (is_ws(c) || c == '[' || c == ']') return false;
        }
        pos = name_end;
        if (text.compare(pos, kCallId.size(), kCallId) == 0) {
            pos += kCallId.size();
            const size_t args_at = text.find(kArgs, pos);
            if (args_at == std::string::npos) return false;
            call.id = python_strip(text.substr(pos, args_at - pos));
            pos = args_at;
        }
        if (text.compare(pos, kArgs.size(), kArgs) != 0) return false;
        pos += kArgs.size();
        while (pos < text.size() && is_ws(text[pos])) ++pos;
        size_t json_end = 0;
        if (!mistral_json_object_end(text, pos, json_end)) return false;
        call.raw_args = text.substr(pos, json_end - pos);
        const auto parsed = nlohmann::ordered_json::parse(call.raw_args, nullptr, false);
        if (parsed.is_discarded() || !parsed.is_object()) return false;
        call.args = parsed;
        if (!is_tool_allowed(tools, call.name)) {
            if (std::find(undeclared.begin(), undeclared.end(), call.name) == undeclared.end()) {
                undeclared.push_back(call.name);
            }
        } else {
            calls.push_back(std::move(call));
        }
        pos = json_end;
        while (pos < text.size() && is_ws(text[pos])) ++pos;
        if (pos >= text.size()) return true;
    }
}

class NemochonkCodec final : public ChatCodec {
public:
    const std::string & id() const override {
        static const std::string kId = "nemochonk/1";
        return kId;
    }
    std::vector<std::string> tool_call_openers() const override { return {"[TOOL_CALLS]"}; }
    // The upstream model settings accept low/high/max (default high).
    std::string template_effort(const std::string & tier) const override {
        if (tier == "low" || tier == "minimal" || tier == "medium") return "low";
        if (tier == "x-high" || tier == "xhigh" || tier == "max") return "max";
        return "high";
    }
    std::string default_effort() const override { return "high"; }
    bool off_disables_thinking() const override { return true; }
    bool supports_disabling_thinking() const override { return false; }
    std::vector<std::string> effort_tiers() const override { return {"low", "high", "max"}; }

    bool render(const ChatCodecInput & input, RenderedPrompt & out,
                std::string & error) const override;
    bool parse_tool_calls(const std::string & block, const nlohmann::json & tools,
                          ToolParseResult & out) const override;
    bool parse_turn(const std::string & turn, const nlohmann::json & tools,
                    ChatMessage & out) const override;
    bool generated_turn(const std::string & rendered, const std::vector<int32_t> & prompt_tokens,
                        const std::vector<int32_t> & generated, const Tokenizer & tokenizer,
                        const nlohmann::json & tools, ChatMessage & message,
                        TurnMemory::Turn & turn) const override;
};

bool NemochonkCodec::render(const ChatCodecInput & input, RenderedPrompt & out,
                            std::string & error) const {
    out = RenderedPrompt();
    if (!input.messages || input.messages->empty()) {
        error = "No messages provided.";
        return false;
    }
    const auto & messages = *input.messages;
    out.messages.assign(messages.size(), MessageLayout());
    out.markup = {"[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]",
                  "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
                  "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
                  "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[IMG]", "[IMG_BREAK]", "[IMG_END]"};

    std::string effort;
    if (!input.enable_thinking) {
        // Mistral 5's [MODEL_SETTINGS] only accepts low/high/max; honor
        // explicitly disabled thinking with the lowest effort tier instead of
        // silently upgrading an empty normalized effort to "high".
        effort = "low";
    } else {
        effort = input.reasoning_effort;
        if (effort.empty()) effort = "high";
        if (effort == "minimal" || effort == "medium") effort = "low";
        if (effort == "x-high" || effort == "xhigh") effort = "max";
        if (effort != "low" && effort != "high" && effort != "max") {
            error = "reasoning_effort must be one of \"low\", \"high\", \"max\"";
            return false;
        }
    }

    struct Group {
        std::string role;
        std::vector<size_t> ids;
    };
    std::vector<Group> groups;
    const auto role_of = [&](size_t i) -> std::string {
        const std::string & r = messages[i].role;
        if (r == "developer") return "system";
        if (r == "function") return "tool";
        return r;
    };
    for (size_t i = 0; i < messages.size(); ++i) {
        const std::string role = role_of(i);
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            error = "Only user, assistant, system and tool roles are supported, got '" + role + "'.";
            return false;
        }
        if (!groups.empty() && groups.back().role == role && role != "system" && role != "tool") {
            groups.back().ids.push_back(i);
        } else {
            groups.push_back({role, {i}});
        }
    }
    if (groups.front().role != "user" && groups.front().role != "system") {
        error = "Conversation must start with a user or system message, got '" +
                groups.front().role + "'.";
        return false;
    }
    for (size_t i = 1; i < groups.size(); ++i) {
        const std::string & prev = groups[i - 1].role;
        const std::string & cur = groups[i].role;
        const bool ok = prev == "system" ? (cur == "user" || cur == "assistant" || cur == "system")
                      : prev == "user" ? (cur == "assistant" || cur == "system" || cur == "user")
                      : prev == "assistant" ? (cur == "assistant" || cur == "user" || cur == "tool")
                      : (cur == "assistant" || cur == "tool" || cur == "user");
        if (!ok) {
            error = "Unexpected role '" + cur + "' after role '" + prev + "'.";
            return false;
        }
    }

    const bool has_tools = input.tools && input.tools->is_array() && !input.tools->empty();
    std::string tools_json;
    if (has_tools) tools_json = python_json_dumps(openai_tool_definitions(*input.tools));

    PromptWriter w(out);
    w.control("<s>");
    bool tools_emitted = false;
    auto emit_tools_and_settings = [&]() {
        if (tools_emitted) return;
        if (has_tools) {
            out.tools.begin = w.at();
            w.control("[AVAILABLE_TOOLS]");
            w.data(tools_json);
            w.control("[/AVAILABLE_TOOLS]");
            out.tools.end = w.at();
        }
        w.control("[MODEL_SETTINGS]");
        w.data("{\"reasoning_effort\": \"" + effort + "\"}");
        w.control("[/MODEL_SETTINGS]");
        tools_emitted = true;
    };
    for (const Group & group : groups) {
        if (group.role == "system") {
            for (size_t idx : group.ids) {
                const ChatMessage & msg = messages[idx];
                MessageLayout & layout = out.messages[idx];
                layout.turn.begin = w.at();
                w.control("[SYSTEM_PROMPT]");
                layout.content.begin = w.at();
                w.data(msg.content);
                layout.content.end = w.at();
                w.control("[/SYSTEM_PROMPT]");
                layout.turn.end = w.at();
            }
        } else if (group.role == "user") {
            emit_tools_and_settings();
            const size_t inst_begin = w.at();
            w.control("[INST]");
            for (size_t j = 0; j < group.ids.size(); ++j) {
                const size_t idx = group.ids[j];
                const ChatMessage & msg = messages[idx];
                MessageLayout & layout = out.messages[idx];
                layout.turn.begin = j == 0 ? inst_begin : w.at();
                if (j > 0) w.text("\n\n");
                w.content(msg.content, input.image_marker, layout.content);
            }
            w.control("[/INST]");
            const size_t inst_end = w.at();
            for (size_t idx : group.ids) out.messages[idx].turn.end = inst_end;
        } else if (group.role == "assistant") {
            emit_tools_and_settings();
            bool nonempty = false;
            for (size_t idx : group.ids) {
                const ChatMessage & msg = messages[idx];
                if (!msg.content.empty() || !msg.tool_calls.empty() || !msg.reasoning_content.empty()) {
                    nonempty = true;
                }
            }
            if (!nonempty) {
                error = "Assistant message must have a string or a list of chunks in content or a list of tool calls.";
                return false;
            }
            bool replayed = false;
            if (group.ids.size() == 1 && input.memory) {
                const ChatMessage & msg = messages[group.ids[0]];
                TurnMemory::Turn generated;
                if (input.memory->lookup(msg, w.context(), generated)) {
                    MessageLayout & layout = out.messages[group.ids[0]];
                    layout.turn.begin = w.at();
                    w.generated(generated, msg.content, 0, generated.thinking, layout.content);
                    w.control("</s>");
                    layout.turn.end = w.at();
                    replayed = true;
                }
            }
            if (!replayed) {
                const size_t group_begin = w.at();
                auto emit_call = [&](const ChatToolCall & call) {
                    w.control("[TOOL_CALLS]");
                    w.data(call.name);
                    w.control("[ARGS]");
                    std::string args;
                    if (call.arguments.is_string()) {
                        args = call.arguments.get<std::string>();
                        if (args.empty()) args = "{}";
                    } else {
                        args = python_json_dumps(call.arguments);
                    }
                    w.data(args);
                };
                if (group.ids.size() == 1 && messages[group.ids[0]].tool_calls_replayed) {
                    const ChatMessage & msg = messages[group.ids[0]];
                    MessageLayout & layout = out.messages[group.ids[0]];
                    layout.turn.begin = group_begin;
                    w.generated_text(msg.content, layout.content);
                    w.control("</s>");
                    layout.turn.end = w.at();
                } else if (group.ids.size() == 1) {
                    const size_t idx = group.ids[0];
                    const ChatMessage & msg = messages[idx];
                    MessageLayout & layout = out.messages[idx];
                    layout.turn.begin = group_begin;
                    if (!msg.reasoning_content.empty()) {
                        w.control("[THINK]");
                        w.data(msg.reasoning_content);
                        w.control("[/THINK]");
                    }
                    layout.content.begin = w.at();
                    w.data(msg.content);
                    layout.content.end = w.at();
                    for (const ChatToolCall & call : msg.tool_calls) emit_call(call);
                    w.control("</s>");
                    layout.turn.end = w.at();
                } else {
                    // The template aggregates consecutive assistant messages: top-level
                    // reasoning becomes a leading thinking chunk, non-empty text chunks
                    // are joined with \n\n around non-text chunks, and all tool calls
                    // follow. Track each message's own rendered content span.
                    struct TextPart { size_t idx; std::string text; };
                    struct Chunk {
                        bool thinking = false;
                        std::string thinking_text;
                        std::vector<TextPart> parts;
                    };
                    std::vector<Chunk> chunks;
                    std::vector<TextPart> text_parts;
                    std::vector<const ChatMessage *> group_msgs;
                    const auto flush_text = [&]() {
                        if (text_parts.empty()) return;
                        Chunk c;
                        c.thinking = false;
                        c.parts = std::move(text_parts);
                        chunks.push_back(std::move(c));
                        text_parts.clear();
                    };
                    for (size_t idx : group.ids) {
                        const ChatMessage & msg = messages[idx];
                        group_msgs.push_back(&msg);
                        MessageLayout & layout = out.messages[idx];
                        layout.turn.begin = group_begin;
                        if (!msg.reasoning_content.empty()) {
                            flush_text();
                            Chunk c;
                            c.thinking = true;
                            c.thinking_text = msg.reasoning_content;
                            chunks.push_back(std::move(c));
                            if (!msg.content.empty()) text_parts.push_back({idx, msg.content});
                        } else if (!msg.content.empty()) {
                            text_parts.push_back({idx, msg.content});
                        }
                    }
                    flush_text();
                    for (const Chunk & chunk : chunks) {
                        if (chunk.thinking) {
                            w.control("[THINK]");
                            w.data(chunk.thinking_text);
                            w.control("[/THINK]");
                        } else {
                            for (size_t k = 0; k < chunk.parts.size(); ++k) {
                                if (k) w.data("\n\n");
                                MessageLayout & layout = out.messages[chunk.parts[k].idx];
                                layout.content.begin = w.at();
                                w.data(chunk.parts[k].text);
                                layout.content.end = w.at();
                            }
                        }
                    }
                    for (const ChatMessage * msg : group_msgs) {
                        for (const ChatToolCall & call : msg->tool_calls) emit_call(call);
                    }
                    w.control("</s>");
                    const size_t group_end = w.at();
                    for (size_t idx : group.ids) {
                        out.messages[idx].turn.end = group_end;
                    }
                }
            }
        } else if (group.role == "tool") {
            emit_tools_and_settings();
            for (size_t idx : group.ids) {
                const ChatMessage & msg = messages[idx];
                MessageLayout & layout = out.messages[idx];
                layout.turn.begin = w.at();
                w.control("[TOOL_RESULTS]");
                w.content(msg.content, input.image_marker, layout.content);
                w.control("[/TOOL_RESULTS]");
                layout.turn.end = w.at();
            }
        }
    }
    emit_tools_and_settings();
    if (input.add_generation_prompt) out.context = w.context();
    return true;
}

bool NemochonkCodec::parse_tool_calls(const std::string & block, const nlohmann::json & tools,
                                      ToolParseResult & out) const {
    std::vector<MistralCall> calls;
    std::vector<std::string> undeclared;
    if (!parse_mistral_calls(block, 0, tools, calls, undeclared)) return false;
    out = {};
    for (MistralCall & call : calls) {
        out.tool_calls.push_back({call.id.empty() ? new_tool_call_id() : call.id,
                                  std::move(call.name), std::move(call.raw_args)});
    }
    out.undeclared_tools = std::move(undeclared);
    return !out.tool_calls.empty() || !out.undeclared_tools.empty();
}

bool NemochonkCodec::parse_turn(const std::string & turn, const nlohmann::json & tools,
                                ChatMessage & out) const {
    out = {};
    out.role = "assistant";
    std::string rest = turn;
    if (starts_with(rest, "[THINK]")) {
        const size_t close = rest.find("[/THINK]", std::strlen("[THINK]"));
        if (close == std::string::npos) return false;
        out.reasoning_content = rest.substr(std::strlen("[THINK]"),
                                            close - std::strlen("[THINK]"));
        rest = rest.substr(close + std::strlen("[/THINK]"));
    }
    const size_t call_at = has_declared_tool(tools) ? rest.find("[TOOL_CALLS]") : std::string::npos;
    out.content = call_at == std::string::npos ? rest : rest.substr(0, call_at);
    if (call_at == std::string::npos) return true;
    std::vector<MistralCall> calls;
    std::vector<std::string> undeclared;
    if (!parse_mistral_calls(rest, call_at, tools, calls, undeclared)) return false;
    if (!undeclared.empty()) return false;
    for (MistralCall & call : calls) {
        ChatToolCall out_call;
        out_call.id = call.id.empty() ? new_tool_call_id() : call.id;
        out_call.name = std::move(call.name);
        out_call.arguments = std::move(call.args);
        out.tool_calls.push_back(std::move(out_call));
    }
    return true;
}

bool NemochonkCodec::generated_turn(const std::string & rendered,
                                    const std::vector<int32_t> & prompt_tokens,
                                    const std::vector<int32_t> & generated,
                                    const Tokenizer & tokenizer, const nlohmann::json & tools,
                                    ChatMessage & message, TurnMemory::Turn & turn) const {
    (void) rendered;
    (void) prompt_tokens;
    if (generated.empty()) return false;
    turn.tokens = generated;
    turn.text = tokenizer.decode(generated);
    message = {};
    message.role = "assistant";

    const int32_t think_open_id = tokenizer.token_to_id("[THINK]");
    const int32_t think_close_id = tokenizer.token_to_id("[/THINK]");
    const bool think_by_token =
        think_open_id >= 0 && tokenizer.is_added_token(think_open_id) &&
        think_close_id >= 0 && tokenizer.is_added_token(think_close_id);

    size_t content_from = 0;
    auto scan_start = generated.begin();
    if (think_by_token) {
        turn.thinking = (generated.front() == think_open_id);
        if (turn.thinking) {
            const auto close_it = std::find(generated.begin() + 1, generated.end(), think_close_id);
            if (close_it == generated.end()) return false;
            const size_t open_len = std::strlen("[THINK]");
            const size_t close_pos = tokenizer.decode(
                std::vector<int32_t>(generated.begin(), close_it)).size();
            if (close_pos < open_len || close_pos > turn.text.size()) return false;
            turn.think_end = close_pos;
            message.reasoning_content = turn.text.substr(open_len, close_pos - open_len);
            content_from = close_pos + std::strlen("[/THINK]");
            scan_start = close_it + 1;
        }
    } else if (starts_with(turn.text, "[THINK]")) {
        const size_t open_len = std::strlen("[THINK]");
        const size_t close_pos = turn.text.find("[/THINK]", open_len);
        if (close_pos == std::string::npos) return false;
        turn.thinking = true;
        turn.think_end = close_pos;
        message.reasoning_content = turn.text.substr(open_len, close_pos - open_len);
        content_from = close_pos + std::strlen("[/THINK]");
    }

    const std::string rest = content_from <= turn.text.size()
        ? turn.text.substr(content_from) : std::string();
    size_t call_rel = std::string::npos;
    if (has_declared_tool(tools)) {
        const int32_t tc_id = tokenizer.token_to_id("[TOOL_CALLS]");
        if (tc_id >= 0 && tokenizer.is_added_token(tc_id)) {
            const auto tc_it = std::find(scan_start, generated.end(), tc_id);
            if (tc_it != generated.end()) {
                call_rel = tokenizer.decode(std::vector<int32_t>(scan_start, tc_it)).size();
            }
        } else {
            call_rel = rest.find("[TOOL_CALLS]");
        }
    }

    if (call_rel != std::string::npos && call_rel > rest.size()) return false;
    message.content = call_rel == std::string::npos ? rest : rest.substr(0, call_rel);
    if (call_rel != std::string::npos) {
        std::vector<MistralCall> calls;
        std::vector<std::string> undeclared;
        if (!parse_mistral_calls(rest, call_rel, tools, calls, undeclared)) return false;
        if (!undeclared.empty()) return false;
        for (MistralCall & call : calls) {
            ChatToolCall out_call;
            out_call.id = call.id.empty() ? new_tool_call_id() : call.id;
            out_call.name = std::move(call.name);
            out_call.arguments = std::move(call.args);
            message.tool_calls.push_back(std::move(out_call));
        }
    }

    if (message.content.empty() && message.tool_calls.empty() &&
        message.reasoning_content.empty()) {
        return false;
    }
    turn.reasoning = message.reasoning_content;
    return true;
}

}  // namespace

int32_t think_close_token(const Tokenizer & tokenizer) {
    const int32_t id = tokenizer.token_to_id("</think>");
    return id >= 0 && tokenizer.is_added_token(id) ? id : -1;
}

std::string lucebox_effort_tier(const std::string & word) {
    if (word == "minimal" || word == "low") return "low";
    if (word == "medium") return "medium";
    if (word == "xhigh" || word == "x-high") return "x-high";
    if (word == "max") return "max";
    return "high";
}

std::string ChatCodec::effort_tier(const std::string & word) const { return lucebox_effort_tier(word); }

namespace {

// Muse Glimmer 1.5 template (models/muse-glimmer-1.5-30b/chat_template.jinja).
const char kMuseSystemPreamble[] =
    "You are an open source large language model trained by Meta Superintelligence Labs";

// Escape caller text while preserving the server's image marker verbatim.
std::string muse_escape_keep_marker(const std::string & text, const std::string & marker);

// The template's esc(): neutralize control sequences in caller text.
std::string muse_escape(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        if (text.compare(i, 2, "<|") == 0) { out += "< |"; i += 2; }
        else if (text.compare(i, 7, "<image>") == 0) { out += "< image>"; i += 7; }
        else if (text.compare(i, 8, "<video>") == 0) { out += "< video>"; i += 8; }
        else { out.push_back(text[i]); ++i; }
    }
    return out;
}

std::string muse_escape_keep_marker(const std::string & text, const std::string & marker) {
    if (marker.empty()) return muse_escape(text);
    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    for (size_t found; (found = text.find(marker, pos)) != std::string::npos;
         pos = found + marker.size()) {
        out += muse_escape(text.substr(pos, found - pos));
        out += marker;
    }
    out += muse_escape(text.substr(pos));
    return out;
}

std::string muse_esc_header(const std::string & text) {
    std::string out = muse_escape(text);
    for (char & c : out) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    return out;
}

std::string muse_esc_attr(const std::string & text) {
    std::string out = muse_esc_header(text);
    auto replace_all = [&out](const std::string & from, const std::string & to) {
        size_t pos = 0;
        while ((pos = out.find(from, pos)) != std::string::npos) {
            out.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    replace_all("&", "&amp;");
    replace_all("\"", "&quot;");
    replace_all("'", "&#39;");
    replace_all("<", "&lt;");
    replace_all(">", "&gt;");
    return out;
}

std::string muse_unescape_attr(const std::string & text) {
    std::string out = text;
    auto replace_all = [&out](const std::string & from, const std::string & to) {
        size_t pos = 0;
        while ((pos = out.find(from, pos)) != std::string::npos) {
            out.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    replace_all("&lt;", "<");
    replace_all("&gt;", ">");
    replace_all("&quot;", "\"");
    replace_all("&#39;", "'");
    replace_all("&amp;", "&");
    return out;
}

std::string muse_current_date() {
    std::time_t now = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &now);
#else
    gmtime_r(&now, &tm);
#endif
    char buf[16] = {};
    std::strftime(buf, sizeof(buf), "%Y-%m-%d", &tm);
    return buf;
}

std::string muse_effort_strength(const ChatCodecInput & input) {
    // Template map: low=8, medium=32, high=256, xhigh=512 (default xhigh).
    if (!input.enable_thinking) return "0";
    const std::string & e = input.reasoning_effort;
    if (e.empty() || e == "x-high" || e == "xhigh" || e == "max") return "512";
    if (e == "low" || e == "minimal") return "8";
    if (e == "medium") return "32";
    if (e == "high") return "256";
    return "512";
}

std::string muse_fn_line(const std::string & name, const nlohmann::ordered_json & fn, bool deferred) {
    std::string desc = tool_json_string(fn, "description");
    nlohmann::ordered_json p = nlohmann::ordered_json::object();
    if (fn.contains("parameters") && fn["parameters"].is_object()) p = fn["parameters"];
    std::string line = "\n{\"name\": " + muse_escape(python_json_dumps(name));
    if (deferred) {
        desc += (desc.empty() ? "" : " ") + std::string("[deferred: use tool_search to load full schema]");
        line += ", \"description\": " + muse_escape(python_json_dumps(desc)) + ", \"defer_loading\": true}";
        return line;
    }
    if (p.empty()) {
        p = nlohmann::ordered_json::object();
        p["type"] = "object";
        p["properties"] = nlohmann::ordered_json::object();
    }
    if (p.is_object() && !p.contains("additionalProperties")) p["additionalProperties"] = false;
    line += ", \"description\": " + muse_escape(python_json_dumps(desc));
    line += ", \"parameters\": " + muse_escape(python_json_dumps(p)) + "}";
    return line;
}

std::string muse_render_tool_defs(const nlohmann::ordered_json & tools) {
    std::string meta, fns;
    bool loose = false;
    for (const auto & tool : openai_tool_definitions(tools)) {
        const std::string type = tool_json_string(tool, "type");
        if (type == "namespace") {
            const std::string ns = tool_json_string(tool, "name");
            const std::string desc = tool_json_string(tool, "description");
            meta += "\n{\"name\": " + muse_escape(python_json_dumps(ns)) +
                    ", \"description\": " + muse_escape(python_json_dumps(desc)) + "}";
            if (tool.contains("tools") && tool["tools"].is_array()) {
                for (const auto & member : tool["tools"]) {
                    const auto * fn = tool_function_object(member);
                    if (!fn) continue;
                    fns += muse_fn_line(ns + "." + tool_json_string(*fn, "name"), *fn, false);
                }
            }
            continue;
        }
        const auto * fn = tool_function_object(tool);
        if (!fn) continue;
        if (!loose) {
            meta += "\n{\"name\": \"\", \"description\": \"\"}";
            loose = true;
        }
        bool deferred = false;
        if (fn->contains("defer_loading") && (*fn)["defer_loading"].is_boolean()) {
            deferred = (*fn)["defer_loading"].get<bool>();
        }
        fns += muse_fn_line(tool_json_string(*fn, "name"), *fn, deferred);
    }
    return std::string(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n"
        "// Tool metadata") + meta + "\n// Function schemas" + fns +
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
}

std::string muse_valid_recipients(const nlohmann::ordered_json & tools) {
    std::string out =
        "Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    const bool has_tools = tools.is_array() && !tools.empty();
    std::vector<std::string> names;
    if (has_tools) {
        bool got_plain = false;
        for (const auto & tool : openai_tool_definitions(tools)) {
            const std::string type = tool_json_string(tool, "type");
            if (type == "namespace") {
                names.push_back(tool_json_string(tool, "name") + ".*");
            } else if (!got_plain) {
                const auto * fn = tool_function_object(tool);
                if (!fn) continue;
                got_plain = true;
                names.push_back(std::string("[func_name] (e.g., ") + tool_json_string(*fn, "name") + ")");
            }
        }
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n";
    std::vector<std::string> recipients = {"\"self\"", "\"commentary\""};
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    for (const auto & n : names) recipients.push_back("\"" + muse_esc_header(n) + "\"");
    recipients.push_back("\"user\"");
    out += "# Valid recipients: ";
    for (size_t i = 0; i < recipients.size(); ++i) {
        if (i) out += ", ";
        out += recipients[i];
    }
    out += ".";
    return out;
}

std::string muse_render_atem(const ChatToolCall & call) {
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + muse_esc_attr(call.name) + "\">\n";
    if (call.arguments.is_object()) {
        for (auto it = call.arguments.begin(); it != call.arguments.end(); ++it) {
            out += "<atem:parameter name=\"" + muse_esc_attr(it.key()) + "\">";
            const auto & v = it.value();
            if (v.is_boolean()) out += v.get<bool>() ? "true" : "false";
            else if (v.is_null()) out += "null";
            else if (v.is_string()) out += muse_escape(v.get<std::string>());
            else if (v.is_object() || v.is_array()) out += muse_escape(python_json_dumps(v));
            else out += v.dump();
            out += "</atem:parameter>\n";
        }
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

class MuseGlimmerCodec final : public ChatCodec {
public:
    MuseGlimmerCodec() : id_("muse-glimmer/2") {}
    const std::string & id() const override { return id_; }

    std::vector<std::string> tool_call_openers() const override {
        return {"<atem:function_calls>"};
    }
    // The generation prompt ends in "<|start|>assistant".
    std::string answer_header() const override { return " to=user<|message|>"; }
    std::string call_header(const std::string & tool) const override {
        return " to=" + muse_esc_header(tool) + "<|message|>";
    }

    bool render(const ChatCodecInput & input, RenderedPrompt & out,
                std::string & error) const override;
    bool parse_tool_calls(const std::string & block, const nlohmann::json & tools,
                          ToolParseResult & out) const override;
    bool parse_turn(const std::string & turn, const nlohmann::json & tools,
                    ChatMessage & out) const override;
    bool generated_turn(const std::string & rendered, const std::vector<int32_t> & prompt_tokens,
                        const std::vector<int32_t> & generated, const Tokenizer & tokenizer,
                        const nlohmann::json & tools, ChatMessage & message,
                        TurnMemory::Turn & turn) const override;

private:
    std::string id_;
};

bool MuseGlimmerCodec::render(const ChatCodecInput & input, RenderedPrompt & out,
                              std::string & error) const {
    out = RenderedPrompt();
    if (!input.messages || input.messages->empty()) {
        error = "No messages provided.";
        return false;
    }
    const auto & messages = *input.messages;
    out.messages.assign(messages.size(), MessageLayout());
    out.literal = {
        "<|start|>", "<|message|>", "<|eot|>", "<|eom|>",
        "<|begin_of_text|>", "<|endoftext|>",
    };
    PromptWriter w(out);

    w.control("<|begin_of_text|>");
    w.control("<|start|>");
    w.text("system");
    w.control("<|message|>");

    size_t first_rest = 0;
    bool has_instructions = false;
    std::string instructions;
    if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
        first_rest = 1;
        has_instructions = true;
        instructions = muse_escape(messages[0].content);
        auto replace_all = [&instructions](const std::string & from, const std::string & to) {
            size_t pos = 0;
            while ((pos = instructions.find(from, pos)) != std::string::npos) {
                instructions.replace(pos, from.size(), to);
                pos += to.size();
            }
        };
        // The template normalizes "Reasoning effort" to "Reasoning strength".
        replace_all("Reasoning effort", "Reasoning strength");
        replace_all("Reasoning Effort", "Reasoning Strength");
        replace_all("reasoning effort", "reasoning strength");
        replace_all("REASONING EFFORT", "REASONING STRENGTH");
        out.messages[0].turn.begin = 0;
    }

    const bool has_tools = input.tools && input.tools->is_array() && !input.tools->empty();
    nlohmann::ordered_json tools_value = nlohmann::ordered_json::array();
    if (has_tools) tools_value = *input.tools;

    bool first_part = true;
    const auto part_sep = [&]() {
        if (!first_part) w.text("\n\n");
        first_part = false;
    };

    part_sep();
    w.text(kMuseSystemPreamble);
    part_sep();
    w.text("Knowledge cutoff: 2026-02-28.");
    part_sep();
    w.text("Current date: " + muse_current_date() + ".");
    if (has_instructions) {
        part_sep();
        out.messages[0].content.begin = w.at();
        w.data(instructions);
        out.messages[0].content.end = w.at();
    }
    if (has_tools) {
        part_sep();
        out.tools.begin = w.at();
        w.text(muse_render_tool_defs(tools_value));
        out.tools.end = w.at();
    }

    std::string lowered = instructions;
    std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lowered.find("reasoning strength:") == std::string::npos) {
        part_sep();
        w.text("Reasoning strength: " + muse_effort_strength(input) + ".");
    }
    part_sep();
    w.text(muse_valid_recipients(tools_value));
    w.control("<|eot|>");
    if (has_instructions) out.messages[0].turn.end = w.at();

    const auto resolve_tool_name = [&](const ChatMessage & msg) -> std::string {
        if (!msg.tool_name.empty()) return msg.tool_name;
        if (!msg.tool_call_id.empty()) {
            for (const auto & prev : messages) {
                if (prev.role != "assistant") continue;
                for (const auto & tc : prev.tool_calls) {
                    if (tc.id == msg.tool_call_id && !tc.name.empty()) return tc.name;
                }
            }
        }
        return {};
    };

    for (size_t i = first_rest; i < messages.size(); ++i) {
        const ChatMessage & msg = messages[i];
        auto & layout = out.messages[i];
        layout.turn.begin = w.at();
        const std::string next_role = (i + 1 < messages.size()) ? messages[i + 1].role : std::string();
        const bool same_role_next = next_role == msg.role;

        if (msg.role == "system" || msg.role == "developer") {
            w.control("<|start|>");
            w.text(msg.role);
            w.control("<|message|>");
            w.content(muse_escape_keep_marker(msg.content, input.image_marker), input.image_marker, layout.content);
            w.control("<|eot|>");
        } else if (msg.role == "user") {
            w.control("<|start|>");
            w.text("user");
            w.control("<|message|>");
            w.content(muse_escape_keep_marker(msg.content, input.image_marker), input.image_marker, layout.content);
            w.control("<|eot|>");
        } else if (msg.role == "tool") {
            const std::string tname = resolve_tool_name(msg);
            if (tname.empty()) {
                error = "tool message has no name and no matching tool_call_id";
                return false;
            }
            const std::string safe_name = muse_esc_header(tname);
            w.control("<|start|>");
            w.text("tool " + safe_name);
            w.control("<|message|>");
            w.text("<tool_output name=\"" + muse_esc_attr(tname) + "\">\n");
            w.content(muse_escape_keep_marker(msg.content, input.image_marker), input.image_marker, layout.content);
            w.text("\n</tool_output>");
            w.control("<|eot|>");
        } else if (msg.role == "assistant") {
            const std::string reasoning = muse_escape(msg.reasoning_content);
            const std::string body = muse_escape_keep_marker(msg.content, input.image_marker);
            if (!reasoning.empty()) {
                w.control("<|start|>");
                w.text("assistant to=self");
                w.control("<|message|>");
                w.data(reasoning);
                w.control("<|eom|>");
            }
            if (!msg.tool_calls.empty()) {
                if (!body.empty()) {
                    w.control("<|start|>");
                    w.text("assistant to=commentary");
                    w.control("<|message|>");
                    layout.content.begin = w.at();
                    w.content(body, input.image_marker, layout.content);
                    w.control("<|eom|>");
                }
                for (size_t c = 0; c < msg.tool_calls.size(); ++c) {
                    const auto & tc = msg.tool_calls[c];
                    if (tc.name.empty()) {
                        error = "tool call function name must be non-empty";
                        return false;
                    }
                    w.control("<|start|>");
                    w.text("assistant to=" + muse_esc_header(tc.name));
                    w.control("<|message|>");
                    w.data(muse_render_atem(tc));
                    if (c + 1 == msg.tool_calls.size()) {
                        w.control(same_role_next ? "<|eom|>" : "<|eot|>");
                    } else {
                        w.control("<|eom|>");
                    }
                }
            } else if (!body.empty() || reasoning.empty()) {
                w.control("<|start|>");
                w.text("assistant to=user");
                w.control("<|message|>");
                layout.content.begin = w.at();
                w.content(body, input.image_marker, layout.content);
                w.control("<|eot|>");
            }
        } else {
            error = "Unsupported message role: " + msg.role;
            return false;
        }
        layout.turn.end = w.at();
    }

    if (input.add_generation_prompt) {
        w.control("<|start|>");
        w.text("assistant");
        out.context = w.context();
    }
    return true;
}

bool MuseGlimmerCodec::parse_tool_calls(const std::string & block,
                                        const nlohmann::json & tools,
                                        ToolParseResult & out) const {
    static const std::string kOpen = "<atem:function_calls>";
    static const std::string kClose = "</atem:function_calls>";
    static const std::string kInvokeOpen = "<atem:invoke";
    static const std::string kInvokeClose = "</atem:invoke>";
    static const std::string kParamOpen = "<atem:parameter";
    static const std::string kParamClose = "</atem:parameter>";

    auto trim = [](const std::string & s) {
        size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return std::string();
        size_t b = s.find_last_not_of(" \t\r\n");
        return s.substr(a, b - a + 1);
    };
    auto attr_value = [&](const std::string & tag, const std::string & name) -> std::string {
        const std::string needle = name + "=";
        size_t p = tag.find(needle);
        if (p == std::string::npos) return {};
        p += needle.size();
        while (p < tag.size() && (tag[p] == ' ' || tag[p] == '\t')) ++p;
        if (p >= tag.size() || (tag[p] != '"' && tag[p] != '\'')) return {};
        const char quote = tag[p++];
        size_t e = tag.find(quote, p);
        if (e == std::string::npos) return {};
        return muse_unescape_attr(tag.substr(p, e - p));
    };

    std::vector<ToolCall> calls;
    std::vector<std::string> undeclared;
    std::string cleaned;
    size_t pos = 0;
    bool found_block = false;
    while (pos < block.size()) {
        const size_t open = block.find(kOpen, pos);
        if (open == std::string::npos) {
            std::string tail = trim(block.substr(pos));
            // A repetition-guarded repeat can leave a truncated opener such as
            // "<atem:function_calls" after the last complete block. It is
            // model syntax, not user-visible content, so drop it.
            if (tail.rfind("<atem:", 0) == 0 || tail.rfind("<atem", 0) == 0)
                tail.clear();
            if (!tail.empty()) {
                if (!cleaned.empty()) cleaned += "\n";
                cleaned += tail;
            }
            break;
        }
        if (open > pos) {
            const std::string pre = trim(block.substr(pos, open - pos));
            if (!pre.empty()) {
                if (!cleaned.empty()) cleaned += "\n";
                cleaned += pre;
            }
        }
        const size_t close = block.find(kClose, open + kOpen.size());
        if (close == std::string::npos) {
            // A repeated/truncated call after one complete block (the Muse
            // repetition guard can cut the second call mid-opener): keep the
            // complete calls and drop the trailing fragment instead of
            // letting it leak into content via the heuristic fallback.
            if (!calls.empty()) break;
            return false;
        }
        found_block = true;
        size_t ipos = open + kOpen.size();
        while (ipos < close) {
            const size_t invoke = block.find(kInvokeOpen, ipos);
            if (invoke == std::string::npos || invoke >= close) break;
            const size_t tag_end = block.find('>', invoke + kInvokeOpen.size());
            if (tag_end == std::string::npos || tag_end >= close) return false;
            const std::string open_tag = block.substr(invoke, tag_end - invoke + 1);
            const std::string name = attr_value(open_tag, "name");
            if (name.empty()) return false;
            const size_t invoke_end = block.find(kInvokeClose, tag_end + 1);
            if (invoke_end == std::string::npos || invoke_end > close) return false;
            const bool declared = is_tool_allowed(tools, name);
            const nlohmann::json props = tool_parameter_properties(tools, name);
            nlohmann::ordered_json args = nlohmann::ordered_json::object();
            size_t ppos = tag_end + 1;
            while (ppos < invoke_end) {
                const size_t param = block.find(kParamOpen, ppos);
                if (param == std::string::npos || param >= invoke_end) break;
                const size_t ptag_end = block.find('>', param + kParamOpen.size());
                if (ptag_end == std::string::npos || ptag_end >= invoke_end) return false;
                const std::string ptag = block.substr(param, ptag_end - param + 1);
                const std::string pname = attr_value(ptag, "name");
                if (pname.empty()) return false;
                const size_t value_start = ptag_end + 1;
                const size_t value_end = block.find(kParamClose, value_start);
                if (value_end == std::string::npos || value_end > invoke_end) return false;
                const std::string value = block.substr(value_start, value_end - value_start);
                const nlohmann::json coerced = coerce_tool_param_value(value, pname, props, false);
                args[pname] = nlohmann::ordered_json::parse(coerced.dump());
                ppos = value_end + kParamClose.size();
            }
            if (declared) {
                calls.push_back({new_tool_call_id(), name, args.dump()});
            } else {
                undeclared.push_back(name);
            }
            ipos = invoke_end + kInvokeClose.size();
        }
        pos = close + kClose.size();
    }
    if (!found_block) return false;
    if (calls.empty() && undeclared.empty()) return false;
    out = {};
    out.cleaned_text = std::move(cleaned);
    out.tool_calls = std::move(calls);
    out.undeclared_tools = std::move(undeclared);
    return true;
}

bool MuseGlimmerCodec::parse_turn(const std::string & turn,
                                  const nlohmann::json & tools,
                                  ChatMessage & out) const {
    static const std::string kMsg = "<|message|>";
    static const std::string kStart = "<|start|>";
    static const std::string kEom = "<|eom|>";
    static const std::string kEot = "<|eot|>";
    auto trim = [](const std::string & s) {
        size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return std::string();
        size_t b = s.find_last_not_of(" \t\r\n");
        return s.substr(a, b - a + 1);
    };

    out = {};
    out.role = "assistant";
    size_t pos = 0;
    size_t chunks = 0;
    while (pos < turn.size()) {
        while (pos < turn.size() && (turn[pos] == ' ' || turn[pos] == '\n' ||
                                     turn[pos] == '\r' || turn[pos] == '\t')) ++pos;
        if (pos >= turn.size()) break;
        if (turn.compare(pos, kStart.size(), kStart) == 0) {
            pos += kStart.size();
            continue;
        }
        if (turn.compare(pos, 9, "assistant") == 0) {
            // The prompt already ends with <|start|>assistant; a replayed turn
            // may begin right after it or include it.
            pos += 9;
            continue;
        }
        if (turn.compare(pos, 3, "to=") != 0) {
            if (chunks == 0) {
                out.content = trim(turn.substr(pos));
                return !out.content.empty();
            }
            return false;
        }
        const size_t hdr_start = pos + 3;
        const size_t msg_pos = turn.find(kMsg, hdr_start);
        if (msg_pos == std::string::npos) return false;
        const std::string recipient = trim(turn.substr(hdr_start, msg_pos - hdr_start));
        if (recipient.empty()) return false;
        const size_t body_start = msg_pos + kMsg.size();
        size_t body_end = turn.size();
        size_t end_len = 0;
        for (const std::string * marker : {&kEom, &kEot, &kStart}) {
            const size_t at = turn.find(*marker, body_start);
            if (at != std::string::npos &&
                (at < body_end || (at == body_end && marker != &kStart))) {
                body_end = at;
                end_len = marker->size();
            }
        }
        const std::string body = turn.substr(body_start, body_end - body_start);
        if (recipient == "self") {
            if (!out.reasoning_content.empty()) out.reasoning_content += "\n";
            out.reasoning_content += body;
        } else if (recipient == "commentary" || recipient == "user") {
            out.content += body;
        } else {
            ToolParseResult parsed;
            if (!parse_tool_calls(body, tools, parsed)) return false;
            for (const auto & tc : parsed.tool_calls) {
                ChatToolCall call;
                call.id = tc.id;
                call.name = tc.name;
                call.arguments = nlohmann::ordered_json::parse(tc.arguments, nullptr, false);
                if (call.arguments.is_discarded()) call.arguments = nlohmann::ordered_json::object();
                out.tool_calls.push_back(std::move(call));
            }
            if (out.tool_calls.empty()) return false;
        }
        ++chunks;
        pos = body_end + end_len;
    }
    return chunks > 0;
}

bool MuseGlimmerCodec::generated_turn(const std::string & rendered,
                                      const std::vector<int32_t> & prompt_tokens,
                                      const std::vector<int32_t> & generated,
                                      const Tokenizer & tokenizer,
                                      const nlohmann::json & tools,
                                      ChatMessage & message,
                                      TurnMemory::Turn & turn) const {
    (void)rendered;
    (void)prompt_tokens;
    if (generated.empty()) return false;
    std::string text;
    for (int32_t id : generated) text += tokenizer.token_text(id);
    if (text.empty()) return false;
    if (!parse_turn(text, tools, message)) return false;
    turn.context = rendered;
    turn.text = text;
    turn.tokens = generated;
    turn.thinking = !message.reasoning_content.empty();
    turn.reasoning = message.reasoning_content;
    return true;
}

}  // namespace

std::unique_ptr<ChatCodec> make_chat_codec(const std::string & name) {
    if (name == "qwen4") return std::make_unique<Qwen4Codec>();
    if (name == "qwen3.8") return std::make_unique<QwenCodec>(QwenVersion::k38);
    if (name == "qwen3.6") return std::make_unique<QwenCodec>(QwenVersion::k36);
    if (name == "qwen3.5") return std::make_unique<QwenCodec>(QwenVersion::k35);
    if (name == "deepseek4") return std::make_unique<DeepSeekCodec>(kDeepSeek4);
    if (name == "deepseek4.1") return std::make_unique<DeepSeekCodec>(kDeepSeek41);
    if (name == "inkling2") return std::make_unique<Inkling2Codec>();
    if (name == "muse-glimmer") return std::make_unique<MuseGlimmerCodec>();
    if (name == "nemochonk") return std::make_unique<NemochonkCodec>();
    return nullptr;
}

std::string default_chat_codec_for_arch(const std::string & arch) {
    if (arch == "deepseek41") return "deepseek4.1";
    if (arch == "deepseek4") return "deepseek4";
    if (arch == "qwen4exp") return "qwen3.8";
    if (arch == "inkling2_loop" || arch == "inkling2") return "inkling2";
    if (arch == "muse_glimmer" || arch == "muse-glimmer") return "muse-glimmer";
    if (arch == "nemochonk") return "nemochonk";
    // Qwen3.5 27B and 35B-A3B; the Qwen3.6 and Qwen3.8 27B cards name their own codec.
    if (arch == "qwen35" || arch == "qwen35moe") return "qwen3.5";
    return {};
}

const std::vector<std::string> & chat_codec_names() {
    static const std::vector<std::string> kNames = {"qwen4", "qwen3.8", "qwen3.6", "qwen3.5", "deepseek4.1", "deepseek4", "inkling2", "muse-glimmer", "nemochonk"};
    return kNames;
}

}  // namespace luce::common
