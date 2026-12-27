#include "common/kv/chat_boundaries.h"

#include <utility>

namespace luce::common {

// ─── Chat marker resolution ────────────────────────────────────────────

bool resolve_chat_markers(const Tokenizer & tok, ChatMarkers & out) {
    out.role_starts_delimit = false;
    out.cut_before_end = false;
    out.cut_after_end = false;
    // DeepSeek V4 uses full-width punctuation in its control tokens. Require
    // each marker to encode as its exact vocabulary token so an unrelated BPE
    // tokenizer cannot be misclassified merely because it can spell the text.
    const auto exact_control_token = [&tok](const char * marker) -> int32_t {
        const int32_t id = tok.token_to_id(marker);
        if (id < 0) return -1;
        const auto encoded = tok.encode(marker);
        return encoded.size() == 1 && encoded[0] == id ? id : -1;
    };
    const int32_t ds_bos = exact_control_token("<｜begin▁of▁sentence｜>");
    const int32_t ds_eos = exact_control_token("<｜end▁of▁sentence｜>");
    const int32_t ds_user = exact_control_token("<｜User｜>");
    const int32_t ds_assistant = exact_control_token("<｜Assistant｜>");
    if (ds_bos >= 0 && ds_eos >= 0 && ds_user >= 0 && ds_assistant >= 0) {
        out.family = "deepseek";
        out.sys_role_prefix = {ds_bos};
        out.end_msg_seqs = {{ds_eos}};
        out.next_role_starts = {{ds_user}, {ds_assistant}};
        out.role_starts_delimit = true;
        return true;
    }

    // Try Qwen family: <|im_end|> and <|im_start|> should be single tokens.
    auto im_end = tok.encode("<|im_end|>");
    auto im_start = tok.encode("<|im_start|>");
    if (im_end.size() == 1 && im_start.size() == 1) {
        auto sys = tok.encode("system");
        out.family = "qwen";
        out.sys_role_prefix = {im_start[0]};
        if (sys.size() == 1) out.sys_role_prefix.push_back(sys[0]);
        out.end_msg_seqs = {{im_end[0]}};
        out.next_role_starts = {{im_start[0]}};
        return true;
    }

    // Try Gemma family: <|turn> (start) and <turn|> (end) are single tokens.
    auto turn_start = tok.encode("<|turn>");
    auto turn_end   = tok.encode("<turn|>");
    if (turn_start.size() == 1 && turn_end.size() == 1) {
        out.family = "gemma";
        out.sys_role_prefix = {turn_start[0]};
        out.end_msg_seqs = {{turn_end[0]}};
        out.next_role_starts = {{turn_start[0]}};
        return true;
    }

    // Try Inkling 2 family: explicit role and end-of-message control tokens.
    // Checked before Laguna (whose XML markers match any BPE tokenizer) and
    // matched via exact vocabulary tokens so unrelated tokenizers cannot hit.
    const int32_t ink_sys  = exact_control_token("<|message_system|>");
    const int32_t ink_usr  = exact_control_token("<|message_user|>");
    const int32_t ink_mdl  = exact_control_token("<|message_model|>");
    const int32_t ink_tool = exact_control_token("<|message_tool|>");
    const int32_t ink_end  = exact_control_token("<|end_message|>");
    if (ink_sys >= 0 && ink_usr >= 0 && ink_mdl >= 0 && ink_tool >= 0 && ink_end >= 0) {
        out.family = "inkling2";
        out.sys_role_prefix = {ink_sys};
        out.end_msg_seqs = {{ink_end}};
        out.next_role_starts = {{ink_usr}, {ink_mdl}, {ink_sys}, {ink_tool}};
        out.cut_before_end = true;
        return true;
    }

    // Try Muse Glimmer: <|start|> opens each role/sub-message, <|eot|> /
    // <|eom|> close it. Checked before Laguna, whose XML text encodes under
    // any BPE tokenizer and would otherwise claim this vocabulary.
    const int32_t muse_start = exact_control_token("<|start|>");
    const int32_t muse_eot = exact_control_token("<|eot|>");
    const int32_t muse_eom = exact_control_token("<|eom|>");
    if (muse_start >= 0 && muse_eot >= 0 && muse_eom >= 0) {
        out.family = "muse";
        out.sys_role_prefix = {muse_start};
        out.end_msg_seqs = {{muse_eot}, {muse_eom}};
        out.next_role_starts = {{muse_start}};
        return true;
    }

    // Try Mistral 5 / NemoChonk family: control tokens delimit system,
    // tools, model settings, user, assistant and tool turns. Cut after each
    // closing marker so the next turn can reuse the full preceding prefix.
    const int32_t mis_sys = exact_control_token("[SYSTEM_PROMPT]");
    const int32_t mis_end_sys = exact_control_token("[/SYSTEM_PROMPT]");
    const int32_t mis_inst = exact_control_token("[INST]");
    const int32_t mis_end_inst = exact_control_token("[/INST]");
    const int32_t mis_eos = exact_control_token("</s>");
    const int32_t mis_tool = exact_control_token("[TOOL_RESULTS]");
    const int32_t mis_end_tool = exact_control_token("[/TOOL_RESULTS]");
    if (mis_sys >= 0 && mis_end_sys >= 0 && mis_inst >= 0 &&
        mis_end_inst >= 0 && mis_eos >= 0 && mis_tool >= 0 &&
        mis_end_tool >= 0) {
        const int32_t mis_avail = exact_control_token("[AVAILABLE_TOOLS]");
        const int32_t mis_end_avail = exact_control_token("[/AVAILABLE_TOOLS]");
        const int32_t mis_settings = exact_control_token("[MODEL_SETTINGS]");
        const int32_t mis_end_settings = exact_control_token("[/MODEL_SETTINGS]");
        out.family = "mistral";
        out.sys_role_prefix = {mis_sys};
        out.end_msg_seqs = {{mis_end_sys}, {mis_end_inst}, {mis_eos}, {mis_end_tool}};
        if (mis_end_avail >= 0) out.end_msg_seqs.push_back({mis_end_avail});
        if (mis_end_settings >= 0) out.end_msg_seqs.push_back({mis_end_settings});
        out.next_role_starts = {{mis_sys}, {mis_inst}, {mis_tool}};
        if (mis_avail >= 0) out.next_role_starts.push_back({mis_avail});
        if (mis_settings >= 0) out.next_role_starts.push_back({mis_settings});
        out.cut_after_end = true;
        return true;
    }

    // Try Laguna family: XML-style markers.
    auto start_sys = tok.encode("<system>");
    auto end_sys   = tok.encode("</system>");
    auto start_usr = tok.encode("<user>");
    auto end_usr   = tok.encode("</user>");
    auto start_ast = tok.encode("<assistant>");
    auto end_ast   = tok.encode("</assistant>");
    if (!start_sys.empty() && !end_sys.empty() && !start_usr.empty() &&
        !end_usr.empty() && !start_ast.empty() && !end_ast.empty()) {
        out.family = "laguna";
        out.sys_role_prefix = start_sys;
        out.end_msg_seqs = {end_sys, end_usr, end_ast};
        out.next_role_starts = {start_usr, start_ast, start_sys};
        return true;
    }

    return false;
}

// ─── Boundary detection ─────────────────────────────────────────────────

static bool seq_at(const std::vector<int32_t> & ids, int idx,
                   const std::vector<int32_t> & seq) {
    if (idx < 0 || idx + (int)seq.size() > (int)ids.size()) return false;
    for (int k = 0; k < (int)seq.size(); k++) {
        if (ids[idx + k] != seq[k]) return false;
    }
    return true;
}

static int find_first_seq(const std::vector<int32_t> & ids,
                          const std::vector<int32_t> & seq, int start = 0) {
    if (seq.empty()) return -1;
    int n = (int)ids.size(), m = (int)seq.size();
    for (int i = start; i + m <= n; i++) {
        if (ids[i] == seq[0] && seq_at(ids, i, seq)) return i;
    }
    return -1;
}

// Single forward scan returning the earliest position >= `start` matching any
// sequence in `seqs` (linear in the remaining prompt instead of rescanning to
// EOF for every marker that never recurs, such as [/SYSTEM_PROMPT]).
static std::pair<int, int> find_first_seq_any(
        const std::vector<int32_t> & ids,
        const std::vector<std::vector<int32_t>> & seqs, int start = 0) {
    const int n = (int) ids.size();
    for (int i = start < 0 ? 0 : start; i < n; ++i) {
        const int32_t tok = ids[(size_t) i];
        for (const auto & s : seqs) {
            if (!s.empty() && tok == s[0] && seq_at(ids, i, s)) {
                return {i, (int) s.size()};
            }
        }
    }
    return {-1, 0};
}

std::vector<int> find_all_boundaries(const std::vector<int32_t> & ids,
                                     const ChatMarkers & markers) {
    std::vector<int> out;
    // Boundaries normally start after the system role prefix. A prompt with
    // no system message (common for API clients) still has role boundaries,
    // so start from the first role marker instead of caching nothing. Take
    // whichever comes first: a system prefix quoted inside a later message
    // (literal ChatML in content) must not displace the real leading role.
    const auto first_start = find_first_seq_any(ids, markers.next_role_starts);
    int start_idx = find_first_seq(ids, markers.sys_role_prefix);
    int start_len = (int)markers.sys_role_prefix.size();
    if (first_start.first >= 0 &&
        (start_idx < 0 || first_start.first < start_idx)) {
        start_idx = first_start.first;
        start_len = first_start.second;
    }
    if (start_idx < 0 || start_len <= 0) return out;

    int cursor = start_idx + start_len;
    if (markers.cut_after_end) {
        while (true) {
            const auto [end_idx, end_len] =
                find_first_seq_any(ids, markers.end_msg_seqs, cursor);
            if (end_idx < 0) break;
            cursor = end_idx + end_len;
            out.push_back(cursor);
        }
        return out;
    }
    if (markers.role_starts_delimit) {
        // Each role marker opens a message and closes the previous one, so
        // the cut after every marker is a reusable prefix: the system text
        // before the first user marker, each completed turn, and the
        // generation prompt itself. A marker quoted inside message content
        // adds a candidate cut too; cuts are reuse hints and exact token
        // matching decides every restore, so that costs at most a snapshot
        // taken at a less useful place.
        while (true) {
            const auto [idx, len] =
                find_first_seq_any(ids, markers.next_role_starts, cursor);
            if (idx < 0) break;
            cursor = idx + len;
            out.push_back(cursor);
        }
        return out;
    }
    int stray_skips = 0;
    while (true) {
        auto [end_idx, end_len] = find_first_seq_any(ids, markers.end_msg_seqs, cursor);
        if (end_idx < 0) break;
        int after_end = end_idx + end_len;

        int next_match = -1, next_len = 0;
        for (int skip = 0; skip < 5; skip++) {
            int probe = after_end + skip;
            for (const auto & s : markers.next_role_starts) {
                if (seq_at(ids, probe, s)) {
                    next_match = probe;
                    next_len = (int)s.size();
                    goto found;
                }
            }
        }
        found:
        if (next_match < 0) {
            // Stray end-of-message marker with no following role start — chatml
            // tokens embedded in message content (file dumps, terminal output,
            // model-echoed markers). Skip this marker and keep scanning instead
            // of truncating the whole boundary list. A lone stray previously cut
            // the walk off here, hiding every real boundary after it; that pinned
            // the inline-snapshot deepen target (second-to-last boundary) at the
            // already-restored prefix length, so no snapshot was ever deepened and
            // every turn re-prefilled the entire tail. Guard against pathological
            // input (or a marker-family mismatch) by capping consecutive strays.
            if (++stray_skips > 8192) break;
            cursor = after_end;
            continue;
        }
        int boundary = markers.cut_before_end ? end_idx : (next_match + next_len);
        out.push_back(boundary);
        cursor = next_match + next_len;
        stray_skips = 0;
    }
    return out;
}

}  // namespace luce::common
