// Model card resolution. See model_card.h and docs/specs/thinking-budget.md §3.

#include "model_card.h"
#include "common/model_capabilities.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#if defined(_WIN32)
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#include <sys/stat.h>
#endif

namespace luce::common {

using json = nlohmann::json;

namespace fs = std::filesystem;

// ── Helpers ─────────────────────────────────────────────────────────────

std::string normalize_model_card_stem(const std::string & general_name) {
    std::string out;
    out.reserve(general_name.size());
    for (char c : general_name) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc == ' ' || uc == '\t' || uc == '_') {
            out.push_back('-');
        } else if (uc >= 'A' && uc <= 'Z') {
            out.push_back(static_cast<char>(uc - 'A' + 'a'));
        } else if ((uc >= 'a' && uc <= 'z') ||
                   (uc >= '0' && uc <= '9') ||
                   uc == '.' || uc == '-') {
            out.push_back(static_cast<char>(uc));
        }
        // else: silently drop punctuation
    }
    return out;
}

static bool file_exists(const std::string & path) {
    std::error_code ec;
    return fs::is_regular_file(path, ec);
}

static std::string self_bin_dir() {
#if defined(_WIN32)
    char buf[MAX_PATH];
    DWORD n = GetModuleFileNameA(nullptr, buf, sizeof(buf));
    if (n == 0 || n >= sizeof(buf)) return {};
    std::string path(buf, n);
    auto slash = path.find_last_of("/\\");
    if (slash == std::string::npos) return {};
    return path.substr(0, slash);
#else
    char buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return {};
    buf[n] = '\0';
    std::string path(buf);
    auto slash = path.find_last_of('/');
    if (slash == std::string::npos) return {};
    return path.substr(0, slash);
#endif
}

// Find share/model_cards/ directory. Search order (spec §1 implementation note):
//   (a) `repo_root_hint`/share/model_cards/ (if hint non-empty)
//   (b) <binary's parent dir>/../share/model_cards/  (install layout)
//   (c) <binary's parent dir>/share/model_cards/     (build layout)
//   (d) ./share/model_cards/                          (cwd, dev runs)
//   (e) $LUCE_MODEL_CARDS_DIR                       (explicit override)
//
// Returns first hit or empty string. The choice (or the miss) is logged to
// stderr when `log` is set, so operators can see which path was used.
std::string find_model_cards_dir(const std::string & repo_root_hint, bool log) {
    std::vector<std::string> candidates;
    if (!repo_root_hint.empty()) {
        candidates.push_back(repo_root_hint + "/share/model_cards");
    }
    // An explicit override has to beat implicit discovery. This used to be tried LAST,
    // after the cwd-relative path, so running from any directory that happened to contain
    // share/model_cards silently ignored the operator's LUCE_MODEL_CARDS_DIR.
    if (const char * envp = std::getenv("LUCE_MODEL_CARDS_DIR")) {
        candidates.push_back(envp);
    }
    std::string bd = self_bin_dir();
    if (!bd.empty()) {
        candidates.push_back(bd + "/../share/model_cards");
        candidates.push_back(bd + "/share/model_cards");
        // CMake build tree: the binary is at <repo>/server/build-*/luce_server while
        // share/ sits at the repo root, two levels up. That is the layout every developer
        // run and both eval boxes use, and without this the shipped cards resolve to
        // nothing -- observed on the H200 as "no share/model_cards/ directory found;
        // tried 3 candidate(s)" with the cards sitting right there in the checkout.
        candidates.push_back(bd + "/../../share/model_cards");
    }
    candidates.push_back("share/model_cards");

    for (const auto & c : candidates) {
        std::error_code ec;
        if (fs::is_directory(c, ec)) {
            if (log) std::fprintf(stderr, "[model_card] using cards dir: %s\n", c.c_str());
            return c;
        }
    }
    if (log) {
        std::fprintf(stderr,
            "[model_card] no share/model_cards/ directory found; "
            "tried %zu candidate(s)\n", candidates.size());
    }
    return {};
}

// Compute the effort tiers from max_tokens + complex_problem_max_tokens
// using the spec §3.3 formula. `think_max` and `complex_think_max` are
// derived in caller.
static EffortTiers compute_default_tiers(int think_max, int complex_think_max) {
    EffortTiers t;
    t.low    = (int)(think_max * 0.125 + 0.5);
    t.medium = (int)(think_max * 0.5   + 0.5);
    t.high   = think_max;
    // x-high midpoint of think_max and complex_think_max
    t.x_high = (think_max + complex_think_max) / 2;
    t.max    = complex_think_max;
    return t;
}

// Apply spec §3.5 monotone-ordering invariant. Clamps to monotone
// non-decreasing order and warns if the sidecar (or computed tiers)
// violate the invariant.
//
// The absolute-ceiling invariant (max ≤ max_ctx − hard_limit_reply_budget)
// is enforced separately in server_main.cpp once max_ctx has been
// resolved from the backend / CLI — model_card resolution runs before
// that, and the card itself doesn't know the operator's runtime ceiling.
static void enforce_tier_invariants(EffortTiers & t,
                                    const std::string & source) {
    auto clamp_one = [&](int prev, int & v, const char * tier) {
        if (v < prev) {
            std::fprintf(stderr,
                "[model_card] %s: effort_tiers.%s=%d < previous tier %d; "
                "clamping up\n", source.c_str(), tier, v, prev);
            v = prev;
        }
    };
    clamp_one(t.low,    t.medium, "medium");
    clamp_one(t.medium, t.high,   "high");
    clamp_one(t.high,   t.x_high, "x-high");
    clamp_one(t.x_high, t.max,    "max");
}

// ── Sidecar parsing ─────────────────────────────────────────────────────

// Shared by the `sampling` (thinking-mode) and `sampling_no_thinking`
// (instruct-mode) sidecar fields — same shape, same field list.
static void parse_sampling_defaults(const json & s, SamplingDefaults & out) {
    auto pick_f = [&](const char * k, float & v, bool & has) {
        if (s.contains(k) && s[k].is_number()) {
            v = s[k].get<float>(); has = true;
        }
    };
    auto pick_i = [&](const char * k, int & v, bool & has) {
        if (s.contains(k) && s[k].is_number_integer()) {
            v = s[k].get<int>(); has = true;
        }
    };
    pick_f("temperature",        out.temperature,        out.has_temperature);
    pick_f("top_p",              out.top_p,              out.has_top_p);
    pick_i("top_k",              out.top_k,              out.has_top_k);
    pick_f("min_p",              out.min_p,              out.has_min_p);
    pick_f("presence_penalty",   out.presence_penalty,   out.has_presence_penalty);
    pick_f("repetition_penalty", out.repetition_penalty, out.has_repetition_penalty);
}

static bool load_sidecar(const std::string & path, ModelCard & out, std::string & err) {
    std::ifstream f(path);
    if (!f.is_open()) {
        err = std::string("open: ") + std::strerror(errno);
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    json j;
    try {
        j = json::parse(ss.str());
    } catch (const std::exception & e) {
        err = std::string("parse: ") + e.what();
        return false;
    }

    // Stash the parsed sidecar verbatim on the ModelCard so the HTTP
    // server can re-emit it under /props.model_card. See spec §4.9.
    out.raw_json = j;

    // Schema sanity check — the four required fields per
    // share/model_cards/_schema.json. We warn but DO NOT fail-start;
    // operators may have a partial card (e.g. only max_tokens) and the
    // family / hard fallback paths still want a chance to fill in the
    // rest. The JSON Schema at share/model_cards/_schema.json catches
    // typos earlier (CI / author-facing validation).
    static const char * const kRequiredFields[] = {
        "name", "source", "verified_at", "max_tokens"
    };
    for (const char * field : kRequiredFields) {
        if (!j.contains(field)) {
            std::fprintf(stderr,
                "[model_card] %s: missing required field '%s' "
                "(see share/model_cards/_schema.json)\n",
                path.c_str(), field);
        }
    }

    if (j.contains("max_tokens") && j["max_tokens"].is_number_integer()) {
        out.max_tokens = j["max_tokens"].get<int>();
    }
    if (j.contains("complex_problem_max_tokens") &&
        j["complex_problem_max_tokens"].is_number_integer()) {
        out.complex_problem_max_tokens = j["complex_problem_max_tokens"].get<int>();
    }
    if (j.contains("hard_limit_reply_budget") &&
        j["hard_limit_reply_budget"].is_number_integer()) {
        // Per-model override of the post-`</think>` reserved reply budget.
        // Verbose-post-close models (Qwen3.6) want 2k-4k; terse models
        // (DeepSeek-V4-flash style) stay at the 512 ds4_eval.c default.
        // See docs/specs/thinking-budget.md §3.3.
        out.hard_limit_reply_budget = j["hard_limit_reply_budget"].get<int>();
    }
    if (j.contains("thinking_marker") &&
        j["thinking_marker"].is_string()) {
        out.thinking_marker = j["thinking_marker"].get<std::string>();
    }
    if (j.contains("thinking_terminator_hint") &&
        j["thinking_terminator_hint"].is_string()) {
        out.thinking_terminator_hint =
            j["thinking_terminator_hint"].get<std::string>();
    }

    if (j.contains("chat_codec") && j["chat_codec"].is_string()) {
        out.chat_codec = j["chat_codec"].get<std::string>();
    }

    if (j.contains("sampling") && j["sampling"].is_object()) {
        parse_sampling_defaults(j["sampling"], out.sampling);
    }
    if (j.contains("sampling_no_thinking") && j["sampling_no_thinking"].is_object()) {
        // Instruct-mode sampler defaults, applied to requests whose final
        // thinking state resolves to OFF. See model_card.h for the
        // has_*-false-means-absent fallback contract.
        parse_sampling_defaults(j["sampling_no_thinking"], out.sampling_no_thinking);
    }
    if (j.contains("default_sampling")) {
        const std::string mode = j["default_sampling"].is_string()
            ? j["default_sampling"].get<std::string>() : std::string();
        if (mode == "greedy" || mode == "sampling") {
            out.sampling.greedy = mode == "greedy";
            out.sampling_no_thinking.greedy = mode == "greedy";
        } else {
            std::fprintf(stderr,
                "[model_card] %s: default_sampling takes greedy or sampling\n",
                path.c_str());
        }
    }

    if (j.contains("reasoning_effort_tiers") && j["reasoning_effort_tiers"].is_object()) {
        const auto & rt = j["reasoning_effort_tiers"];
        auto pick = [&](const char * k, int & v) {
            if (rt.contains(k) && rt[k].is_number_integer()) v = rt[k].get<int>();
        };
        pick("low",    out.effort_tiers.low);
        pick("medium", out.effort_tiers.medium);
        pick("high",   out.effort_tiers.high);
        pick("x-high", out.effort_tiers.x_high);
        pick("max",    out.effort_tiers.max);
    }

    return true;
}

// ── Per-family fallback table ───────────────────────────────────────────

static bool family_fallback(const std::string & arch, ModelCard & out) {
    // Coarse safety net when no sidecar matches. Values are conservative
    // and intentionally not aspirational — operators are expected to ship
    // a sidecar for production models. See spec §3.1.
    if (arch == "qwen35" || arch == "qwen36" || arch == "qwen3" ||
        arch == "qwen4exp") {
        out.max_tokens                 = 32768;
        out.complex_problem_max_tokens = 0;
        // Qwen3.x is verbose post-`</think>` — restates derivation in the
        // visible area before writing the answer line. The 512 default
        // from ds4_eval.c (DeepSeek terse-style) clips this pattern. See
        // docs/specs/thinking-budget.md §3.3.
        out.hard_limit_reply_budget    = 4096;
        out.source_label = "family:" + arch;
        return true;
    }
    if (arch == "bailingmoe3") {
        out.max_tokens                 = 32768;
        out.complex_problem_max_tokens = 0;
        out.hard_limit_reply_budget    = 4096;
        // Official Ling 3.0 Flash sampling defaults.
        out.sampling.temperature = 0.6f;
        out.sampling.top_p = 0.95f;
        out.sampling.top_k = 20;
        out.sampling.has_temperature = true;
        out.sampling.has_top_p = true;
        out.sampling.has_top_k = true;
        out.source_label = "family:bailingmoe3";
        return true;
    }
    if (arch == "gemma4") {
        // Gemma4 verified value: see Gemma model card; conservative
        // 16384 keeps us inside published recommendations.
        out.max_tokens                 = 16384;
        out.complex_problem_max_tokens = 0;
        out.source_label = "family:gemma4";
        return true;
    }
    if (arch == "laguna") {
        // Laguna (DeepSeek-V3-derivative) — same conservative ceiling
        // as the Qwen family until a verified card lands.
        out.max_tokens                 = 32768;
        out.complex_problem_max_tokens = 0;
        out.source_label = "family:laguna";
        return true;
    }
    if (arch_is_deepseek4_family(arch)) {
        // There was no entry here, so every DeepSeek4 artifact — including the
        // published ROCmFPX GGUFs — fell through to the §3.4 hard fallback. That
        // clamped replies hard enough to truncate ~35% of HumanEval completions
        // mid-code on a 27B-class model, which reads as a quality problem and is
        // not one.
        //
        // 32768 matches the conservative ceiling used for the other families. The
        // upstream card recommends up to 384K output for the high/max reasoning
        // levels, but this is the no-sidecar safety net and the comment above is
        // explicit that these values are deliberately not aspirational; ship
        // share/model_cards/<general.name>.json to get the real figures.
        out.max_tokens                 = 32768;
        out.complex_problem_max_tokens = 0;
        // DeepSeek's visible answer after `</think>` is terse, so the 512 default
        // from ds4_eval.c fits the style — but chat-formatted code answers wrap the
        // function in prose, and 512 clips those. 4096 matches Qwen's reasoning for
        // the same failure mode.
        out.hard_limit_reply_budget    = 4096;
        out.source_label = "family:deepseek4";
        return true;
    }
    if (arch_is_inkling2_family(arch)) {
        out.max_tokens                 = 32768;
        out.complex_problem_max_tokens = 65536;
        out.hard_limit_reply_budget    = 4096;
        out.sampling.temperature       = 1.0f;
        out.sampling.top_p             = 0.95f;
        out.sampling.has_temperature   = true;
        out.sampling.has_top_p         = true;
        out.source_label               = "family:inkling2";
        return true;
    }
    if (arch == "muse-glimmer") {
        out.max_tokens                 = 32768;
        out.complex_problem_max_tokens = 65536;
        out.hard_limit_reply_budget    = 4096;
        out.sampling.temperature       = 1.0f;
        out.sampling.top_p             = 0.95f;
        out.sampling.top_k             = 64;
        out.sampling.has_temperature   = true;
        out.sampling.has_top_p         = true;
        out.sampling.has_top_k         = true;
        out.source_label               = "family:muse-glimmer";
        return true;
    }
    return false;
}

// ── Public entry point ──────────────────────────────────────────────────

ModelCard resolve_model_card(const std::string & gguf_path,
                             const std::string & general_name,
                             const std::string & general_architecture,
                             const std::string & repo_root_hint) {
    (void)gguf_path;  // currently unused; kept in signature for future cards
                     // keyed by file hash or path-based overrides.

    ModelCard card;

    // Sidecar fields overlay the family defaults, so a partial sidecar that
    // omits a field still inherits the family safety net for it.
    bool resolved = false;
    if (!general_name.empty()) {
        std::string stem = normalize_model_card_stem(general_name);
        std::string dir  = find_model_cards_dir(repo_root_hint);
        if (!dir.empty() && !stem.empty()) {
            std::string path = dir + "/" + stem + ".json";
            std::fprintf(stderr,
                "[model_card] probing sidecar: %s (from general.name='%s')\n",
                path.c_str(), general_name.c_str());
            if (file_exists(path)) {
                std::string err;
                ModelCard sidecar;
                (void) family_fallback(general_architecture, sidecar);
                if (load_sidecar(path, sidecar, err)) {
                    sidecar.source_label = path;
                    card = sidecar;
                    resolved = true;
                } else {
                    std::fprintf(stderr,
                        "[model_card] sidecar parse failed (%s): %s — "
                        "falling through\n", path.c_str(), err.c_str());
                }
            } else {
                std::fprintf(stderr,
                    "[model_card] sidecar not found at %s\n", path.c_str());
            }
        }
    }

    // Family fallback.
    if (!resolved) {
        if (family_fallback(general_architecture, card)) {
            std::fprintf(stderr,
                "[model_card] using family fallback for arch='%s'\n",
                general_architecture.c_str());
            resolved = true;
        }
    }

    // Hard fallback.
    if (!resolved) {
        std::fprintf(stderr,
            "[model_card] using hard fallback (no sidecar, no family match "
            "for arch='%s')\n", general_architecture.c_str());
        card.source_label = "hard-fallback";
        card.max_tokens   = 16000;
        card.complex_problem_max_tokens = 0;
    }

    // Derive think_max_tokens and missing tier values.
    if (card.hard_limit_reply_budget < 0) card.hard_limit_reply_budget = 0;
    card.think_max_tokens = (std::max)(0, card.max_tokens - card.hard_limit_reply_budget);

    int complex_think_max = card.complex_problem_max_tokens > 0
        ? (std::max)(0, card.complex_problem_max_tokens - card.hard_limit_reply_budget)
        : card.think_max_tokens;

    // For each tier not explicitly set, fill via §3.3 formula.
    EffortTiers computed = compute_default_tiers(card.think_max_tokens, complex_think_max);
    if (card.effort_tiers.low    <= 0) card.effort_tiers.low    = computed.low;
    if (card.effort_tiers.medium <= 0) card.effort_tiers.medium = computed.medium;
    if (card.effort_tiers.high   <= 0) card.effort_tiers.high   = computed.high;
    if (card.effort_tiers.x_high <= 0) card.effort_tiers.x_high = computed.x_high;
    if (card.effort_tiers.max    <= 0) card.effort_tiers.max    = computed.max;

    // If complex_problem_max_tokens is unspecified, collapse x-high and max
    // to high (spec §3.3 last paragraph).
    if (card.complex_problem_max_tokens <= 0) {
        if (card.effort_tiers.x_high > card.effort_tiers.high) card.effort_tiers.x_high = card.effort_tiers.high;
        if (card.effort_tiers.max    > card.effort_tiers.high) card.effort_tiers.max    = card.effort_tiers.high;
    }

    // Enforce monotone non-decreasing tiers. The absolute ceiling
    // (max ≤ max_ctx − hard_limit_reply_budget) is applied later in
    // server_main once max_ctx has been resolved.
    enforce_tier_invariants(card.effort_tiers, card.source_label);

    return card;
}

}  // namespace luce::common
