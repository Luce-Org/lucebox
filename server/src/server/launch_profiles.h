// Launch profiles (`--profile <name>`).
//
// A profile is a qualified hardware + model configuration: the server flags
// and the tuning environment a documented recipe needs, under one name. The
// profiles live in the model cards (share/model_cards/<model>.json), beside
// the model's other Lucebox defaults. A card may name default profiles, and
// luce_server applies the first one whose qualified GPUs, with the memory it
// needs of each, are the first ones visible to a single model;
// `--profile <name>` picks another profile and `--profile none` applies none.
//
// Everything a profile sets is a default. Flags given on the command line
// replace the profile's value for that flag, `--no-<flag>` leaves a profile
// flag out, and environment variables that are already set keep their value,
// so a profile never overrides an explicit choice.

#pragma once

#include "common/kvflash_prefill_reselect.h"
#include "placement/kfd_topology.h"
#include "placement/placement_config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace luce::server {

struct LaunchProfileFlag {
    std::string flag;
    std::string value;  // empty for boolean flags
};

struct LaunchProfileEnv {
    std::string name;
    std::string value;
};

struct LaunchProfile {
    std::string name;
    std::vector<std::string> aliases;  // earlier names --profile still accepts
    std::string summary;
    // The GPU architectures the profile was qualified on, from hip:0 upward,
    // and the memory (GiB, as KFD reports it) each needs; empty: any.
    std::vector<std::string> gpus;
    std::vector<uint64_t> min_gpu_memory_gib;
    std::vector<LaunchProfileFlag> flags;
    std::vector<LaunchProfileEnv> env;
};

// Long flag name without any `--flag=value` suffix.
inline std::string_view launch_flag_name(std::string_view token) {
    if (token.rfind("--", 0) != 0) return token;
    const size_t eq = token.find('=');
    return eq == std::string_view::npos ? token : token.substr(0, eq);
}

// Flags that select the same setting. A profile's --target-device yields to
// an explicit --target-devices as well as to an explicit --target-device, and
// --ds4-expert-placement is an alias of --expert-placement.
inline bool launch_flags_overlap(const std::string & a, const std::string & b) {
    const std::string_view fa = launch_flag_name(a);
    const std::string_view fb = launch_flag_name(b);
    auto target = [](std::string_view f) {
        return f == "--target-device" || f == "--target-devices";
    };
    auto expert_placement = [](std::string_view f) {
        return f == "--expert-placement" || f == "--ds4-expert-placement";
    };
    return fa == fb || (target(fa) && target(fb)) ||
           (expert_placement(fa) && expert_placement(fb));
}

// Whether a profile targets a multi-GPU topology (via --expert-device or
// --target-devices, matching exact flag names rather than --target-device).
inline bool profile_is_multi_gpu(const LaunchProfile & profile) {
    return std::any_of(profile.flags.begin(), profile.flags.end(),
        [](const LaunchProfileFlag & entry) {
            const std::string_view name = launch_flag_name(entry.flag);
            return name == "--expert-device" || name == "--target-devices";
        });
}

// The profiles of one model card, and the ones it applies by default.
struct CardProfiles {
    std::vector<LaunchProfile> profiles;
    std::vector<std::string> default_profiles;  // in order; the first that matches applies

    // The profile with this name or alias.
    const LaunchProfile * find(const std::string & name) const {
        for (const LaunchProfile & profile : profiles) {
            if (profile.name == name ||
                std::find(profile.aliases.begin(), profile.aliases.end(), name) != profile.aliases.end()) {
                return &profile;
            }
        }
        return nullptr;
    }

    // Whether a profile of this card sets `flag` (or a flag of the same setting).
    bool sets(const std::string & flag) const {
        for (const LaunchProfile & profile : profiles) {
            for (const LaunchProfileFlag & entry : profile.flags) {
                if (launch_flags_overlap(entry.flag, flag)) return true;
            }
        }
        return false;
    }
};

// Reads the "profiles" and "default_profile" fields of a model card. A card
// without them has no profiles. Flags keep the card's order.
inline bool parse_card_profiles(const std::string & text, CardProfiles & out, std::string & error) {
    using json = nlohmann::ordered_json;
    out = {};
    json card;
    try {
        card = json::parse(text);
    } catch (const json::exception & e) {
        error = e.what();
        return false;
    }
    if (!card.is_object()) {
        error = "not a JSON object";
        return false;
    }
    if (card.contains("profiles")) {
        if (!card["profiles"].is_object()) {
            error = "profiles is not an object";
            return false;
        }
        std::set<std::string> names;
        for (const auto & item : card["profiles"].items()) {
            LaunchProfile profile;
            profile.name = item.key();
            const std::string where = "profile " + profile.name + ": ";
            if (profile.name.empty() || profile.name == "none" || !item.value().is_object()) {
                error = where + "needs a name other than none and an object";
                return false;
            }
            if (!names.insert(profile.name).second) {
                error = where + "the name is already another profile's alias";
                return false;
            }
            for (const auto & field : item.value().items()) {
                const std::string & key = field.key();
                const json & value = field.value();
                if (key == "summary" && value.is_string()) {
                    profile.summary = value.get<std::string>();
                } else if (key == "notes" && value.is_string()) {
                    // For the reader: why the values are what they are.
                } else if (key == "aliases" && value.is_array()) {
                    for (const json & alias : value) {
                        if (!alias.is_string() || alias.get<std::string>().empty() ||
                            alias.get<std::string>() == "none" ||
                            !names.insert(alias.get<std::string>()).second) {
                            error = where + "aliases takes names no other profile or alias has, other than none";
                            return false;
                        }
                        profile.aliases.push_back(alias.get<std::string>());
                    }
                } else if (key == "gpus" && value.is_array()) {
                    for (const json & gpu : value) {
                        if (!gpu.is_string() || gpu.get<std::string>().rfind("gfx", 0) != 0) {
                            error = where + "gpus takes architecture names such as gfx1201";
                            return false;
                        }
                        profile.gpus.push_back(gpu.get<std::string>());
                    }
                } else if (key == "min_gpu_memory_gib" && value.is_array()) {
                    for (const json & gib : value) {
                        if (!gib.is_number_unsigned()) {
                            error = where + "min_gpu_memory_gib takes whole GiB, one per gpus entry";
                            return false;
                        }
                        profile.min_gpu_memory_gib.push_back(gib.get<uint64_t>());
                    }
                } else if (key == "flags" && value.is_object()) {
                    for (const auto & flag : value.items()) {
                        const bool boolean = flag.value().is_boolean() && flag.value().get<bool>();
                        if (flag.key().rfind("--", 0) != 0 || flag.key().rfind("--no-", 0) == 0 ||
                            flag.key() == "--profile" ||
                            !(boolean || (flag.value().is_string() &&
                                          !flag.value().get<std::string>().empty()))) {
                            error = where + "flag '" + flag.key() +
                                    "' needs a --name and a string value, or true";
                            return false;
                        }
                        profile.flags.push_back(
                            {flag.key(), boolean ? std::string() : flag.value().get<std::string>()});
                    }
                } else if (key == "env" && value.is_object()) {
                    for (const auto & env : value.items()) {
                        if (env.key().empty() || !env.value().is_string()) {
                            error = where + "env value of '" + env.key() + "' is not a string";
                            return false;
                        }
                        profile.env.push_back({env.key(), env.value().get<std::string>()});
                    }
                } else {
                    error = where + "unexpected field '" + key + "' or value";
                    return false;
                }
            }
            if (!profile.min_gpu_memory_gib.empty() &&
                profile.min_gpu_memory_gib.size() != profile.gpus.size()) {
                error = where + "min_gpu_memory_gib takes whole GiB, one per gpus entry";
                return false;
            }
            out.profiles.push_back(std::move(profile));
        }
    }
    if (card.contains("default_profile")) {
        // One name, or several to try in order.
        const json & names = card["default_profile"];
        const json list = names.is_array() ? names : json::array({names});
        for (const json & name : list) {
            const LaunchProfile * profile =
                name.is_string() ? out.find(name.get<std::string>()) : nullptr;
            if (!profile || profile->gpus.empty() ||
                std::find(out.default_profiles.begin(), out.default_profiles.end(), profile->name) !=
                    out.default_profiles.end()) {
                error = "default_profile must name profiles of the card that list their gpus, "
                        "each once";
                return false;
            }
            out.default_profiles.push_back(profile->name);
        }
        if (out.default_profiles.empty()) {
            error = "default_profile must name profiles of the card that list their gpus, each once";
            return false;
        }
    }
    return true;
}

// A card's profiles; a card that does not exist has none.
inline bool load_card_profiles(const std::filesystem::path & card, CardProfiles & out,
                               std::string & error) {
    out = {};
    std::error_code ec;
    const std::filesystem::file_status status = std::filesystem::status(card, ec);
    if (status.type() == std::filesystem::file_type::not_found) return true;
    if (ec || status.type() != std::filesystem::file_type::regular) {
        error = card.string() + ": " + (ec ? ec.message() : std::string("not a regular file"));
        return false;
    }
    std::ifstream in(card);
    std::stringstream text;
    text << in.rdbuf();
    if (!in || !parse_card_profiles(text.str(), out, error)) {
        error = card.string() + ": " + (error.empty() ? "cannot read" : error);
        return false;
    }
    return true;
}

// The model cards in a directory, by file name (the schema is not one).
inline std::vector<std::filesystem::path> model_card_files(const std::filesystem::path & dir) {
    std::vector<std::filesystem::path> cards;
    std::error_code ec;
    for (auto entry = std::filesystem::directory_iterator(dir, ec);
         !ec && entry != std::filesystem::directory_iterator(); entry.increment(ec)) {
        const std::filesystem::path & path = entry->path();
        if (path.extension() == ".json" && path.filename().string().rfind('_', 0) != 0) {
            cards.push_back(path);
        }
    }
    std::sort(cards.begin(), cards.end());
    return cards;
}

using VisibleGpu = luce::common::detail::KfdGpu;

// Whether a profile's GPUs are the first visible ones, in order, each with
// the memory the profile needs of it.
inline bool profile_gpus_match(const LaunchProfile & profile, const std::vector<VisibleGpu> & visible) {
    if (profile.gpus.empty() || visible.size() < profile.gpus.size()) return false;
    for (size_t i = 0; i < profile.gpus.size(); ++i) {
        if (visible[i].arch != profile.gpus[i]) return false;
        if (i < profile.min_gpu_memory_gib.size() &&
            visible[i].memory_bytes < (profile.min_gpu_memory_gib[i] << 30)) {
            return false;
        }
    }
    return true;
}

// The first of a card's default profiles that matches the visible GPUs.
inline const LaunchProfile * default_profile_for(const CardProfiles & card,
                                                 const std::vector<VisibleGpu> & visible) {
    for (const std::string & name : card.default_profiles) {
        const LaunchProfile * profile = card.find(name);
        if (profile && profile_gpus_match(*profile, visible)) return profile;
    }
    return nullptr;
}

inline std::string join_names(const std::vector<std::string> & names) {
    std::string out;
    for (const std::string & name : names) out += (out.empty() ? "" : ",") + name;
    return out;
}

// For messages: "gfx1201,gfx1151 160+ GiB", the GPUs a profile was qualified on.
inline std::string profile_gpus_text(const LaunchProfile & profile) {
    std::string out;
    for (size_t i = 0; i < profile.gpus.size(); ++i) {
        out += (i ? "," : "") + profile.gpus[i];
        if (i < profile.min_gpu_memory_gib.size() && profile.min_gpu_memory_gib[i] > 0) {
            out += " " + std::to_string(profile.min_gpu_memory_gib[i]) + "+ GiB";
        }
    }
    return out;
}

// For messages: "gfx1201 32 GiB,gfx1151 96 GiB".
inline std::string visible_gpus_text(const std::vector<VisibleGpu> & visible) {
    std::string out;
    for (const VisibleGpu & gpu : visible) {
        char gib[32];
        std::snprintf(gib, sizeof(gib), " %.0f GiB", (double) gpu.memory_bytes / (1ull << 30));
        out += (out.empty() ? "" : ",") + gpu.arch + gib;
    }
    return out;
}

// Environment defaults of expert-parallel cluster mode (--cluster-size > 1):
// the measured two-box DeepSeek V4.1 configuration. They are installed before
// a launch profile's defaults, so they win over a profile but never over a
// variable that is already set. Setting a switch to 0 turns it off;
// LUCE_CLUSTER_FAST_REDUCE_STALL_S=0 turns the stall watchdog off, and the
// cache slot counts and LUCE_DS4_ENGRAM_PRECOMPUTE take a size.
inline const std::vector<LaunchProfileEnv> & cluster_launch_env() {
    static const std::vector<LaunchProfileEnv> env = {
        // Decode exchange: the raw-RDMA fast reduce, zero-copy rows on a bf16
        // wire, no slot-reuse waits; the hybrid exchange reduces the iGPU's
        // cold partial with the R9700's hot + shared partial in one export.
        {"LUCE_CLUSTER_FAST_REDUCE", "1"},
        {"LUCE_CLUSTER_FAST_REDUCE_STALL_S", "15"},
        {"LUCE_CLUSTER_HYBRID_EXCHANGE", "1"},
        // Prefill-sized reductions stay on RCCL: 8-bit blocks, or bf16 with
        // LUCE_CLUSTER_PREFILL_Q8=0.
        {"LUCE_CLUSTER_PREFILL_Q8", "1"},
        {"LUCE_CLUSTER_PREFILL_BF16", "1"},
        // Work split: attention heads, the greedy verify head and the DSpark
        // draft head are halved across the ranks; each rank loads only its
        // slices of the dense weights.
        {"LUCE_CLUSTER_ATTENTION_PARALLEL", "1"},
        {"LUCE_CLUSTER_VOCAB_SPLIT", "1"},
        {"LUCE_CLUSTER_DRAFT_VOCAB_SPLIT", "1"},
        {"LUCE_CLUSTER_DRAFT_SPLIT", "1"},
        {"LUCE_CLUSTER_WORKER_SKIP_DRAFT", "1"},
        // DS4.1 verify step: batched verify lanes, the drafter's context K/V
        // window, GPU argmax, the drafter swapped out for long prompts (a
        // cluster rank runs without the prefix cache, so no cached prefix has
        // to match the swap's chunks), and the Engram projection run inside
        // the exchange wait.
        {"LUCE_DS4_GPU_ARGMAX_VERIFY", "1"},
        {"LUCE_DS4_LANE_BATCH", "1"},
        {"LUCE_DS4_DRAFT_CONTEXT_KV_CACHE", "1"},
        {"LUCE_DS4_DRAFT_SWAP", "1"},
        {"LUCE_DS4_SCHED_DEDICATED_COPIES", "1"},
        {"LUCE_DS4_HC_BOUNDARY_SPLIT", "1"},
        {"LUCE_DS4_ENGRAM_PRECOMPUTE", "2560"},
        {"LUCE_DS4_TP_CAPTURE_CACHE_SLOTS", "64"},
        {"LUCE_DS4_TP_FUSED_CACHE_SLOTS", "64"},
        // Expert products: q8_1 inputs handed to the expert owners, grouped
        // MUL_MAT_ID (in prefill on both owners: the R9700's hot experts too),
        // the ROCmFP2 prefetch loop and one peer-copy kernel per layer.
        {"LUCE_MOE_Q8_HANDOFF", "1"},
        {"LUCE_MMID_GROUPED", "1"},
        {"LUCE_DS4_GROUPED_HYBRID_PREFILL", "2"},
        {"LUCE_MMID_GROUPED_TYPES", "79"},
        {"LUCE_CUDA_MMVQ_MOE_FP2_PREFETCH", "1"},
        {"GGML_CUDA_PEER_COPY_KERNEL", "1"},
        // The fast reduce reads pinned host rows from the GPU.
        {"HSA_FORCE_FINE_GRAIN_PCIE", "1"},
    };
    return env;
}

// KVFlash recall profile: selector v2 with the GPU scorer (exact attention mass), mode-4
// prefill reselect, k recalled blocks of `select_unit` chunks on the recency scoring pool, the
// system+tools preamble pin and the latest user question as `uq_queries` queries.
// `--kvflash` on a qwen35 target installs it as defaults, so a launcher passes one flag. Without
// `--kvflash`, or on any other architecture, nothing is installed. A variable that is already
// set keeps its value, and `--kvflash-policy` still wins over the policy default.
// The values live here and nowhere else. The scorer device (GPU, with a CPU fallback when the
// GPU scorer refuses) is fixed in the backend and has no variable.
struct KvflashRecallProfile {
    static constexpr int          prefill_reselect = 5;      // mode 5: PFlash v3 drafter recall (+ TF-Rewind)
    static constexpr int          recall_blocks    = 6;
    static constexpr int          select_unit      = 2;      // chunks per recall unit
    static constexpr int          preamble_rows    = 2048;   // pool rows reserved for pinned preamble (dynamic effective reserve)
    static constexpr int          think_rewind     = 64;     // TF-Rewind buffered <think> queries; the qualified config (needs >1 slot)
};

// Startup line for the recall profile, rendered from the resolved environment
// (after CLI --kvflash-policy overrides and profile defaults are applied).
inline std::string kvflash_recall_banner(std::string_view arch,
                                         const std::function<std::string(const char *)> & get,
                                         bool concurrent = true) {
    if (arch != "qwen35") return "recall profile not applied (it is qwen35-only)";
    const std::string policy = get("LUCE_KVFLASH_POLICY");
    if (policy == "lru") return "recall profile: off (--kvflash-policy lru)";
    const std::string preset = get("LUCE_KVFLASH_PREFILL_RESELECT");
    const int mode = preset.empty() ? KvflashRecallProfile::prefill_reselect
                                    : std::atoi(preset.c_str());
    const std::string tr = get("LUCE_KVFLASH_THINK_REWIND");
    const int tr_n = (concurrent && mode == 5 && !tr.empty())
        ? std::max(0, std::atoi(tr.c_str())) : 0;
    const std::string tr_suffix = tr_n > 0
        ? " + TF-Rewind(" + std::to_string(tr_n) + ")"
        : "";
    if (preset.empty()) {
        return "recall profile: mode 5 (pflash-v3 drafter" + tr_suffix + ")";
    }
    if (mode != 5) {
        return "recall profile: mode " + preset + " (off; LUCE_KVFLASH_PREFILL_RESELECT set by the environment)";
    }
    return "recall profile: mode " + preset + tr_suffix +
           " (LUCE_KVFLASH_PREFILL_RESELECT set by the environment)";
}

inline std::vector<LaunchProfileEnv> kvflash_recall_env(std::string_view arch) {
    if (arch != "qwen35") return {};
    using P = KvflashRecallProfile;
    return {
        {"LUCE_KVFLASH_PREFILL_RESELECT", std::to_string(P::prefill_reselect)},
        {"LUCE_KVFLASH_RECALL_BLOCKS", std::to_string(P::recall_blocks)},
        {"LUCE_KVFLASH_SELECT_UNIT", std::to_string(P::select_unit)},
        {"LUCE_KVFLASH_PREAMBLE_ROWS", std::to_string(P::preamble_rows)},
        {"LUCE_KVFLASH_THINK_REWIND", std::to_string(P::think_rewind)},
    };
}

// /props.kvflash.mode: the reselect mode the qwen35 backend resolves from LUCE_KVFLASH_PREFILL_RESELECT
// and LUCE_KVFLASH_POLICY. Empty = recall off.
inline std::string kvflash_recall_mode(std::string_view arch, const std::string & reselect,
                                       const std::string & policy) {
    const int mode = arch == "qwen35"
        ? luce::common::kvflash_reselect_mode(std::atoi(reselect.c_str()), policy != "lru", nullptr) : 0;
    return mode ? "prefill-reselect=" + std::to_string(mode) : "";
}

// The PFlash release profile (Qwen3.8-27B target, Qwen3.5-0.8B drafter). With
// prefill compression on and all four components resolved
// (pflash_resolve_components below), the server installs these environment
// defaults and the threshold and curve below for flags the command line did not
// give; a variable that is already set keeps its value. The request-probe query
// and its candidates yield to an experiment arm they cannot combine with.
inline constexpr int kPFlashReleaseThreshold = 8192;

inline const std::vector<std::pair<int, float>> & pflash_release_curve() {
    static const std::vector<std::pair<int, float>> curve = {
        {8192, 0.450f}, {16384, 0.350f}, {32768, 0.270f}, {65536, 0.260f}, {120000, 0.240f}};
    return curve;
}

// Appends the TOKENS:RATIO points of one --prefill-curve argument to `curve`.
// Points may share an argument, separated by spaces or commas, so a quoted
// "16384:0.315 32768:0.270" reads the same as two arguments. A point needs
// TOKENS > 0 and 0 < RATIO <= 1 with nothing after the ratio.
inline bool parse_pflash_curve_arg(const char * arg, std::vector<std::pair<int, float>> & curve,
                                   std::string & error) {
    const auto is_sep = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == ','; };
    const char * p = arg;
    while (*p) {
        if (is_sep(*p)) { ++p; continue; }
        const char * end = p;
        while (*end && !is_sep(*end)) ++end;
        const std::string point(p, end);
        p = end;
        errno = 0;
        char * tok_end = nullptr;
        const long tok = std::strtol(point.c_str(), &tok_end, 10);
        char * ratio_end = nullptr;
        const float ratio = (*tok_end == ':') ? std::strtof(tok_end + 1, &ratio_end) : 0.0f;
        if (tok_end == point.c_str() || *tok_end != ':' || ratio_end == tok_end + 1 || *ratio_end != '\0' ||
            errno != 0 || tok <= 0 || tok > INT_MAX || !(ratio > 0.0f && ratio <= 1.0f)) {
            error = "bad point '" + point + "' (expected TOKENS:RATIO with TOKENS > 0 and 0 < RATIO <= 1)";
            return false;
        }
        curve.push_back({(int) tok, ratio});
    }
    return true;
}

// All four PFlash model components must be present whenever PFlash is selected:
//   1. PFLASH_SCORING_HEAD_GGUF   (seg-scoring-head.gguf)
//   2. PFLASH_SEGMENT_PROBE_GGUF  (segment-probe.gguf; auto-discovered beside head)
//   3. PFLASH_REQUEST_PROBE_GGUF  (request-probe.gguf; auto-discovered beside head)
//   4. PFLASH_SEG_RERANKER_GGUF   (seg-reranker.gguf; auto-discovered beside head)
// A set variable names its file, and an empty value or 0/off/none/false/no
// turns the component off; an unset probe or reranker variable finds its file
// beside the scoring head. A component is present only when its file opens.
// If any component is missing (or disabled), PFlash cannot be selected:
// --pflash auto leaves it off and --pflash on refuses to start.
struct PFlashComponents {
    std::string scoring_head;
    std::string segment_probe;
    std::string request_probe;
    std::string seg_reranker;
    std::vector<std::string> unreadable;   // paths that were given but do not open

    bool complete() const {
        return !scoring_head.empty() && !segment_probe.empty() &&
               !request_probe.empty() && !seg_reranker.empty();
    }

    std::vector<std::string> missing() const {
        std::vector<std::string> out;
        if (scoring_head.empty())  out.push_back("PFLASH_SCORING_HEAD_GGUF (seg-scoring-head.gguf)");
        if (segment_probe.empty()) out.push_back("PFLASH_SEGMENT_PROBE_GGUF (segment-probe.gguf)");
        if (request_probe.empty()) out.push_back("PFLASH_REQUEST_PROBE_GGUF (request-probe.gguf)");
        if (seg_reranker.empty())  out.push_back("PFLASH_SEG_RERANKER_GGUF (seg-reranker.gguf)");
        return out;
    }

    std::string missing_summary() const {
        const auto m = missing();
        std::string s;
        for (size_t i = 0; i < m.size(); ++i) {
            if (i > 0) s += ", ";
            s += m[i];
        }
        for (const auto & path : unreadable) s += "; does not open: " + path;
        return s;
    }
};

inline PFlashComponents pflash_resolve_components() {
    PFlashComponents out;
    const auto is_disabled = [](const std::string & val) -> bool {
        std::string low;
        low.reserve(val.size());
        for (unsigned char c : val) low.push_back((char) std::tolower(c));
        return low.empty() || low == "0" || low == "off" || low == "none" || low == "false" || low == "no";
    };
    const auto opens = [](const std::string & path) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec) || ec) return false;
        FILE * f = std::fopen(path.c_str(), "rb");
        if (f) std::fclose(f);
        return f != nullptr;
    };
    const auto resolve = [&](const char * name, const char * sibling) -> std::string {
        if (const char * raw = std::getenv(name)) {
            if (is_disabled(raw)) return {};
            if (opens(raw)) return raw;
            out.unreadable.push_back(raw);
            return {};
        }
        if (!sibling || out.scoring_head.empty()) return {};
        const size_t slash = out.scoring_head.find_last_of("/\\");
        const std::string candidate =
            (slash == std::string::npos ? std::string() : out.scoring_head.substr(0, slash + 1)) + sibling;
        return opens(candidate) ? candidate : std::string();
    };
    out.scoring_head = resolve("PFLASH_SCORING_HEAD_GGUF", nullptr);
    out.segment_probe = resolve("PFLASH_SEGMENT_PROBE_GGUF", "segment-probe.gguf");
    out.request_probe = resolve("PFLASH_REQUEST_PROBE_GGUF", "request-probe.gguf");
    out.seg_reranker = resolve("PFLASH_SEG_RERANKER_GGUF", "seg-reranker.gguf");
    return out;
}

inline std::vector<LaunchProfileEnv> pflash_release_env(const PFlashComponents & comps) {
    if (!comps.complete()) return {};
    // Populate sibling-discovered component paths when not explicitly set;
    // the November Update selection and query defaults are baked in.
    return {
        {"PFLASH_SEGMENT_PROBE_GGUF", comps.segment_probe},
        {"PFLASH_REQUEST_PROBE_GGUF", comps.request_probe},
        {"PFLASH_SEG_RERANKER_GGUF", comps.seg_reranker},
    };
}

inline std::vector<LaunchProfileEnv> pflash_release_env() {
    return pflash_release_env(pflash_resolve_components());
}

// The flag `--no-<flag>` leaves out of a profile ("--no-peer-access" ->
// "--peer-access"), or empty for a token of another form.
inline std::string dropped_profile_flag(const std::string & token) {
    return token.rfind("--no-", 0) == 0 && token.size() > 5 ? "--" + token.substr(5) : std::string();
}

// Whether two single-device placement strings resolve to the same GPU under
// the compiled backend (e.g. `auto:0` and `hip:0` on a HIP build).
inline bool same_placement_device(std::string_view a, std::string_view b) {
    if (a == b) return true;
    luce::common::DevicePlacement pa, pb;
    if (!luce::common::parse_placement_device(std::string(a), pa) ||
        !luce::common::parse_placement_device(std::string(b), pb)) {
        return false;
    }
    const auto compiled = luce::common::compiled_placement_backend();
    const auto ba = pa.backend == luce::common::PlacementBackend::Auto ? compiled : pa.backend;
    const auto bb = pb.backend == luce::common::PlacementBackend::Auto ? compiled : pb.backend;
    return ba == bb && pa.gpu == pb.gpu;
}

// Profile flags that only apply alongside a multi-GPU `--expert-device` split.
inline bool is_expert_split_only_flag(std::string_view flag) {
    return flag == "--peer-access" || flag == "--expert-placement" ||
           flag == "--ds4-expert-placement" || flag == "--ds4-router-bias" ||
           flag == "--ds4-protected-experts";
}

// Multi-GPU profile flags sized for the split topology that must also yield
// when a default multi-GPU profile drops down to a single GPU.
inline bool is_multi_gpu_profile_only_flag(std::string_view flag) {
    return is_expert_split_only_flag(flag) ||
           flag == "--max-concurrency" ||
           flag == "--paged-attention" ||
           flag == "--kv-pool-tokens";
}

struct LaunchTargetOverride {
    bool target_auto = false;
    bool target_moved = false;
    bool target_list = false;
    bool caller_expert = false;
};

inline LaunchTargetOverride inspect_launch_target_override(
    const LaunchProfile & profile,
    const std::vector<std::string> & given) {
    std::string_view profile_target;
    for (const LaunchProfileFlag & entry : profile.flags) {
        if (entry.flag == "--target-device") {
            profile_target = entry.value;
            break;
        }
    }
    std::string_view given_target;
    LaunchTargetOverride out;
    for (size_t i = 0; i < given.size(); ++i) {
        const std::string_view tok = given[i];
        const std::string_view name = launch_flag_name(tok);
        if (name == "--target-devices") {
            out.target_list = true;
        } else if (name == "--expert-device") {
            out.caller_expert = true;
        } else if (name == "--target-device") {
            if (const size_t eq = tok.find('='); eq != std::string_view::npos) {
                given_target = tok.substr(eq + 1);
            } else if (i + 1 < given.size()) {
                given_target = given[i + 1];
            }
        }
    }
    out.target_auto = (given_target == "auto");
    out.target_moved =
        !given_target.empty() && !out.target_auto &&
        (profile_target.empty() || !same_placement_device(given_target, profile_target));
    return out;
}

// True when an auto-applied default profile's multi-GPU split is dropped up
// front because the caller pinned `--target-device` to a different GPU without
// passing `--expert-device`. False for `--target-device auto`, which may still
// pick ExpertParallel and relies on resolve_auto_target_device() to roll back
// split flags and profile env defaults on single-GPU fallback.
inline bool launch_profile_drops_auto_split(
    const LaunchProfile & profile,
    const std::vector<std::string> & given,
    bool by_default) {
    if (!by_default) return false;
    const LaunchTargetOverride ov = inspect_launch_target_override(profile, given);
    return ov.target_moved && !ov.caller_expert;
}

// Profile flags the command line has not already set or dropped, flattened
// into argv tokens. `given` holds the tokens of the model block the profile
// applies to; `dropped` the flags its --no-<flag> tokens leave out.
// `by_default` is true for an auto-applied default profile, whose fixed
// `--expert-device` / `--draft-device` yield when the caller sets
// `--target-device auto` (deferring split-flag rollback to
// resolve_auto_target_device()) or pins a different resolved `--target-device`
// (which also drops split-only flags unless `--expert-device` was given); an
// explicit `--profile` keeps its qualified multi-GPU `--expert-device`.
inline std::vector<std::string> launch_profile_args(
    const LaunchProfile & profile,
    const std::vector<std::string> & given,
    const std::set<std::string> & dropped = {},
    bool by_default = false)
{
    // --draft-block-size reshapes a drafter loaded in process (--draft without
    // --draft-ipc-bin), and the engine refuses it otherwise; a profile sets it
    // only for such a block, so a model launched without its drafter still runs.
    const auto has = [&](const char * flag) {
        return std::find(given.begin(), given.end(), flag) != given.end();
    };
    const bool local_drafter = has("--draft") && !has("--draft-ipc-bin");
    const bool multi_gpu_profile = profile_is_multi_gpu(profile);
    const LaunchTargetOverride ov = inspect_launch_target_override(profile, given);
    const bool drop_auto_expert = by_default && (ov.target_auto || ov.target_moved);
    const bool drop_moved_split = by_default && ov.target_moved && !ov.caller_expert;
    std::vector<std::string> out;
    for (const LaunchProfileFlag & entry : profile.flags) {
        if (entry.flag == "--draft-block-size" && (!local_drafter || ov.target_list)) continue;
        if (entry.flag == "--expert-device" && (ov.target_list || drop_auto_expert)) continue;
        if (drop_moved_split &&
            (multi_gpu_profile ? is_multi_gpu_profile_only_flag(entry.flag)
                               : is_expert_split_only_flag(entry.flag))) {
            continue;
        }
        if (entry.flag == "--draft-device" && ((ov.target_auto && !multi_gpu_profile) || drop_auto_expert)) continue;
        bool explicit_flag = std::any_of(dropped.begin(), dropped.end(),
            [&](const std::string & flag) { return launch_flags_overlap(flag, entry.flag); });
        for (const std::string & token : given) {
            if (launch_flags_overlap(token, entry.flag)) {
                explicit_flag = true;
                break;
            }
        }
        if (explicit_flag) continue;
        out.push_back(entry.flag);
        if (!entry.value.empty()) out.push_back(entry.value);
    }
    return out;
}

}  // namespace luce::server
