// Pure chat-codec name registry and architecture defaults.
//
// Kept dependency-free so policy-only unit tests (test_feature_gate) can
// verify model-card and PFlash codec readiness without linking chat_codec.cpp
// or the tokenizer stack.

#pragma once

#include <string>
#include <vector>

namespace luce::common {

inline std::string default_chat_codec_for_arch(const std::string & arch) {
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

inline const std::vector<std::string> & chat_codec_names() {
    static const std::vector<std::string> kNames = {
        "qwen4", "qwen3.8", "qwen3.6", "qwen3.5",
        "deepseek4.1", "deepseek4", "inkling2", "muse-glimmer", "nemochonk"
    };
    return kNames;
}

}  // namespace luce::common
