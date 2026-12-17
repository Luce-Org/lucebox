// Lightweight LoRA adapter specification shared between CLI parsing, backend
// planning, feature gating, and backend loaders. Kept free of ggml headers so
// policy-only unit tests (test_feature_gate) compile without the GPU stack.

#pragma once

#include <string>

namespace luce::common {

struct LoraAdapterSpec {
    std::string path;
    float       scale = 1.0f;

    bool operator==(const LoraAdapterSpec & other) const {
        return path == other.path && scale == other.scale;
    }
    bool operator!=(const LoraAdapterSpec & other) const {
        return !(*this == other);
    }
};

}  // namespace luce::common
