// The Vulkan launcher has no PFlash drafter. HttpServer still links the PFlash
// scoring window, which dispatches into the Qwen3.5 drafter. That drafter is
// built on the CUDA/HIP target stack (qwen35_target_graph.cpp, kv_cache.cpp,
// the vendored ggml-cuda tree), none of which is part of this build. Define its
// entry points as "not available" so every load fails cleanly and nothing runs.
#include "pflash/pflash_session_offload.h"
#include "pflash/qwen35_drafter.h"

namespace luce::common {

// File identity helpers also live in qwen35_loader.cpp. They only feed cache
// keys, and the identity of an unset or absent drafter path is all that is read.
std::string pflash_file_identity(const std::string & path) { return luce::pflash::pflash_file_identity(path); }
std::string pflash_file_identity_from_fd(const std::string & path, int) { return luce::pflash::pflash_file_identity(path); }

bool qwen35_head_block_available(const TargetWeights &, std::string & error) {
    error = "PFlash drafter is not available in the Vulkan launcher";
    return false;
}
bool load_qwen35_drafter(const std::string &, DrafterContext &) { return false; }
void free_qwen35_drafter_state(DrafterContext &) {}
void free_qwen35_scoring_session(Qwen35ScoringSession &) {}
void qwen35_offload_sessions(DrafterContext &) {}
void qwen35_restore_sessions(DrafterContext &, Qwen35DrafterState &, const std::vector<int32_t> &) {}
std::string qwen35_session_identity(const DrafterContext &, const Qwen35DrafterState &) { return {}; }
std::vector<ggml_tensor *> qwen35_session_tensors(const Qwen35ScoringSession &) { return {}; }

std::vector<int32_t> qwen35_score_and_compress(
    TargetWeights &, const std::vector<int32_t> &, float, int, int, int, int,
    const luce::pflash::PFlashSelectionConfig &, const std::vector<PFlashTokenSpan> &,
    std::vector<float> *) { return {}; }
std::vector<int32_t> qwen35_strict_score_and_compress(
    Qwen35DrafterState &, const std::vector<int32_t> &, float, int, int,
    const luce::pflash::PFlashSelectionConfig &, const std::vector<PFlashTokenSpan> &) { return {}; }

std::vector<int32_t> qwen35_drafter_score_and_compress(
    DrafterContext &, const std::vector<int32_t> &, float, int, int, int, int,
    const luce::pflash::PFlashSelectionConfig &, const std::vector<PFlashTokenSpan> &) { return {}; }
ggml_tensor * build_qwen35_causal_mask(ggml_context *, ggml_cgraph *, int, int) { return nullptr; }

}  // namespace luce::common
