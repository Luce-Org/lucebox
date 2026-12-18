// Only the isolated Vulkan target links this translation unit. Fail before
// device discovery: neither the public dispatch API nor Qwen scoring is usable.
#include "pflash_pool_shim.h"
#include "pflash/qwen35_drafter.h"
#include "pflash/pflash_compress.h"
#include <sys/stat.h>

namespace luce::common {
namespace {
constexpr const char * unavailable = "PFlash drafter is not available in the Vulkan launcher";
bool fail_unavailable() { set_last_error(unavailable); return false; }
// Match qwen35_loader.cpp's public identity contract, including ctime and
// descriptor identity during atomic pathname replacement. Do not substitute
// pflash_session_offload's different cache-key format.
std::string stat_identity(const std::string & path, const struct stat & s) {
    return path + "@" + std::to_string((long long)s.st_size) + ":" +
        std::to_string((long long)s.st_mtim.tv_sec) + "." + std::to_string((long long)s.st_mtim.tv_nsec) + ":" +
        std::to_string((long long)s.st_ctim.tv_sec) + "." + std::to_string((long long)s.st_ctim.tv_nsec) + ":" +
        std::to_string((unsigned long long)s.st_ino);
}
}
std::string pflash_file_identity(const std::string & path) {
    if (path.empty()) return {};
    struct stat s{};
    return ::stat(path.c_str(), &s) == 0 ? stat_identity(path, s) : path;
}
std::string pflash_file_identity_from_fd(const std::string & path, int fd) {
    if (path.empty()) return {};
    struct stat s{};
    return fd >= 0 && ::fstat(fd, &s) == 0 ? stat_identity(path, s) : pflash_file_identity(path);
}
bool load_drafter(const std::string &, int, DrafterContext &) { return fail_unavailable(); }
bool load_drafter(const std::string &, int, int, DrafterContext &) { return fail_unavailable(); }
bool load_qwen35_drafter(const std::string &, DrafterContext &) { return fail_unavailable(); }
bool validate_pflash_component_ggufs(const std::string &, const std::string &, const std::string &,
                                    const std::string &, const std::string &, std::string & error) {
    error = unavailable;
    return fail_unavailable();
}
void free_drafter_weights(DrafterContext & ctx) {
    // No scorer state can be allocated by this build.
    ctx.loaded = false;
    ctx.path.clear();
    ctx.loaded_assets_identity.clear();
}
void free_drafter(DrafterContext & ctx) {
    free_drafter_weights(ctx);
    if (ctx.backend) { ggml_backend_free(ctx.backend); ctx.backend = nullptr; }
    ctx.gpu = -1;
}
void drafter_offload_sessions(DrafterContext &) {}
std::vector<int32_t> drafter_score_and_compress(
    DrafterContext &, const std::vector<int32_t> &, float, int, int, int, int,
    const std::vector<PFlashTokenSpan> &, bool, const std::vector<PFlashTokenSpan> &,
    PFlashTokenSpan, const PFlashRequestMessages *, const std::vector<PFlashTokenSpan> &) {
    pflash_clear_kept_spans();
    fail_unavailable();
    return {};
}
bool qwen35_head_block_available(const TargetWeights &, std::string & error) {
    error = unavailable;
    return fail_unavailable();
}
void free_qwen35_drafter_state(DrafterContext &) {}
void free_qwen35_scoring_session(Qwen35ScoringSession &) {}
void qwen35_offload_sessions(DrafterContext &) {}
void qwen35_restore_sessions(DrafterContext &, Qwen35DrafterState &, const std::vector<int32_t> &) { fail_unavailable(); }
std::string qwen35_session_identity(const DrafterContext &, const Qwen35DrafterState &) { return {}; }
std::vector<ggml_tensor *> qwen35_session_tensors(const Qwen35ScoringSession &) { return {}; }
std::vector<int32_t> qwen35_score_and_compress(
    TargetWeights &, const std::vector<int32_t> &, float, int, int, int, int,
    const luce::pflash::PFlashSelectionConfig &, const std::vector<PFlashTokenSpan> &,
    std::vector<float> * scores) {
    if (scores) scores->clear();
    fail_unavailable(); return {};
}
std::vector<int32_t> qwen35_strict_score_and_compress(
    Qwen35DrafterState &, const std::vector<int32_t> &, float, int, int,
    const luce::pflash::PFlashSelectionConfig &, const std::vector<PFlashTokenSpan> &) { fail_unavailable(); return {}; }
std::vector<int32_t> qwen35_drafter_score_and_compress(
    DrafterContext &, const std::vector<int32_t> &, float, int, int, int, int,
    const luce::pflash::PFlashSelectionConfig &, const std::vector<PFlashTokenSpan> &) { fail_unavailable(); return {}; }
ggml_tensor * build_qwen35_causal_mask(ggml_context *, ggml_cgraph *, int, int) { fail_unavailable(); return nullptr; }
}  // namespace luce::common
