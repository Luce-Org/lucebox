// DeepSeek4Backend implementation — AR-only decode, chunked prefill.
#include "deepseek4_roctx.h"

#include "deepseek4_backend.h"
#include "deepseek4_batch_engine.h"
#include "deepseek4_cluster.h"
#include "cluster/cluster_decision_hooks.h"
#include "thinking_budget.h"
#include "deepseek4_internal.h"
#include "deepseek4_image_spans.h"
#include "../common/paged_attention_config.h"
#include "deepseek4_image_budget.h"
#include "deepseek4_image_assembly.h"
#include "deepseek4_image_admission.h"
#include "../common/vision/image_decode.h"
#include "luce.h"
#include "deepseek4_snapshot.h"
#include "deepseek4_page_layout.h"
#include "deepseek4_residual_dump.h"
#include "common/dynamic_backend.h"
#include "common/io_utils.h"
#include "common/parallel_upload.h"
#include "common/peer_access.h"
#include "common/platform_env.h"
#include "common/env_defaults.h"
#include "common/sampler.h"
#ifdef LUCE_HAVE_GPU_SAMPLER
#include "common/geometric_sampler_cuda.h"
#endif
#include "common/sha1.h"
#include "common/dspark_head.h"
#include "pflash/pflash_compress.h"
#include "pflash/pflash_window.h"
#include "common/moe_hybrid_expert_cache.h"
#include "common/moe_hybrid_routing_stats.h"

#include <optional>
#include <nlohmann/json.hpp>

#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
#include "common/gpu_runtime_compat.h"
#endif

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
// ggml_cuda_uma_tiered_capacity (header-only, as server/src/common uses it).
#include "../../deps/llama.cpp/ggml/src/ggml-cuda/uma-budget.h"

#include <algorithm>
#include <charconv>
#include <system_error>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <cinttypes>
#include <fstream>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <limits>
#include <new>
#include <sstream>
#include <utility>

namespace luce::common {

class DeepSeek4ImagePrompt final : public ImagePromptPayload {
public:
    bool matches(const std::vector<int32_t> & tokens) const override {
        return tokens == prepared_.tokens;
    }
    std::vector<int32_t> cache_key(const std::vector<int32_t> & tokens) const override {
        if (!matches(tokens) || image_hashes_.size() != spans_.size()) return {};
        std::vector<int32_t> key = tokens;
        for (size_t i = 0; i < spans_.size(); ++i) {
            const auto & span = spans_[i];
            for (uint64_t p = span.block_begin; p < span.block_end; ++p) {
                uint64_t h = image_hashes_[i] ^ ((p - span.block_begin + 1) * 0x9E3779B97F4A7C15ull);
                h ^= h >> 33;
                h *= 0xFF51AFD7ED558CCDull;
                h ^= h >> 33;
                key[(size_t) p] = -1 - int32_t(h & 0x3FFFFFFF);
            }
        }
        return key;
    }
    vision::ImageSpanView spans() const { return {spans_.data(), spans_.size()}; }

private:
    friend class DeepSeek4Backend;
    DeepSeek4ImagePrompt(const DeepSeek4Backend * owner,
                        vision::PreparedImagePrompt prepared,
                        std::vector<EncodedImage> encoded,
                        size_t max_images)
        : owner_(owner), prepared_(std::move(prepared)), encoded_(std::move(encoded)),
          max_images_(max_images) {
        for (const auto & image : prepared_.images) spans_.push_back(image.layout.span);
        if (encoded_.size() == spans_.size()) {
            for (size_t i = 0; i < encoded_.size(); ++i) {
                uint64_t h = 0xCBF29CE484222325ull;
                for (uint8_t b : encoded_[i].bytes) h = (h ^ b) * 0x100000001B3ull;
                image_hashes_.push_back(h ^ (spans_[i].block_end - spans_[i].block_begin));
            }
        }
    }
    // `tokens` is the prompt from `offset` on, or a leading part of it.
    bool matches_suffix(const std::vector<int32_t> & tokens, size_t offset) const {
        return offset <= prepared_.tokens.size() &&
               tokens.size() <= prepared_.tokens.size() - offset &&
               std::equal(tokens.begin(), tokens.end(), prepared_.tokens.begin() + (ptrdiff_t) offset);
    }
    bool has_image_from(uint64_t position) const {
        return !spans_.empty() && spans_.back().block_end > position;
    }
    bool splits_image(uint64_t position) const {
        const auto * span = vision::image_block_at(spans(), position);
        return span && span->block_begin < position;
    }

    bool embed_chunk(const CpuEmbedder & embedder, size_t position, int count, float * output,
                     const std::function<bool()> & cancelled = {}) const {
        if (!output || count <= 0 || embedder.n_embd <= 0) return false;
        if (!wait_for_images(position, size_t(count), cancelled)) return false;
        std::vector<float> result;
        std::string error;
        const bool ok = vision::embed_image_prompt_chunk(
            prepared_, materialized_, embedder.n_vocab, size_t(embedder.n_embd),
            position, size_t(count),
            [&](const int32_t * ids, size_t n, float * rows) {
                return n <= size_t(std::numeric_limits<int>::max()) &&
                    embedder.embed(ids, int(n), rows);
            }, result, error, max_images_);
        if (ok) std::copy(result.begin(), result.end(), output);
        return ok;
    }

    // Streaming encode: images arrive in prompt order. A chunk waits only for
    // the images it contains; failure or cancellation releases every waiter.
    size_t images_needed(size_t position, size_t count) const {
        size_t needed = 0;
        for (size_t i = 0; i < spans_.size(); ++i) {
            if (spans_[i].block_begin < position + count && spans_[i].block_end > position) needed = i + 1;
        }
        return needed;
    }
    // `cancelled` (polled while waiting) lets a request that ends early stop
    // waiting for images it no longer needs.
    bool wait_for_images(size_t position, size_t count,
                         const std::function<bool()> & cancelled = {}) const {
        const size_t needed = images_needed(position, count);
        std::unique_lock<std::mutex> lock(stream_mutex_);
        while (!stream_failed_ && ready_ < needed) {
            if (cancelled && cancelled()) return false;
            stream_ready_.wait_for(lock, std::chrono::milliseconds(50));
        }
        return ready_ >= needed;
    }
    // Non-blocking: every image overlapping [position, position + count) is in.
    bool images_ready(size_t position, size_t count) const {
        const size_t needed = images_needed(position, count);
        std::lock_guard<std::mutex> lock(stream_mutex_);
        return ready_ >= needed;
    }
    void wait_images_for(size_t position, size_t count, int timeout_ms) const {
        const size_t needed = images_needed(position, count);
        std::unique_lock<std::mutex> lock(stream_mutex_);
        stream_ready_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                               [&] { return stream_failed_ || ready_ >= needed; });
    }
    bool stream_failed() const {
        std::lock_guard<std::mutex> lock(stream_mutex_);
        return stream_failed_;
    }
    // A new encode of every image; the stream settles when it ends.
    void begin_stream() const {
        std::lock_guard<std::mutex> lock(stream_mutex_);
        materialized_.assign(prepared_.images.size(), {});
        ready_ = 0;
        stream_failed_ = false;
        cancelled_.store(false);
    }
    void publish_image(size_t index, std::vector<float> rows) const {
        std::lock_guard<std::mutex> lock(stream_mutex_);
        materialized_[index] = std::move(rows);
        ready_ = index + 1;
        stream_ready_.notify_all();
    }
    void settle_stream(bool ok) const {
        std::lock_guard<std::mutex> lock(stream_mutex_);
        stream_failed_ = stream_failed_ || !ok;
        stream_ready_.notify_all();
    }
    // Stops a queued or running encode at its next image. The worker owns a
    // reference to the payload, so nothing needs to wait for it.
    void cancel_stream() const { cancelled_.store(true); }
    bool stream_cancelled() const { return cancelled_.load(); }
    bool complete() const {
        std::lock_guard<std::mutex> lock(stream_mutex_);
        return !materialized_.empty() && ready_ == materialized_.size();
    }

    const DeepSeek4Backend * const owner_;
    const vision::PreparedImagePrompt prepared_;
    const std::vector<EncodedImage> encoded_;
    const size_t max_images_;
    std::vector<vision::TokenSpan> spans_;
    std::vector<uint64_t> image_hashes_;
    mutable std::vector<std::vector<float>> materialized_;
    mutable std::mutex stream_mutex_;
    mutable std::condition_variable stream_ready_;
    mutable size_t ready_ = 0;
    mutable bool stream_failed_ = false;
    mutable std::atomic<bool> cancelled_{false};
};

static bool ds4_device_integrated(int device);
static size_t ds4_device_headroom_bytes(int device);

namespace {
using Clock = std::chrono::steady_clock;

static double elapsed_s(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

static uint64_t elapsed_us(Clock::time_point start, Clock::time_point end) {
    return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
}

// True only when the variable is set to "0" (a default-on switch turned off).
static bool env_flag_disabled(const char * name) {
    const char * value = std::getenv(name);
    return value && std::strcmp(value, "0") == 0;
}

static int deepseek4_late_context_begin() {
    static const int late_context_begin = [] {
        const char * raw = std::getenv("LUCE_DS4_LATE_CONTEXT_BEGIN");
        if (!raw || !*raw) return 32768;
        char * end = nullptr;
        const long parsed = std::strtol(raw, &end, 10);
        return end && end != raw && *end == '\0' && parsed > 0 &&
                       parsed <= 262144
            ? (int) parsed
            : 32768;
    }();
    return late_context_begin;
}


// The expert usage profile that ranks placement: LUCE_DS4_HOTNESS_CSV, or
// else the route counts earlier runs learned into LUCE_DS4_ROUTING_STATS_OUT.
static const char * ds4_usage_profile_path() {
    const char * given = std::getenv("LUCE_DS4_HOTNESS_CSV");
    if (given && *given) return given;
    const char * learned = std::getenv("LUCE_DS4_ROUTING_STATS_OUT");
    if (learned && *learned && std::ifstream(learned).good()) return learned;
    return nullptr;
}

struct AffineMmqPrefillScope {
    bool active = false;

    explicit AffineMmqPrefillScope(bool speculative_decode) {
        // A dedicated phase-only switch matters here: setting the ordinary
        // MMQ opt-in in the server environment exposes it while DSpark's
        // persistent graphs are initialized, before this scope exists. Keep
        // the master switch absent at startup and raise it only around the
        // target prefill call.
        static const bool configured =
            env_flag_enabled("LUCE_CUDA_MMQ_FP2_AFFINE_PREFILL_ONLY");
        active = speculative_decode && configured;
        set_enabled(true);
    }

    void set_enabled(bool enabled) {
        if (!active) return;
        if (enabled) {
            set_environment_variable(
                "LUCE_CUDA_MMQ_FP2_AFFINE", "1", true);
            unset_environment_variable(
                "LUCE_CUDA_MMQ_FP2_AFFINE_RUNTIME_DISABLE");
        } else {
            unset_environment_variable("LUCE_CUDA_MMQ_FP2_AFFINE");
            set_environment_variable(
                "LUCE_CUDA_MMQ_FP2_AFFINE_RUNTIME_DISABLE", "1", true);
        }
    }

    ~AffineMmqPrefillScope() {
        if (active) {
            set_enabled(false);
        }
    }
};

struct PackedFp3DecodeScope {
    bool active = false;

    explicit PackedFp3DecodeScope(bool speculative_decode) {
        // The packed FP3 MMVQ specialization is faster for q4 verification
        // on gfx1151, but slower for the heterogeneous expert sub-batches
        // used by bulk prefill. Keep the configured kernel available to the
        // decoder while selecting the reference FP3 kernel during prefill.
        active = speculative_decode &&
            env_flag_enabled(
                "LUCE_CUDA_MMVQ_MOE_FP3_PACKED24_DECODE_ONLY") &&
            env_flag_enabled("LUCE_CUDA_MMVQ_MOE_FP3_PACKED24");
        if (active) {
            set_environment_variable(
                "LUCE_CUDA_MMVQ_MOE_FP3_PACKED24_RUNTIME_DISABLE",
                "1", true);
        }
    }

    ~PackedFp3DecodeScope() {
        if (active) {
            unset_environment_variable(
                "LUCE_CUDA_MMVQ_MOE_FP3_PACKED24_RUNTIME_DISABLE");
        }
    }
};
static bool positive_env_double(const char * name, double fallback,
                                double & out, std::string * err) {
    out = fallback;
    const char * raw = std::getenv(name);
    if (!raw || !*raw) return true;
    char * end = nullptr;
    const double parsed = std::strtod(raw, &end);
    if (end == raw || *end != '\0' || !std::isfinite(parsed) ||
        parsed <= 0.0) {
        if (err) {
            *err = std::string(name) + " must be a finite value greater than zero";
        }
        return false;
    }
    out = parsed;
    return true;
}

static bool env_int_in_range(const char * name, int fallback,
                             int minimum, int maximum,
                             int & out, std::string * err) {
    out = fallback;
    const char * raw = std::getenv(name);
    if (!raw || !*raw) return true;

    int parsed = 0;
    const char * end = raw + std::strlen(raw);
    const auto result = std::from_chars(raw, end, parsed);
    if (result.ec != std::errc{} || result.ptr != end ||
        parsed < minimum || parsed > maximum) {
        if (err) {
            *err = std::string(name) + " must be an integer from " +
                   std::to_string(minimum) + " through " +
                   std::to_string(maximum);
        }
        return false;
    }
    out = parsed;
    return true;
}

static bool is_gfx_device(int gpu, const char * arch) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    cudaDeviceProp prop{};
    return cudaGetDeviceProperties(&prop, gpu) == cudaSuccess &&
           std::strncmp(prop.gcnArchName, arch, std::strlen(arch)) == 0;
#else
    (void) gpu;
    (void) arch;
    return false;
#endif
}

static bool configure_dspark_mmvq_defaults(int gpu, bool spec, bool paged) {
    if (env_flag_enabled("LUCE_DS4_Q6_VERIFY")) {
        std::fprintf(stderr,
                     "[deepseek4] q=6 verification is unsupported; use q=5\n");
        return false;
    }
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (!spec) {
        return true;
    }

    cudaDeviceProp prop{};
    const bool have_prop = cudaGetDeviceProperties(&prop, gpu) == cudaSuccess;
    const bool qualified_wave32 = have_prop &&
        (std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0 ||
         std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0);
    // DSpark verifies five nearby proposals whose routed-expert sets overlap.
    // The grouped ROCmFP4 kernel preserves every dot/reduction order while
    // reusing those expert rows. Scope the default type mask to ROCmFP4-fast;
    // explicit process settings always win.
    if (qualified_wave32 && !paged) {
        if (std::getenv("LUCE_MMID_GROUPED") == nullptr &&
            set_environment_variable("LUCE_MMID_GROUPED", "1", false) != 0) {
            std::fprintf(stderr,
                         "[deepseek4] failed to enable grouped ROCmFP4 MMID\n");
            return false;
        }
        if (std::getenv("LUCE_MMID_GROUPED_TYPES") == nullptr &&
            set_environment_variable("LUCE_MMID_GROUPED_TYPES", "16", false) != 0) {
            std::fprintf(stderr,
                         "[deepseek4] failed to select grouped ROCmFP4 MMID\n");
            return false;
        }
    }

    // q=5 verification is an explicit AMD-only path and needs the plain quantized
    // verifier matmuls to stay on MMVQ. The process-wide crossover applies to
    // both owners in the heterogeneous graph, so set it before inspecting the
    // target device (which is gfx1201 in the R9700 + gfx1151 launch).
    if (env_flag_enabled("LUCE_DS4_Q5_VERIFY")) {
        if (std::getenv("LUCE_MMVQ_MAX_NCOLS") == nullptr &&
            set_environment_variable("LUCE_MMVQ_MAX_NCOLS", "5", false) != 0) {
            std::fprintf(stderr,
                         "[deepseek4] failed to set LUCE_MMVQ_MAX_NCOLS=5\n");
            return false;
        }
        if (std::strcmp(std::getenv("LUCE_MMVQ_MAX_NCOLS"), "5") == 0) {
            std::fprintf(stderr,
                         "[deepseek4] AMD DSpark q=5: defaulting "
                         "LUCE_MMVQ_MAX_NCOLS=5\n");
        }

        const char * fp4_x4 = std::getenv("LUCE_CUDA_MMVQ_FP4_X4");
        if (!fp4_x4 && set_environment_variable("LUCE_CUDA_MMVQ_FP4_X4", "1", false) != 0) {
            std::fprintf(stderr,
                         "[deepseek4] failed to enable ROCmFP4 x4 MMVQ\n");
            return false;
        }
        fp4_x4 = std::getenv("LUCE_CUDA_MMVQ_FP4_X4");
        // Zero deliberately selects the generic five-column MMVQ fallback.
        if (!fp4_x4 ||
            (std::strcmp(fp4_x4, "0") != 0 &&
             std::strcmp(fp4_x4, "1") != 0)) {
            std::fprintf(stderr,
                         "[deepseek4] LUCE_CUDA_MMVQ_FP4_X4 must be 0 or 1\n");
            return false;
        }

        if (std::strcmp(fp4_x4, "1") == 0 &&
            std::getenv("LUCE_CUDA_MMVQ_FP4_Q5_X4_PLUS1") == nullptr &&
            qualified_wave32 &&
            set_environment_variable("LUCE_CUDA_MMVQ_FP4_Q5_X4_PLUS1", "1", false) == 0) {
            std::fprintf(stderr,
                         "[deepseek4] %s DSpark q5: defaulting "
                         "ROCmFP4 x4+1 MMVQ\n",
                         prop.gcnArchName);
        }
        return true;
    }

    if (std::getenv("LUCE_MMVQ_MAX_NCOLS") != nullptr) {
        return true;
    }

    if (!have_prop ||
        std::strncmp(prop.gcnArchName, "gfx1151", 7) != 0) {
        return true;
    }

    if (set_environment_variable("LUCE_MMVQ_MAX_NCOLS", "4", false) == 0) {
        std::fprintf(stderr,
                     "[deepseek4] gfx1151 DSpark: defaulting "
                     "LUCE_MMVQ_MAX_NCOLS=4\n");
    }
#else
    (void) gpu;
#endif
    return true;
}

// Monolithic paged serving packs up to sixteen chronological prompt rows.
// The gfx1151 dense ROCmFP4 weight-reuse kernel preserves single-column
// arithmetic through that width. Keep those projections on MMVQ while
// honoring an explicit LUCE_MMVQ_MAX_NCOLS setting.
static void configure_gfx1151_paged_mmvq_default(int gpu, bool paged_attention,
                                                bool spec) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (!paged_attention || spec ||
        !is_gfx_device(gpu, "gfx1151")) {
        return;
    }
    if (std::getenv("LUCE_MMVQ_MAX_NCOLS") == nullptr &&
        set_environment_variable("LUCE_MMVQ_MAX_NCOLS", "16", false) == 0) {
        std::fprintf(stderr,
                     "[deepseek4] gfx1151 paged serving: defaulting "
                     "LUCE_MMVQ_MAX_NCOLS=16 (ROCmFP4 weight-reuse MMVQ)\n");
    }
    for (const char * name : {"LUCE_CUDA_MMVQ_FP4_X4",
                              "LUCE_CUDA_MMVQ_FP4_Q5_X4_PLUS1",
                              "LUCE_CUDA_MMVQ_MOE_FP3_PACKED24"}) {
        if (set_environment_variable(name, "1", false) != 0) {
            std::fprintf(stderr, "[deepseek4] failed to default %s=1\n", name);
        }
    }
#else
    (void) gpu;
    (void) paged_attention;
#endif
}

#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
// One gfx1151 device-profile entry: a process default installed only when
// the variable is unset. An explicit value, including 0, is an operator
// override and the per-path kill switch, so it is never overwritten.
struct Gfx1151ProfileDefault {
    const char * name;
    const char * value;
};

// Returns false only when the environment could not be updated. `changed`
// reports whether at least one default was installed, so the caller prints
// its banner once and only when the profile actually acted.
static bool apply_gfx1151_profile_defaults(
        const Gfx1151ProfileDefault * defaults, size_t count, bool & changed) {
    for (size_t i = 0; i < count; ++i) {
        const Gfx1151ProfileDefault & setting = defaults[i];
        if (std::getenv(setting.name) != nullptr) {
            continue;
        }
        if (set_environment_variable(setting.name, setting.value, false) != 0) {
            std::fprintf(stderr,
                         "[deepseek4] failed to set %s=%s\n",
                         setting.name, setting.value);
            return false;
        }
        changed = true;
    }
    return true;
}
#endif

// gfx1151 DSpark device profile. The qualified Strix Halo configuration is
// the fused whole-model verifier driven by the acceptance-and-cost adaptive
// width controller over q2..q5 (q5 is the cap, not a fixed width), plus the
// exact-path buffer and padding defaults it was measured with (8K 317/42,
// 123K 281/36 tok/s, identical output). It runs before the MMVQ crossover
// defaults, which read LUCE_DS4_Q5_VERIFY.
//
// LUCE_DS4_SPARSE_DECODE_FLASH is deliberately not part of the profile:
// it can change generated tokens and stays an explicit opt-in (64ed6f97a;
// test_failed_init_preserves_sparse_opt_in asserts init() leaves it alone).
// Returns false when a default could not be installed, so init() never
// continues with a partially applied verifier profile.
static bool configure_gfx1151_dspark_verifier_defaults(int gpu, bool spec) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (!spec ||
        !is_gfx_device(gpu, "gfx1151")) {
        return true;
    }

    constexpr Gfx1151ProfileDefault defaults[] = {
        // Fused verify is part of the qualified configuration: without it
        // the dense full-expert verify path makes q5 cost more than q4 and
        // the controller never promotes.
        {"LUCE_DS4_Q5_VERIFY", "1"},
        {"LUCE_DS4_ADAPTIVE_WIDTH", "1"},
        {"LUCE_DS4_FUSED_VERIFY", "1"},
        // A q5 verifier advances through four ratio-4 phases. Narrow
        // compressed-history buckets create short-lived graph shapes and
        // repeatedly recapture the native HIP graph. A 128-row bucket
        // reduced a 256-token 123K run from ten verifier shapes to six, while
        // the extra masked work stayed below the saved build/recapture cost
        // at both 32K and 123K.
        {"LUCE_DS4_COMP_PAD_STRIDE", "128"},
        // Compact pinned host buffers remove repeated pageable copies from
        // rollback and from the three-layer drafter context without changing
        // the target graph or accepted tokens.
        {"LUCE_DS4_PINNED_ROLLBACK", "1"},
        {"LUCE_DS4_DRAFT_CONTEXT_KV_CACHE", "1"},
        // Greedy speculative verification consumes only the winning token
        // per lane. Reducing the vocabulary logits on-device avoids copying
        // q*n_vocab floats back to the host and selects the same IDs.
        // Callers that explicitly request verifier logits still receive them.
        {"LUCE_DS4_GPU_ARGMAX_VERIFY", "1"},
    };
    bool changed = false;
    if (!apply_gfx1151_profile_defaults(
            defaults, sizeof(defaults) / sizeof(defaults[0]), changed)) {
        return false;
    }
    if (changed) {
        std::fprintf(stderr,
                     "[deepseek4] gfx1151 DSpark: defaulting fused verify with "
                     "adaptive width (q2-q5), 128-row graph padding, pinned "
                     "rollback state, and GPU argmax on\n");
    }
    return true;
#else
    (void) gpu;
    return true;
#endif
}

static ggml_mixed_mmq_policy gfx1151_mix_mmq_prefill_policy(
        int gpu, PrefillAttentionMode mode) {
    // Read explicit policy without changing the process environment. The
    // returned value is carried by this model's graph operations.
    const char * value = std::getenv("LUCE_DS4_MIX_MMQ_PREFILL");
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, gpu) == cudaSuccess) {
        return deepseek4_mix_mmq_prefill_policy(mode, prop.gcnArchName, value);
    }
#else
    (void) gpu;
    (void) mode;
#endif
    return deepseek4_mix_mmq_prefill_policy(mode, nullptr, value);
}

static bool configure_gfx1151_sparse_prefill_kernel_defaults(
        int gpu, PrefillAttentionMode mode) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (mode != PrefillAttentionMode::Sparse) {
        return true;
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, gpu) != cudaSuccess ||
        std::strncmp(prop.gcnArchName, "gfx1151", 7) != 0) {
        return true;
    }

    // gfx1151 sparse-prefill kernel profile: the rocWMMA streaming and dense
    // high-ratio attention paths, the indexer m32 cache, F16 indexer queries,
    // F16 selected-KV transport, and the analytic causal window were
    // qualified together (identical output, +10% prefill from the causal
    // window alone).
    constexpr Gfx1151ProfileDefault defaults[] = {
        {"GGML_CUDA_MLA_STREAM_WMMA", "1"},
        {"GGML_CUDA_MLA_STREAM_WMMA_HEAD_GROUPS", "2"},
        {"GGML_CUDA_MLA_DENSE_WMMA", "1"},
        {"GGML_CUDA_MLA_DENSE_HIGH_RATIO", "1"},
        {"GGML_DS4_INDEXER_M32_CACHE_B", "1"},
        {"LUCE_DS4_INDEXER_F16_Q", "1"},
        {"LUCE_DS4_PREFILL_F16_KV_ALL", "1"},
        {"LUCE_DS4_DIRECT_CONTIGUOUS_CAUSAL", "1"},
    };
    bool changed = false;
    if (!apply_gfx1151_profile_defaults(
            defaults, sizeof(defaults) / sizeof(defaults[0]), changed)) {
        return false;
    }
    if (changed) {
        std::fprintf(stderr,
                     "[deepseek4] gfx1151 sparse prefill: defaulting "
                     "qualified WMMA, F16-KV, and indexer kernels on\n");
    }
#else
    (void) gpu;
    (void) mode;
#endif
    return true;
}

static void configure_gfx1201_hybrid_sub_batch_default(int gpu) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (std::getenv("LUCE_MMQ_SUB_BATCH") != nullptr) {
        return;
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, gpu) != cudaSuccess ||
        std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0) {
        return;
    }

    // The generic HIP fallback is q=1 because reduced-stack MMQ is unsafe on
    // older AMD parts.  ROCmFPX MMVQ on gfx1201 is qualified through q=4;
    // using that width removes 75% of hot-owner launches while retaining the
    // stable vector kernel instead of the pathological full-batch MMQ path.
    if (set_environment_variable("LUCE_MMQ_SUB_BATCH", "4", false) == 0) {
        std::fprintf(stderr,
                     "[deepseek4] gfx1201 hybrid prefill: defaulting hot "
                     "expert sub-batch to 4\n");
    }
#else
    (void) gpu;
#endif
}

struct Ds4MoeTpConfig {
    bool requested = false;
    bool in_process = false;
    bool backend_valid = true;
    PlacementBackend secondary_backend = PlacementBackend::Auto;
    int secondary_gpu = 0;
    bool all_on_secondary = false;
    bool concentrate_secondary = false;
    bool profile_hot_on_secondary = false;
};

static Ds4MoeTpConfig ds4_moe_tp_config(int local_gpu) {
    Ds4MoeTpConfig result;
    result.requested = env_flag_enabled("LUCE_DS4_MOE_TP");
    result.in_process = result.requested &&
        env_flag_enabled("LUCE_DS4_MOE_TP_INPROC");
    result.all_on_secondary = result.requested &&
        env_flag_enabled("LUCE_DS4_MOE_TP_ALL_COLD");
    result.concentrate_secondary = result.requested &&
        env_flag_enabled("LUCE_DS4_MOE_TP_CONCENTRATE_COLD");
    result.profile_hot_on_secondary = result.in_process &&
        env_flag_enabled("LUCE_DS4_MOE_TP_PEER_HOT");

    const char * raw = std::getenv("LUCE_DS4_MOE_TP_BACKEND");
    if (!raw || !*raw) raw = std::getenv("LUCE_MOE_TP_BACKEND");
    if (!raw || !*raw) {
#if defined(LUCE_BACKEND_MIXED)
        result.secondary_backend =
            compiled_placement_backend() == PlacementBackend::Cuda
            ? PlacementBackend::Hip : PlacementBackend::Cuda;
#else
        result.secondary_backend = compiled_placement_backend();
#endif
    } else {
        result.backend_valid = parse_placement_backend(
            raw, result.secondary_backend) &&
            result.secondary_backend != PlacementBackend::Auto;
    }

    const char * gpu_raw = std::getenv("LUCE_DS4_MOE_TP_GPU");
    if (!gpu_raw || !*gpu_raw) {
        gpu_raw = std::getenv("LUCE_MOE_EXPERT_COMPUTE_IPC_GPU");
    }
    if (gpu_raw && *gpu_raw) {
        result.secondary_gpu = std::max(0, std::atoi(gpu_raw));
    } else if (result.backend_valid &&
               result.secondary_backend != compiled_placement_backend()) {
        // CUDA and HIP have independent device namespaces. The first device
        // in the peer runtime is therefore backend:0 even when the target is
        // also device zero in its own runtime.
        result.secondary_gpu = 0;
    } else {
        result.secondary_gpu = local_gpu == 0 ? 1 : 0;
    }
    return result;
}

static bool ds4_draft_backend(PlacementBackend & out) {
    const char * raw = std::getenv("LUCE_DS4_DRAFT_BACKEND");
    if (!raw || !*raw) {
        out = compiled_placement_backend();
        return true;
    }
    return parse_placement_backend(raw, out) &&
           out != PlacementBackend::Auto;
}

static double gib(uint64_t bytes) {
    return (double) bytes / 1024.0 / 1024.0 / 1024.0;
}

static void add_step_tel(DeepSeek4StepTelemetry & dst, const DeepSeek4StepTelemetry & src) {
    dst.total_us += src.total_us;
    dst.embed_us += src.embed_us;
    dst.hc_pre_attn_us += src.hc_pre_attn_us;
    dst.hc_pre_build_us += src.hc_pre_build_us;
    dst.hc_pre_input_us += src.hc_pre_input_us;
    dst.hc_pre_compute_us += src.hc_pre_compute_us;
    dst.attn_build_us += src.attn_build_us;
    dst.attn_compute_us += src.attn_compute_us;
    dst.attn_read_us += src.attn_read_us;
    dst.full_graph_build_us += src.full_graph_build_us;
    dst.full_graph_set_us += src.full_graph_set_us;
    dst.full_graph_compute_us += src.full_graph_compute_us;
    dst.full_graph_read_us += src.full_graph_read_us;
    dst.engram_read_us += src.engram_read_us;
    dst.engram_apply_us += src.engram_apply_us;
    dst.hc_post_attn_us += src.hc_post_attn_us;
    dst.hc_pre_ffn_us += src.hc_pre_ffn_us;
    dst.ffn_build_us += src.ffn_build_us;
    dst.ffn_compute_us += src.ffn_compute_us;
    dst.ffn_read_us += src.ffn_read_us;
    dst.route_build_us += src.route_build_us;
    dst.route_compute_us += src.route_compute_us;
    dst.route_read_us += src.route_read_us;
    dst.route_select_us += src.route_select_us;
    dst.ffn_eval_us += src.ffn_eval_us;
    dst.ffn_hot_us += src.ffn_hot_us;
    dst.ffn_cold_us += src.ffn_cold_us;
    dst.ffn_combine_us += src.ffn_combine_us;
    dst.ffn_partition_us += src.ffn_partition_us;
    dst.ffn_hot_graph_builds += src.ffn_hot_graph_builds;
    dst.ffn_hot_graph_hits += src.ffn_hot_graph_hits;
    dst.ffn_cold_graph_builds += src.ffn_cold_graph_builds;
    dst.ffn_cold_graph_hits += src.ffn_cold_graph_hits;
    dst.hc_post_ffn_us += src.hc_post_ffn_us;
    dst.output_us += src.output_us;
    dst.sample_us += src.sample_us;
    dst.emit_us += src.emit_us;
    dst.hot_selected += src.hot_selected;
    dst.cold_selected += src.cold_selected;
}

static double ms(uint64_t us) {
    return (double)us / 1000.0;
}

static uint64_t layer_expert_bytes(const DeepSeek4Layer & layer, int n_expert) {
    if (n_expert <= 0) return 0;
    uint64_t bytes = 0;
    const ggml_tensor * exps[3] = { layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps };
    for (int p = 0; p < 3; ++p) {
        if (!exps[p]) continue;
        uint64_t part_bytes = ggml_nbytes(exps[p]);
        if (exps[p]->type == GGML_TYPE_LUCE_LUTVQ) {
            if (!layer.lutvq[p].expert_codes_bytes.empty()) {
                uint64_t sum_codes = 0;
                for (uint64_t cb : layer.lutvq[p].expert_codes_bytes) sum_codes += cb;
                part_bytes += sum_codes + (uint64_t) n_expert * 32u;
            } else {
                if (layer.lutvq[p].codes) part_bytes += ggml_nbytes(layer.lutvq[p].codes);
                if (layer.lutvq[p].index) part_bytes += ggml_nbytes(layer.lutvq[p].index);
            }
        }
        bytes += (part_bytes + (uint64_t) n_expert - 1) / (uint64_t) n_expert;
    }
    return bytes;
}

static uint64_t layer_expert_bytes_exact(const DeepSeek4Layer & layer, int n_expert, int expert_id) {
    if (n_expert <= 0 || expert_id < 0 || expert_id >= n_expert) return 0;
    uint64_t bytes = 0;
    const ggml_tensor * exps[3] = { layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps };
    for (int p = 0; p < 3; ++p) {
        if (!exps[p]) continue;
        if (exps[p]->type == GGML_TYPE_LUCE_LUTVQ &&
            layer.lutvq[p].expert_codes_bytes.size() == (size_t) n_expert) {
            bytes += (uint64_t) exps[p]->nb[2] +
                     layer.lutvq[p].expert_codes_bytes[(size_t) expert_id] + 32u;
        } else {
            uint64_t part_bytes = ggml_nbytes(exps[p]);
            if (exps[p]->type == GGML_TYPE_LUCE_LUTVQ) {
                if (layer.lutvq[p].codes) part_bytes += ggml_nbytes(layer.lutvq[p].codes);
                if (layer.lutvq[p].index) part_bytes += ggml_nbytes(layer.lutvq[p].index);
            }
            bytes += (part_bytes + (uint64_t) n_expert - 1) / (uint64_t) n_expert;
        }
    }
    return bytes;
}

static uint64_t ds4_lutvq_fixed_overhead_bytes(const DeepSeek4Weights & w) {
    uint64_t total = 0;
    for (const DeepSeek4Layer & L : w.layers) {
        for (int p = 0; p < 3; ++p) {
            total += L.lutvq[p].fixed_lut_bytes;
        }
    }
    return total;
}

static bool ds4_has_lutvq_experts(const DeepSeek4Weights & w) {
    for (const DeepSeek4Layer & L : w.layers) {
        if ((L.ffn_gate_exps && L.ffn_gate_exps->type == GGML_TYPE_LUCE_LUTVQ) ||
            (L.ffn_up_exps   && L.ffn_up_exps->type   == GGML_TYPE_LUCE_LUTVQ) ||
            (L.ffn_down_exps && L.ffn_down_exps->type == GGML_TYPE_LUCE_LUTVQ)) {
            return true;
        }
    }
    return false;
}

static uint64_t layer_shared_expert_bytes(const DeepSeek4Layer & layer) {
    uint64_t bytes = 0;
    if (layer.ffn_gate_shexp) bytes += ggml_nbytes(layer.ffn_gate_shexp);
    if (layer.ffn_up_shexp) bytes += ggml_nbytes(layer.ffn_up_shexp);
    if (layer.ffn_down_shexp) bytes += ggml_nbytes(layer.ffn_down_shexp);
    return bytes;
}

struct Ds4ExpertMemoryInfo {
    std::vector<uint64_t> layer_expert_bytes;
    uint64_t total_expert_bytes = 0;
    uint64_t bytes_per_uniform_round = 0;
    uint64_t hot_bytes = 0;
    uint64_t cold_bytes = 0;
    int total_hot = 0;
    int total_cold = 0;
};

struct Ds4HybridBudgetInfo {
    Ds4ExpertMemoryInfo mem;
    size_t gpu_free = 0;
    size_t gpu_total = 0;
    uint64_t core_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t warm_bytes = 256ULL * 1024 * 1024;
    uint64_t safety_bytes = 512ULL * 1024 * 1024;
    uint64_t expert_budget = 0;
    int max_hot_per_layer = 0;
};

static bool compute_ds4_expert_memory_info(const DeepSeek4Weights & w,
                                           const MoeHybridPlacement * placement,
                                           Ds4ExpertMemoryInfo & out,
                                           std::string * err) {
    out = {};
    out.layer_expert_bytes.assign((size_t) w.n_layer, 0);
    const bool exact_lutvq = ds4_has_lutvq_experts(w);
    const uint64_t lut_overhead = ds4_lutvq_fixed_overhead_bytes(w);
    for (int il = 0; il < w.n_layer; ++il) {
        const uint64_t bytes = layer_expert_bytes(w.layers[(size_t) il], w.n_expert);
        out.layer_expert_bytes[(size_t) il] = bytes;
        if (exact_lutvq) {
            for (int e = 0; e < w.n_expert; ++e) {
                out.total_expert_bytes += layer_expert_bytes_exact(w.layers[(size_t) il], w.n_expert, e);
            }
        } else {
            out.total_expert_bytes += bytes * (uint64_t) w.n_expert;
        }
        out.bytes_per_uniform_round += bytes;
    }
    out.total_expert_bytes += lut_overhead;
    if (out.bytes_per_uniform_round == 0) {
        if (err) *err = "expert tensor metadata missing after partial load";
        return false;
    }
    if (!placement) return true;
    if (!placement->matches(w.n_layer, w.n_expert, w.n_expert_used)) {
        if (err) *err = "placement does not match DS4 dimensions";
        return false;
    }
    out.total_hot = placement->total_hot;
    out.total_cold = w.n_layer * w.n_expert - placement->total_hot;
    for (int il = 0; il < w.n_layer; ++il) {
        if (exact_lutvq) {
            std::vector<uint8_t> is_hot((size_t) w.n_expert, 0);
            for (int32_t e : placement->hot_expert_ids[(size_t) il]) {
                if (e >= 0 && e < w.n_expert) is_hot[(size_t) e] = 1;
            }
            for (int e = 0; e < w.n_expert; ++e) {
                const uint64_t eb = layer_expert_bytes_exact(w.layers[(size_t) il], w.n_expert, e);
                if (is_hot[(size_t) e]) out.hot_bytes += eb;
                else out.cold_bytes += eb;
            }
        } else {
            const uint64_t layer_bytes = out.layer_expert_bytes[(size_t) il];
            const uint64_t hot_count = (uint64_t) placement->hot_counts[(size_t) il];
            out.hot_bytes += layer_bytes * hot_count;
            out.cold_bytes += layer_bytes * ((uint64_t) w.n_expert - hot_count);
        }
    }
    if (out.total_hot > 0) out.hot_bytes += lut_overhead;
    if (out.total_cold > 0) out.cold_bytes += lut_overhead;
    return true;
}

static void log_ds4_expert_memory_info(const char * tag,
                                       const Ds4ExpertMemoryInfo & info,
                                       int n_layer) {
    (void) n_layer;
    std::fprintf(stderr,
                 "[deepseek4] %s expert_memory: total=%.2f GiB uniform_round=%.2f MiB hot=%d %.2f GiB cold=%d %.2f GiB\n",
                 tag,
                 gib(info.total_expert_bytes),
                 (double) info.bytes_per_uniform_round / 1024.0 / 1024.0,
                 info.total_hot,
                 gib(info.hot_bytes),
                 info.total_cold,
                 gib(info.cold_bytes));
}

static uint64_t estimate_ds4_cache_bytes(const DeepSeek4Weights & w, int max_ctx) {
    return deepseek4_estimate_cache_bytes(w, max_ctx);
}

static void fill_prefix_hot_placement(const DeepSeek4Weights & w,
                                      int hot_per_layer,
                                      MoeHybridPlacement & out) {
    out = {};
    out.n_layer = w.n_layer;
    out.n_expert = w.n_expert;
    out.n_expert_used = w.n_expert_used;
    out.hot_counts.assign((size_t) w.n_layer, hot_per_layer);
    out.hot_expert_ids.resize((size_t) w.n_layer);
    out.total_hot = hot_per_layer * w.n_layer;
    for (int il = 0; il < w.n_layer; ++il) {
        auto & ids = out.hot_expert_ids[(size_t) il];
        ids.reserve((size_t) hot_per_layer);
        for (int ie = 0; ie < hot_per_layer; ++ie) {
            ids.push_back((int32_t) ie);
        }
    }
}

// Cross-runtime joins are much more expensive than native peer handoffs. Keep
// approximately the same expert residency as the uniform placement, but
// concentrate the cold owner into complete layers. A partial cold layer costs
// another cross-runtime join and some CUDA prefill paths require a complete
// expert stack, so retain the small remainder on the target backend.
static int fill_concentrated_cold_placement(const DeepSeek4Weights & w,
                                            int hot_per_layer,
                                            MoeHybridPlacement & out) {
    out = {};
    out.n_layer = w.n_layer;
    out.n_expert = w.n_expert;
    out.n_expert_used = w.n_expert_used;
    out.hot_counts.assign((size_t) w.n_layer, w.n_expert);
    out.hot_expert_ids.resize((size_t) w.n_layer);

    const int requested_cold =
        w.n_layer * std::max(0, w.n_expert - hot_per_layer);
    int cold_remaining = w.n_expert > 0
        ? requested_cold / w.n_expert * w.n_expert : 0;
    const int retained_local = requested_cold - cold_remaining;
    for (int il = w.n_layer - 1; il >= 0; --il) {
        const int cold = std::min(w.n_expert, cold_remaining);
        const int hot = w.n_expert - cold;
        out.hot_counts[(size_t) il] = hot;
        auto & ids = out.hot_expert_ids[(size_t) il];
        ids.reserve((size_t) hot);
        for (int ie = 0; ie < hot; ++ie) {
            ids.push_back((int32_t) ie);
        }
        out.total_hot += hot;
        cold_remaining -= cold;
    }
    return retained_local;
}

static bool fill_profiled_hot_placement(const DeepSeek4Weights & w,
                                        int hot_per_layer,
                                        const char * profile_path,
                                        bool profile_hot_on_secondary,
                                        MoeHybridPlacement & out,
                                        std::string * err) {
    MoeHybridRoutingStats stats;
    if (!MoeHybridRoutingStats::load_csv(profile_path, stats, err)) {
        return false;
    }
    if (stats.n_layer != w.n_layer || stats.n_expert != w.n_expert) {
        if (err) {
            *err = "routing profile shape does not match DeepSeek V4 target";
        }
        return false;
    }

    out = {};
    out.n_layer = w.n_layer;
    out.n_expert = w.n_expert;
    out.n_expert_used = w.n_expert_used;
    out.hot_counts.assign((size_t)w.n_layer, hot_per_layer);
    out.hot_expert_ids.resize((size_t)w.n_layer);
    out.total_hot = hot_per_layer * w.n_layer;
    for (int il = 0; il < w.n_layer; ++il) {
        auto & ids = out.hot_expert_ids[(size_t)il];
        if (!profile_hot_on_secondary) {
            std::vector<int> ranked = stats.hot_experts(il, hot_per_layer);
            ids.assign(ranked.begin(), ranked.end());
            continue;
        }

        // `hot` is the primary-backend side of MoeHybridPlacement.  On a
        // memory-rich iGPU paired with a smaller, faster dGPU, filling that
        // primary side with the most frequently routed experts starves the
        // dGPU of useful work. Reserve the peer-sized complement for the
        // hottest experts and keep every other expert on the primary. This
        // changes ownership only; route order and reduction semantics stay
        // unchanged.
        const int peer_count = w.n_expert - hot_per_layer;
        const std::vector<int> ranked_peer =
            stats.hot_experts(il, peer_count);
        std::vector<uint8_t> on_peer((size_t)w.n_expert, 0);
        for (int expert : ranked_peer) {
            if (expert >= 0 && expert < w.n_expert) {
                on_peer[(size_t)expert] = 1;
            }
        }
        ids.reserve((size_t)hot_per_layer);
        for (int expert = 0; expert < w.n_expert; ++expert) {
            if (!on_peer[(size_t)expert]) {
                ids.push_back((int32_t)expert);
            }
        }
        if ((int)ids.size() != hot_per_layer) {
            if (err) {
                *err = "routing profile did not yield a complete expert ranking";
            }
            return false;
        }
    }
    return true;
}

// Assign the same total number of resident experts as the uniform placement,
// but distribute those slots across layers to minimize the predicted owner
// critical path.  Uniform expert counts are a poor fit for heterogeneous EP:
// routing skew varies substantially by layer, while every layer joins on the
// slower of its primary/shared and secondary expert branches.
//
// The cost model intentionally uses measured bandwidth rather than advertised
// peak bandwidth.  It is only an allocation objective; actual placement still
// uses authoritative router statistics and evaluates every selected expert.
static bool compute_ds4_hybrid_budget_info(const DeepSeek4Weights & w,
                                           ggml_backend_t backend,
                                           int device,
                                           uint64_t kv_bytes,
                                           bool all_cold,
                                           bool with_vision,
                                           Ds4HybridBudgetInfo & out,
                                           std::string * err,
                                           uint64_t lora_bytes = 0) {
    out = {};
    if (!backend || !ggml_backend_get_device(backend)) {
        if (err) *err = "target backend has no device";
        return false;
    }
    ggml_backend_dev_memory(
        ggml_backend_get_device(backend), &out.gpu_free, &out.gpu_total);
    if (out.gpu_total == 0) {
        if (err) *err = "could not query GPU memory";
        return false;
    }

    if (!compute_ds4_expert_memory_info(w, nullptr, out.mem, err)) {
        return false;
    }

    out.core_bytes = moe_hybrid_core_bytes_from_memory(
        "deepseek4", out.gpu_free, out.gpu_total);
    if (lora_bytes > 0) {
        out.core_bytes = (out.core_bytes > UINT64_MAX - lora_bytes)
            ? UINT64_MAX
            : (out.core_bytes + lora_bytes);
    }
    out.kv_bytes = kv_bytes;
    // Leave the same free-memory floor required by check_device_headroom()
    // after load, even when LUCE_EXPERT_BUDGET_MB does not cap the hot set.
    out.safety_bytes = std::max<uint64_t>(out.safety_bytes, ds4_device_headroom_bytes(device));

    // Both contiguous and paged KV caches are allocated on the primary,
    // including when every routed expert belongs to the secondary.
    const uint64_t retained_workspace = with_vision &&
        (vision::detail::hip_bias_launches(backend) || vision::detail::hip_av_launches(backend))
        ? vision::detail::hip_bias_workspace(backend) : 0;
    out.expert_budget = vision::remaining_expert_budget(
        out.gpu_total, out.core_bytes, out.kv_bytes, out.warm_bytes, out.safety_bytes,
        with_vision ? vision::SCRATCH_RESERVATION : 0, retained_workspace);
    if (out.expert_budget > out.mem.total_expert_bytes) {
        out.expert_budget = out.mem.total_expert_bytes;
    }
    if (const uint64_t cap_bytes = expert_budget_bytes_from_env();
        cap_bytes > 0 && cap_bytes < out.expert_budget) {
        out.expert_budget = cap_bytes;
    }
    // All-cold placement allocates no primary experts, so it does not need
    // room for even one hot round. The final headroom check still validates
    // the primary's actual persistent allocations.
    if (all_cold) return true;
    if (out.expert_budget == 0) {
        if (err) *err = "no VRAM budget available for DS4 experts";
        return false;
    }

    out.max_hot_per_layer = std::min(w.n_expert, (int) (out.expert_budget / out.mem.bytes_per_uniform_round));
    if (out.max_hot_per_layer <= 0) {
        if (err) *err = "expert budget is smaller than one uniform expert round";
        return false;
    }
    return true;
}

static MoeHybridConfig make_ds4_parent_worker_cfg(const DeepSeek4Weights & w) {
    MoeHybridConfig cfg;
    cfg.n_embd = w.n_embd;
    cfg.n_expert = w.n_expert;
    cfg.n_expert_used = w.n_expert_used;
    cfg.n_ff_exp = w.n_ff_exp;
    cfg.n_ff_shexp = w.n_ff_exp;
    cfg.n_layer = w.n_layer;
    cfg.first_moe_layer = 0;
    cfg.swiglu_clamp = w.swiglu_clamp_exp;
    cfg.mixed_mmq_policy = w.mixed_mmq_policy;
    cfg.materialize_cold_experts = false;
    return cfg;
}


static MoeLayerDesc make_ds4_expert_layer_desc(const DeepSeek4Layer & layer) {
    MoeLayerDesc desc;
    desc.ffn_gate_exps = layer.ffn_gate_exps;
    desc.ffn_up_exps = layer.ffn_up_exps;
    desc.ffn_down_exps = layer.ffn_down_exps;
    desc.ffn_gate_shexp = layer.ffn_gate_shexp;
    desc.ffn_up_shexp = layer.ffn_up_shexp;
    desc.ffn_down_shexp = layer.ffn_down_shexp;
    return desc;
}

}  // namespace

bool deepseek4_mix_mmq_prefill_default(
        PrefillAttentionMode mode, const char * gcn_arch) {
    if (!prefill_attention_mode_is_approximate(mode) || gcn_arch == nullptr ||
        std::strncmp(gcn_arch, "gfx1151", 7) != 0) {
        return false;
    }
    return gcn_arch[7] == '\0' || gcn_arch[7] == ':';
}

ggml_mixed_mmq_policy deepseek4_mix_mmq_prefill_policy(
        PrefillAttentionMode mode, const char * gcn_arch, const char * explicit_value) {
    if (explicit_value) {
        return std::strcmp(explicit_value, "0") == 0
            ? GGML_MIXED_MMQ_DISABLED : GGML_MIXED_MMQ_ENABLED;
    }
    return deepseek4_mix_mmq_prefill_default(mode, gcn_arch)
        ? GGML_MIXED_MMQ_ENABLED : GGML_MIXED_MMQ_DEFAULT;
}

void log_deepseek4_step_telemetry(const char * phase,
                         int tokens,
                         int steps,
                         double wall_s,
                         const DeepSeek4StepTelemetry & t) {
    const double tok_s = wall_s > 0.0 ? (double)tokens / wall_s : 0.0;
    std::fprintf(stderr,
        "[deepseek4-timing] %s tokens=%d steps=%d wall=%.3fs %.2f tok/s "
        "step=%.1fms embed=%.1fms attn_build=%.1fms attn_compute=%.1fms attn_read=%.1fms "
        "full_build=%.1fms full_set=%.1fms full_compute=%.1fms full_read=%.1fms "
        "ffn_build=%.1fms ffn_compute=%.1fms ffn_read=%.1fms "
        "route_build=%.1fms route_compute=%.1fms route_read=%.1fms route_select=%.1fms "
        "ffn=%.1fms hot=%.1fms cold=%.1fms combine=%.1fms partition=%.1fms "
        "ffn_hot_graph_build=%llu ffn_hot_graph_hit=%llu ffn_cold_graph_build=%llu ffn_cold_graph_hit=%llu "
        "hc_pre=%.1fms hc_pre_build=%.1fms hc_pre_input=%.1fms hc_pre_compute=%.1fms "
        "hc_post=%.1fms output=%.1fms sample=%.1fms emit=%.1fms "
        "engram_read=%.1fms engram_apply=%.1fms hot_sel=%d cold_sel=%d\n",
        phase, tokens, steps, wall_s, tok_s,
        ms(t.total_us), ms(t.embed_us), ms(t.attn_build_us), ms(t.attn_compute_us), ms(t.attn_read_us),
        ms(t.full_graph_build_us), ms(t.full_graph_set_us),
        ms(t.full_graph_compute_us), ms(t.full_graph_read_us),
        ms(t.ffn_build_us), ms(t.ffn_compute_us), ms(t.ffn_read_us),
        ms(t.route_build_us), ms(t.route_compute_us), ms(t.route_read_us), ms(t.route_select_us),
        ms(t.ffn_eval_us), ms(t.ffn_hot_us), ms(t.ffn_cold_us), ms(t.ffn_combine_us),
        ms(t.ffn_partition_us),
        (unsigned long long)t.ffn_hot_graph_builds, (unsigned long long)t.ffn_hot_graph_hits,
        (unsigned long long)t.ffn_cold_graph_builds, (unsigned long long)t.ffn_cold_graph_hits,
        ms(t.hc_pre_attn_us + t.hc_pre_ffn_us),
        ms(t.hc_pre_build_us),
        ms(t.hc_pre_input_us),
        ms(t.hc_pre_compute_us),
        ms(t.hc_post_attn_us + t.hc_post_ffn_us),
        ms(t.output_us), ms(t.sample_us), ms(t.emit_us),
        ms(t.engram_read_us), ms(t.engram_apply_us),
        t.hot_selected, t.cold_selected);
}


DeepSeek4Backend::DeepSeek4Backend(DeepSeek4BackendConfig cfg)
    : cfg_(std::move(cfg)) {}

// ─── Expert-parallel cluster ───────────────────────────────────────────

bool DeepSeek4Backend::cluster_active() const {
    return hooks_ != nullptr && hooks_->is_cluster();
}

bool DeepSeek4Backend::cluster_worker() const {
    return cluster_active() && !hooks_->is_head();
}

uint64_t DeepSeek4Backend::cluster_placement_hash() const {
    if (!cluster_) return 0;
    const uint64_t h = cluster_->placement.hash();
    if (!ds4_cluster_dense_mode(*cluster_)) return h;
    // Dense-owner mode is part of the placement identity, so the head refuses
    // a worker started without the same --cluster-dense-rank (placement_hash
    // mismatch in accept_workers). A matched pair's hash is unchanged.
    const int32_t dense_rank = cluster_->cfg->dense_rank;
    return cluster::fnv1a64(&dense_rank, sizeof(dense_rank), h);
}

uint64_t DeepSeek4Backend::cluster_resident_expert_bytes() const {
    return cluster_ ? cluster_->resident_expert_bytes : 0;
}

bool DeepSeek4Backend::cluster_ingraph_allreduce() const {
    return cluster_ && ds4_cluster_fused_graph_available(cluster_.get());
}

// Dense-owner start-up compares 24-bit hashes through all-gathers, exact in
// their f32 slots. An explicit --cluster-allreduce-dtype bf16 would round them
// to 8 bits on the RCCL path and could hide a difference, so these gathers sum
// in f32 (every rank switches alike, whatever dtype it was started with).
struct Ds4ScopedF32Gathers {
    cluster::ClusterConfig & cfg;
    const cluster::AllreduceDType dtype = cfg.allreduce_dtype;
    explicit Ds4ScopedF32Gathers(cluster::ClusterConfig & c) : cfg(c) {
        cfg.allreduce_dtype = cluster::AllreduceDType::F32;
    }
    ~Ds4ScopedF32Gathers() { cfg.allreduce_dtype = dtype; }
};

bool DeepSeek4Backend::set_cluster(const cluster::ClusterConfig * cfg,
                                   cluster::IClusterComm * comm) {
    if (!cfg || !cfg->enabled()) {
        if (cluster_ && !w_.layers.empty()) {
            std::fprintf(stderr,
                         "[deepseek4-cluster] set_cluster(nullptr) after the sharded model "
                         "was loaded; keeping the runtime (reload is not supported)\n");
            return false;
        }
        cluster_.reset();
        cache_.cluster_rt = nullptr;
        return true;
    }
    if (!cfg_.loras.empty()) {
        std::fprintf(stderr, "[deepseek4] --lora is not supported in cluster mode\n");
        return false;
    }
    if (comm && (comm->size() != cfg->size || comm->rank() != cfg->rank)) {
        std::fprintf(stderr,
                     "[deepseek4-cluster] communicator %d/%d does not match config %d/%d\n",
                     comm->rank(), comm->size(), cfg->rank, cfg->size);
        return false;
    }
    if (cluster_) {
        // Second call (head/worker after RCCL is up): the placement-defining
        // fields must not change; the communicator is attached.
        const cluster::ClusterConfig & have = cluster_->cfg_storage;
        if (have.rank != cfg->rank || have.size != cfg->size ||
            have.placement_source != cfg->placement_source ||
            have.placement_file != cfg->placement_file ||
            have.replicate_hot != cfg->replicate_hot ||
            have.shared_expert != cfg->shared_expert ||
            have.dense_rank != cfg->dense_rank) {
            std::fprintf(stderr,
                         "[deepseek4-cluster] set_cluster(): placement-defining config "
                         "changed after the expert shard was built; refusing\n");
            return false;
        }
        cluster_->cfg_storage = *cfg;
        cluster_->cfg = &cluster_->cfg_storage;
        if (comm) cluster_->comm = comm;
        cluster_->trace = cluster::cluster_env_trace();
        cache_.cluster_rt = cluster_.get();
        if (comm && cfg->size > 1 && !cluster_->fast) {
            // Every rank must reduce the same way or the collectives desync:
            // keep the fast path only if all ranks brought it up. Every rank
            // takes part in the agreement, even one with the switch off.
            const char * fe = std::getenv("LUCE_CLUSTER_FAST_REDUCE");
            cluster::FastReduce::Config fc;
            std::unique_ptr<cluster::FastReduce> fast;
            std::string ferr = "LUCE_CLUSTER_FAST_REDUCE is off";
            bool up = false;
            if (fe && std::atoi(fe) != 0) {
                fc.rank = cfg->rank;
                fc.size = cfg->size;
                fc.hca = cfg->ib_hca.substr(0, cfg->ib_hca.find(':'));
                // 0 is a valid ibverbs GID index (soft RoCE uses the EUI64
                // link-local GID); -1 keeps the historical default 1.
                fc.gid_index = cfg->gid_index >= 0 ? cfg->gid_index : 1;
                fc.bootstrap_host = cfg->head_host;
                fc.bootstrap_port = cfg->head_port + 100;
                fc.max_elems = 81920;   // q=6 verify: 6 x 5120 reduce, 6 x 12288 Engram broadcast
                fc.slots = 256;         // ~6 verify steps of lookahead
                if (const char * e = std::getenv("LUCE_CLUSTER_FAST_REDUCE_ELEMS")) fc.max_elems = std::max(1024, std::atoi(e));
                if (const char * e = std::getenv("LUCE_CLUSTER_FAST_REDUCE_SLOTS")) fc.slots = std::max(8, std::atoi(e));
                fast = std::make_unique<cluster::FastReduce>();
                ferr.clear();
                up = fast->init(fc, &ferr);
            }
            std::vector<int32_t> ups;
            std::string aerr;
            if (!ds4_cluster_allgather_i32(*cluster_, backend_, up ? 1 : 0, ups, &aerr)) {
                std::fprintf(stderr, "[deepseek4-cluster] fast reduce agreement failed: %s\n", aerr.c_str());
                return false;
            }
            bool all_up = std::all_of(ups.begin(), ups.end(), [](int32_t v) { return v != 0; });
            bool sizes_differ = false;
            if (ds4_cluster_dense_mode(*cluster_)) {
                // Dense mode carries its start-up gathers and every layer's
                // exchanges over the fast reduce, and each rank finds its
                // peer's row from its own row and ring sizes: compare them
                // here, while the agreement still runs on RCCL.
                const std::string sizes = up
                    ? std::to_string(fc.max_elems) + " x " + std::to_string(fc.slots) : "off";
                const int32_t mine = (int32_t) (cluster::fnv1a64(sizes.data(), sizes.size()) & 0xFFFFFFu);
                std::vector<int32_t> all;
                Ds4ScopedF32Gathers f32_gathers{cluster_->cfg_storage};
                if (!ds4_cluster_allgather_i32(*cluster_, backend_, mine, all, &aerr)) {
                    std::fprintf(stderr, "[deepseek4-cluster] fast reduce agreement failed: %s\n", aerr.c_str());
                    return false;
                }
                sizes_differ = all_up &&
                    std::any_of(all.begin(), all.end(), [&](int32_t v) { return v != all[0]; });
                if (sizes_differ) all_up = false;
            }
            if (all_up) {
                cluster_->fast = std::move(fast);
                cluster_->fast_max_elems = fc.max_elems;
                std::fprintf(stderr, "[deepseek4-cluster] rank %d fast reduce up on %s gid %d "
                             "(%d floats x %d slots), bootstrap :%d\n", cfg->rank, fc.hca.c_str(),
                             fc.gid_index, fc.max_elems, fc.slots, fc.bootstrap_port);
            } else if (fast) {
                std::fprintf(stderr, "[deepseek4-cluster] rank %d fast reduce unavailable, keeping "
                             "RCCL: %s\n", cfg->rank,
                             sizes_differ ? "the ranks differ in LUCE_CLUSTER_FAST_REDUCE_ELEMS or "
                                            "LUCE_CLUSTER_FAST_REDUCE_SLOTS"
                             : up ? "a peer could not bring it up" : ferr.c_str());
            }
        }
        if (comm && (!cluster_agree_prefill_chunk() || !cluster_agree_drafter() ||
                     !cluster_agree_forward_plan())) return false;
        return true;
    }
    if (backend_ && !w_.layers.empty()) {
        std::fprintf(stderr, "[deepseek4-cluster] set_cluster() must run before init()\n");
        return false;
    }
    cluster_ = std::make_unique<Ds4ClusterRuntime>();
    cluster_->cfg_storage = *cfg;
    cluster_->cfg = &cluster_->cfg_storage;
    cluster_->comm = comm;
    cluster_->trace = cluster::cluster_env_trace();
    if (ds4_cluster_dense_mode(*cluster_)) {
        std::fprintf(stderr, "[deepseek4-cluster] rank %d: --cluster-dense-rank %d is part of the "
                     "placement hash; a rank started without it is refused as a placement_hash "
                     "mismatch\n", cfg->rank, cfg->dense_rank);
        std::fprintf(stderr, "[deepseek4-cluster] rank %d: --cluster-shared-expert %s has no "
                     "effect in dense-owner mode (rank 0 holds the whole shared expert); every "
                     "rank must still pass the same value\n", cfg->rank,
                     cluster::shared_expert_mode_name(cfg->shared_expert));
        if (cfg_.prefill_mode != PrefillAttentionMode::Exact &&
            cfg_.prefill_mode != PrefillAttentionMode::Dense) {
            std::fprintf(stderr, "[deepseek4-cluster] rank %d: --cluster-dense-rank supports "
                         "--ds4-prefill exact or dense, not %s (not verified on two unequal "
                         "boxes)\n", cfg->rank, prefill_attention_mode_name(cfg_.prefill_mode));
            return false;
        }
    }
    return true;
}

// Drafting changes the shape of every verify step, and a split drafter
// all-reduces inside its own graph. Rank 0 decides whether a request drafts
// (no drafter there: every rank decodes AR), so every other rank must draft,
// and split, the way rank 0 does, or the collectives desync on the first
// speculative request.
bool DeepSeek4Backend::cluster_agree_drafter() {
    const int32_t mine = !spec_enabled_ || !spec_drafter_ ? 0 : spec_drafter_->split_size > 1 ? 2 : 1;
    std::vector<int32_t> all;
    std::string err;
    if (!ds4_cluster_allgather_i32(*cluster_, backend_, mine, all, &err)) {
        std::fprintf(stderr, "[deepseek4-cluster] drafter agreement failed: %s\n", err.c_str());
        return false;
    }
    static const char * const kMode[] = {"no drafter", "a whole drafter", "a split drafter"};
    const int32_t head = all.empty() ? 0 : all[0];
    for (size_t r = 1; head != 0 && r < all.size(); ++r) {
        if (all[r] == head) continue;
        std::fprintf(stderr, "[deepseek4-cluster] rank 0 has %s, rank %zu has %s: start every rank "
                     "with the same drafter and draft device\n", kMode[std::clamp<int32_t>(head, 0, 2)],
                     r, kMode[std::clamp<int32_t>(all[r], 0, 2)]);
        return false;
    }
    return true;
}

// The batched prefill chunk is fitted to each rank's free memory at load,
// and every chunk is a collective: all ranks must use the same one.
bool DeepSeek4Backend::cluster_agree_prefill_chunk() {
    std::string err;
    std::vector<int32_t> caps;
    if (!ds4_cluster_allgather_i32(*cluster_, backend_, hybrid_prefill_chunk_cap_, caps, &err)) {
        std::fprintf(stderr, "[deepseek4-cluster] prefill chunk agreement failed: %s\n", err.c_str());
        return false;
    }
    int agreed = 0;   // 0 = uncapped
    for (int32_t c : caps) {
        if (c > 0) agreed = agreed > 0 ? std::min(agreed, (int) c) : (int) c;
    }
    std::vector<int32_t> long_chunks;
    if (!ds4_cluster_allgather_i32(*cluster_, backend_, hybrid_long_context_chunk_, long_chunks, &err)) {
        std::fprintf(stderr, "[deepseek4-cluster] prefill chunk agreement failed: %s\n", err.c_str());
        return false;
    }
    int long_chunk = hybrid_long_context_chunk_;
    for (int32_t c : long_chunks) long_chunk = std::min(long_chunk, (int) c);
    if (agreed != hybrid_prefill_chunk_cap_ || long_chunk != hybrid_long_context_chunk_) {
        std::fprintf(stderr, "[deepseek4-cluster] rank %d prefill chunk cap %d -> %d, long-context "
                     "chunk %d -> %d (agreed across ranks)\n", cluster_->rank(),
                     hybrid_prefill_chunk_cap_, agreed, hybrid_long_context_chunk_, long_chunk);
    }
    // Every prefill chunk reads all of a rank's experts once, so the smallest
    // rank's chunk sets the whole cluster's prompt speed: name it.
    for (size_t r = 0; agreed > 0 && cluster_->rank() == 0 && r < caps.size(); ++r) {
        if (caps[r] == agreed && agreed < kDs4ClusterPipelineMinBand) {
            std::fprintf(stderr, "[deepseek4-cluster] rank %zu holds every prefill chunk to %d rows; a "
                         "smaller LUCE_EXPERT_BUDGET_MB on that rank leaves room for longer chunks\n",
                         r, agreed);
            break;
        }
    }
    hybrid_prefill_chunk_cap_ = agreed;
    hybrid_long_context_chunk_ = long_chunk;
    // The drafter swap's long-prompt chunk is agreed the same way. Every rank
    // swaps for the same requests (the decision depends on the prompt alone),
    // so the band sizes stay collective. A rank without the swap reports its
    // ordinary cap, which keeps the agreed chunk within its memory.
    const int32_t without = draft_swap_.host ? draft_swap_.cap_without : agreed;
    std::vector<int32_t> withouts;
    if (!ds4_cluster_allgather_i32(*cluster_, backend_, without, withouts, &err)) {
        std::fprintf(stderr, "[deepseek4-cluster] prefill chunk agreement failed: %s\n", err.c_str());
        return false;
    }
    int agreed_without = 0;   // 0 = uncapped
    bool all_swap = true;
    for (int32_t c : withouts) {
        if (c > 0) agreed_without = agreed_without > 0 ? std::min(agreed_without, (int) c) : (int) c;
    }
    std::vector<int32_t> swaps;
    if (!ds4_cluster_allgather_i32(*cluster_, backend_, draft_swap_.host ? 1 : 0, swaps, &err)) {
        std::fprintf(stderr, "[deepseek4-cluster] prefill chunk agreement failed: %s\n", err.c_str());
        return false;
    }
    for (int32_t v : swaps) all_swap = all_swap && v != 0;
    if (draft_swap_.host) {
        if (!all_swap) {
            // One rank cannot swap: none does, or the bands would differ.
            draft_swap_release();
            std::fprintf(stderr, "[deepseek4-cluster] rank %d draft swap off (not every rank "
                         "can swap)\n", cluster_->rank());
        } else {
            draft_swap_.cap_with = agreed;
            draft_swap_.cap_without = agreed_without;
            std::fprintf(stderr, "[deepseek4-cluster] rank %d draft swap: prefill chunk cap %d with "
                         "the drafter, %d with it swapped out (agreed across ranks)\n",
                         cluster_->rank(), agreed, agreed_without);
        }
    }
    if (ds4_cluster_dense_mode(*cluster_)) {
        agreed_draft_swap_ = {true, draft_swap_.host != nullptr, draft_swap_.cap_with,
                              draft_swap_.cap_without};
    }
    return true;
}

DeepSeek4Backend::ChunkPlan DeepSeek4Backend::chunk_plan() const {
    return {hybrid_prefill_chunk_cap_, hybrid_long_context_chunk_, draft_swap_.host != nullptr};
}

// Dense-owner split: a reload re-derives the prompt-chunk plan from this
// rank's own hardware (the long-context chunk, the cap from free memory, the
// drafter swap), and PFlash compression reloads rank 0's target alone, so
// the plan cannot be agreed again. Put back the one the ranks run in step.
bool DeepSeek4Backend::keep_cluster_chunk_plan(const ChunkPlan & before) {
    if (!cluster_ || !ds4_cluster_dense_mode(*cluster_) || !agreed_draft_swap_.set) return true;
    if (hybrid_prefill_chunk_cap_ != before.cap) {
        std::fprintf(stderr, "[deepseek4-cluster] rank %d: after the reload this rank sizes prefill "
                     "chunks to %d rows; keeping the %d the ranks run (0 = uncapped)\n",
                     cluster_->rank(), hybrid_prefill_chunk_cap_, before.cap);
    }
    hybrid_prefill_chunk_cap_ = before.cap;
    hybrid_long_context_chunk_ = before.long_chunk;
    if (before.swap_live) return true;   // the mirror and its caps were not touched
    const AgreedDraftSwap & a = agreed_draft_swap_;
    if (!a.on) {
        if (draft_swap_.host) draft_swap_release();
        return true;
    }
    if (draft_swap_.host) {
        draft_swap_.cap_with = a.cap_with;
        draft_swap_.cap_without = a.cap_without;
    } else if (spec_drafter_) {
        std::fprintf(stderr, "[deepseek4-cluster] rank %d: the drafter swap every rank agreed on "
                     "could not be set up again after the reload\n", cluster_->rank());
        return false;
    }
    return true;
}

// Dense-owner split: the ranks run on different hardware, so nothing makes
// their forwards alike by default. Every setting that changes a prompt's
// chunks or bands, a verify's forwards or the number of exchanges in them is
// compared here, one small hash per setting, and a mismatch refuses the start.
bool DeepSeek4Backend::cluster_agree_forward_plan() {
    if (!ds4_cluster_dense_mode(*cluster_)) return true;
    const auto env = [](const char * name) {
        const char * v = std::getenv(name);
        return std::string(v ? v : "");
    };
    std::string drafter_shape = "none";
    if (spec_enabled_ && spec_drafter_) {
        drafter_shape = "layers";
        for (int il : spec_drafter_->capture_layer_ids) drafter_shape += " " + std::to_string(il);
        drafter_shape += " targets " + std::to_string(spec_drafter_->n_target_layers) +
                         " block " + std::to_string(spec_drafter_->block_size);
    }
    const std::pair<const char *, std::string> settings[] = {
        {"--ds4-prefill", prefill_attention_mode_name(cfg_.prefill_mode)},
        {"--chunk", std::to_string(cfg_.chunk)},
        {"vision model (--mmproj)", vision_ ? "loaded" : "none"},
        {"DSpark drafter (--draft)", spec_enabled_ && spec_drafter_ ? "loaded" : "none"},
        {"LUCE_DS4_LONG_CONTEXT_CHUNK", env("LUCE_DS4_LONG_CONTEXT_CHUNK")},
        {"LUCE_DS4_LATE_CONTEXT_BEGIN", env("LUCE_DS4_LATE_CONTEXT_BEGIN")},
        {"LUCE_DS4_DISABLE_ADAPTIVE_PREFILL", env("LUCE_DS4_DISABLE_ADAPTIVE_PREFILL")},
        {"LUCE_DS41_DECODER_BOUNDED_REPLAY", env("LUCE_DS41_DECODER_BOUNDED_REPLAY")},
        {"LUCE_DS4_PREFILL_PIPELINE", env("LUCE_DS4_PREFILL_PIPELINE")},
        {"LUCE_CLUSTER_PREFILL_PIPELINE", env("LUCE_CLUSTER_PREFILL_PIPELINE")},
        {"LUCE_DS4_ENGRAM_DEVICE", env("LUCE_DS4_ENGRAM_DEVICE")},
        {"LUCE_DS4_SPEC_REFERENCE_EXACT", env("LUCE_DS4_SPEC_REFERENCE_EXACT")},
        {"LUCE_DS4_SEQ_VERIFY", env("LUCE_DS4_SEQ_VERIFY")},
        {"LUCE_DS4_FULL_SNAP", env("LUCE_DS4_FULL_SNAP")},
        {"LUCE_DS4_DISABLE_BOUNDARY_CHECKPOINT", env("LUCE_DS4_DISABLE_BOUNDARY_CHECKPOINT")},
        // The route width sizes every layer's broadcast; the other rank
        // masks rank 0's routes, so only rank 0's choice counts.
        {"--ds4-expert-top-k", std::to_string(cfg_.expert_top_k)},
        {"LUCE_DS4_TOPK", env("LUCE_DS4_TOPK")},
        // How a prompt's expert sums cross the link.
        {"LUCE_CLUSTER_PREFILL_BF16", env("LUCE_CLUSTER_PREFILL_BF16")},
        // Sizes the caches and position rings both ranks keep.
        {"--max-ctx", std::to_string(cfg_.max_ctx)},
        // Bounded replay and the capture splits read the drafter's layers.
        {"DSpark drafter shape (--draft)", drafter_shape},
    };
    // The fast reduce's row and ring sizes are compared where it is agreed
    // (set_cluster).
    Ds4ScopedF32Gathers f32_gathers{cluster_->cfg_storage};
    for (const auto & [name, value] : settings) {
        const int32_t mine = (int32_t) (cluster::fnv1a64(value.data(), value.size()) & 0xFFFFFFu);
        std::vector<int32_t> all;
        std::string err;
        if (!ds4_cluster_allgather_i32(*cluster_, backend_, mine, all, &err)) {
            std::fprintf(stderr, "[deepseek4-cluster] forward plan agreement failed: %s\n", err.c_str());
            return false;
        }
        for (size_t r = 1; r < all.size(); ++r) {
            if (all[r] == all[0]) continue;
            std::fprintf(stderr, "[deepseek4-cluster] rank %zu differs from rank 0 in %s (this rank: "
                         "\"%s\"): start every rank with the same value\n", r, name, value.c_str());
            return false;
        }
    }
    return true;
}

DeepSeek4Backend::~DeepSeek4Backend() {
    shutdown();
}

ImagePrepareStatus DeepSeek4Backend::prepare_images(
        std::vector<int32_t> & tokens, std::vector<EncodedImage> images,
        uint64_t context_capacity, uint64_t output_reserve,
        ImagePromptHandle & payload, std::string & error) const {
    if (images.empty()) {
        // With a projector loaded, a marker left in a text prompt would be
        // embedded as an ordinary token. Text-only backends skip the scan.
        if (image_capable_) {
            const int32_t marker = vision::ImageTokenizerContract{}.marker;
            for (int32_t token : tokens) {
                if (token == marker || token < 0 || token >= w_.n_vocab) {
                    error = "unbound image marker or invalid token in rendered prompt";
                    return ImagePrepareStatus::invalid;
                }
            }
        }
        payload.reset();
        return ImagePrepareStatus::ok;
    }
    if (!image_capable_) {
        error = "image input requires a validated --mmproj projector and heterogeneous HIP sparse prefill";
        return ImagePrepareStatus::invalid;
    }
    try {
        if (exceeds_request_image_limit(images.size(), cfg_.max_request_images)) {
            error = "too many images in request";
            return ImagePrepareStatus::invalid;
        }
        // Image requests queue like text ones: a waiting request holds only
        // its patches (a few MB per image); the encoded rows exist only once
        // it runs, so the slots bound them. Short host memory is capacity.
        if (!vision::check_deepseek4_image_host_preparation(4ULL * 1024 * 1024 * 1024, error)) {
            return ImagePrepareStatus::busy;
        }
        std::vector<vision::ImagePatchInput> patches;
        patches.reserve(images.size());
        size_t encoded_bytes = 0;
        for (const auto & image : images) {
            if (image.bytes.size() > 16ULL * 1024 * 1024 ||
                encoded_bytes > 32ULL * 1024 * 1024 - image.bytes.size()) {
                error = "images exceed request byte limit";
                return ImagePrepareStatus::invalid;
            }
            encoded_bytes += image.bytes.size();
            auto decoded = vision::decode_image({image.bytes.data(), image.bytes.size()});
            if (!decoded) { error = decoded.status.message; return ImagePrepareStatus::invalid; }
            auto processed = vision::preprocess_rgb(decoded.image.view(), 0, image_recipe());
            if (!processed) { error = processed.status.message; return ImagePrepareStatus::invalid; }
            patches.push_back({processed.image.plan, std::move(processed.image.patches_bf16)});
        }
        vision::ImagePromptLimits limits;
        limits.context_capacity = context_capacity;
        limits.output_reserve = output_reserve;
        limits.max_expanded_tokens = std::min(context_capacity, vision::MAX_PREPARED_PROMPT_TOKENS);
        limits.max_images = cfg_.max_request_images;
        auto prepared = vision::prepare_image_prompt(tokens, patches, limits, {}, image_recipe());
        if (!prepared) { error = prepared.message; return ImagePrepareStatus::invalid; }
        auto binding = std::shared_ptr<DeepSeek4ImagePrompt>(
            new DeepSeek4ImagePrompt(this, std::move(prepared), std::move(images), cfg_.max_request_images));
        if (!vision::valid_image_spans(binding->spans(), binding->prepared_.tokens.size(),
                                       cfg_.max_request_images,
                                       vision::max_image_block_tokens(deepseek4_is_v41(w_)))) {
            error = "invalid prepared image spans";
            return ImagePrepareStatus::invalid;
        }
        std::vector<int32_t> expanded = binding->prepared_.tokens;
        tokens.swap(expanded);
        payload = std::move(binding);
        return ImagePrepareStatus::ok;
    } catch (const std::bad_alloc &) {
        error = "image preparation allocation failed";
        return ImagePrepareStatus::invalid;
    }
}

bool DeepSeek4Backend::encode_image_request(const std::vector<int32_t> & prompt,
                                            const ImagePromptHandle & handle, std::string & error) {
    auto images = std::dynamic_pointer_cast<const DeepSeek4ImagePrompt>(handle);
    if (!images || images->owner_ != this || !images->matches(prompt)) {
        error = "image binding does not match this prompt";
        return false;
    }
    if (vision_backend_) {
        // The encoder has its own GPU: queue and return, so admission never
        // stalls the batch. Staged prefill takes each image as it lands.
        images->begin_stream();
        enqueue_image_encode(std::move(images));
        return true;
    }
    DaemonIO io;
    const auto t0 = Clock::now();
    if (!materialize_images(images, io, error)) return false;
    std::fprintf(stderr, "[deepseek4] batched image request encoded in %.0f ms on the target GPU\n",
                 elapsed_s(t0) * 1000.0);
    return true;
}

DeepSeek4Cache * DeepSeek4Backend::image_staging_cache(int slot) {
    if (slot == 0) return cache_.buf ? &cache_ : nullptr;
    if (slot < 1 || size_t(slot) > image_staging_caches_.size()) return nullptr;
    return image_staging_caches_[size_t(slot) - 1].get();
}

static void ds4_trim_device_pools(ggml_backend_t backend, const MoeHybridStorage * moe_hybrid) {
    ggml_backend_cuda_trim_pool(backend);
    if (moe_hybrid && moe_hybrid->cold_backend && moe_hybrid->cold_backend != backend) {
        ggml_backend_cuda_trim_pool(moe_hybrid->cold_backend);
    }
}

void DeepSeek4Backend::release_staged_prefill_scratch(DeepSeek4Cache & staging) {
    deepseek4_release_prefill_scratch(staging, moe_hybrid_.get());
    ds4_trim_device_pools(backend_, moe_hybrid_.get());
}

void DeepSeek4Backend::release_paged_decode_graphs() {
    deepseek4_release_paged_gathered_graphs(paged_cache_);
    reset_deepseek4_dspark_runtime_cache();
    dspark_release_batched_head_cache();
    ds4_trim_device_pools(backend_, moe_hybrid_.get());
}

bool DeepSeek4Backend::begin_staged_prefill(StagedPrefill & item, const DeepSeek4Snapshot * from,
                                            const DeepSeek4Snapshot * rows_from) {
    // Without images the item is a text prompt (sparse text staging).
    const auto * images = item.images
        ? dynamic_cast<const DeepSeek4ImagePrompt *>(item.images.get()) : nullptr;
    if ((item.images && !images) || (!images && !text_staging_) ||
        !item.staging || item.prefix < DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS ||
        item.prefix > int(item.prompt.size()) || item.prefix > item.staging->max_ctx ||
        (from && (item.images || from->cur_pos > item.prefix))) {
        item.error = "invalid staged prefill request";
        return false;
    }
    reset_deepseek4_cache(*item.staging);
    item.staging->prefill_mode = PrefillAttentionMode::Sparse;
    item.staging->max_request_images = cfg_.max_request_images;
    item.done = item.restored = 0;
    if (from) {
        if (!deepseek4_snapshot_restore(*from, *item.staging, rows_from)) {
            item.error = "prefix checkpoint could not be restored";
            return false;
        }
        item.done = item.restored = from->cur_pos;
    }
    return true;
}

void DeepSeek4Backend::prepare_staged_prefill(DeepSeek4Cache & staging) {
    deepseek4_release_retry_scratch(staging, moe_hybrid_.get());
    if (&cache_ != &staging) {
        deepseek4_release_image_scratch(cache_, moe_hybrid_.get());
    }
    for (auto & other : image_staging_caches_) {
        if (other && other.get() != &staging) {
            deepseek4_release_image_scratch(*other, moe_hybrid_.get());
        }
    }
    ds4_trim_device_pools(backend_, moe_hybrid_.get());
}

int DeepSeek4Backend::staged_chunk_rows(const StagedPrefill & item, int max_rows) const {
    constexpr int min_rows = DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS;
    const int remaining = item.stop() - item.done;
    if (remaining <= 0) return 0;
    // The row budget is the caller's (it trades decode stalls against the
    // per-chunk fixed cost); only the late-context scratch bound applies.
    // Same placement-aware cap as single-request sparse prefill: only the
    // qualified R9700 + Strix Halo placement takes 2K chunks at long context.
    const int late_begin = deepseek4_late_context_begin();
    const bool use_early_cap = !item.images && !cluster_ &&
                               hybrid_early_context_chunk_cap_ > hybrid_prefill_chunk_cap_ &&
                               item.done < late_begin;
    const int effective_cap = use_early_cap
        ? hybrid_early_context_chunk_cap_
        : hybrid_prefill_chunk_cap_;
    const int capped = deepseek4_hybrid_prefill_chunk_tokens(
        std::max(min_rows, max_rows), item.prefix,
        effective_cap, hybrid_long_context_chunk_);
    const int late_capped = deepseek4_hybrid_prefill_chunk_tokens(
        std::max(min_rows, max_rows), item.prefix,
        hybrid_prefill_chunk_cap_, hybrid_long_context_chunk_);
    const auto * images = item.images
        ? dynamic_cast<const DeepSeek4ImagePrompt *>(item.images.get()) : nullptr;
    if (images) {
        // Whole image blocks only; a block with the short text before it may
        // exceed the budget.
        return vision::staged_prefill_chunk(images->spans(), uint64_t(item.done), remaining,
                                            std::max(min_rows, capped), min_rows);
    }
    const int mem_cap = std::max(min_rows, capped);
    int n = deepseek4_hybrid_prefill_step_tokens(mem_cap, item.done, remaining);
    // Keep the hard early/late memory boundary independent of adaptive
    // throughput flags whenever the early cap exceeds the long-context cap.
    if (use_early_cap && item.done < late_begin && item.done + n > late_begin) {
        n = late_begin - item.done;
    }
    n = std::min({n, remaining, mem_cap});
    if (n < remaining && remaining - n < min_rows) {
        const int merge_cap = (item.done + remaining <= late_begin)
            ? mem_cap
            : std::min(mem_cap, std::max(min_rows, late_capped));
        if (remaining <= merge_cap) {
            n = remaining;
        } else if (n > min_rows) {
            n = std::max(min_rows, remaining - min_rows);
        }
    }
    if (n < min_rows) {
        // Short boundary fragment (e.g. item.done just below late_begin with a
        // large remaining prompt): never bypass the fitted memory limit.
        const int safe_cap = (item.done + remaining <= late_begin)
            ? mem_cap
            : std::min(mem_cap, std::max(min_rows, late_capped));
        n = std::min(remaining, std::max(min_rows, safe_cap));
    }
    return n;
}

bool DeepSeek4Backend::staged_chunk_ready(const StagedPrefill & item, int max_rows) const {
    const auto * images = item.images
        ? dynamic_cast<const DeepSeek4ImagePrompt *>(item.images.get()) : nullptr;
    if (!images) return true;
    if (images->stream_failed()) return true;  // run_staged_chunk reports it
    const int n = staged_chunk_rows(item, max_rows);
    return n <= 0 || images->images_ready(size_t(item.done), size_t(n));
}

int DeepSeek4Backend::staged_layer_major_band_cap(int default_band, int chunk_cap) {
    // Fall back to 1024 rows when unset/below the two-band floor; clamp to max.
    const int base = default_band >= 2 * DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS
        ? std::min(default_band, DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS)
        : 1024;
    // A cap of 0 means no memory bound was set (ample VRAM): use the full band.
    return chunk_cap > 0
        ? std::min(base, std::max(DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS, chunk_cap))
        : base;
}

int DeepSeek4Backend::compute_short_prompt_rows(int base_cap, int fitted_rows) {
    const int rows = std::min(fitted_rows, DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS);
    return rows > base_cap ? rows : 0;
}

bool DeepSeek4Backend::run_staged_chunk(StagedPrefill & item, int max_rows,
                                        std::string & error) {
    const auto * images = item.images
        ? dynamic_cast<const DeepSeek4ImagePrompt *>(item.images.get()) : nullptr;
    if ((item.images && (!images || !staged_images_use_chunks())) || !item.staging ||
        item.finished() || !staged_chunks_available()) {
        error = "staged prefill is not available for this placement";
        return false;
    }
    if (images && images->stream_failed()) {
        error = "image encoding failed";
        return false;
    }
    // Layer-major staged text prefill (+ decoder SWA bounded replay when
    // LUCE_DS41_DECODER_BOUNDED_REPLAY=1): reads each expert weight matrix ONCE
    // per layer per pass and skips layers > replay_cut for tokens before the
    // final n_swa window (since import_deepseek4_paged_slot only imports the
    // 128-row raw ring for layers past the deepest KV compressor source).
    const int remaining = item.stop() - item.done;
    if (!images && moe_hybrid_ && remaining >= 2 * DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS) {
        const int late_begin = deepseek4_late_context_begin();
        const auto staged_band_cap_at = [&](int pos) {
            const int cap = (!cluster_ &&
                             hybrid_early_context_chunk_cap_ > hybrid_prefill_chunk_cap_ &&
                             pos < late_begin)
                ? hybrid_early_context_chunk_cap_
                : hybrid_prefill_chunk_cap_;
            const int def_band = vision_
                ? 1024
                : deepseek4_hybrid_prefill_chunk_tokens(
                      cfg_.chunk > 0 ? cfg_.chunk : 1024, item.prefix,
                      cap, hybrid_long_context_chunk_);
            return staged_layer_major_band_cap(def_band, cap);
        };
        const int cut = bounded_replay_cut();
        const int replay_tail_start = item.prefix - w_.n_swa;
        const int replay_tail_cap = (item.prefix <= late_begin)
            ? staged_band_cap_at(replay_tail_start)
            : std::min(staged_band_cap_at(replay_tail_start), staged_band_cap_at(late_begin));
        const bool use_replay = (cut >= 0 && cut + 1 < w_.n_layer &&
                                 item.cuts.empty() &&
                                 item.prefix > w_.n_swa + 2 * DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS &&
                                 w_.n_swa >= DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS &&
                                 w_.n_swa <= replay_tail_cap &&
                                 item.done < replay_tail_start);
        const int replay_from = use_replay ? (item.prefix - w_.n_swa) : item.stop();
        const int target_end  = use_replay ? replay_from : item.stop();
        const int rem_target  = target_end - item.done;

        const int dev_rows = deepseek4_layer_major_device_rows(cfg_.device.gpu, w_);
        const int pass_cap = std::min({
            rem_target,
            std::max(max_rows, 2 * DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS),
            DS4_LAYER_MAJOR_PROMPT_SPAN,
            dev_rows >= 2 * DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS ? dev_rows : DS4_LAYER_MAJOR_PROMPT_SPAN,
        });
        std::vector<int> bands;
        std::vector<int> band_starts;
        int span = 0;
        while (span < pass_cap) {
            const int band_pos = item.done + span;
            const int band_cap = staged_band_cap_at(band_pos);
            const int late_band_cap = staged_band_cap_at(late_begin);
            const int left_pass = pass_cap - span;
            const int left_total = rem_target - span;
            int b = deepseek4_hybrid_prefill_step_tokens(band_cap, band_pos, left_pass);
            if (band_cap > late_band_cap && band_pos < late_begin && band_pos + b > late_begin) {
                b = late_begin - band_pos;
            }
            b = std::min({b, left_pass, band_cap});
            if (b < left_total && left_total - b < DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS) {
                const int merge_cap = (band_pos + left_total <= late_begin)
                    ? band_cap : std::min(band_cap, late_band_cap);
                if (left_total <= pass_cap && left_total <= merge_cap &&
                    left_total <= DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS) {
                    b = left_total;
                } else if (b > DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS) {
                    b = std::max(DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS,
                                 left_total - DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS);
                }
            }
            if (b < DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS) break;
            bands.push_back(b);
            band_starts.push_back(band_pos);
            span += b;
        }
        const bool with_tail = use_replay && !bands.empty() && (item.done + span == replay_from);
        const int tail_rows  = with_tail ? w_.n_swa : 0;
        if ((bands.size() >= 2 || with_tail) && span > 0) {
            const int last_start = band_starts.back();
            const int last_band_cap = (last_start + bands.back() + tail_rows <= late_begin)
                ? staged_band_cap_at(last_start)
                : std::min(staged_band_cap_at(last_start), staged_band_cap_at(late_begin));
            const bool tail_merged = with_tail &&
                bands.back() + tail_rows <= last_band_cap &&
                bands.back() + tail_rows <= DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS;
            if (tail_merged) bands.back() += tail_rows;
            else if (with_tail) bands.push_back(tail_rows);

            const int pass_rows = span + tail_rows;
            std::vector<float> embed(size_t(pass_rows) * size_t(w_.n_embd));
            if (!w_.embedder.embed(item.prompt.data() + item.done, pass_rows, embed.data())) {
                error = "staged prefill embedding failed";
                return false;
            }
            DeepSeek4LayerMajorTail replay_tail;
            replay_tail.rows = tail_rows;
            if (!deepseek4_prefill_layer_major(
                    backend_, cfg_.device.gpu, w_, *item.staging, embed.data(),
                    item.prompt.data() + item.done, item.done, bands, nullptr,
                    moe_hybrid_.get(), expert_runtime_.compute ? &expert_runtime_ : nullptr,
                    routing_stats_.get(), use_replay ? (cut + 1) : -1,
                    with_tail ? &replay_tail : nullptr)) {
                error = "staged text layer-major prefill failed";
                return false;
            }
            if (with_tail) {
                item.staging->cur_pos = replay_from;
                for (int il = cut + 1; il < w_.n_layer; ++il) {
                    item.staging->layers[(size_t) il].swa_floor = replay_from;
                }
                DeepSeek4LayerMajorBand tail_band;
                tail_band.staggered_pre = &replay_tail.pre;
                tail_band.selection_first = replay_tail.selection_first;
                tail_band.selection_columns = replay_tail.selection_columns;
                item.staging->layer_major_band = &tail_band;
                Ds4VerifyHooks tail_hooks;
                std::vector<float> tail_cap;
                const bool want_tail_cap = spec_enabled_ && spec_drafter_;
                if (want_tail_cap) {
                    tail_hooks.capture_layer_ids = &spec_drafter_->capture_layer_ids;
                    tail_hooks.capture_out = &tail_cap;
                    tail_hooks.capture_token_begin = std::max(0, tail_rows - w_.n_swa);
                    tail_hooks.capture_token_end = tail_rows;
                }
                std::vector<float> hc_state;
                const bool tail_ok = deepseek4_step_layer_range(
                    backend_, cfg_.device.gpu, w_, *item.staging, hc_state,
                    replay_tail.residual.data(), tail_rows, replay_from,
                    cut + 1, w_.n_layer, nullptr,
                    item.prompt.data() + replay_from, nullptr,
                    /*allow_decode_graph_reuse=*/false,
                    want_tail_cap ? &tail_hooks : nullptr,
                    moe_hybrid_.get(),
                    expert_runtime_.compute ? &expert_runtime_ : nullptr,
                    routing_stats_.get(), vision::ImageSpanView{});
                item.staging->layer_major_band = nullptr;
                for (int il = cut + 1; il < w_.n_layer; ++il) {
                    item.staging->layers[(size_t) il].swa_floor = 0;
                }
                if (!tail_ok) {
                    error = "staged text bounded replay tail failed";
                    return false;
                }
                if (want_tail_cap && !tail_cap.empty()) {
                    item.captured_features = std::move(tail_cap);
                }
                std::fprintf(stderr,
                             "[deepseek4] staged layer-major replay: %d+%d tokens (cut=%d) in %zu bands at pos=%d\n",
                             span, tail_rows, cut, bands.size(), item.done);
                item.done = item.prefix;
                return true;
            }
            std::fprintf(stderr, "[deepseek4] staged layer-major prefill: %d tokens (layers 0-%d) in %zu bands at pos=%d\n",
                         span, use_replay ? cut : (w_.n_layer - 1), bands.size(), item.done);
            item.done += span;
            return true;
        }
    }

    const int n = staged_chunk_rows(item, max_rows);
    if (n <= 0) {
        error = "staged prefill could not be chunked";
        return false;
    }
    std::vector<float> embed(size_t(n) * size_t(w_.n_embd));
    const bool embedded = images
        ? images->embed_chunk(w_.embedder, size_t(item.done), n, embed.data())
        : w_.embedder.embed(item.prompt.data() + item.done, n, embed.data());
    if (!embedded) {
        error = "staged prefill embedding failed";
        return false;
    }
    Ds4VerifyHooks chunk_hooks;
    std::vector<float> chunk_cap;
    const int tail_start = std::max(0, item.prefix - w_.n_swa);
    const int cap_begin = std::max(0, tail_start - item.done);
    const bool want_chunk_cap = spec_enabled_ && spec_drafter_ && cap_begin < n;
    if (want_chunk_cap) {
        chunk_hooks.capture_layer_ids = &spec_drafter_->capture_layer_ids;
        chunk_hooks.capture_out = &chunk_cap;
        chunk_hooks.capture_token_begin = cap_begin;
        chunk_hooks.capture_token_end = n;
    }
    std::vector<float> hc_state;
    if (!deepseek4_step_layer_range(
            backend_, cfg_.device.gpu, w_, *item.staging, hc_state,
            embed.data(), n, item.done, 0, w_.n_layer, nullptr,
            item.prompt.data() + item.done, nullptr,
            /*allow_decode_graph_reuse=*/true,
            want_chunk_cap ? &chunk_hooks : nullptr, moe_hybrid_.get(),
            expert_runtime_.compute ? &expert_runtime_ : nullptr,
            routing_stats_.get(), images ? images->spans() : vision::ImageSpanView{})) {
        error = images ? "staged image prefill failed" : "staged text prefill failed";
        return false;
    }
    if (want_chunk_cap && !chunk_cap.empty()) {
        item.captured_features.insert(item.captured_features.end(),
                                      chunk_cap.begin(), chunk_cap.end());
        const size_t max_floats = (size_t) w_.n_swa *
                                  (size_t) spec_drafter_->n_target_layers * (size_t) w_.n_embd;
        if (max_floats > 0 && item.captured_features.size() > max_floats) {
            item.captured_features.erase(
                item.captured_features.begin(),
                item.captured_features.end() - (ptrdiff_t) max_floats);
        }
    }
    item.done += n;
    return true;
}

bool DeepSeek4Backend::begin_staged_pass(const std::vector<StagedPrefill *> & items, int row_budget,
                                         DeepSeek4PrefillPass & pass, std::vector<int> & rows) {
    // One pass takes the next chunk of every ready, unfinished request while
    // the budget lasts: whole image blocks only (a block may exceed the
    // budget), never a chunk or a tail below the layer-major minimum, and only
    // rows whose images the encoder has already published.
    constexpr int min_rows = DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS;
    rows.assign(items.size(), 0);
    std::vector<DeepSeek4PrefillSeq> seqs;
    std::vector<size_t> members;
    std::vector<std::vector<float>> embeds;
    int budget = row_budget;
    for (size_t k = 0; k < items.size(); ++k) {
        StagedPrefill * item = items[k];
        if (item->finished() || budget < min_rows) continue;
        const auto * images = static_cast<const DeepSeek4ImagePrompt *>(item->images.get());
        int n = 0;
        if (images) {
            if (images->stream_failed()) {
                item->error = "image encoding failed";
                continue;
            }
            n = vision::staged_prefill_chunk(images->spans(), uint64_t(item->done),
                                             item->prefix - item->done, budget, min_rows);
            if (n == 0) {
                item->error = "staged prefill could not be chunked";
                continue;
            }
            if (!images->images_ready(size_t(item->done), size_t(n))) continue;
        } else {
            // Text: the budget's worth of rows, never leaving a tail below the
            // layer-major minimum for the next pass.
            const int remaining = item->stop() - item->done;
            n = std::min(remaining, budget);
            if (n < remaining && remaining - n < min_rows) n = remaining - min_rows;
            // A short tail that fits the remaining budget goes in whole.
            if (n < min_rows && remaining <= budget) n = remaining;
            if (n < min_rows) continue;
        }
        std::vector<float> embed(size_t(n) * size_t(w_.n_embd));
        const bool embedded = images
            ? images->embed_chunk(w_.embedder, size_t(item->done), n, embed.data())
            : w_.embedder.embed(item->prompt.data() + item->done, n, embed.data());
        if (!embedded) {
            item->error = "staged prefill embedding failed";
            continue;
        }
        embeds.push_back(std::move(embed));
        DeepSeek4PrefillSeq seq;
        seq.cache = item->staging;
        seq.embed = embeds.back().data();
        seq.token_ids = item->prompt.data() + item->done;
        seq.n_tokens = n;
        seq.kv_start = item->done;
        if (images) seq.image_spans = images->spans();
        seqs.push_back(seq);
        members.push_back(k);
        budget -= n;
    }
    if (seqs.empty()) return false;
    std::string error;
    if (!pass.begin(backend_, cfg_.device.gpu, w_, seqs, error)) {
        for (size_t k : members) items[k]->error = error.empty() ? "staged prefill failed" : error;
        return false;
    }
    for (size_t m = 0; m < members.size(); ++m) rows[members[m]] = seqs[m].n_tokens;
    return true;
}

void DeepSeek4Backend::wait_staged_ready(const StagedPrefill & item, int row_budget,
                                         int timeout_ms) const {
    const auto * images = static_cast<const DeepSeek4ImagePrompt *>(item.images.get());
    if (!images || item.finished()) return;
    // Wake as soon as the next chunk's images are in, not all of them.
    const int n = vision::staged_prefill_chunk(images->spans(), uint64_t(item.done),
                                               item.prefix - item.done, row_budget,
                                               DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS);
    if (n > 0) images->wait_images_for(size_t(item.done), size_t(n), timeout_ms);
}

bool DeepSeek4Backend::encode_one_image(const vision::PromptImage & image,
                                        vision::ImageRaster & raster, std::string & error) {
    std::vector<float> patches(image.input.patches_bf16.size());
    for (size_t i = 0; i < patches.size(); ++i) {
        const uint32_t bits = uint32_t(image.input.patches_bf16[i]) << 16;
        std::memcpy(&patches[i], &bits, sizeof(bits));
    }
    vision::VisionOutput output;
    if (!vision_->encode(patches,
            {int(image.input.plan.vit_rows), int(image.input.plan.vit_cols)},
            output, error)) return false;
    if (output.rows <= 0 || output.columns != w_.n_embd) {
        error = "vision output shape differs from decoder dimensions";
        return false;
    }
    raster = {size_t(output.rows), size_t(output.columns), std::move(output.embeddings)};
    return true;
}

void DeepSeek4Backend::enqueue_image_encode(std::shared_ptr<const DeepSeek4ImagePrompt> images) {
    std::lock_guard<std::mutex> lock(encode_mutex_);
    if (encode_stop_) {
        images->settle_stream(false);
        return;
    }
    if (!encode_worker_.joinable()) encode_worker_ = std::thread([this] { encode_worker_loop(); });
    encode_queue_.push_back(std::move(images));
    encode_ready_.notify_one();
}

void DeepSeek4Backend::encode_worker_loop() {
    for (;;) {
        std::shared_ptr<const DeepSeek4ImagePrompt> images;
        {
            std::unique_lock<std::mutex> lock(encode_mutex_);
            if (encode_queue_.empty()) {
                // Idle: hand the scratch back before sleeping.
                lock.unlock();
                vision_->release_scratch();
                lock.lock();
            }
            encode_ready_.wait(lock, [&] { return encode_stop_ || !encode_queue_.empty(); });
            if (encode_stop_) {
                for (auto & queued : encode_queue_) queued->settle_stream(false);
                encode_queue_.clear();
                return;
            }
            images = std::move(encode_queue_.front());
            encode_queue_.pop_front();
        }
        const auto t0 = Clock::now();
        bool ok = true;
        std::string error;
        try {
            const auto cancelled = [&] { return images->stream_cancelled() || encode_stop_; };
            for (size_t i = 0; ok && i < images->prepared_.images.size(); ++i) {
                vision::ImageRows one;
                ok = vision::materialize_image_rows({images->prepared_.images[i]}, image_sentinels_,
                        size_t(w_.n_embd),
                        [this](const vision::PromptImage & image, vision::ImageRaster & raster,
                               std::string & encode_error) {
                            return encode_one_image(image, raster, encode_error);
                        }, cancelled, one, error, cfg_.max_request_images) && one.size() == 1;
                if (ok) images->publish_image(i, std::move(one.front()));
            }
        } catch (const std::exception & e) {
            // Nothing may escape the worker: fail the stream so prefill stops waiting.
            ok = false;
            error = e.what();
        }
        images->settle_stream(ok);
        if (ok) {
            std::fprintf(stderr, "[deepseek4] %zu image(s) encoded in %.0f ms on the --mmproj-device GPU\n",
                         images->prepared_.images.size(), elapsed_s(t0) * 1000.0);
        } else {
            std::fprintf(stderr, "[deepseek4] image encode stopped: %s\n",
                         error.empty() ? "cancelled" : error.c_str());
        }
    }
}

void DeepSeek4Backend::cancel_image_encode(const ImagePromptPayload & payload) const {
    if (const auto * images = dynamic_cast<const DeepSeek4ImagePrompt *>(&payload)) images->cancel_stream();
}

void DeepSeek4Backend::release_vision() {
    {
        std::lock_guard<std::mutex> lock(encode_mutex_);
        encode_stop_ = true;
        encode_ready_.notify_all();
    }
    if (encode_worker_.joinable()) encode_worker_.join();
    {
        std::lock_guard<std::mutex> lock(encode_mutex_);
        encode_stop_ = false;
    }
    vision_.reset();
    if (vision_backend_) {
        ggml_backend_cuda_release_device(vision_backend_);
    }
}

bool DeepSeek4Backend::materialize_images(const std::shared_ptr<const DeepSeek4ImagePrompt> & handle,
                                         const DaemonIO & io, std::string & error) {
    const DeepSeek4ImagePrompt & images = *handle;
    if (io.is_cancelled()) return false;
    if (images.owner_ != this || !vision_ || parked_) {
        error = "image binding does not belong to the loaded backend";
        return false;
    }
    ggml_backend_synchronize(backend_);
    if (expert_backend_) ggml_backend_synchronize(expert_backend_);
    if (spec_backend_) ggml_backend_synchronize(spec_backend_);
    deepseek4_release_image_scratch(cache_, moe_hybrid_.get());
    // With the whole model on one GPU, text prefill keeps per-layer graph
    // arenas alive between requests. They are rebuilt on demand, and the
    // headroom measured below should not have to fit around them.
    if (!moe_hybrid_) deepseek4_release_runtime_graphs(w_);
    reset_deepseek4_dspark_runtime_cache();
    // Gallocr teardown leaves operator temporaries in legacy CUDA/HIP pools.
    // Retire their captured executables and activation memos through the
    // backend API before measuring headroom for the next image request.
    const auto trim_pool = [](ggml_backend_t owner, const char * name) {
        const size_t released = ggml_backend_cuda_trim_pool(owner);
        std::fprintf(stderr,
                     "[deepseek4] image transition pool trim: owner=%s released=%zu bytes\n",
                     name, released);
    };
    trim_pool(backend_, "primary");
    if (vision_backend_) trim_pool(vision_backend_, "vision");
    if (expert_backend_ && expert_backend_ != backend_) {
        trim_pool(expert_backend_, "expert");
    }
    if (spec_backend_ && spec_backend_ != backend_ && spec_backend_ != expert_backend_) {
        trim_pool(spec_backend_, "spec");
    }
    auto reserves = image_reserves_;
    const uint64_t resident_workspace = !vision_backend_ &&
        (vision::detail::hip_bias_launches(backend_) || vision::detail::hip_av_launches(backend_))
        ? vision::detail::hip_bias_workspace(backend_) : 0;
    if (resident_workspace > vision::SCRATCH_RESERVATION) {
        error = "resident vision workspace exceeds its reservation";
        return false;
    }
    // Current free memory already reflects weights, KV, optional drafter,
    // snapshots and retained backend pools. Charge only upcoming work here;
    // an encoder on its own GPU charges nothing to the target.
    reserves.primary_future_bytes = (vision_backend_ ? 0 : vision::SCRATCH_RESERVATION - resident_workspace) +
        128ULL * 1024 * 1024;
    if (!moe_hybrid_) {
        uint64_t free_bytes = 0;
        if (!vision::check_deepseek4_image_single_gpu_admission(backend_, reserves.primary_domain,
                reserves.primary_future_bytes, free_bytes, error)) {
            std::fprintf(stderr, "[deepseek4] image runtime admission failed (one GPU): required/free=%.3f/%.3f GiB: %s\n",
                         gib(reserves.primary_future_bytes), gib(free_bytes), error.c_str());
            return false;
        }
    }
    vision::ImageAdmissionReport report;
    MoeHybridConfig runtime_cfg = make_ds4_parent_worker_cfg(w_);
    runtime_cfg.materialize_cold_experts = true;
    runtime_cfg.cold_expert_backend = MoeHybridColdBackend::Gpu;
    if (moe_hybrid_ && !vision::check_deepseek4_image_runtime_admission(runtime_cfg,
            backend_, expert_backend_, reserves, report, error)) {
        std::fprintf(stderr,
            "[deepseek4] image runtime admission failed: primary required/free=%.3f/%.3f GiB "
            "cold required/free=%.3f/%.3f GiB host required/available=%.3f/%.3f GiB: %s\n",
            gib(report.primary_required_bytes), gib(report.primary_free_bytes),
            gib(report.cold_required_bytes), gib(report.cold_free_bytes),
            gib(report.host_required_bytes), gib(report.host_available_bytes), error.c_str());
        return false;
    }
    if (images.complete()) return true;
    if (vision_backend_) {
        // The encoder has its own GPU: encode image k+1 there while the target
        // prefills image k. Prefill waits per chunk in embed_chunk.
        images.begin_stream();
        enqueue_image_encode(handle);
        return true;
    }
    struct ReleaseScratch {
        vision::VisionRuntime & runtime;
        ~ReleaseScratch() { runtime.release_scratch(); }
    } release{*vision_};
    try {
        vision::ImageRows rows;
        if (!vision::materialize_image_rows(images.prepared_.images, image_sentinels_, size_t(w_.n_embd),
                [this](const vision::PromptImage & image, vision::ImageRaster & raster,
                       std::string & encode_error) {
                    return encode_one_image(image, raster, encode_error);
                }, [&] { return io.is_cancelled(); }, rows, error, cfg_.max_request_images)) return false;
        std::lock_guard<std::mutex> lock(images.stream_mutex_);
        images.materialized_ = std::move(rows);
        images.ready_ = images.materialized_.size();
        return true;
    } catch (const std::bad_alloc &) {
        error = "image materialization allocation failed";
        return false;
    }
}

// The whole model is already on one GPU: load the projector next to it and
// check that the image scratch still fits.
bool DeepSeek4Backend::init_single_gpu_vision() {
    if (cfg_.mmproj_path.empty()) return true;
    if (!load_vision()) return false;
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    hipDeviceProp_t properties{};
    if (hipGetDeviceProperties(&properties, cfg_.device.gpu) != hipSuccess) {
        std::fprintf(stderr, "[deepseek4] cannot classify the image owner's memory domain\n");
        return false;
    }
    vision::ImageAdmissionReserves reserves;
    reserves.primary_domain = properties.integrated || std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY")
        ? vision::ImageMemoryDomain::HostShared : vision::ImageMemoryDomain::Dedicated;
    const int admit_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192;
    DeepSeek4PrimaryKvPlan kv_plan;
    if (!deepseek4_plan_primary_kv_bytes(
            w_, admit_ctx, cfg_.paged_attention, cfg_.max_concurrency,
            cfg_.kv_pool_tokens > 0 ? (uint64_t) cfg_.kv_pool_tokens : 0,
            /*with_vision=*/true, cfg_.prefill_mode, kv_plan)) {
        std::fprintf(stderr, "[deepseek4] failed to plan KV memory for image admission\n");
        return false;
    }
    reserves.primary_future_bytes = kv_plan.required_bytes +
        (vision_backend_ ? 0 : vision::SCRATCH_RESERVATION) + 256ULL * 1024 * 1024;
    uint64_t free_bytes = 0;
    std::string error;
    const bool admitted = vision::check_deepseek4_image_single_gpu_admission(
        backend_, reserves.primary_domain, reserves.primary_future_bytes, free_bytes, error);
    std::fprintf(stderr, "[deepseek4] image memory admission (one GPU): required/free=%.3f/%.3f GiB result=%s\n",
                 gib(reserves.primary_future_bytes), gib(free_bytes), admitted ? "admitted" : error.c_str());
    if (!admitted) return false;
    image_reserves_ = reserves;
    return true;
#else
    return false;
#endif
}

vision::PreprocessConfig DeepSeek4Backend::image_recipe() const {
    const vision::VisionConfig * config = vision_ ? vision_->config() : nullptr;
    return config && config->variant == vision::VisionVariant::V41
        ? vision::v41_preprocess_config() : vision::PreprocessConfig{};
}

bool DeepSeek4Backend::load_vision() {
    if (cfg_.mmproj_path.empty()) return true;
    // V4 image blocks attend bidirectionally, which only the sparse attention
    // builds (batched serving prefills its images into a sparse staging cache);
    // V4.1 attends causally over images, so its dense prefill takes them.
    if (!deepseek4_is_v41(w_) && cfg_.prefill_mode != PrefillAttentionMode::Sparse &&
        !cfg_.paged_attention) {
        std::fprintf(stderr, "[deepseek4] --mmproj with DeepSeek V4 requires --ds4-prefill sparse\n");
        return false;
    }
    if (deepseek4_is_v41(w_) && cfg_.prefill_mode == PrefillAttentionMode::Exact &&
        !cfg_.paged_attention) {
        std::fprintf(stderr, "[deepseek4] --mmproj with DeepSeek V4.1 needs a batched prefill "
                             "(--ds4-prefill dense or sparse)\n");
        return false;
    }
    // The projector checks the decoder's width and vocabulary when it loads.
    // Here: every layer carries a finite F32[n_expert] image router bias.
    std::vector<float> values(size_t(w_.n_expert));
    for (const auto & layer : w_.layers) {
        const auto bias = layer.ffn_gate_bias_vl;
        if (!bias || bias->type != GGML_TYPE_F32 || bias->ne[0] != w_.n_expert ||
            ggml_nelements(bias) != w_.n_expert) {
            std::fprintf(stderr, "[deepseek4] --mmproj requires one F32[n_expert] image router bias per layer\n");
            return false;
        }
        ggml_backend_tensor_get(bias, values.data(), 0, values.size() * sizeof(float));
        if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); })) {
            std::fprintf(stderr, "[deepseek4] nonfinite image router bias\n");
            return false;
        }
    }
    if (cfg_.mmproj_gpu >= 0 && cfg_.mmproj_gpu != cfg_.device.gpu && !vision_backend_) {
        // The encoder only hands host rows to the decoder, so it can run on a
        // faster idle GPU (an R9700 next to a Strix Halo holding the model).
        vision_backend_ = ggml_backend_cuda_init(cfg_.mmproj_gpu);
        if (vision_backend_) note_used_gpu(cfg_.mmproj_gpu);
        size_t free_bytes = 0, total_bytes = 0;
        if (vision_backend_) {
            ggml_backend_dev_memory(ggml_backend_get_device(vision_backend_), &free_bytes, &total_bytes);
        }
        if (!vision_backend_ || !vision::detail::hip_bias_workspace(vision_backend_) ||
            free_bytes < vision::SCRATCH_RESERVATION + 2ULL * 1024 * 1024 * 1024) {
            std::fprintf(stderr, "[deepseek4] --mmproj-device hip:%d is unavailable, lacks the DS4V "
                                 "vision ops, or has under 4 GiB free\n", cfg_.mmproj_gpu);
            return false;
        }
    }
    ggml_backend_t vision_owner = vision_backend_ ? vision_backend_ : backend_;
    auto runtime = std::make_unique<vision::VisionRuntime>();
    std::string error;
    if (!runtime->load(cfg_.mmproj_path, vision_owner, w_.n_embd, w_.n_vocab, error)) {
        std::fprintf(stderr, "[deepseek4] projector load failed: %s\n", error.c_str());
        return false;
    }
    const vision::VisionConfig & vision_cfg = *runtime->config();
    const bool v41_projector = vision_cfg.variant == vision::VisionVariant::V41;
    const std::string mismatch =
        vision::projector_mismatch(vision_cfg, deepseek4_is_v41(w_), w_.source_revision);
    if (!mismatch.empty()) {
        std::fprintf(stderr, "[deepseek4] %s\n", mismatch.c_str());
        return false;
    }
    std::fprintf(stderr,
        "[deepseek4] vision weights=%.3f GiB scratch reservation=%.3f GiB on %s (DeepSeek %s projector%s%s)\n",
        gib(runtime->weight_bytes()), gib(vision::SCRATCH_RESERVATION),
        vision_backend_ ? "the --mmproj-device GPU" : "the target GPU, before expert placement",
        v41_projector ? "V4.1" : "V4",
        vision_cfg.source_revision.empty() ? "" : ", checkpoint ",
        vision_cfg.source_revision.empty() ? "" : vision_cfg.source_revision.substr(0, 8).c_str());
    vision::ImageSentinels sentinels;
    if (!runtime->sentinel(vision::Sentinel::Start, sentinels.start, error) ||
        (vision_cfg.has_pad_sentinel && !runtime->sentinel(vision::Sentinel::Pad, sentinels.pad, error)) ||
        !runtime->sentinel(vision::Sentinel::Newline, sentinels.newline, error) ||
        !runtime->sentinel(vision::Sentinel::End, sentinels.end, error)) {
        std::fprintf(stderr, "[deepseek4] projector sentinels unavailable: %s\n", error.c_str());
        return false;
    }
    image_sentinels_ = std::move(sentinels);
    vision_ = std::move(runtime);
    return true;
}

bool DeepSeek4Backend::requires_monolithic_model() const {
    return cfg_.paged_attention || cfg_.fused_decode ||
           cfg_.fused_verify_f16_kv ||
           prefill_attention_mode_is_approximate(cfg_.prefill_mode);
}

// DeepSeek V4.1 runs with dense attention over its shared compressed caches
// on the host hyper-connection paths, the fused whole-model graph (decode and
// DSpark verify) and paged concurrent serving. The paths below do not
// implement its cache sharing or staggered pre-mix yet, so refuse them
// instead of silently producing wrong tokens.
bool DeepSeek4Backend::validate_model_features() const {
    if (!w_.hc_staggered_pre) return true;
    const char * unsupported = nullptr;
#if !defined(LUCE_BACKEND_HIP) && !defined(GGML_USE_HIP)
    // Qualified on ROCm only: on CUDA the candidate-block selection (past
    // 16,384 compressed rows) does not match the reference yet.
    unsupported = "a CUDA build (V4.1 is qualified on ROCm)";
#endif
    if (cfg_.fused_decode || env_flag_enabled("LUCE_DS4_FUSED_DECODE")) {
        unsupported = "fused decode";
    } else if (cfg_.fused_verify_f16_kv) {
        unsupported = "the fused verifier's F16 K/V";
    } else if (cfg_.device.is_layer_split()) {
        unsupported = "layer split";
    }
    if (!w_.protected_experts.empty() && !w_.moe_hybrid) {
        std::fprintf(stderr, "[deepseek4] --ds4-protected-experts applies on the host routing of the "
                     "hybrid expert tier; this model is fully resident\n");
        return false;
    }
    if (unsupported) {
        std::fprintf(stderr, "[deepseek4] %s is not implemented for %s (see server/docs/DS41.md)\n",
                     unsupported, w_.arch.c_str());
        return false;
    }
    // Paged V4.1 serving is qualified with the default expert-owner kernels
    // only: these switches were on when paged serving faulted the GPU in
    // September (the fault the record explains is in DS41.md, Reliability),
    // so they stay refused.
    if (cfg_.paged_attention) {
        for (const char * name : DEEPSEEK41_PAGED_UNQUALIFIED_ENV) {
            if (env_flag_enabled(name)) {
                std::fprintf(stderr, "[deepseek4] %s is not qualified with paged serving of %s "
                             "(see server/docs/DS41.md); unset it or drop --paged-attention\n",
                             name, w_.arch.c_str());
                return false;
            }
        }
    }
    return true;
}

// Opens the Engram tables of a V4.1 model: every forward path then applies
// the n-gram memory at the Engram layers (deepseek4_engram.h).
bool DeepSeek4Backend::init_engram() {
    w_.engram_runtime.reset();
    if (!w_.engram.present()) return true;
    auto runtime = std::make_shared<DeepSeek4EngramRuntime>();
    std::string err;
    if (!runtime->init(w_, cfg_.model_path, &err)) {
        std::fprintf(stderr, "[deepseek4] %s\n", err.c_str());
        return false;
    }
    w_.engram_runtime = std::move(runtime);
    return true;
}

// ─── Routing adjustments and explicit expert ownership ─────────────────

// Reads --ds4-router-bias (raw little-endian f32 [n_layer][n_expert]) and
// --ds4-protected-experts ({"<layer>": [expert ids], ...}) into the weights.
bool DeepSeek4Backend::load_routing_adjustments() {
    const size_t n = (size_t) w_.n_layer * (size_t) w_.n_expert;
    if (routing_pinned_) {
        if ((!pinned_router_bias_delta_.empty() && pinned_router_bias_delta_.size() != n) ||
            (!pinned_protected_experts_.empty() && pinned_protected_experts_.size() != n)) {
            std::fprintf(stderr, "[deepseek4] pinned routing adjustments shape mismatch on reload\n");
            return false;
        }
        w_.router_bias_delta = pinned_router_bias_delta_;
        w_.protected_experts = pinned_protected_experts_;
        return true;
    }
    w_.router_bias_delta.clear();
    w_.protected_experts.clear();
    if (!cfg_.router_bias_path.empty()) {
        std::ifstream f(cfg_.router_bias_path, std::ios::binary | std::ios::ate);
        if (!f || (size_t) f.tellg() != n * sizeof(float)) {
            std::fprintf(stderr, "[deepseek4] router bias %s must hold %zu f32 values ([%d][%d])\n",
                         cfg_.router_bias_path.c_str(), n, w_.n_layer, w_.n_expert);
            return false;
        }
        w_.router_bias_delta.resize(n);
        f.seekg(0);
        f.read(reinterpret_cast<char *>(w_.router_bias_delta.data()), (std::streamsize) (n * sizeof(float)));
        if (!f) return false;
        for (float v : w_.router_bias_delta) {
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "[deepseek4] router bias %s holds a non-finite value\n",
                             cfg_.router_bias_path.c_str());
                return false;
            }
        }
    }
    if (!cfg_.protected_experts_path.empty()) {
        std::ifstream f(cfg_.protected_experts_path);
        nlohmann::json j;
        try {
            f >> j;
        } catch (const std::exception & ex) {
            std::fprintf(stderr, "[deepseek4] protected experts %s: %s\n",
                         cfg_.protected_experts_path.c_str(), ex.what());
            return false;
        }
        if (!j.is_object()) {
            std::fprintf(stderr, "[deepseek4] protected experts %s: expected an object of layer -> experts\n",
                         cfg_.protected_experts_path.c_str());
            return false;
        }
        w_.protected_experts.assign(n, 0);
        for (auto it = j.begin(); it != j.end(); ++it) {
            int layer = -1;
            const std::string & key = it.key();
            const auto parsed = std::from_chars(key.data(), key.data() + key.size(), layer);
            if (parsed.ec != std::errc() || parsed.ptr != key.data() + key.size() ||
                layer < 0 || layer >= w_.n_layer || !it.value().is_array()) {
                std::fprintf(stderr, "[deepseek4] protected experts: bad layer entry \"%s\"\n", key.c_str());
                return false;
            }
            for (const auto & e : it.value()) {
                const int expert = e.is_number_integer() ? e.get<int>() : -1;
                if (expert < 0 || expert >= w_.n_expert) {
                    std::fprintf(stderr, "[deepseek4] protected experts: bad expert in layer %d\n", layer);
                    return false;
                }
                w_.protected_experts[(size_t) layer * (size_t) w_.n_expert + (size_t) expert] = 1;
            }
        }
    }
    pinned_router_bias_delta_ = w_.router_bias_delta;
    pinned_protected_experts_ = w_.protected_experts;
    routing_pinned_ = true;
    has_routing_digest_ = !pinned_router_bias_delta_.empty() || !pinned_protected_experts_.empty();
    if (has_routing_digest_) {
        std::vector<uint8_t> canonical;
        static constexpr char kTag[] = "ds4-routing-v1";
        canonical.insert(canonical.end(), std::begin(kTag), std::end(kTag));
        auto append_u32 = [&](uint32_t v) {
            for (int shift = 0; shift < 32; shift += 8) {
                canonical.push_back(static_cast<uint8_t>((v >> shift) & 0xffu));
            }
        };
        append_u32(static_cast<uint32_t>(w_.n_layer));
        append_u32(static_cast<uint32_t>(w_.n_expert));
        append_u32(static_cast<uint32_t>(pinned_router_bias_delta_.size()));
        for (float v : pinned_router_bias_delta_) {
            const float norm = (v == 0.0f) ? 0.0f : v;
            uint32_t bits = 0;
            static_assert(sizeof(bits) == sizeof(norm));
            std::memcpy(&bits, &norm, sizeof(bits));
            append_u32(bits);
        }
        append_u32(static_cast<uint32_t>(pinned_protected_experts_.size()));
        canonical.insert(canonical.end(),
                         pinned_protected_experts_.begin(),
                         pinned_protected_experts_.end());
        sha1_hash(canonical.data(), canonical.size(), routing_content_digest_.data());
    }
    return true;
}

// Device routing keeps a protected expert exactly as host routing does
// (ds4_select_routed_experts): per layer it needs the selection bias without
// the router bias delta and the protected mask on the device.
bool DeepSeek4Backend::upload_protected_routing() {
    if (w_.protected_experts.empty() || w_.router_bias_delta.empty()) return true;
    const ggml_init_params params{3 * (size_t) w_.n_layer * ggml_tensor_overhead(), nullptr, true};
    w_.routing_ctx = ggml_init(params);
    if (!w_.routing_ctx) return false;
    for (DeepSeek4Layer & L : w_.layers) {
        L.native_selection_bias = ggml_new_tensor_1d(w_.routing_ctx, GGML_TYPE_F32, w_.n_expert);
        L.protected_mask = ggml_new_tensor_1d(w_.routing_ctx, GGML_TYPE_I32, w_.n_expert);
        L.router_bias_delta_dev = ggml_new_tensor_1d(w_.routing_ctx, GGML_TYPE_F32, w_.n_expert);
    }
    w_.routing_buf = ggml_backend_alloc_ctx_tensors(w_.routing_ctx, backend_);
    if (!w_.routing_buf) {
        std::fprintf(stderr, "[deepseek4] failed to allocate the protected routing tables\n");
        return false;
    }
    std::vector<float> bias((size_t) w_.n_expert);
    std::vector<int32_t> mask((size_t) w_.n_expert);
    for (int il = 0; il < w_.n_layer; ++il) {
        DeepSeek4Layer & L = w_.layers[(size_t) il];
        const size_t row = (size_t) il * (size_t) w_.n_expert;
        ggml_backend_tensor_get(L.ffn_exp_probs_b, bias.data(), 0, sizeof(float) * bias.size());
        for (int e = 0; e < w_.n_expert; ++e) {
            bias[(size_t) e] -= w_.router_bias_delta[row + (size_t) e];
            mask[(size_t) e] = w_.protected_experts[row + (size_t) e];
        }
        ggml_backend_tensor_set(L.native_selection_bias, bias.data(), 0, sizeof(float) * bias.size());
        ggml_backend_tensor_set(L.protected_mask, mask.data(), 0, sizeof(int32_t) * mask.size());
        ggml_backend_tensor_set(L.router_bias_delta_dev, w_.router_bias_delta.data() + row, 0,
                                sizeof(float) * (size_t) w_.n_expert);
    }
    return true;
}

// Adds the router bias delta to every layer's selection bias once, so routing
// pays nothing per token. Mixing weights are unaffected (they never read it).
bool DeepSeek4Backend::apply_routing_adjustments() {
    if (!load_routing_adjustments()) return false;
    if (!w_.router_bias_delta.empty()) {
        std::vector<float> bias((size_t) w_.n_expert);
        for (int il = 0; il < w_.n_layer; ++il) {
            ggml_tensor * t = w_.layers[(size_t) il].ffn_exp_probs_b;
            if (!t || t->type != GGML_TYPE_F32 || ggml_nelements(t) != w_.n_expert) {
                std::fprintf(stderr, "[deepseek4] layer %d has no F32 selection bias for --ds4-router-bias\n", il);
                return false;
            }
            ggml_backend_tensor_get(t, bias.data(), 0, sizeof(float) * bias.size());
            for (int e = 0; e < w_.n_expert; ++e) {
                bias[(size_t) e] += w_.router_bias_delta[(size_t) il * (size_t) w_.n_expert + (size_t) e];
            }
            ggml_backend_tensor_set(t, bias.data(), 0, sizeof(float) * bias.size());
        }
    }
    if (!upload_protected_routing()) return false;
    // Host routing reads a selection bias per layer and token; keep a copy.
    w_.selection_bias_host.clear();
    const bool f32_biases = std::all_of(w_.layers.begin(), w_.layers.end(), [&](const DeepSeek4Layer & L) {
        return L.ffn_exp_probs_b && L.ffn_exp_probs_b->type == GGML_TYPE_F32 &&
               ggml_nelements(L.ffn_exp_probs_b) == w_.n_expert;
    });
    if (f32_biases && !w_.layers.empty()) {
        w_.selection_bias_host.resize((size_t) w_.n_layer * (size_t) w_.n_expert);
        for (int il = 0; il < w_.n_layer; ++il) {
            ggml_backend_tensor_get(w_.layers[(size_t) il].ffn_exp_probs_b,
                                    w_.selection_bias_host.data() + (size_t) il * (size_t) w_.n_expert,
                                    0, sizeof(float) * (size_t) w_.n_expert);
        }
    }
    if (!w_.router_bias_delta.empty() || !w_.protected_experts.empty()) {
        std::fprintf(stderr, "[deepseek4] routing: router bias %s, %d protected experts\n",
                     w_.router_bias_delta.empty() ? "off" : cfg_.router_bias_path.c_str(),
                     (int) std::count(w_.protected_experts.begin(), w_.protected_experts.end(), 1));
    }
    return true;
}

// Host RAM kept free of the locked expert tier: the OS and this process's
// own host buffers (a layer-major pass keeps its HC state and embeddings,
// (n_hc + 1) * n_embd floats per token of at most one pass span, on the host).
static uint64_t ds4_host_reserve_bytes(const DeepSeek4Weights & w, int max_ctx) {
    uint64_t base = 5ULL << 30;
    if (const char * raw = std::getenv("LUCE_DS4_HOST_RESERVE_MB")) {
        if (*raw) {
            char * end = nullptr;
            const long mb = std::strtol(raw, &end, 10);
            if (end != raw && *end == '\0' && mb >= 1024 && mb <= (1L << 20)) {
                base = static_cast<uint64_t>(mb) << 20;
            }
        }
    }
    const int span = std::min(std::max(0, max_ctx), DS4_LAYER_MAJOR_PROMPT_SPAN);
    return base + (uint64_t) span * (uint64_t) (w.n_hc + 1) * (uint64_t) w.n_embd * sizeof(float);
}

// The streamed expert cache an integrated secondary keeps in its carve when
// its experts spill to host memory (the cache itself takes whatever the carve
// has left; see init_streamed_expert_tier).
static uint64_t ds4_stream_cache_request_bytes() {
    return (uint64_t) 4608 << 20;
}

static bool ds4_has_mix_experts(const DeepSeek4Weights & w) {
    for (const auto & L : w.layers) {
        for (const ggml_tensor * t : {L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps}) {
            if (t && (t->type == GGML_TYPE_Q3_1_ROCMFP3_MIX ||
                      t->type == GGML_TYPE_Q2_1_ROCMFP2_MIX ||
                      t->type == GGML_TYPE_LUCE_LUTVQ)) {
                return true;
            }
        }
    }
    return false;
}

// Replaces the uniform hot set with an explicit three-tier ownership: the
// placement file (or the uniform placement when only protected experts are
// given, or when cold experts overflow the secondary device's carve and need
// host-spill / storage streaming), protected experts pinned to the primary,
// fitted to the primary budget (what the uniform placement spends) and the
// secondary device.
bool DeepSeek4Backend::apply_expert_ownership(bool secondary_owner, int secondary_gpu,
                                              MoeHybridConfig & hybrid_cfg) {
    if (!load_routing_adjustments()) return false;
    const bool explicit_ownership =
        !cfg_.expert_placement_path.empty() || !w_.protected_experts.empty();
    if (!explicit_ownership && (!secondary_owner || cluster_)) return true;

    // Match moe_hybrid_storage.cpp:71-76 (any non-empty value except "0").
    const char * dup_raw = std::getenv("LUCE_MOE_DUPLICATE_HOT_ON_COLD");
    const bool duplicate_hot_on_cold =
        dup_raw && *dup_raw && std::strcmp(dup_raw, "0") != 0;
    const bool has_lutvq = ds4_has_lutvq_experts(w_);
    const uint64_t lut_overhead = ds4_lutvq_fixed_overhead_bytes(w_);
    std::vector<uint64_t> expert_bytes((size_t) w_.n_layer);
    std::vector<uint64_t> per_expert_bytes((size_t) w_.n_layer * (size_t) w_.n_expert, 0);
    for (int il = 0; il < w_.n_layer; ++il) {
        const DeepSeek4Layer & L = w_.layers[(size_t) il];
        expert_bytes[(size_t) il] = layer_expert_bytes(L, w_.n_expert);
        for (int e = 0; e < w_.n_expert; ++e) {
            per_expert_bytes[(size_t) il * (size_t) w_.n_expert + (size_t) e] =
                layer_expert_bytes_exact(L, w_.n_expert, e);
        }
    }
    uint64_t primary_budget = 0;
    uint64_t primary_need_exact = lut_overhead;
    uint64_t cold_need = lut_overhead;
    for (int il = 0; il < w_.n_layer; ++il) {
        const uint64_t hot = (uint64_t) moe_placement_.hot_counts[(size_t) il];
        primary_budget += expert_bytes[(size_t) il] * hot;
        std::vector<uint8_t> is_hot((size_t) w_.n_expert, 0);
        for (int32_t e : moe_placement_.hot_expert_ids[(size_t) il]) {
            if (e >= 0 && e < w_.n_expert) is_hot[(size_t) e] = 1;
        }
        for (int e = 0; e < w_.n_expert; ++e) {
            const uint64_t eb = per_expert_bytes[(size_t) il * (size_t) w_.n_expert + (size_t) e];
            if (is_hot[(size_t) e]) {
                primary_need_exact += eb;
                if (duplicate_hot_on_cold) cold_need += eb;
            } else {
                cold_need += eb;
            }
        }
    }
    const uint64_t primary_budget_for_experts =
        primary_budget > lut_overhead ? (primary_budget - lut_overhead) : 0;
    uint64_t secondary_budget = 0;
    if (secondary_owner) {
        size_t free_bytes = 0, total_bytes = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(expert_backend_), &free_bytes, &total_bytes);
        uint64_t carve_reserve = 4ULL << 30;   // compute buffers on the secondary
        if (!explicit_ownership) {
            // Keep the legacy all-resident path untouched when every cold
            // expert already fits in the secondary device's carve; only enter
            // host-spill / SSD-streaming demotion when they would overflow it.
            // For variable-mode LUT-VQ, only short-circuit when the exact
            // primary allocation also fits primary_budget.
            size_t carve_free = free_bytes;
            if (secondary_gpu >= 0) {
                size_t heap = 0, heap_total = 0, room = 0;
                const bool have_heap =
                    ggml_backend_cuda_get_device_room(secondary_gpu, &heap, &heap_total);
                const bool have_uma = ggml_backend_cuda_get_uma_room(secondary_gpu, &room);
                if (have_heap && have_uma) {
                    carve_free = std::min(heap, room);
                } else if (have_heap) {
                    carve_free = std::min(carve_free, heap);
                }
            }
            if (carve_free > carve_reserve && cold_need <= carve_free - carve_reserve &&
                (!has_lutvq || primary_need_exact <= primary_budget)) {
                return true;
            }
            if (duplicate_hot_on_cold) {
                std::fprintf(stderr,
                    "[deepseek4] secondary device needs %.2f GiB for duplicated hot+cold experts "
                    "(only %.2f GiB available after %.2f GiB reserve); unset "
                    "LUCE_MOE_DUPLICATE_HOT_ON_COLD to enable host-spill/streaming\n",
                    cold_need / 1073741824.0,
                    (carve_free > carve_reserve ? carve_free - carve_reserve : 0) / 1073741824.0,
                    carve_reserve / 1073741824.0);
                return false;
            }
        }
        uint64_t host_bytes = 0;
        uint64_t host_keep = 0;
        uint64_t avail = 0;
        bool have_host_avail = false;
        size_t heap = 0, total = 0, room = 0;
        const bool secondary_integrated = secondary_gpu >= 0 && ds4_device_integrated(secondary_gpu);
        const bool resident_unreserved = secondary_uses_unreserved_uma(secondary_gpu);
        const bool have_heap = secondary_integrated && (resident_unreserved
            ? ggml_backend_cuda_get_device_available_room(secondary_gpu, &heap, &total)
            : ggml_backend_cuda_get_device_room(secondary_gpu, &heap, &total));
        const bool have_uma = secondary_integrated && (resident_unreserved
            ? ggml_backend_cuda_get_uma_available_room(secondary_gpu, &room)
            : ggml_backend_cuda_get_uma_room(secondary_gpu, &room));
        const bool have_aggregate_uma = have_heap && have_uma;
        if (secondary_gpu >= 0) {
            // An integrated secondary also holds experts in locked host memory
            // past its carve. Mixed/LUT-VQ formats reject SSD streaming, so
            // they do not need the 4.5 GiB streamed-expert cache reserve.
            const uint64_t stream_cache_reserve =
                ds4_has_mix_experts(w_) ? 0 : ds4_stream_cache_request_bytes();
            carve_reserve = ds4_device_headroom_bytes(secondary_gpu) + stream_cache_reserve +
                            (1ULL << 30);
            // Credit the reclaimable amdgpu TTM page pool ONLY when an integrated
            // secondary's aggregate UMA probes both succeed so
            // ggml_cuda_uma_tiered_capacity bounds unified RAM. Otherwise use plain
            // conservative host availability (distinguishing known-zero from unknown).
            have_host_avail = have_aggregate_uma
                ? query_host_available_bytes_with_gpu_pool(avail)
                : query_host_available_bytes(avail);
            if (!have_host_avail) avail = 0;
            host_keep = ds4_host_reserve_bytes(w_, cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192);
            const uint64_t host_want = avail > host_keep ? avail - host_keep : 0;
            const uint64_t spill_used_before = ggml_backend_cuda_host_spill_bytes(secondary_gpu);
            const uint64_t spill_req = host_want > UINT64_MAX - spill_used_before
                ? UINT64_MAX : (spill_used_before + host_want);
            const uint64_t gross_host_bytes =
                ggml_backend_cuda_set_host_spill(secondary_gpu, carve_reserve, spill_req);
            host_bytes = gross_host_bytes > spill_used_before ? (gross_host_bytes - spill_used_before) : 0;
            if (host_bytes + (1ULL << 30) < host_want) {
                std::fprintf(stderr, "[deepseek4] device %d: only %.2f of %.2f GiB of host memory can be locked "
                             "(RLIMIT_MEMLOCK); the rest of these experts stream from the drive. Run as a "
                             "service with LimitMEMLOCK=infinity (or as root), or raise `ulimit -l`.\n",
                             secondary_gpu, host_bytes / 1073741824.0, host_want / 1073741824.0);
            }
            if (host_bytes > 0) {
                std::fprintf(stderr, "[deepseek4] device %d: experts past the carve (keeping %.2f GiB free) "
                             "go to locked host memory, up to %.2f GiB (%.2f GiB available, %.2f GiB kept)\n",
                             secondary_gpu, carve_reserve / 1073741824.0, host_bytes / 1073741824.0,
                             avail / 1073741824.0, host_keep / 1073741824.0);
            }
        }
        const uint64_t dev_net = free_bytes > carve_reserve ? free_bytes - carve_reserve : 0;
        uint64_t capacity = dev_net + host_bytes;
        if (have_aggregate_uma) {
            // When using unreserved UMA room (no 1/16 managed reserve), keep at
            // least `max(carve_reserve, host_keep)` free on aggregate unified RAM
            // so RAM-backed hipMalloc allocations cannot consume the host reserve.
            const uint64_t room_reserve = resident_unreserved
                ? std::max(carve_reserve, host_keep) : carve_reserve;
            capacity = ggml_cuda_uma_tiered_capacity(
                heap > room_reserve ? heap - room_reserve : 0,
                host_bytes,
                room > room_reserve ? room - room_reserve : 0);
        } else if (secondary_integrated && have_host_avail) {
            // Integrated secondary fallback without aggregate UMA room probes:
            // device GTT and host memory overlap the same physical RAM, so never
            // sum them past conservative available RAM (including known-zero avail)
            // minus the larger reserve. Discrete secondaries keep independent VRAM.
            const uint64_t fallback_reserve = std::max(carve_reserve, host_keep);
            const uint64_t conservative_cap = avail > fallback_reserve ? (avail - fallback_reserve) : 0;
            capacity = std::min(capacity, conservative_cap);
        }
        secondary_budget = capacity > lut_overhead ? (capacity - lut_overhead) : 0;
    }

    MoeExpertOwnership own;
    std::string err;
    if (!cfg_.expert_placement_path.empty()) {
        if (!MoeExpertOwnership::load_json(cfg_.expert_placement_path, w_.n_layer, w_.n_expert, own, &err)) {
            std::fprintf(stderr, "[deepseek4] %s\n", err.c_str());
            return false;
        }
    } else {
        own.init(w_.n_layer, w_.n_expert,
                 secondary_owner ? MoeExpertOwnership::Secondary : MoeExpertOwnership::Stream);
        for (int il = 0; il < w_.n_layer; ++il) {
            for (int32_t e : moe_placement_.hot_expert_ids[(size_t) il]) {
                own.set(il, e, MoeExpertOwnership::Primary);
            }
        }
    }
    // Cluster rank: the rank map (--cluster-expert-placement) decides which
    // rank evaluates each expert; this rank's tiers hold only its own share.
    // Every other expert stays out of all tiers (never resident, never
    // streamed) and its routes are masked before the owners run.
    std::vector<std::vector<int32_t>> foreign((size_t) w_.n_layer);
    if (cluster_) {
        for (int il = 0; il < w_.n_layer; ++il) {
            for (int e = 0; e < w_.n_expert; ++e) {
                const size_t i = (size_t) il * (size_t) w_.n_expert + (size_t) e;
                const bool here = ds4_cluster_resident(*cluster_, il, e);
                const bool marked_remote = !own.remote.empty() && own.remote[i];
                if (here && marked_remote) {
                    std::fprintf(stderr, "[deepseek4-cluster] %s marks layer %d expert %d remote, "
                                 "but the rank map gives it to rank %d\n",
                                 cfg_.expert_placement_path.c_str(), il, e, cluster_->rank());
                    return false;
                }
                if (here) {
                    if (own.at(il, e) == MoeExpertOwnership::Stream) own.set(il, e, MoeExpertOwnership::Secondary);
                } else {
                    own.set(il, e, MoeExpertOwnership::Stream);
                    foreign[(size_t) il].push_back(e);
                }
            }
        }
    }
    for (size_t i = 0; i < w_.protected_experts.size(); ++i) {
        const int il = (int) (i / (size_t) w_.n_expert), e = (int) (i % (size_t) w_.n_expert);
        if (cluster_ && !ds4_cluster_resident(*cluster_, il, e)) continue;
        if (w_.protected_experts[i]) own.pin_primary(il, e);
    }
    MoeHybridRoutingStats usage;
    const char * usage_path = ds4_usage_profile_path();
    const bool have_usage = usage_path && *usage_path && MoeHybridRoutingStats::load_csv(usage_path, usage, &err);
    if (!own.fit_budgets_exact(per_expert_bytes, primary_budget_for_experts, secondary_budget,
                               have_usage ? &usage : nullptr, &err,
                               /*promote_to_primary=*/!cluster_ && ds4_has_mix_experts(w_))) {
        std::fprintf(stderr, "[deepseek4] expert ownership: %s\n", err.c_str());
        return false;
    }
    // Cluster ranks mark foreign experts as Stream; lines below reject any
    // rank-local streamed expert regardless of weight type.
    if (!cluster_ && own.count(MoeExpertOwnership::Stream) > 0 && ds4_has_mix_experts(w_)) {
        std::fprintf(stderr,
            "[deepseek4] %d mixed-codebook experts do not fit in primary/secondary memory and "
            "cannot stream from storage (mixed ROCmFP decode tables require resident stacks)\n",
            own.count(MoeExpertOwnership::Stream));
        return false;
    }

    if (cluster_) {
        // Nothing of this rank's share may stream: the streamed tier would
        // also serve the other rank's experts (and a rank's sparse model copy
        // holds none of them).
        int demoted = 0;
        for (int il = 0; il < w_.n_layer; ++il) {
            for (int e = 0; e < w_.n_expert; ++e) {
                if (ds4_cluster_resident(*cluster_, il, e) &&
                    own.at(il, e) == MoeExpertOwnership::Stream) ++demoted;
            }
        }
        if (demoted > 0) {
            std::fprintf(stderr, "[deepseek4-cluster] %d of this rank's experts do not fit its "
                                 "primary and secondary devices; lower LUCE_EXPERT_BUDGET_MB or "
                                 "--max-ctx, or give the rank fewer experts\n", demoted);
            return false;
        }
        hybrid_cfg.foreign_expert_ids = foreign;
    }
    moe_placement_.hot_expert_ids = own.expert_ids(MoeExpertOwnership::Primary);
    moe_placement_.total_hot = 0;
    for (int il = 0; il < w_.n_layer; ++il) {
        moe_placement_.hot_counts[(size_t) il] = (int) moe_placement_.hot_expert_ids[(size_t) il].size();
        moe_placement_.total_hot += moe_placement_.hot_counts[(size_t) il];
    }
    moe_decode_placement_ = {};
    if (secondary_owner) hybrid_cfg.cold_expert_ids = own.expert_ids(MoeExpertOwnership::Secondary);

    using O = MoeExpertOwnership;
    std::fprintf(stderr,
                 "[deepseek4] expert ownership: primary %d experts %.2f GiB (budget %.2f GiB), "
                 "secondary %d experts %.2f GiB (budget %.2f GiB), streamed %d experts %.2f GiB\n",
                 own.count(O::Primary), gib(own.bytes_exact(O::Primary, per_expert_bytes)), gib(primary_budget),
                 own.count(O::Secondary), gib(own.bytes_exact(O::Secondary, per_expert_bytes)), gib(secondary_budget),
                 own.count(O::Stream), gib(own.bytes_exact(O::Stream, per_expert_bytes)));
    std::fprintf(stderr, "[deepseek4] expert ownership from %s; demotions ranked by %s\n",
                 cfg_.expert_placement_path.empty() ? "the uniform placement" : cfg_.expert_placement_path.c_str(),
                 have_usage ? usage_path : "layer balance");
    return true;
}

// One line per phase of a request: where its routed expert calls went and
// what the streamed ones cost (mmap read incl. SSD faults, upload, compute).
void DeepSeek4Backend::log_route_counts(const char * phase) {
    if (!moe_hybrid_) return;
    MoeHybridStorage::RouteCounts & c = moe_hybrid_->route_counts;
    const double total = (double) std::max<uint64_t>(1, c.total());
    const MoeHybridStreamEngine::Stats & st = stream_engine_.stats();
    const MoeStreamedExpertCache::Stats cs =
        expert_cache_.ready() ? expert_cache_.stats() : MoeStreamedExpertCache::Stats{};
    // The fused graph counts no host routes; its streamed loads still show.
    if ((c.total() > 0 || cs.experts > 0) && expert_cache_.ready()) {
        const double used = (double) std::max<uint64_t>(1, cs.experts);
        std::fprintf(stderr, "[deepseek4] %s routed calls: %" PRIu64 " primary %.1f%%, secondary %.1f%%, "
                     "streamed %.1f%%; streamed %" PRIu64 " experts, cache hit %.1f%% (prefetched %.1f%%, warm %.1f%%), "
                     "loaded %" PRIu64 " (%" PRIu64 " by prefetch) %.2f GiB: read %.0f ms, upload %.0f ms, "
                     "wait %.0f ms (%" PRIu64 " missed, %" PRIu64 " late), compute %.0f ms; "
                     "prefetch accuracy %.1f%% of %" PRIu64 "\n",
                     phase, c.total(), 100.0 * (double) c.primary / total,
                     100.0 * (double) c.secondary / total, 100.0 * (double) c.streamed / total,
                     cs.experts, 100.0 * (double) cs.hits / used, 100.0 * (double) cs.prefetch_hits / used,
                     100.0 * (double) cs.warm_hits / used,
                     cs.loads, cs.prefetched, gib(cs.bytes), cs.read_us / 1000.0, cs.upload_us / 1000.0,
                     cs.wait_us / 1000.0, cs.missed, cs.late, cs.compute_us / 1000.0,
                     100.0 * (double) cs.predicted_used / (double) std::max<uint64_t>(1, cs.predicted_of),
                     cs.predicted_of);
    } else if (c.total() > 0) {
        std::fprintf(stderr, "[deepseek4] %s routed calls: %" PRIu64 " primary %.1f%%, secondary %.1f%%, "
                     "streamed %.1f%%; streamed %" PRIu64 " experts %.2f GiB: read %.0f ms, upload %.0f ms, "
                     "compute %.0f ms\n",
                     phase, c.total(), 100.0 * (double) c.primary / total,
                     100.0 * (double) c.secondary / total, 100.0 * (double) c.streamed / total,
                     st.experts, gib(st.bytes), st.read_us / 1000.0, st.upload_us / 1000.0,
                     st.compute_us / 1000.0);
    }
    reset_route_counts();
    // Runtime allocations (graph caches, prefill scratch) must stay inside
    // the headroom the fit check left; report where each phase ends.
    if (moe_hybrid_) log_device_memory(phase);
}

void DeepSeek4Backend::reset_route_counts() {
    if (moe_hybrid_) moe_hybrid_->route_counts = {};
    stream_engine_.reset_stats();
    if (expert_cache_.ready()) expert_cache_.reset_stats();
}

bool DeepSeek4Backend::validate_prefill_mode() const {
    if (cfg_.prefill_mode == PrefillAttentionMode::Exact) {
        return true;
    }
    const PlacementBackend target_backend =
        cfg_.device.backend == PlacementBackend::Auto
            ? compiled_placement_backend()
            : cfg_.device.backend;
    if (target_backend != PlacementBackend::Hip ||
        cfg_.device.is_layer_split()) {
        std::fprintf(stderr,
            "[deepseek4] %s prefill requires a single HIP target\n",
            prefill_attention_mode_name(cfg_.prefill_mode));
        return false;
    }
    if (w_.moe_hybrid || moe_hybrid_) {
        std::fprintf(stderr,
            "[deepseek4] %s prefill using heterogeneous layer-major experts\n",
            prefill_attention_mode_name(cfg_.prefill_mode));
    }
    return true;
}

bool DeepSeek4Backend::load_model() {
    const PlacementBackend target_backend =
        cfg_.device.backend == PlacementBackend::Auto
            ? compiled_placement_backend()
            : cfg_.device.backend;

    // Paged concurrency, fused decode, and layer-major prefill normally require
    // monolithic expert residency. In-process heterogeneous TP is the explicit
    // exception: its fused graph owns a fixed expert split across two local GPU
    // backends, so forcing a full load would disable the requested placement
    // before the TP runtime can initialize. init() has already rejected paged
    // deployments outside the qualified R9700 + Strix Halo topology.
    const bool force_full = env_flag_enabled("LUCE_DS4_FORCE_FULL_LOAD");
    const bool heterogeneous_tp = env_flag_enabled("LUCE_DS4_MOE_TP");
    if (!cfg_.mmproj_path.empty()) {
        // Images run on one HIP GPU holding the whole model, or on two HIP GPUs
        // that split the experts in process. The prefill each model family
        // needs is checked once its weights name the family (load_vision).
        const auto tp = ds4_moe_tp_config(cfg_.device.gpu);
        const bool two_gpu_ok = tp.in_process && tp.backend_valid &&
            tp.secondary_backend == PlacementBackend::Hip &&
            tp.secondary_gpu != cfg_.device.gpu && !tp.all_on_secondary && !force_full;
        if (cluster_ && (ds4_cluster_is_expert_only_rank(*cluster_) || !tp.requested)) {
            std::fprintf(stderr, "[deepseek4-cluster] --mmproj is not supported on a single-GPU "
                                 "cluster rank without a secondary expert owner (--expert-device)\n");
            return false;
        }
        if (target_backend != PlacementBackend::Hip || cfg_.device.is_layer_split() ||
            (tp.requested && !two_gpu_ok) ||
            env_flag_enabled("LUCE_DS4_DENSE_TP_MASK")) {
            std::fprintf(stderr, "[deepseek4] --mmproj requires a HIP target, on one GPU or with "
                                 "in-process expert owners on two distinct GPUs\n");
            return false;
        }
        if (cfg_.mmproj_gpu >= 0 && tp.requested) {
            std::fprintf(stderr, "[deepseek4] --mmproj-device is for the one-GPU layout; with two GPUs "
                                 "the encoder already runs on the primary\n");
            return false;
        }
        if (!vision::detail::hip_bias_workspace(backend_)) {
            std::fprintf(stderr, "[deepseek4] --mmproj needs the DS4V vision ops, which this build lacks "
                                 "(hipBLASLt was not found when ggml-hip was configured)\n");
            return false;
        }
    }
    // Dense-owner mode: the expert-only rank's experts are split across
    // processes, as --expert-device splits them on rank 0, so like
    // heterogeneous_tp it always takes the hybrid path.
    const bool expert_only_rank = cluster_ && ds4_cluster_is_expert_only_rank(*cluster_);
    if (expert_only_rank &&
        (target_backend != PlacementBackend::Hip || force_full || cfg_.paged_attention)) {
        std::fprintf(stderr, "[deepseek4-cluster] an expert-only rank loads its expert share on "
                     "one HIP GPU through the hybrid path; drop LUCE_DS4_FORCE_FULL_LOAD and "
                     "--paged-attention on this rank\n");
        return false;
    }
    if (expert_only_rank && (heterogeneous_tp || !cfg_.expert_placement_path.empty())) {
        std::fprintf(stderr, "[deepseek4-cluster] an expert-only rank holds its whole share on its "
                     "one GPU from the cluster rank map; drop --expert-device (LUCE_DS4_MOE_TP) "
                     "and --ds4-expert-placement on this rank\n");
        return false;
    }
    const bool need_monolithic =
        requires_monolithic_model() && !heterogeneous_tp && !expert_only_rank && !cluster_;
    if (target_backend == PlacementBackend::Hip &&
        (force_full || need_monolithic)) {
        // A fully resident model has no expert owners to place.
        if (!cfg_.expert_placement_path.empty()) {
            std::fprintf(stderr, "[deepseek4] --expert-placement needs the hybrid expert tier, "
                         "which this configuration loads fully resident; add --expert-device or "
                         "drop the placement\n");
            return false;
        }
        std::fprintf(stderr,
                     "[deepseek4] monolithic execution requested "
                     "(forced=%s, paged=%s, fused_decode=%s, "
                     "fused_verify_f16_kv=%s, prefill=%s)\n",
                     force_full ? "yes" : "no",
                     cfg_.paged_attention ? "on" : "off",
                     cfg_.fused_decode ? "on" : "off",
                     cfg_.fused_verify_f16_kv ? "on" : "off",
                     prefill_attention_mode_name(cfg_.prefill_mode));
        TargetLoadPlan full_plan;
        full_plan.load_ds4_image_bias = !cfg_.mmproj_path.empty();
        if (!load_deepseek4_gguf_partial(cfg_.model_path, backend_, full_plan, w_)) {
            if (prefill_attention_mode_is_approximate(cfg_.prefill_mode)) {
                std::fprintf(stderr,
                    "[deepseek4] monolithic HIP load required for %s prefill\n",
                    prefill_attention_mode_name(cfg_.prefill_mode));
                return false;
            }
            std::fprintf(stderr,
                         "[deepseek4] explicit HIP full-model load failed: %s\n",
                         cfg_.model_path.c_str());
            return false;
        }
        if (!init_single_gpu_vision()) return false;
    } else if (target_backend == PlacementBackend::Hip || heterogeneous_tp) {
        std::fprintf(stderr,
                     "[deepseek4] heterogeneous target detected; using hybrid expert load path\n");
        if (!init_hybrid_model()) {
            std::fprintf(
                stderr, "[deepseek4] hybrid mode failed: %s\n",
                cfg_.model_path.c_str());
            return false;
        }
    } else if (!load_deepseek4_gguf(cfg_.model_path, backend_, w_)) {
        std::fprintf(stderr, "[deepseek4] full model load failed, trying hybrid mode...\n");
        if (!init_hybrid_model()) {
            std::fprintf(
                stderr, "[deepseek4] hybrid mode also failed: %s\n",
                cfg_.model_path.c_str());
            return false;
        }
    }

    if (cfg_.expert_top_k < 0 || cfg_.expert_top_k > w_.n_expert_used) {
        std::fprintf(stderr,
                     "[deepseek4] expert top-k must be in [0,%d], got %d\n",
                     w_.n_expert_used, cfg_.expert_top_k);
        return false;
    }
    w_.routed_expert_top_k  = cfg_.expert_top_k;
    w_.verify_expert_budget = cfg_.verify_expert_budget;
    if (!moe_hybrid_) {
        w_.mixed_mmq_policy = gfx1151_mix_mmq_prefill_policy(
            cfg_.device.gpu, cfg_.prefill_mode);
    }
    std::fprintf(stderr, "[deepseek4] model-local mixed ROCmFP MMQ: %s\n",
                 w_.mixed_mmq_policy == GGML_MIXED_MMQ_ENABLED ? "enabled" :
                 w_.mixed_mmq_policy == GGML_MIXED_MMQ_DISABLED ? "disabled" :
                 "backend default");
    w_.fused_decode = cfg_.fused_decode && !moe_hybrid_;
    w_.fused_verify_f16_kv = (cfg_.fused_verify_f16_kv && !moe_hybrid_) ||
        (moe_hybrid_ && env_flag_enabled("LUCE_DS4_HYBRID_F16_VERIFY_KV"));
    if (moe_hybrid_ && w_.fused_verify_f16_kv) {
        std::fprintf(stderr, "[deepseek4] hybrid tier: F16 verify K/V on (LUCE_DS4_HYBRID_F16_VERIFY_KV)\n");
    }
    if (cfg_.fused_decode && moe_hybrid_) {
        std::fprintf(stderr,
                     "[deepseek4] fused decode unavailable with hybrid expert placement; "
                     "using layered decode\n");
    }
    if (cfg_.fused_verify_f16_kv && moe_hybrid_) {
        std::fprintf(stderr,
                     "[deepseek4] fused verifier F16 K/V unavailable with hybrid "
                     "expert placement; using F32 verifier attention\n");
    }
    if (!cfg_.loras.empty()) {
        const auto target_map = build_deepseek4_lora_target_map(w_);
        std::string lora_err;
        if (moe_hybrid_) {
            LoraBoundShardTarget hot_shard;
            hot_shard.backend = backend_;
            hot_shard.out = &w_.lora;
            for (const auto & kv : target_map) {
                hot_shard.target_bindings.emplace(
                    kv.first, LoraTargetBinding{kv.second, nullptr, 0});
            }

            LoraBoundShardTarget cold_shard;
            cold_shard.backend = moe_hybrid_->cold_backend
                ? moe_hybrid_->cold_backend : moe_hybrid_->cpu_backend;
            cold_shard.out = &moe_hybrid_->cold_lora;

            const bool streamed_any = moe_hybrid_->streams_cold_experts();
            for (int il = 0; il < w_.n_layer && il < (int)moe_hybrid_->layers.size(); ++il) {
                const auto & st = moe_hybrid_->layers[(size_t)il];
                const std::string p = "blk." + std::to_string(il) + ".";
                if (!streamed_any) {
                    if (st.gate_hot && !st.hot_expert_ids.empty()) {
                        hot_shard.target_bindings.emplace(
                            p + "ffn_gate_exps.weight",
                            LoraTargetBinding{st.gate_hot, &st.hot_expert_ids, w_.n_expert});
                    }
                    if (st.up_hot && !st.hot_expert_ids.empty()) {
                        hot_shard.target_bindings.emplace(
                            p + "ffn_up_exps.weight",
                            LoraTargetBinding{st.up_hot, &st.hot_expert_ids, w_.n_expert});
                    }
                    if (st.down_hot && !st.hot_expert_ids.empty()) {
                        hot_shard.target_bindings.emplace(
                            p + "ffn_down_exps.weight",
                            LoraTargetBinding{st.down_hot, &st.hot_expert_ids, w_.n_expert});
                    }
                    if (cold_shard.backend) {
                        if (st.gate_cold && !st.cold_expert_ids.empty()) {
                            cold_shard.target_bindings.emplace(
                                p + "ffn_gate_exps.weight",
                                LoraTargetBinding{st.gate_cold, &st.cold_expert_ids, w_.n_expert});
                        }
                        if (st.up_cold && !st.cold_expert_ids.empty()) {
                            cold_shard.target_bindings.emplace(
                                p + "ffn_up_exps.weight",
                                LoraTargetBinding{st.up_cold, &st.cold_expert_ids, w_.n_expert});
                        }
                        if (st.down_cold && !st.cold_expert_ids.empty()) {
                            cold_shard.target_bindings.emplace(
                                p + "ffn_down_exps.weight",
                                LoraTargetBinding{st.down_cold, &st.cold_expert_ids, w_.n_expert});
                        }
                    }
                }
            }

            std::vector<LoraBoundShardTarget> shards;
            shards.push_back(std::move(hot_shard));
            if (cold_shard.backend && !cold_shard.target_bindings.empty()) {
                shards.push_back(std::move(cold_shard));
            }
            const auto * expected = lora_digests_.empty() ? nullptr : &lora_digests_;
            std::vector<std::array<uint8_t, 20>> digests;
            if (!load_lora_adapters_bound(cfg_.loras, w_.arch, shards, digests, lora_err, expected)) {
                std::fprintf(stderr, "[deepseek4] LoRA load failed: %s\n", lora_err.c_str());
                return false;
            }
            if (lora_digests_.empty()) {
                lora_digests_ = std::move(digests);
            }
            for (auto & st : moe_hybrid_->layers) {
                st.hot_lora = w_.lora.get();
                st.cold_lora = moe_hybrid_->cold_lora.get();
            }
        } else {
            if (!load_or_reload_lora_adapters(cfg_.loras, w_.arch, target_map, backend_,
                                              w_.lora, lora_digests_, lora_err)) {
                std::fprintf(stderr, "[deepseek4] LoRA load failed: %s\n", lora_err.c_str());
                return false;
            }
        }
    }
    return true;
}

bool DeepSeek4Backend::load_spec_drafter() {
    if (spec_draft_path_.empty()) return true;
    if (parked_) {
        std::fprintf(stderr,
                     "[deepseek4] cannot load DSpark drafter while target is parked\n");
        return false;
    }

    ggml_backend_t draft_backend = backend_;
    int draft_gpu = cfg_.device.gpu;
    const bool separate_draft_stream =
        env_flag_enabled("LUCE_DS4_DRAFT_SEPARATE_STREAM");
    PlacementBackend draft_kind = PlacementBackend::Auto;
    // server_main makes an explicit --draft-device concrete (auto:N included),
    // so an auto backend here means "not placed": environment, then target.
    if (cfg_.draft_device.backend != PlacementBackend::Auto) {
        draft_kind = cfg_.draft_device.backend;
        draft_gpu = cfg_.draft_device.gpu;
    } else {
        if (const char * gpu = std::getenv("LUCE_DS4_DRAFT_GPU")) {
            draft_gpu = std::max(0, std::atoi(gpu));
        }
        if (!ds4_draft_backend(draft_kind)) {
            std::fprintf(stderr,
                         "[deepseek4] invalid LUCE_DS4_DRAFT_BACKEND; "
                         "expected cuda or hip\n");
            return false;
        }
    }
    const PlacementBackend target_kind = placement_backend_of(backend_);
    if (draft_kind != target_kind || draft_gpu != cfg_.device.gpu ||
        separate_draft_stream) {
        std::string backend_error;
        spec_backend_ = init_placement_backend(
            draft_kind, draft_gpu, &backend_error);
        if (spec_backend_) note_used_gpu(draft_gpu);
        if (!spec_backend_) {
            std::fprintf(stderr,
                         "[deepseek4] failed to initialize DSpark %s:%d: %s\n",
                         placement_backend_name(draft_kind), draft_gpu,
                         backend_error.c_str());
            return false;
        }
        draft_backend = spec_backend_;
        const bool low_priority = separate_draft_stream &&
            env_flag_enabled("LUCE_DS4_DRAFT_LOW_PRIORITY");
        const bool priority_configured = low_priority &&
            backend_pair_capabilities(backend_, spec_backend_).same_runtime &&
            ggml_backend_cuda_set_low_priority_stream(spec_backend_);
        std::fprintf(stderr,
                     "[deepseek4] DSpark backend=%s:%d target=%s:%d "
                     "separate_stream=%d low_priority=%d\n",
                     placement_backend_name(draft_kind), draft_gpu,
                     placement_backend_name(target_kind), cfg_.device.gpu,
                     (int) separate_draft_stream,
                     (int) priority_configured);
    }

    auto drafter = std::make_unique<DSparkDrafter>();
    // LUCE_CLUSTER_DRAFT_SPLIT=1 (two ranks, drafter beside the target): each
    // rank loads its half of the routed experts and drafts with its half of
    // the heads; the partial sums meet in the drafter graph's all-reduces.
    // Dense-owner mode never splits the drafter: rank 0 drafts whole and the
    // expert-only rank loads it whole and never runs it.
    DSparkLoadSplit draft_split{};
    if (ds4_cluster_split_drafter(cluster_.get())) {
        if (draft_backend != backend_) {
            std::fprintf(stderr,
                         "[deepseek4] LUCE_CLUSTER_DRAFT_SPLIT needs the drafter on the "
                         "target GPU (no --draft-device); drafting whole\n");
        } else {
            draft_split.rank = cluster_->cfg->rank;
            draft_split.size = cluster_->cfg->size;
        }
    }
    if (!load_deepseek4_dspark_drafter(
            spec_draft_path_, draft_backend, *drafter,
            draft_split.size > 1 ? &draft_split : nullptr)) {
        std::fprintf(stderr, "[deepseek4] DSpark drafter load FAILED: %s\n",
                     deepseek4_dspark_last_error());
        if (spec_backend_) {
            ggml_backend_free(spec_backend_);
            spec_backend_ = nullptr;
        }
        return false;
    }

    if (spec_backend_ && !clone_deepseek4_dspark_heads(*drafter, backend_)) {
        std::fprintf(stderr,
                     "[deepseek4] failed to clone DSpark sampling heads to target GPU\n");
        free_deepseek4_dspark_drafter(*drafter);
        ggml_backend_free(spec_backend_);
        spec_backend_ = nullptr;
        return false;
    }

    if (drafter->split_size > 1) {
        drafter->cluster_rt = cluster_.get();
        std::fprintf(stderr,
                     "[deepseek4] DSpark split: rank %d of %d drafts with experts %d..%d of %d "
                     "and half the heads\n",
                     drafter->split_rank, drafter->split_size, drafter->expert_first,
                     drafter->expert_first + drafter->expert_local, drafter->core.n_expert);
    }
    const DSparkDrafter & d = *drafter;
    // A drafter is trained against one target: its hyper-connection rules
    // (the staggered pre-mix of V4.1) must match the target's.
    bool compatible = d.core.hc_staggered_pre == w_.hc_staggered_pre &&
                      d.core.n_embd == w_.n_embd &&
                      d.core.n_vocab == w_.n_vocab &&
                      d.vocab_size == w_.n_vocab &&
                      d.mask_token_id >= 0 && d.mask_token_id < w_.n_vocab &&
                      (int) d.capture_layer_ids.size() == d.n_target_layers;
    for (int layer : d.capture_layer_ids) {
        compatible = compatible && layer >= 0 && layer < w_.n_layer;
    }
    if (!compatible) {
        std::fprintf(stderr,
                     "[deepseek4] DSpark drafter is incompatible with target "
                     "(target %s embd/vocab/layers=%d/%d/%d, draft %s %d/%d)\n",
                     w_.arch.c_str(), w_.n_embd, w_.n_vocab, w_.n_layer,
                     d.core.arch.c_str(), d.core.n_embd, d.vocab_size);
        free_deepseek4_dspark_drafter(*drafter);
        if (spec_backend_) {
            ggml_backend_free(spec_backend_);
            spec_backend_ = nullptr;
        }
        return false;
    }

    drafter->flash_attention = placement_backend_of(draft_backend) == PlacementBackend::Hip;
    spec_drafter_ = std::move(drafter);
    spec_enabled_ = true;
    spec_drafter_parked_ = false;
    std::fprintf(stderr, "[deepseek4] DSpark spec-decode ENABLED (drafter=%s)\n",
                 spec_draft_path_.c_str());
    return true;
}

// LUCE_DS4_DRAFT_SWAP with the drafter on the target GPU: mirror it and size
// the long-prompt chunk as if it were absent. A no-op without the switch,
// without a drafter on the target or without room for the pinned mirror;
// false only when the sizing fails.
bool DeepSeek4Backend::setup_draft_swap() {
    // Requests run one at a time here: paged (concurrent) serving loads no
    // drafter, so no other sequence can be decoding while it is swapped out.
    if (!env_flag_enabled("LUCE_DS4_DRAFT_SWAP") || cfg_.paged_attention || !spec_drafter_ ||
        !moe_hybrid_ || spec_drafter_->core.backend != backend_ || !draft_swap_prepare()) {
        return true;
    }
    DraftSwap & s = draft_swap_;
    s.cap_with = hybrid_prefill_chunk_cap_;
    hybrid_prefill_chunk_cap_ = 0;
    prefill_sizing_extra_free_ = s.size;
    const bool sized = size_hybrid_prefill_chunk();
    prefill_sizing_extra_free_ = 0;
    s.cap_without = hybrid_prefill_chunk_cap_;
    hybrid_prefill_chunk_cap_ = s.cap_with;
    if (!sized) return false;
    std::fprintf(stderr, "[deepseek4] draft swap: prefill chunk cap %d with the drafter, "
                 "%d with it swapped out (0 = uncapped)\n", s.cap_with, s.cap_without);
    return true;
}

bool DeepSeek4Backend::draft_swap_prepare() {
    DraftSwap & s = draft_swap_;
    if (s.host) return true;
    if (!spec_drafter_ || !spec_drafter_->core.buf || !spec_drafter_->core.ctx) return false;
    ggml_backend_buffer_t dev = spec_drafter_->core.buf;
    s.buft = ggml_backend_buffer_get_type(dev);
    s.usage = ggml_backend_buffer_get_usage(dev);
    s.size = ggml_backend_buffer_get_size(dev);
    s.host = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), s.size);
    if (!s.host) {
        std::fprintf(stderr, "[deepseek4] draft swap: pinned host mirror of %.2f GiB failed\n",
                     s.size / 1073741824.0);
        return false;
    }
    char * base = (char *) ggml_backend_buffer_get_base(dev);
    char * hbase = (char *) ggml_backend_buffer_get_base(s.host);
    for (ggml_tensor * t = ggml_get_first_tensor(spec_drafter_->core.ctx); t;
         t = ggml_get_next_tensor(spec_drafter_->core.ctx, t)) {
        if (t->buffer != dev || !t->data) continue;
        if (t->view_src) { s.views.push_back(t); continue; }
        const size_t off = (size_t) ((char *) t->data - base);
        ggml_backend_tensor_get(t, hbase + off, 0, ggml_nbytes(t));
        s.tensors.push_back({t, off});
    }
    std::fprintf(stderr, "[deepseek4] draft swap: %.2f GiB of DSpark weights mirrored in pinned "
                 "host memory (%zu tensors)\n", s.size / 1073741824.0, s.tensors.size());
    return true;
}

// Decoder SWA bounded replay (LUCE_DS41_DECODER_BOUNDED_REPLAY=1). The
// layers after the last kv source read the encoder only through that
// source's compressed rows plus a raw window of their own, so every prompt
// row runs the layers up to that source and only the final n_swa rows run
// the rest, their raw window floored at the first replay row. Not exact:
// V4.1 is trained to tolerate it (tech report, sec. 3.2.2).
int DeepSeek4Backend::bounded_replay_cut() const {
    static const bool requested = env_flag_enabled("LUCE_DS41_DECODER_BOUNDED_REPLAY");
    if (!requested) return -1;
    int cut = -1;
    for (int il = 0; il < w_.n_layer; ++il) {
        // The cut is the deepest layer any layer reads its compressed KV
        // from (V4.1: 20); the per-layer source flags may be unset.
        cut = std::max(cut, deepseek4_kv_source_layer(w_, il));
    }
    for (int il = cut + 1; cut >= 0 && il < w_.n_layer; ++il) {
        // Index sources after the cut (V4.1: 24-36) are fine: the cut layer
        // publishes every row; only an Engram layer past it disables replay.
        if (w_.layers[(size_t) il].engram_q) return -1;
    }
    return cut;
}

// Replay runs on the layer-range hybrid path's dense text prefill only, and
// only when the drafter captures layers past the cut: the replay tail runs
// the captured layers for the last rows alone.
bool DeepSeek4Backend::bounded_replay_runs(bool images) const {
    const int cut = bounded_replay_cut();
    if (cut < 0 || cut + 1 >= w_.n_layer || images || !moe_hybrid_ ||
        !(expert_runtime_.compute || expert_backend_ ||
          (cluster_ && !expert_backend_ && moe_hybrid_ && moe_hybrid_->cold_backend_kind == MoeHybridColdBackend::None)) ||
        cache_.prefill_mode != PrefillAttentionMode::Dense) {
        return false;
    }
    if (spec_drafter_) {
        for (int il : spec_drafter_->capture_layer_ids) {
            if (il <= cut) return false;
        }
    }
    return true;
}

bool DeepSeek4Backend::draft_swap_out() {
    DraftSwap & s = draft_swap_;
    if (s.out || !s.host || !spec_drafter_ || !spec_drafter_->core.buf) return false;
    ggml_backend_synchronize(backend_);
    // Cached DSpark graphs point into the buffer: drop them, and bump the
    // drafter generation so none is reused after the swap-in.
    reset_deepseek4_dspark_runtime_cache();
    dspark_note_drafter_lifecycle();
    ggml_backend_buffer_free(spec_drafter_->core.buf);
    spec_drafter_->core.buf = nullptr;
    for (auto & e : s.tensors) { e.first->buffer = nullptr; e.first->data = nullptr; }
    for (ggml_tensor * v : s.views) { v->buffer = nullptr; v->data = nullptr; }
    s.out = true;
    return true;
}

bool DeepSeek4Backend::draft_swap_in() {
    DraftSwap & s = draft_swap_;
    if (!s.out) return true;
    const auto t0 = Clock::now();
    ggml_backend_buffer_t dev = ggml_backend_buft_alloc_buffer(s.buft, s.size);
    if (!dev) {
        std::fprintf(stderr, "[deepseek4] draft swap: device buffer of %.2f GiB unavailable\n",
                     s.size / 1073741824.0);
        return false;
    }
    ggml_backend_buffer_set_usage(dev, s.usage);
    char * base = (char *) ggml_backend_buffer_get_base(dev);
    const auto * hbase = (const uint8_t *) ggml_backend_buffer_get_base(s.host);
    std::vector<UploadPiece> pieces;
    pieces.reserve(s.tensors.size());
    for (auto & e : s.tensors) {
        if (ggml_backend_tensor_alloc(dev, e.first, base + e.second) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "[deepseek4] draft swap: tensor placement failed\n");
            for (auto & placed : s.tensors) { placed.first->buffer = nullptr; placed.first->data = nullptr; }
            ggml_backend_buffer_free(dev);
            return false;
        }
        append_upload_pieces(pieces, e.first, hbase + e.second, ggml_nbytes(e.first));
    }
    bool upload_ok = true;
    try {
        upload_pieces(pieces, 0, &upload_ok);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[deepseek4] draft swap: GPU weight upload threw: %s\n", e.what());
        upload_ok = false;
    } catch (...) {
        upload_ok = false;
    }
    if (!upload_ok) {
        std::fprintf(stderr, "[deepseek4] draft swap: GPU weight upload failed\n");
        for (auto & placed : s.tensors) { placed.first->buffer = nullptr; placed.first->data = nullptr; }
        ggml_backend_buffer_free(dev);
        return false;
    }
    for (ggml_tensor * v : s.views) ggml_backend_view_init(v);
    spec_drafter_->core.buf = dev;
    s.out = false;
    reset_deepseek4_dspark_runtime_cache();
    dspark_note_drafter_lifecycle();
    std::fprintf(stderr, "[deepseek4] draft swap: DSpark weights restored in %.0f ms\n",
                 elapsed_s(t0) * 1000.0);
    return true;
}

// Forget the mirror before its drafter goes: its tensor pointers belong to
// that drafter's context.
void DeepSeek4Backend::draft_swap_release() {
    if (draft_swap_.host) ggml_backend_buffer_free(draft_swap_.host);
    draft_swap_ = DraftSwap{};
}

void DeepSeek4Backend::release_spec_drafter(bool mark_parked) {
    draft_swap_release();
    if (spec_drafter_) {
        free_deepseek4_dspark_drafter(*spec_drafter_);
    }
    spec_drafter_.reset();
    if (spec_backend_) {
        ggml_backend_free(spec_backend_);
        spec_backend_ = nullptr;
    }
    spec_enabled_ = false;
    spec_feat_window_.clear();
    spec_drafter_parked_ = mark_parked && !spec_draft_path_.empty();
}

void DeepSeek4Backend::keep_spec_feature_tail(
        std::vector<float> & features, size_t max_rows) const {
    if (!spec_drafter_) return;
    const int feat_row = spec_drafter_->n_target_layers * w_.n_embd;
    if (feat_row <= 0 || features.size() % (size_t) feat_row != 0) {
        features.clear();
        return;
    }
    const size_t rows = features.size() / (size_t) feat_row;
    const size_t keep_rows = std::min(rows, max_rows);
    if (rows == keep_rows) return;
    const size_t keep_floats = keep_rows * (size_t) feat_row;
    const size_t drop_floats = features.size() - keep_floats;
    if (keep_floats > 0) {
        std::memmove(features.data(), features.data() + drop_floats,
                     keep_floats * sizeof(float));
    }
    features.resize(keep_floats);
}

int DeepSeek4Backend::capture_safe_prefill_tokens(
        int token_offset,
        int requested_tokens,
        int final_capture_from,
        bool batch_final_capture,
        bool snapshot_pending,
        int snapshot_capture_from,
        int snapshot_capture_to) {
    if (requested_tokens <= 0) return 0;

    int safe_tokens = requested_tokens;
    const auto split_at = [&](int boundary) {
        const int distance = boundary - token_offset;
        if (distance > 0 && distance < safe_tokens) {
            safe_tokens = distance;
        }
    };

    // A batched capture returns every requested row of its chunk, so only a
    // token-by-token capture splits at the capture windows.
    if (!batch_final_capture) {
        split_at(final_capture_from);
        if (snapshot_pending) {
            split_at(snapshot_capture_from);
            split_at(snapshot_capture_to);
        }
    }
    return safe_tokens;
}

bool DeepSeek4Backend::supports_batched_spec_feature_capture(
        bool hybrid,
        PrefillAttentionMode mode,
        int n_tokens) {
    if (mode == PrefillAttentionMode::Exact || n_tokens <= 4 ||
        n_tokens > DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS) {
        return false;
    }
    // The monolithic layer-major path reads only the requested token range.
    // Batched heterogeneous prefill returns every requested capture row; the
    // caller then retains the final/snapshot window. Hybrid prefill that runs
    // token by token never reaches here with more than one token.
    (void) hybrid;
    return true;
}

// Two HIP architectures in one process: rocBLAS 7.2's legacy Tensile path
// (ROCBLAS_USE_HIPBLASLT=0) caches its kernels process-wide, so interleaved
// gfx1201 and gfx1151 F32 GEMMs (a hot/cold owner pair evaluating an adapter,
// for one) poison that cache and the next gfx1201 call fails with
// hipErrorNoBinaryForGpu. hipBLASLt keeps per-architecture kernel state, so
// prefer it whenever the launch spans two different architectures. A value
// the operator set is left alone; a launch-profile default is revised.
static bool configure_heterogeneous_hipblaslt_default(int target_gpu, int secondary_gpu) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    // Compare the base GCN target name only: gcnArchName may carry feature
    // suffixes such as ":sramecc+:xnack-".
    auto same_gcn_arch = [](const char * a, const char * b) {
        const size_t la = std::strcspn(a, ":");
        const size_t lb = std::strcspn(b, ":");
        return la == lb && std::strncmp(a, b, la) == 0;
    };
    if (secondary_gpu < 0 || secondary_gpu == target_gpu) {
        return true;
    }
    cudaDeviceProp target{};
    cudaDeviceProp secondary{};
    if (cudaGetDeviceProperties(&target, target_gpu) != cudaSuccess ||
        cudaGetDeviceProperties(&secondary, secondary_gpu) != cudaSuccess) {
        return true;
    }
    if (same_gcn_arch(target.gcnArchName, secondary.gcnArchName)) {
        return true;
    }
    const char * current = std::getenv("ROCBLAS_USE_HIPBLASLT");
    if (current != nullptr &&
        (!env_default_installed("ROCBLAS_USE_HIPBLASLT") ||
         std::strcmp(current, "1") == 0)) {
        return true;
    }
    if (set_environment_variable("ROCBLAS_USE_HIPBLASLT", "1", true) != 0) {
        std::fprintf(stderr,
                     "[deepseek4] failed to enable rocBLAS hipBLASLt for the %s + %s launch\n",
                     target.gcnArchName, secondary.gcnArchName);
        return false;
    }
    std::fprintf(stderr,
                 "[deepseek4] %s + %s: enabling rocBLAS hipBLASLt (the legacy Tensile "
                 "path is unsafe across two architectures in one process)\n",
                 target.gcnArchName, secondary.gcnArchName);
    return true;
#else
    (void) target_gpu;
    (void) secondary_gpu;
    return true;
#endif
}

bool DeepSeek4Backend::init() {
    {
        const Ds4MoeTpConfig tp = ds4_moe_tp_config(cfg_.device.gpu);
        if (tp.requested && tp.in_process && tp.backend_valid &&
            tp.secondary_backend == PlacementBackend::Hip &&
            tp.secondary_gpu != cfg_.device.gpu &&
            !configure_heterogeneous_hipblaslt_default(cfg_.device.gpu, tp.secondary_gpu)) {
            return false;
        }
    }
    if (cfg_.cluster.enabled() && !set_cluster(&cfg_.cluster, nullptr)) return false;
    if (!cfg_.loras.empty()) {
        const char * dense_tp = std::getenv("LUCE_DS4_DENSE_TP_MASK");
        const bool dense_tp_enabled = dense_tp && std::atoi(dense_tp) > 0;
        if (cluster_ || dense_tp_enabled) {
            std::fprintf(stderr,
                         "[deepseek4] --lora is not supported with cluster mode or "
                         "LUCE_DS4_DENSE_TP_MASK\n");
            return false;
        }
    }
    // --draft selects DSpark directly; LUCE_DS4_SPEC + LUCE_DS4_DRAFT remain
    // the environment spelling of the same request.
    spec_requested_ = !cfg_.draft_path.empty() || env_flag_enabled("LUCE_DS4_SPEC");
    if (cfg_.paged_attention) {
        const PlacementBackend target_backend =
            cfg_.device.backend == PlacementBackend::Auto
                ? compiled_placement_backend() : cfg_.device.backend;
        const Ds4MoeTpConfig tp = ds4_moe_tp_config(cfg_.device.gpu);
        if (target_backend != PlacementBackend::Hip) {
            std::fprintf(stderr,
                "[deepseek4] paged concurrency requires a local HIP target\n");
            return false;
        }
        if (!tp.requested) {
            if (!is_gfx_device(cfg_.device.gpu, "gfx1151")) {
                std::fprintf(stderr,
                    "[deepseek4] monolithic paged concurrency requires one "
                    "local Strix Halo (gfx1151) target\n");
                return false;
            }
        } else if (!tp.in_process || !tp.backend_valid ||
                   tp.secondary_backend != PlacementBackend::Hip) {
            std::fprintf(stderr,
                "[deepseek4] heterogeneous paged concurrency requires "
                "in-process HIP expert parallelism\n");
            return false;
        } else if (tp.secondary_gpu == cfg_.device.gpu ||
                   !is_gfx_device(cfg_.device.gpu, "gfx1201") ||
                   !is_gfx_device(tp.secondary_gpu, "gfx1151")) {
            std::fprintf(stderr,
                "[deepseek4] heterogeneous paged concurrency requires an "
                "R9700 (gfx1201) target and Strix Halo (gfx1151) secondary\n");
            return false;
        }
    }

    // Install the gfx1151 DSpark verifier profile first: the MMVQ crossover
    // below reads LUCE_DS4_Q5_VERIFY.
    if (!configure_gfx1151_dspark_verifier_defaults(cfg_.device.gpu, spec_requested_)) {
        return false;
    }
    // The shared MMVQ/MMQ crossover defaults to q=3 for NVIDIA. On gfx1151,
    // DSpark q=4 is faster through MMVQ. Keep AR and other devices unchanged,
    // and preserve LUCE_MMVQ_MAX_NCOLS as an explicit override.
    if (!configure_dspark_mmvq_defaults(cfg_.device.gpu, spec_requested_, cfg_.paged_attention)) {
        return false;
    }
    configure_gfx1151_paged_mmvq_default(cfg_.device.gpu, cfg_.paged_attention,
                                         spec_requested_);
    if (!configure_gfx1151_sparse_prefill_kernel_defaults(
            cfg_.device.gpu, cfg_.prefill_mode)) {
        return false;
    }
    configure_gfx1201_hybrid_sub_batch_default(cfg_.device.gpu);

    if (cfg_.paged_attention &&
        (cfg_.max_concurrency < 1 ||
         cfg_.max_concurrency > DEEPSEEK4_MAX_PAGED_SEQUENCES ||
         cfg_.device.is_layer_split() ||
         (cfg_.prefill_mode != PrefillAttentionMode::Exact &&
          cfg_.prefill_mode != PrefillAttentionMode::Sparse) ||
         cfg_.fused_decode || cfg_.fused_verify_f16_kv ||
         env_flag_enabled("LUCE_DS4_FUSED_DECODE"))) {
        std::fprintf(stderr,
            "[deepseek4] paged serving requires 1..%d local slots, exact "
            "or sparse prefill, and non-fused decode\n",
            DEEPSEEK4_MAX_PAGED_SEQUENCES);
        return false;
    }

    backend_ = ggml_backend_cuda_init(cfg_.device.gpu);
    if (!backend_) {
        std::fprintf(stderr, "[deepseek4] failed to create CUDA backend (gpu=%d)\n",
                     cfg_.device.gpu);
        return false;
    }

    snap_backend_ = ggml_backend_init_by_name("cpu", nullptr);

    if (!load_model() || !apply_routing_adjustments() || !init_engram()) {
        return false;
    }
    if (!validate_prefill_mode() || !validate_model_features()) {
        return false;
    }
    if (prefill_attention_mode_is_approximate(cfg_.prefill_mode)) {
        std::fprintf(stderr,
            "[deepseek4] warning: %s prefill is approximate and may change "
            "generated tokens; use --ds4-prefill exact for reference output\n",
            prefill_attention_mode_name(cfg_.prefill_mode));
    }

    const int max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192;
    if (cfg_.paged_attention) {
        const uint64_t requested = cfg_.kv_pool_tokens > 0
            ? (uint64_t)cfg_.kv_pool_tokens
            : (uint64_t)max_ctx * (uint64_t)cfg_.max_concurrency;
        uint32_t physical_blocks = 0;
        if (!plan_deepseek4_paged_pool_blocks(
                (uint32_t)max_ctx, (uint32_t)cfg_.max_concurrency,
                cfg_.kv_pool_tokens > 0 ? (uint64_t)cfg_.kv_pool_tokens : 0,
                physical_blocks) ||
            !create_deepseek4_paged_cache(
                backend_, w_, (uint32_t)cfg_.max_concurrency,
                (uint32_t)max_ctx, physical_blocks, paged_cache_)) {
            std::fprintf(stderr,
                "[deepseek4] paged cache allocation failed (ctx=%d slots=%d "
                "requested_pool_tokens=%llu); reduce --max-ctx/--max-concurrency "
                "or set --kv-pool-tokens\n", max_ctx, cfg_.max_concurrency,
                (unsigned long long)requested);
            return false;
        }
        const bool stage_text = cfg_.prefill_mode == PrefillAttentionMode::Sparse;
        const bool shared_staging =
            deepseek4_shared_text_staging(w_, vision_ != nullptr, cfg_.prefill_mode);
        if (vision_ || stage_text) {
            // Image admissions, and text prompts under --ds4-prefill sparse,
            // prefill on the single-request sparse path into a staging cache
            // (slot 0 uses cache_), then copy it into the paged slot. When
            // text staging runs sequentially one chunk at a time
            // (!staged_pass_supported() and no vision), one shared staging
            // cache serves all slots and saves (max_concurrency - 1) full
            // caches of primary VRAM.
            const int n_staging = shared_staging ? 1 : cfg_.max_concurrency;
            bool staged = create_deepseek4_cache(backend_, w_, max_ctx, cache_);
            cache_.max_request_images = cfg_.max_request_images;
            image_staging_caches_.clear();
            for (int slot = 1; staged && slot < n_staging; ++slot) {
                auto cache = std::make_unique<DeepSeek4Cache>();
                staged = create_deepseek4_cache(backend_, w_, max_ctx, *cache);
                cache->max_request_images = cfg_.max_request_images;
                if (staged) image_staging_caches_.push_back(std::move(cache));
            }
            if (!staged && vision_) {
                std::fprintf(stderr, "[deepseek4] image staging caches do not fit (%d x ctx=%d); "
                                     "reduce --max-ctx or --max-concurrency\n", n_staging, max_ctx);
                return false;
            }
            if (!staged) {
                // Text staging is an optimization: keep serving without it.
                for (auto & cache : image_staging_caches_) free_deepseek4_cache(*cache);
                image_staging_caches_.clear();
                free_deepseek4_cache(cache_); live_tokens_.clear(); live_tokens_valid_ = false; live_source_gen_ = 0; live_source_pos_ = 0;  // paged text serving does not use it
                std::fprintf(stderr, "[deepseek4] staging caches do not fit (%d x ctx=%d): text prompts "
                                     "prefill in the batch\n", n_staging, max_ctx);
            }
            text_staging_ = stage_text && staged;
            cache_.prefill_mode = PrefillAttentionMode::Sparse;
            if (staged) {
                std::fprintf(stderr, "[deepseek4] staged prefill (%s%s): %d slots, %d staging cache%s %.0f MB "
                                     "(ctx=%d each)\n", vision_ ? "images" : "",
                             text_staging_ ? (vision_ ? ", sparse text" : "sparse text") : "",
                             cfg_.max_concurrency, n_staging, n_staging == 1 ? "" : "s",
                             double(estimate_ds4_cache_bytes(w_, max_ctx)) * n_staging / (1024.0 * 1024.0),
                             max_ctx);
            }
        }
    } else {
        if (!create_deepseek4_cache(backend_, w_, max_ctx, cache_)) {
            std::fprintf(stderr, "[deepseek4] failed to allocate KV cache (ctx=%d)\n", max_ctx);
            return false;
        }
        cache_.prefill_mode = cfg_.prefill_mode;
        cache_.max_request_images = cfg_.max_request_images;
    }

    if (env_flag_enabled("LUCE_DS4_MOE_TP") && !init_moe_tensor_parallel()) {
        return false;
    }
    if (cfg_.paged_attention && moe_hybrid_ &&
        cfg_.max_concurrency >
            deepseek4_max_paged_sequences(moe_hybrid_->streams_cold_experts())) {
        std::fprintf(stderr,
            "[deepseek4] streamed-expert paged serving supports at most %d "
            "concurrent slots (requested %d)\n",
            deepseek4_max_paged_sequences(true), cfg_.max_concurrency);
        return false;
    }
    if (cfg_.paged_attention && expert_runtime_.compute) {
        std::fprintf(stderr,
            "[deepseek4] paged serving cannot use the out-of-process expert "
            "compute callback; select in-process LUCE_DS4_MOE_TP or disable paged attention\n");
        return false;
    }

    if (const char * stats_path = std::getenv("LUCE_DS4_ROUTING_STATS_OUT")) {
        if (*stats_path) {
            routing_stats_ = std::make_shared<MoeHybridRoutingStats>();
            if (!routing_stats_->init(w_.n_layer, w_.n_expert, w_.n_expert_used)) {
                std::fprintf(stderr, "[deepseek4] failed to initialize routing stats\n");
                return false;
            }
            routing_stats_out_path_ = stats_path;
            // Keep learning across restarts: resume the counts saved there.
            MoeHybridRoutingStats saved;
            std::string load_err;
            const bool resumed = std::ifstream(stats_path).good() &&
                MoeHybridRoutingStats::load_csv(stats_path, saved, &load_err) &&
                saved.matches(w_.n_layer, w_.n_expert, w_.n_expert_used);
            if (resumed) *routing_stats_ = std::move(saved);
            std::fprintf(stderr, "[deepseek4] routing stats enabled output=%s%s\n",
                         routing_stats_out_path_.c_str(), resumed ? " (resumed)" : "");
        }
    }
    if (env_flag_enabled("LUCE_DS4_TP_ROUTE_STATS") && !routing_stats_) {
        routing_stats_ = std::make_shared<MoeHybridRoutingStats>();
        if (!routing_stats_->init(w_.n_layer, w_.n_expert,
                                  w_.n_expert_used)) {
            std::fprintf(stderr,
                         "[deepseek4] failed to initialize TP routing stats\n");
            return false;
        }
        std::fprintf(stderr,
                     "[deepseek4-moe-tp] in-memory routing stats enabled\n");
    }
    if (cfg_.paged_attention) {
        batch_engine_ = std::make_unique<DeepSeek4BatchEngine>(
            *this, *paged_cache_.pool, max_ctx,
            paged_cache_.plan.max_blocks_per_sequence);
        std::fprintf(stderr,
            "[deepseek4-parallel] enabled %d slots mode=%s, %u x %d-token physical "
            "blocks; prefill is exact reference mode at %s\n",
            cfg_.max_concurrency, moe_hybrid_ ? "r9700+strix" : "strix",
            paged_cache_.plan.physical_blocks,
            DS4_PAGE_TOKENS,
            moe_hybrid_
                ? "one prompt token per slot per scheduler iteration"
                : "up to sixteen chronological rows for a lone prompt, "
                  "four per concurrent prompt, and sixteen total per iteration");
    }
    const int active_experts =
        w_.routed_expert_top_k > 0 ? w_.routed_expert_top_k : w_.n_expert_used;
    std::fprintf(stderr,
                 "[deepseek4] initialized: %d layers, ctx=%d, %d experts "
                 "(%d/%d routed), fused_decode=%s, prefill=%s%s\n",
                 w_.n_layer, max_ctx, w_.n_expert, active_experts, w_.n_expert_used,
                 w_.fused_decode ? "on" : "off",
                 prefill_attention_mode_name(cfg_.prefill_mode),
                 moe_hybrid_ ? " [hybrid]" : "");

    const bool paged_dspark_allowed =
        !cfg_.paged_attention ||
        (w_.hc_staggered_pre && (!moe_hybrid_ || !moe_hybrid_->streams_cold_experts()));
    if (!cfg_.draft_path.empty()) {
        if (!paged_dspark_allowed) {
            std::fprintf(stderr, "[deepseek4] paged --draft requires resident DeepSeek V4.1\n");
            return false;
        }
        // An explicit --draft is part of the launch contract: fail rather
        // than silently serving without the requested drafter.
        spec_draft_path_ = cfg_.draft_path;
        if (!load_spec_drafter()) {
            std::fprintf(stderr, "[deepseek4] --draft %s could not be loaded as a "
                                 "DSpark drafter\n", cfg_.draft_path.c_str());
            return false;
        }
    } else if (spec_requested_) {
        if (!paged_dspark_allowed) {
            std::fprintf(stderr, "[deepseek4] paged LUCE_DS4_SPEC requires resident DeepSeek V4.1\n");
            return false;
        }
        const char * dp = std::getenv("LUCE_DS4_DRAFT");
        if (dp && *dp) {
            spec_draft_path_ = dp;
            if (!load_spec_drafter()) {
                std::fprintf(stderr,
                             "[deepseek4] DSpark drafter load failed; "
                             "continuing with autoregressive decode\n");
            }
        } else {
            std::fprintf(stderr, "[deepseek4] LUCE_DS4_SPEC set but LUCE_DS4_DRAFT gguf missing\n");
        }
    }
    if (!init_streamed_expert_tier() || !check_device_headroom()) return false;
    if (!size_hybrid_prefill_chunk()) return false;
    // A cluster rank's prefill chunks, the swapped-out one included, are
    // agreed with the other ranks once the communicator is up.
    if (!setup_draft_swap()) return false;
    if (cluster_) {
        if (!moe_hybrid_ || (!expert_backend_ && moe_hybrid_->cold_backend_kind != MoeHybridColdBackend::None)) {
            std::fprintf(stderr, "[deepseek4-cluster] a cluster rank needs the hybrid expert "
                                 "tiers (--expert-device for the secondary owner)\n");
            return false;
        }
        cache_.cluster_rt = cluster_.get();
    }
    image_capable_ = vision_ != nullptr;
    return true;
}

// Free memory a device must keep after every persistent allocation: room for
// the graph compute buffers allocated at the first request, and on an APU for
// the driver, so no allocation spills past the carve into shared (SVM) memory.
static bool ds4_device_integrated(int device) {
    cudaDeviceProp prop{};
    return cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.integrated;
}

static size_t ds4_device_headroom_bytes(int device) {
    if (ds4_device_integrated(device)) {
        if (const char * raw = std::getenv("LUCE_DS4_SECONDARY_HEADROOM_MB")) {
            if (*raw) {
                char * end = nullptr;
                const long mb = std::strtol(raw, &end, 10);
                if (end != raw && *end == '\0' && mb >= 1024 && mb <= (1L << 20)) {
                    return static_cast<size_t>(mb) << 20;
                }
            }
        }
        return (size_t) 4 << 30;
    }
    return (size_t) 3 << 29;
}

// Streamed expert cache, sized from what is left after
// the model, the owner stacks, the caches and the drafter are in place.
bool DeepSeek4Backend::init_streamed_expert_tier() {
    MoeHybridStorage * hybrid = moe_hybrid_.get();
    if (!hybrid || !hybrid->stream_engine || stream_cache_device_ < 0) return true;
    std::string err;
    // The cache takes what the device has left beyond its headroom, less room
    // for what it allocates after sizing its slots (its backend, the pinned
    // loader staging and the mapped mailbox, which an APU takes from the same
    // memory); without it the load check finds the device a few MiB short.
    // An APU's room is the RAM it shares with the host, so every host
    // allocation until the check counts too, and the driver's page pool in
    // that room is an estimate good to about 0.8 GiB: on Strix Halo
    // (ds41-lucebox) 0.6 GiB went between sizing and the check.
    MoeExpertCacheOptions cache_opts;
    cache_opts.device = stream_cache_device_;
    cache_opts.reserve_bytes = ds4_device_headroom_bytes(cache_opts.device) +
                               (ds4_device_integrated(cache_opts.device) ? ((size_t) 3 << 29) : ((size_t) 128 << 20));
    cache_opts.direct_path = cfg_.model_path;
    // Once experts are locked in host memory the page cache is too small to
    // hold the streamed tier, so every load reads the drive directly.
    cache_opts.direct_all = ggml_backend_cuda_host_spill_bytes(cache_opts.device) > 0;
    {
        // On an APU, what its allocations can take (ggml_backend_cuda_get_device_room):
        // its runtime's free need not follow what the stacks took.
        size_t free_b = 0, total_b = 0;
        ggml_backend_cuda_get_device_room(cache_opts.device, &free_b, &total_b);
        cache_opts.pool_bytes = free_b > cache_opts.reserve_bytes ? free_b - cache_opts.reserve_bytes : 0;
        if (cache_opts.pool_bytes > 0 &&
            init_deepseek4_streamed_expert_cache(w_, *hybrid, cache_opts, expert_cache_, &err)) {
            hybrid->expert_cache = &expert_cache_;
            // Start with the most used streamed experts resident; the
            // loaders fill the pool while the server comes up.
            MoeHybridRoutingStats usage;
            const char * usage_path = ds4_usage_profile_path();
            std::string usage_err;
            if (usage_path && MoeHybridRoutingStats::load_csv(usage_path, usage, &usage_err)) {
                expert_cache_.warm(usage);
            }
        } else {
            std::fprintf(stderr, "[deepseek4] streamed expert cache disabled: %s\n",
                         cache_opts.pool_bytes ? err.c_str() : "no room left on the device");
        }
    }
    if (hybrid->streams_cold_experts() && !hybrid->expert_cache && ds4_has_mix_experts(w_)) {
        std::fprintf(stderr,
            "[deepseek4] mixed-codebook experts cannot run on the uncached stream engine\n");
        return false;
    }
    if (cfg_.paged_attention && hybrid->streams_cold_experts() && !hybrid->expert_cache) {
        std::fprintf(stderr,
            "[deepseek4] paged serving requires statically materialized "
            "expert ownership or the streamed expert cache\n");
        return false;
    }
    return true;
}

// Logs every device's used / total / free memory against its headroom.
// At load (`when` null) every device must keep the whole headroom free; while
// serving, the prefill chunk may spend half of it (size_hybrid_prefill_chunk)
// and the decode/verify graphs the rest, so a phase only warns below half.
// A reinstate beside a kept expert tier loads nothing new on the expert
// device, which has been serving all along: it gets the serving limit there.
// On an integrated GPU that matters, since its free memory is the system's,
// which the model that ran meanwhile may have taken some of.
// False when a device is below its limit.
bool DeepSeek4Backend::secondary_uses_unreserved_uma(int device) const {
    if (device < 0 || !ds4_has_mix_experts(w_) || !ds4_device_integrated(device)) {
        return false;
    }
    // Only bypass the 1/16 managed-buffer reserve when per-layer cold expert
    // allocations stay on hipMalloc/host-spill (not hipMallocManaged).
    size_t max_layer_bytes = 0;
    for (int il = 0; il < w_.n_layer; ++il) {
        const uint64_t lb = layer_expert_bytes(w_.layers[(size_t) il], w_.n_expert) *
                            static_cast<uint64_t>(std::max(1, w_.n_expert));
        if (lb > max_layer_bytes) max_layer_bytes = static_cast<size_t>(lb);
    }
    return !ggml_backend_cuda_will_use_managed_memory(device, max_layer_bytes);
}

size_t DeepSeek4Backend::resident_snapshot_bytes() const {
    size_t total = 0;
    for (int i = 0; i < PREFIX_SLOTS; ++i) {
        if (snapshots_[i].buf) {
            total += ggml_backend_buffer_get_size(snapshots_[i].buf);
        }
        if (displaced_snapshots_[i].buf) {
            total += ggml_backend_buffer_get_size(displaced_snapshots_[i].buf);
        }
        total += (snapshot_aux_[i].last_logits.capacity() +
                  snapshot_aux_[i].spec_feat_window.capacity()) * sizeof(float);
        total += snapshot_aux_[i].tokens.capacity() * sizeof(int32_t);
    }
    return total;
}

size_t DeepSeek4Backend::live_snapshot_spare_bytes() const {
    const int secondary_mem_device =
        (stream_cache_device_ >= 0 && stream_cache_device_ != cfg_.device.gpu)
            ? stream_cache_device_
            : (expert_gpu_same_runtime_ && expert_gpu_ >= 0 && expert_gpu_ != cfg_.device.gpu
                   ? expert_gpu_ : -1);
    if (!moe_hybrid_ || secondary_mem_device < 0 || !ds4_device_integrated(secondary_mem_device)) {
        return SIZE_MAX;
    }
    // On an integrated secondary (e.g. 128 GB Strix Halo), CPU prefix snapshots,
    // secondary prefill scratch, and the OS all draw from the same unified RAM.
    // Keep serving headroom floor (headroom/2 = 2 GiB) + secondary prefill scratch + 1 GiB OS margin.
    const int max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192;
    const int cfg_chunk = cfg_.chunk > 0 ? cfg_.chunk : w_.n_swa;
    const int chunk = hybrid_prefill_chunk_cap_ > 0
        ? std::max({1, hybrid_prefill_chunk_cap_, hybrid_early_context_chunk_cap_,
                    hybrid_short_prompt_rows_})
        : std::max(1, cfg_chunk);
    const HybridPrefillScratch scratch = hybrid_prefill_scratch_per_token(w_, max_ctx, chunk);
    const size_t secondary_prefill_bytes = static_cast<size_t>(chunk) * scratch.second;
    const size_t min_keep =
        ds4_device_headroom_bytes(secondary_mem_device) / 2 + secondary_prefill_bytes + (1ULL << 30);

    // CPU snapshots allocate from host RAM, not from the secondary GPU's GTT
    // carve quota (`dev_free`, already sized by `size_hybrid_prefill_chunk()`).
    // When `host_avail` (+ reclaimable GPU page pool) is known, size CPU
    // snapshots against unified host RAM directly so a full 96 GiB GTT carve
    // with 10+ GiB of free host RAM does not falsely clamp allowance to 0.
    uint64_t host_avail = 0;
    if (query_host_available_bytes_with_gpu_pool(host_avail)) {
        return host_avail > min_keep ? static_cast<size_t>(host_avail - min_keep) : 0;
    }
    size_t dev_free = 0, dev_total = 0;
    const bool have_dev = secondary_uses_unreserved_uma(secondary_mem_device)
        ? ggml_backend_cuda_get_device_available_room(secondary_mem_device, &dev_free, &dev_total)
        : ggml_backend_cuda_get_device_room(secondary_mem_device, &dev_free, &dev_total);
    if (have_dev) {
        return dev_free > min_keep ? (dev_free - min_keep) : 0;
    }
    // Fallback when device room probe is unavailable: do not credit GPU pool.
    if (query_host_available_bytes(host_avail)) {
        return host_avail > min_keep ? static_cast<size_t>(host_avail - min_keep) : 0;
    }
    return 0;
}

size_t DeepSeek4Backend::snapshot_allowance_bytes() const {
    const int secondary_mem_device =
        (stream_cache_device_ >= 0 && stream_cache_device_ != cfg_.device.gpu)
            ? stream_cache_device_
            : (expert_gpu_same_runtime_ && expert_gpu_ >= 0 && expert_gpu_ != cfg_.device.gpu
                   ? expert_gpu_ : -1);
    if (!moe_hybrid_ || secondary_mem_device < 0 || !ds4_device_integrated(secondary_mem_device)) {
        return SIZE_MAX;
    }
    // Total snapshot bytes admitted (matching ModelBackend::snapshot_allowance_bytes
    // contract): current free unified RAM + already-held DS4 snapshots minus min_keep.
    const int max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192;
    const int cfg_chunk = cfg_.chunk > 0 ? cfg_.chunk : w_.n_swa;
    const int chunk = hybrid_prefill_chunk_cap_ > 0
        ? std::max({1, hybrid_prefill_chunk_cap_, hybrid_early_context_chunk_cap_,
                    hybrid_short_prompt_rows_})
        : std::max(1, cfg_chunk);
    const HybridPrefillScratch scratch = hybrid_prefill_scratch_per_token(w_, max_ctx, chunk);
    const size_t secondary_prefill_bytes = static_cast<size_t>(chunk) * scratch.second;
    const size_t min_keep =
        ds4_device_headroom_bytes(secondary_mem_device) / 2 + secondary_prefill_bytes + (1ULL << 30);
    const size_t held = resident_snapshot_bytes();
    const auto total_allowance = [&](uint64_t free_b) -> size_t {
        const uint64_t sum = free_b > UINT64_MAX - held ? UINT64_MAX : (free_b + held);
        return sum > min_keep ? static_cast<size_t>(sum - min_keep) : 0;
    };

    uint64_t host_avail = 0;
    if (query_host_available_bytes_with_gpu_pool(host_avail)) {
        return total_allowance(host_avail);
    }
    size_t dev_free = 0, dev_total = 0;
    const bool have_dev = secondary_uses_unreserved_uma(secondary_mem_device)
        ? ggml_backend_cuda_get_device_available_room(secondary_mem_device, &dev_free, &dev_total)
        : ggml_backend_cuda_get_device_room(secondary_mem_device, &dev_free, &dev_total);
    if (have_dev) {
        return total_allowance(dev_free);
    }
    if (query_host_available_bytes(host_avail)) {
        return total_allowance(host_avail);
    }
    return 0;
}

bool DeepSeek4Backend::log_device_memory(const char * when, bool expert_tier_serving) const {
    const int secondary_mem_device =
        (stream_cache_device_ >= 0 && stream_cache_device_ != cfg_.device.gpu)
            ? stream_cache_device_
            : (expert_gpu_same_runtime_ && expert_gpu_ >= 0 && expert_gpu_ != cfg_.device.gpu
                   ? expert_gpu_ : -1);
    std::vector<int> devices = {cfg_.device.gpu};
    if (secondary_mem_device >= 0) {
        devices.push_back(secondary_mem_device);
    }
    bool ok = true;
    for (int device : devices) {
        size_t free_b = 0, total_b = 0;
        if (device == secondary_mem_device && secondary_uses_unreserved_uma(device)) {
            ggml_backend_cuda_get_device_available_room(device, &free_b, &total_b);
        } else {
            ggml_backend_cuda_get_device_room(device, &free_b, &total_b);
        }
        const size_t headroom = ds4_device_headroom_bytes(device);
        const bool serving = when || (expert_tier_serving && device == expert_gpu_ && device != cfg_.device.gpu);
        const size_t need = serving ? headroom / 2 : headroom;
        std::fprintf(stderr, "[deepseek4] device %d memory%s%s: %.2f of %.2f GiB used, %.2f GiB free "
                     "(headroom %.2f GiB)%s\n", device, when ? " " : "", when ? when : "",
                     (total_b - free_b) / 1073741824.0,
                     total_b / 1073741824.0, free_b / 1073741824.0, headroom / 1073741824.0,
                     free_b < need ? (when ? ": runtime allocations ate more than half the headroom"
                                           : ": does not fit") : "");
        ok = ok && free_b >= need;
    }
    return ok;
}

// Logs every device's memory once everything persistent is allocated and
// refuses a configuration that leaves less than the device's headroom, rather
// than let the driver overcommit it at the first request.
bool DeepSeek4Backend::check_device_headroom(bool expert_tier_serving) const {
    bool ok = log_device_memory(nullptr, expert_tier_serving);
    // Locked host memory cannot be reclaimed: the host keeps the OS reserve free.
    const int secondary_mem_device =
        (stream_cache_device_ >= 0) ? stream_cache_device_
        : (expert_gpu_same_runtime_ && expert_gpu_ >= 0 ? expert_gpu_ : -1);
    const size_t locked = secondary_mem_device >= 0 ? ggml_backend_cuda_host_spill_bytes(secondary_mem_device) : 0;
    if (locked > 0) {
        bool have_aggregate_uma = false;
        if (secondary_mem_device >= 0 && ds4_device_integrated(secondary_mem_device)) {
            size_t heap_b = 0, total_b = 0, room_b = 0;
            const bool unreserved = secondary_uses_unreserved_uma(secondary_mem_device);
            const bool have_heap = unreserved
                ? ggml_backend_cuda_get_device_available_room(secondary_mem_device, &heap_b, &total_b)
                : ggml_backend_cuda_get_device_room(secondary_mem_device, &heap_b, &total_b);
            const bool have_uma = unreserved
                ? ggml_backend_cuda_get_uma_available_room(secondary_mem_device, &room_b)
                : ggml_backend_cuda_get_uma_room(secondary_mem_device, &room_b);
            have_aggregate_uma = have_heap && have_uma;
        }
        const uint64_t avail = have_aggregate_uma
            ? host_available_bytes_with_gpu_pool()
            : host_available_bytes();
        // Beside a kept tier nothing new is locked: the serving limit, as on the device.
        uint64_t need = expert_tier_serving ? 2ULL << 30 : 4ULL << 30;
        if (const char * raw = std::getenv("LUCE_DS4_HOST_RESERVE_MB")) {
            if (*raw) {
                char * end = nullptr;
                const long mb = std::strtol(raw, &end, 10);
                if (end != raw && *end == '\0' && mb >= 1024 && mb <= (1L << 20)) {
                    const uint64_t override_bytes = static_cast<uint64_t>(mb) << 20;
                    need = std::min(need, override_bytes);
                }
            }
        }
        std::fprintf(stderr, "[deepseek4] host memory: %.2f GiB available beside %.2f GiB of locked experts "
                     "(headroom %.2f GiB)%s\n", avail / 1073741824.0, locked / 1073741824.0,
                     need / 1073741824.0, avail < need ? ": does not fit" : "");
        ok = ok && avail >= need;
    }
    if (!ok) {
        std::fprintf(stderr, "[deepseek4] the configuration does not fit the devices with their "
                     "headroom; lower LUCE_EXPERT_BUDGET_MB, "
                     "--kv-pool-tokens or --max-ctx\n");
    }
    return ok;
}

// Scratch one token of a batched mixed-owner prefill chunk needs. The target
// holds the attention graph (queries, context and the causal mask over the raw
// window, the chunk and every compressed row `max_ctx` can reach) and the
// routing and hot-owner arenas; the GPU of the second owner and the streamed
// experts holds their arenas.
DeepSeek4Backend::HybridPrefillScratch DeepSeek4Backend::hybrid_prefill_scratch_per_token(
        const DeepSeek4Weights & w, int max_ctx, int chunk) {
    size_t comp_rows = 0;
    for (uint32_t ratio : w.compress_ratios) {
        if (ratio > 0) comp_rows = std::max(comp_rows, (size_t) std::max(0, max_ctx) / ratio);
    }
    const size_t f32 = sizeof(float);
    const size_t heads = (size_t) w.n_head * (size_t) w.head_dim * f32;
    const size_t mask_row = ((size_t) w.n_swa + (size_t) std::max(1, chunk) + comp_rows) *
                            (f32 + sizeof(uint16_t));
    size_t mask = mask_row;
    // Per routed token the expert-major MoE graph holds the gathered input and
    // the down output (n_embd each) besides gate, up and their product
    // (n_ff_exp each); measured about 270 KiB a token on the R9700 at a 4K
    // chunk, which the three ff rows alone undercounted.
    const size_t routes = (size_t) w.n_expert_used *
                          (2 * (size_t) w.n_embd + 3 * (size_t) w.n_ff_exp) * f32;
    const size_t token = (size_t) w.n_embd * f32;
    HybridPrefillScratch out;
    if (w.shared_index_topk) {
        // V4.1 selects on every compressed layer. A prefill band whose
        // queries have a selection attends without a mask, so the mask spans
        // at most top_k compressed rows (plus one short tail band of up to
        // n_swa tokens with a full one). The index sources score every
        // compressed row per token (scores, their ranked copy, top-k and
        // candidate-block scratch: 9 bytes), and each band gathers every
        // compressed row as F32 attention rows (cast and concat).
        mask = ((size_t) w.n_swa + (size_t) std::max(1, chunk) +
                std::min(comp_rows, (size_t) w.n_indexer_top_k)) * (f32 + sizeof(uint16_t)) +
               comp_rows * (2 * f32 + 1);
        out.target_fixed = (size_t) w.n_swa * mask_row + 2 * comp_rows * (size_t) w.head_dim * f32;
    }
    out.target = 4 * heads + mask + routes + 4 * token + 2 * (size_t) w.n_expert * f32;
    out.second = 2 * routes + 4 * token;
    return out;
}

// Chunk tokens whose scratch fits `free_bytes` while `keep_bytes` stay free:
// a multiple of 64, and at least 64.
int DeepSeek4Backend::hybrid_prefill_fit_tokens(size_t free_bytes, size_t keep_bytes,
                                                size_t per_token_bytes) {
    constexpr size_t granule = 64;
    const size_t room = free_bytes > keep_bytes ? free_bytes - keep_bytes : 0;
    const size_t tokens = per_token_bytes > 0 ? room / per_token_bytes : 0;
    return (int) std::min<size_t>(DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS,
                                  std::max(granule, tokens / granule * granule));
}

// Bounds a batched mixed-owner prefill chunk by the memory left after load;
// each device keeps half its headroom for the decode and verify graphs. The
// cap is fixed for the life of the target, so a prompt is always cut into the
// same chunks and a restored prefix reproduces a cold prefill
// (GenerateRequest::restore_points).
bool DeepSeek4Backend::size_hybrid_prefill_chunk() {
    if (!moe_hybrid_ || cfg_.prefill_mode == PrefillAttentionMode::Exact) return true;
    const int chunk = std::max(1, cfg_.chunk > 0 ? cfg_.chunk : w_.n_swa);
    const int max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192;
    const HybridPrefillScratch per_token = hybrid_prefill_scratch_per_token(w_, max_ctx, chunk);
    const int secondary_mem_device =
        (stream_cache_device_ >= 0 && stream_cache_device_ != cfg_.device.gpu)
            ? stream_cache_device_
            : (expert_gpu_same_runtime_ && expert_gpu_ >= 0 && expert_gpu_ != cfg_.device.gpu
                   ? expert_gpu_ : -1);
    const auto query_device_free = [&](int device, size_t * free_b, size_t * total_b) {
        if (device == secondary_mem_device && secondary_uses_unreserved_uma(device)) {
            ggml_backend_cuda_get_device_available_room(device, free_b, total_b);
        } else {
            ggml_backend_cuda_get_device_room(device, free_b, total_b);
        }
    };
    const auto fit = [this, &query_device_free](int device, size_t bytes, size_t fixed) {
        size_t free_b = 0, total_b = 0;
        query_device_free(device, &free_b, &total_b);
        if (device == cfg_.device.gpu) free_b += prefill_sizing_extra_free_;
        return hybrid_prefill_fit_tokens(free_b, ds4_device_headroom_bytes(device) / 2 + fixed, bytes);
    };
    {
        // A context the smallest chunk cannot prefill at its end is refused
        // at load rather than failing an allocation in the middle of a prompt.
        size_t free_b = 0, total_b = 0;
        query_device_free(cfg_.device.gpu, &free_b, &total_b);
        const size_t keep = ds4_device_headroom_bytes(cfg_.device.gpu) / 2 + per_token.target_fixed;
        const size_t smallest = 64 * per_token.target;
        if (free_b < keep + smallest) {
            std::fprintf(stderr,
                         "[deepseek4] --max-ctx %d needs %.2f GiB free on device %d to prefill 64 tokens "
                         "at the end of the context, %.2f GiB are; lower --max-ctx or the expert budgets\n",
                         max_ctx, (keep + smallest) / 1073741824.0, cfg_.device.gpu, free_b / 1073741824.0);
            return false;
        }
    }
    int tokens = fit(cfg_.device.gpu, per_token.target, per_token.target_fixed);
    if (secondary_mem_device >= 0) {
        size_t free_b = 0, total_b = 0;
        query_device_free(secondary_mem_device, &free_b, &total_b);
        const size_t keep = ds4_device_headroom_bytes(secondary_mem_device) / 2;
        if (free_b < keep + 64 * per_token.second) {
            std::fprintf(stderr,
                         "[deepseek4] device %d needs %.2f GiB free to prefill 64 tokens, %.2f GiB are; "
                         "lower the expert budgets\n",
                         secondary_mem_device, (keep + 64 * per_token.second) / 1073741824.0,
                         free_b / 1073741824.0);
            return false;
        }
        tokens = std::min(tokens, fit(secondary_mem_device, per_token.second, 0));
    }
    // A prompt that ends within one band and its replay tail runs with the
    // context at its shortest: that band may exceed the long-context cap, up
    // to the most rows whose scratch fits at that context. Disabled in cluster
    // mode where all ranks must agree on one collective chunk plan.
    if (prefill_sizing_extra_free_ == 0 && !cluster_) {
        int rows = std::min(chunk, DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS);
        for (int it = 0; it < 4; ++it) {
            const HybridPrefillScratch s = hybrid_prefill_scratch_per_token(w_, rows + w_.n_swa, rows);
            int fits = fit(cfg_.device.gpu, s.target, s.target_fixed);
            if (secondary_mem_device >= 0) {
                fits = std::min(fits, fit(secondary_mem_device, s.second, 0));
            }
            if (fits >= rows) break;
            rows = fits;
        }
        const int effective_cap = vision_ ? std::min(tokens, 1024) : tokens;
        hybrid_short_prompt_rows_ = compute_short_prompt_rows(effective_cap, rows);
        if (hybrid_short_prompt_rows_ > 0) {
            std::fprintf(stderr, "[deepseek4] a prompt of up to %d tokens prefills as one band of up to %d\n",
                         hybrid_short_prompt_rows_ + w_.n_swa, hybrid_short_prompt_rows_);
        }
        // Deterministic position-based cap for pos < late_context_begin (32768
        // by default): comp_rows is bounded by early_ctx instead of full 204K
        // max_ctx. Sized strictly for UNSPLIT execution so direct/staged/retry
        // (pipeline_off) paths keep identical numerical chunk boundaries and
        // full primary/secondary VRAM headroom.
        // Reset on every real sizing pass so a tighter post-unpark fit never
        // retains a stale larger early-context cap from an earlier load.
        hybrid_early_context_chunk_cap_ = 0;
        const int late_begin = deepseek4_late_context_begin();
        if (!vision_ && max_ctx > late_begin && tokens < chunk) {
            const int early_ctx = std::min(max_ctx, late_begin);
            const HybridPrefillScratch early_s =
                hybrid_prefill_scratch_per_token(w_, early_ctx, chunk);
            int early_tokens = fit(cfg_.device.gpu, early_s.target, early_s.target_fixed);
            if (secondary_mem_device >= 0) {
                early_tokens = std::min(early_tokens, fit(secondary_mem_device, early_s.second, 0));
            }
            early_tokens = std::min(early_tokens, chunk);
            if (early_tokens > tokens) {
                hybrid_early_context_chunk_cap_ = early_tokens;
                std::fprintf(stderr,
                             "[deepseek4] early-context (<%d) prefill chunk cap: %d tokens "
                             "(unsplit fit, long-context cap=%d)\n",
                             late_begin, early_tokens, tokens);
            }
        }
    }
    if (tokens < chunk) {
        hybrid_prefill_chunk_cap_ = hybrid_prefill_chunk_cap_ > 0
            ? std::min(hybrid_prefill_chunk_cap_, tokens) : tokens;
        std::fprintf(stderr, "[deepseek4] batched prefill chunk %d -> %d tokens to fit the "
                     "devices' free memory\n", chunk, tokens);
    }
    return true;
}

// Tokens of a batched prefill chunk at absolute `pos` that stop at the next
// restore point, so every restore point starts a chunk.
int DeepSeek4Backend::restore_safe_prefill_tokens(int pos, int requested_tokens,
                                                  const std::vector<int> & restore_points) {
    const auto next = std::upper_bound(restore_points.begin(), restore_points.end(), pos);
    return next != restore_points.end() && *next < pos + requested_tokens
        ? *next - pos : requested_tokens;
}

// The first chunk after a restored prefix. A restore point fewer than
// DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS rows past the restore would leave a chunk
// for the decode-shaped path, which at a long context runs out of memory beside
// the model. PFlash re-renders the end of the last turn, so its snapshot can land
// a few tokens before the next turn's boundary. That chunk runs on to the next
// restore point instead, and the chunks after it still match a cold prefill.
int DeepSeek4Backend::restored_prefill_first_tokens(int pos, int requested_tokens,
                                                    const std::vector<int> & restore_points) {
    int n_tok = restore_safe_prefill_tokens(pos, requested_tokens, restore_points);
    while (n_tok < DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS && n_tok < requested_tokens) {
        n_tok += restore_safe_prefill_tokens(pos + n_tok, requested_tokens - n_tok, restore_points);
    }
    return n_tok;
}

bool DeepSeek4Backend::init_moe_tensor_parallel() {
    if (!moe_hybrid_) {
        std::fprintf(stderr,
                     "[deepseek4-moe-tp] requires a partial local expert placement\n");
        return false;
    }

    const Ds4MoeTpConfig tp = ds4_moe_tp_config(cfg_.device.gpu);
    if (tp.in_process) {
        if (!expert_backend_ || !moe_hybrid_->materialized_cold_experts ||
            moe_hybrid_->cold_backend != expert_backend_) {
            std::fprintf(stderr,
                         "[deepseek4-moe-tp] in-process expert backend is not ready\n");
            return false;
        }
        expert_runtime_.reset();
        const PlacementBackend local_kind =
            cfg_.device.backend == PlacementBackend::Auto
                ? compiled_placement_backend() : cfg_.device.backend;
        int secondary_experts = 0;
        for (const MoeHybridLayerStorage & layer : moe_hybrid_->layers) {
            secondary_experts += (int) layer.cold_expert_ids.size();
        }
        std::fprintf(stderr,
                     "[deepseek4-moe-tp] enabled mode=in-process local=%s:%d "
                     "secondary=%s:%d primary_experts=%d "
                     "secondary_experts=%d\n",
                     placement_backend_name(local_kind), cfg_.device.gpu,
                     placement_backend_name(tp.secondary_backend),
                     tp.secondary_gpu,
                     moe_placement_.total_hot,
                     secondary_experts);
        return true;
    }

    std::vector<MoeLayerDesc> layer_descs((size_t)w_.n_layer);
    for (int il = 0; il < w_.n_layer; ++il) {
        layer_descs[(size_t)il] = make_ds4_expert_layer_desc(w_.layers[(size_t)il]);
    }

    MoeExpertComputeRuntimeConfig runtime_cfg;
    runtime_cfg.target_path = cfg_.model_path;
    runtime_cfg.n_layer = w_.n_layer;
    runtime_cfg.n_expert = w_.n_expert;
    runtime_cfg.n_expert_used = w_.n_expert_used;
    runtime_cfg.n_embd = w_.n_embd;
    runtime_cfg.n_ff_exp = w_.n_ff_exp;
    runtime_cfg.enabled = true;
    runtime_cfg.require_remote = true;
    runtime_cfg.log_prefix = "[deepseek4-moe-tp]";

    std::string err;
    if (!ensure_moe_expert_compute_runtime(expert_runtime_, runtime_cfg,
                                           *moe_hybrid_, layer_descs, &err)) {
        std::fprintf(stderr, "[deepseek4-moe-tp] initialization failed: %s\n",
                     err.c_str());
        return false;
    }

    std::fprintf(stderr,
                 "[deepseek4-moe-tp] enabled local_experts=%d remote_experts=%d\n",
                 moe_placement_.total_hot,
                 w_.n_layer * w_.n_expert - moe_placement_.total_hot);
    return true;
}

bool DeepSeek4Backend::compute_uniform_hybrid_placement(const DeepSeek4Weights & w,
                                                       int max_ctx,
                                                       MoeHybridPlacement & out,
                                                       MoeHybridPlacement * decode_out,
                                                       std::string * err) const {
    if (decode_out) *decode_out = {};
    DeepSeek4PrimaryKvPlan kv_plan;
    if (!deepseek4_plan_primary_kv_bytes(
            w, max_ctx, cfg_.paged_attention, cfg_.max_concurrency,
            cfg_.kv_pool_tokens > 0 ? (uint64_t) cfg_.kv_pool_tokens : 0,
            vision_ != nullptr, cfg_.prefill_mode, kv_plan,
            /*assume_moe_hybrid=*/true)) {
        if (err) *err = "failed to plan KV memory for hybrid placement";
        return false;
    }
    Ds4HybridBudgetInfo budget;
    const Ds4MoeTpConfig tp = ds4_moe_tp_config(cfg_.device.gpu);
    const uint64_t lora_bytes = estimate_lora_adapters_bytes(cfg_.loras, backend_);
    uint64_t kv_bytes = kv_plan.required_bytes;
    bool budget_ok = false;
    if (kv_plan.optional_staging_bytes > 0 &&
        kv_bytes <= UINT64_MAX - kv_plan.optional_staging_bytes) {
        std::string staging_err;
        budget_ok = compute_ds4_hybrid_budget_info(
            w, backend_, cfg_.device.gpu,
            kv_bytes + kv_plan.optional_staging_bytes,
            tp.all_on_secondary, vision_ != nullptr, budget, &staging_err, lora_bytes);
        if (budget_ok) kv_bytes += kv_plan.optional_staging_bytes;
    }
    if (!budget_ok &&
        !compute_ds4_hybrid_budget_info(
            w, backend_, cfg_.device.gpu, kv_bytes, tp.all_on_secondary,
            vision_ != nullptr, budget, err, lora_bytes)) {
        return false;
    }

    int hot_per_layer = tp.all_on_secondary ? 0 : budget.max_hot_per_layer;
    if (tp.all_on_secondary) {
        std::fprintf(stderr,
                     "[deepseek4-moe-tp] all routed experts assigned to the "
                     "secondary backend\n");
    }
    const bool concentrate_requested = tp.concentrate_secondary;
    bool concentrated = false;
    int retained_local = 0;
    const char * profile_path = ds4_usage_profile_path();
    const char * decode_profile_path =
        std::getenv("LUCE_DS4_DECODE_HOTNESS_CSV");
    const bool phase_aware_placement = decode_profile_path &&
        *decode_profile_path;
    const bool critical_path_placement =
        !tp.all_on_secondary && !concentrate_requested &&
        env_flag_enabled("LUCE_DS4_TP_CRITICAL_PATH_PLACEMENT");
    if (critical_path_placement && tp.profile_hot_on_secondary) {
        if (err) {
            *err = "critical-path placement is incompatible with "
                   "LUCE_DS4_MOE_TP_PEER_HOT";
        }
        return false;
    }
    const int requested_cold =
        w.n_layer * std::max(0, w.n_expert - hot_per_layer);
    if (concentrate_requested && requested_cold >= w.n_expert) {
        retained_local =
            fill_concentrated_cold_placement(w, hot_per_layer, out);
        concentrated = true;
    } else if (concentrate_requested) {
        std::fprintf(stderr,
                     "[deepseek4] concentrated secondary placement needs at least "
                     "one complete layer; using uniform placement\n");
        fill_prefix_hot_placement(w, hot_per_layer, out);
    } else if (critical_path_placement) {
        if (!profile_path || !*profile_path) {
            if (err) {
                *err = "critical-path placement requires LUCE_DS4_HOTNESS_CSV";
            }
            return false;
        }
        const char * balance_profile_path = phase_aware_placement
            ? decode_profile_path : profile_path;
        MoeHybridRoutingStats stats;
        if (!MoeHybridRoutingStats::load_csv(
                balance_profile_path, stats, err)) {
            return false;
        }
        if (stats.n_layer != w.n_layer || stats.n_expert != w.n_expert) {
            if (err) {
                *err = "routing profile shape does not match DeepSeek V4 target";
            }
            return false;
        }

        int active_experts = cfg_.expert_top_k > 0
            ? cfg_.expert_top_k : w.n_expert_used;
        if (!env_int_in_range(
                "LUCE_DS4_TOPK", active_experts,
                1, w.n_expert_used, active_experts, err)) {
            return false;
        }

        double main_to_peer_rate = 3.4;
        if (!positive_env_double(
                "LUCE_DS4_TP_MAIN_TO_PEER_RATE", 3.4,
                main_to_peer_rate, err)) {
            return false;
        }
        MoeHybridCriticalPathConfig balance_cfg;
        balance_cfg.active_experts = active_experts;
        balance_cfg.main_to_peer_rate = main_to_peer_rate;
        if (!env_int_in_range(
                "LUCE_DS4_TP_BALANCE_MIN_HOT", 0,
                0, w.n_expert, balance_cfg.min_hot_per_layer, err)) {
            return false;
        }
        if (!env_int_in_range(
                "LUCE_DS4_TP_BALANCE_MAX_HOT", 0,
                0, w.n_expert, balance_cfg.max_hot_per_layer, err)) {
            return false;
        }

        std::vector<uint64_t> main_fixed_bytes((size_t) w.n_layer, 0);
        for (int il = 0; il < w.n_layer; ++il) {
            main_fixed_bytes[(size_t) il] =
                layer_shared_expert_bytes(w.layers[(size_t) il]);
        }
        if (!MoeHybridPlacement::build_critical_path_balanced_from_stats(
                stats, budget.mem.layer_expert_bytes, main_fixed_bytes,
                budget.expert_budget, balance_cfg, out, err)) {
            return false;
        }

        if (phase_aware_placement) {
            if (!decode_out) {
                if (err) *err = "phase-aware placement requires decode output";
                return false;
            }
            *decode_out = out;
            MoeHybridRoutingStats residency_stats;
            if (!MoeHybridRoutingStats::load_csv(
                    profile_path, residency_stats, err)) {
                return false;
            }
            if (residency_stats.n_layer != w.n_layer ||
                residency_stats.n_expert != w.n_expert ||
                residency_stats.n_expert_used != w.n_expert_used) {
                if (err) {
                    *err = "residency routing profile shape does not match "
                           "DeepSeek V4 target";
                }
                return false;
            }
            if (!MoeHybridPlacement::expand_from_stats_with_layer_bytes(
                    residency_stats, budget.mem.layer_expert_bytes,
                    budget.expert_budget, out, err)) {
                return false;
            }
            std::fprintf(stderr,
                         "[deepseek4] hybrid phase-aware placement: "
                         "decode_profile=%s resident_profile=%s "
                         "decode=%d resident=%d\n",
                         decode_profile_path, profile_path,
                         decode_out->total_hot, out.total_hot);
        }

        const auto [min_hot, max_hot] = std::minmax_element(
            out.hot_counts.begin(), out.hot_counts.end());
        const double mean_hot = out.hot_counts.empty() ? 0.0
            : (double) out.total_hot / (double) out.hot_counts.size();
        std::fprintf(stderr,
                     "[deepseek4] hybrid critical-path placement: "
                     "profile=%s active=%d main/peer=%.3f cap=%d "
                     "hot/layer=%.1f [%d,%d]\n",
                     balance_profile_path, active_experts, main_to_peer_rate,
                     balance_cfg.max_hot_per_layer,
                     mean_hot,
                     min_hot != out.hot_counts.end() ? *min_hot : 0,
                     max_hot != out.hot_counts.end() ? *max_hot : 0);
        std::fprintf(stderr,
                     "[deepseek4] hybrid critical-path hot counts:");
        for (int count : out.hot_counts) {
            std::fprintf(stderr, " %d", count);
        }
        std::fprintf(stderr, "\n");
    } else if (profile_path) {
        if (*profile_path) {
            const bool profile_hot_on_secondary =
                tp.in_process && tp.profile_hot_on_secondary;
            if (!fill_profiled_hot_placement(
                    w, hot_per_layer, profile_path,
                    profile_hot_on_secondary,
                    out, err)) {
                return false;
            }
            std::fprintf(stderr,
                         "[deepseek4] hybrid placement profile=%s%s\n",
                         profile_path,
                         profile_hot_on_secondary
                             ? " profile-hot-owner=secondary" : "");
        } else {
            fill_prefix_hot_placement(w, hot_per_layer, out);
        }
    } else {
        fill_prefix_hot_placement(w, hot_per_layer, out);
    }

    Ds4ExpertMemoryInfo placed_mem;
    if (!compute_ds4_expert_memory_info(w, &out, placed_mem, err)) {
        return false;
    }
    if (concentrated && placed_mem.hot_bytes > budget.expert_budget) {
        std::fprintf(stderr,
                     "[deepseek4] concentrated secondary placement exceeds the "
                     "primary expert budget; using uniform placement\n");
        fill_prefix_hot_placement(w, hot_per_layer, out);
        if (!compute_ds4_expert_memory_info(w, &out, placed_mem, err)) {
            return false;
        }
        concentrated = false;
    }
    if (concentrated) {
        const int cold_layers =
            w.n_expert > 0
                ? (w.n_layer * w.n_expert - out.total_hot) / w.n_expert : 0;
        std::fprintf(stderr,
                     "[deepseek4] concentrated secondary placement: "
                     "cross-owner layers=%d primary_experts=%d "
                     "secondary_experts=%d retained_primary=%d\n",
                     cold_layers, out.total_hot,
                     w.n_layer * w.n_expert - out.total_hot,
                     retained_local);
    }

    const std::string hot_label = critical_path_placement
        ? "balanced" : std::to_string(hot_per_layer);
    std::fprintf(stderr,
                 "[deepseek4] hybrid placement: gpu_total=%.2f GiB gpu_free=%.2f GiB core=%.2f GiB kv=%.2f GiB warm=%.2f GiB safety=%.2f GiB expert_budget=%.2f GiB hot/layer=%s\n",
                 gib((uint64_t) budget.gpu_total),
                 gib((uint64_t) budget.gpu_free),
                 gib(budget.core_bytes),
                 gib(budget.kv_bytes),
                 gib(budget.warm_bytes),
                 gib(budget.safety_bytes),
                 gib(budget.expert_budget),
                 hot_label.c_str());
    log_ds4_expert_memory_info("placement", placed_mem, w.n_layer);
    return true;
}

// Seconds per stage of a load, logged on one line: "dense 2.10, hot experts 3.02".
namespace {
struct Ds4StageClock {
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    std::string line;
    void lap(const char * stage) {
        const auto now = std::chrono::steady_clock::now();
        char part[64];
        std::snprintf(part, sizeof(part), "%s%s %.2f", line.empty() ? "" : ", ", stage,
                      std::chrono::duration<double>(now - t).count());
        line += part;
        t = now;
    }
};
}  // namespace

// The largest expert (gate, up and down) of any layer: what the streaming
// engine stages at once.
static size_t ds4_largest_expert_bytes(const MoeHybridStorage & hybrid) {
    size_t largest = 0;
    for (const auto & layer : hybrid.layers) {
        largest = std::max(largest, layer.fused_gate_up
            ? layer.gate_up_expert_bytes + layer.down_expert_bytes
            : layer.gate_expert_bytes + layer.up_expert_bytes + layer.down_expert_bytes);
    }
    return largest;
}

bool DeepSeek4Backend::init_hybrid_model() {
    if (expert_tier_kept()) return reload_target_beside_expert_tier();
    TargetLoadPlan plan;
    plan.skip_expert_tensors = true;
    plan.load_ds4_image_bias = !cfg_.mmproj_path.empty();
    // A cluster rank loads only the dense slices its head split and
    // shared-expert shard read, which leaves room for more hot experts.
    if (cluster_ && cluster_->cfg && cluster_->cfg->size > 1 &&
        !ds4_cluster_dense_mode(*cluster_)) {
        plan.slice_rank = cluster_->cfg->rank;
        plan.slice_ranks = cluster_->cfg->size;
        plan.slice_attention = ds4_cluster_attention_parallel_enabled();
        plan.slice_shared_expert =
            cluster_->cfg->shared_expert == cluster::SharedExpertMode::Shard;
    }
    // Dense-owner mode: rank 0 keeps the default plan (whole attention, whole
    // shared expert). The expert-only rank loads neither; it keeps the output
    // head like any worker, but computes no word scores.
    if (cluster_ && ds4_cluster_is_expert_only_rank(*cluster_)) {
        plan.skip_dense_attention = true;
        plan.skip_shared_expert = true;
    }
    if (!load_deepseek4_gguf_partial(cfg_.model_path, backend_, plan, w_)) {
        std::fprintf(stderr, "[deepseek4] failed to partially load model for hybrid mode: %s (%s)\n",
                     cfg_.model_path.c_str(), luce_last_error());
        return false;
    }

    if (cluster_ && (ds4_cluster_is_expert_only_rank(*cluster_) || !ds4_moe_tp_config(cfg_.device.gpu).requested)) {
        if (!cfg_.mmproj_path.empty()) {
            std::fprintf(stderr, "[deepseek4-cluster] --mmproj is not supported on a single-GPU "
                                 "cluster rank without a secondary expert owner (--expert-device)\n");
            return false;
        }
        return init_expert_only_shard();
    }
    if (!load_vision()) return false;

    std::string err;
    const int max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192;
    if (!compute_uniform_hybrid_placement(
            w_, max_ctx, moe_placement_, &moe_decode_placement_, &err)) {
        std::fprintf(stderr, "[deepseek4] failed to compute hybrid placement: %s\n", err.c_str());
        return false;
    }

    if (moe_placement_.total_hot >= w_.n_layer * w_.n_expert) {
        if (vision_) {
            std::fprintf(stderr, "[deepseek4] image prefill requires resident cold experts on the secondary HIP device\n");
            return false;
        }
        release_vision();
        free_deepseek4_weights(w_);
        if (!load_deepseek4_gguf(cfg_.model_path, backend_, w_)) {
            std::fprintf(stderr, "[deepseek4] failed to reload full model after placement: %s\n",
                         cfg_.model_path.c_str());
            return false;
        }
        return true;
    }

    const Ds4MoeTpConfig tp = ds4_moe_tp_config(cfg_.device.gpu);
    const bool inprocess_tp = tp.requested && tp.in_process;
    const PlacementBackend local_kind =
        cfg_.device.backend == PlacementBackend::Auto
            ? compiled_placement_backend() : cfg_.device.backend;
    if (inprocess_tp && !tp.backend_valid) {
        std::fprintf(stderr,
                     "[deepseek4-moe-tp] invalid LUCE_DS4_MOE_TP_BACKEND; "
                     "expected cuda or hip\n");
        return false;
    }
    const bool same_runtime_tp = inprocess_tp && tp.backend_valid &&
        tp.secondary_backend == local_kind;
    expert_gpu_same_runtime_ = same_runtime_tp;

    // Mix qtypes need a learned decode table for every resident tensor. The
    // same-runtime GPU path registers the matching expert subset after it
    // creates both owner tensors. CPU offload and cross-runtime peers keep the
    // existing monolithic fallback.
    bool has_mix_experts = false;
    for (const auto & L : w_.layers) {
        const struct { ggml_tensor * t; int qtype; const char * what; } mix_experts[] = {
            { L.ffn_gate_exps, GGML_TYPE_Q3_1_ROCMFP3_MIX, "qtype-105 (mixed ROCmFP3) gate" },
            { L.ffn_up_exps,   GGML_TYPE_Q3_1_ROCMFP3_MIX, "qtype-105 (mixed ROCmFP3) up"   },
            { L.ffn_down_exps, GGML_TYPE_Q3_1_ROCMFP3_MIX, "qtype-105 (mixed ROCmFP3) down" },
            { L.ffn_gate_exps, GGML_TYPE_Q2_1_ROCMFP2_MIX, "qtype-106 (mixed ROCmFP2) gate" },
            { L.ffn_up_exps,   GGML_TYPE_Q2_1_ROCMFP2_MIX, "qtype-106 (mixed ROCmFP2) up"   },
            { L.ffn_down_exps, GGML_TYPE_Q2_1_ROCMFP2_MIX, "qtype-106 (mixed ROCmFP2) down" },
            { L.ffn_gate_exps, GGML_TYPE_LUCE_LUTVQ,       "qtype-108 (Lucechip LUT-VQ) gate" },
            { L.ffn_up_exps,   GGML_TYPE_LUCE_LUTVQ,       "qtype-108 (Lucechip LUT-VQ) up"   },
            { L.ffn_down_exps, GGML_TYPE_LUCE_LUTVQ,       "qtype-108 (Lucechip LUT-VQ) down" },
        };
        for (const auto & m : mix_experts) {
            if (!m.t || m.t->type != m.qtype) {
                continue;
            }
            has_mix_experts = true;
            if (same_runtime_tp) continue;

            std::fprintf(stderr,
                "[deepseek4] %s experts cannot decode from hybrid/cold "
                "placement; falling back to monolithic full load\n", m.what);
            release_vision();
            free_deepseek4_weights(w_);
            if (!load_deepseek4_gguf(cfg_.model_path, backend_, w_)) {
                std::fprintf(stderr,
                    "[deepseek4] monolithic fallback failed (model does not "
                    "fit resident): %s\n", cfg_.model_path.c_str());
                return false;
            }
            return true;
        }
    }

#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (same_runtime_tp && has_mix_experts) {
        const char * mix_mmq = std::getenv("LUCE_DS4_MIX_MMQ_PREFILL");
        if (mix_mmq && std::strcmp(mix_mmq, "0") == 0) {
            std::fprintf(stderr,
                         "[deepseek4] heterogeneous mixed experts require "
                         "LUCE_DS4_MIX_MMQ_PREFILL=1\n");
            return false;
        }
    }
#endif

    auto hybrid = std::make_shared<MoeHybridStorage>();
    const auto fail_hybrid_init = [&]() {
        expert_cache_.destroy();
        stream_engine_.destroy();
        hybrid.reset();
        if (expert_backend_) {
            ggml_backend_free(expert_backend_);
            expert_backend_ = nullptr;
        }
        return false;
    };
    MoeHybridConfig hybrid_cfg = make_ds4_parent_worker_cfg(w_);
    hybrid_cfg.mixed_mmq_policy = same_runtime_tp && has_mix_experts
        ? GGML_MIXED_MMQ_ENABLED
        : gfx1151_mix_mmq_prefill_policy(cfg_.device.gpu, cfg_.prefill_mode);
    w_.mixed_mmq_policy = hybrid_cfg.mixed_mmq_policy;
    if (inprocess_tp) {
        const int expert_gpu = tp.secondary_gpu;
        const PlacementBackend expert_kind = tp.secondary_backend;
        if (expert_kind == local_kind && expert_gpu == cfg_.device.gpu) {
            std::fprintf(stderr,
                         "[deepseek4-moe-tp] in-process secondary device must "
                         "differ from the primary device\n");
            return false;
        }
        if (expert_kind == local_kind && g_peer_access_opt_in) {
            const bool peer_ok = enable_peer_access_pair(cfg_.device.gpu, expert_gpu);
            std::fprintf(stderr,
                         "[deepseek4-moe-tp] peer access %s:%d <-> %s:%d: %s\n",
                         placement_backend_name(local_kind), cfg_.device.gpu,
                         placement_backend_name(expert_kind), expert_gpu,
                         peer_ok ? "enabled" : "unavailable");
        } else if (expert_kind != local_kind) {
            std::fprintf(stderr,
                         "[deepseek4-moe-tp] cross-vendor owner join %s:%d <-> %s:%d "
                         "uses in-process host staging\n",
                         placement_backend_name(local_kind), cfg_.device.gpu,
                         placement_backend_name(expert_kind), expert_gpu);
        }
        expert_backend_ = init_placement_backend(expert_kind, expert_gpu, &err);
        if (expert_backend_) {
            note_used_gpu(expert_gpu);
            expert_gpu_ = expert_gpu;
        }
        if (!expert_backend_) {
            std::fprintf(stderr,
                         "[deepseek4-moe-tp] failed to initialize in-process "
                         "secondary backend %s:%d: %s\n",
                         placement_backend_name(expert_kind), expert_gpu,
                         err.c_str());
            return false;
        }
        hybrid_cfg.materialize_cold_experts = true;
        hybrid_cfg.cold_expert_backend = MoeHybridColdBackend::Gpu;
    }
    const int host_spill_gpu = same_runtime_tp ? tp.secondary_gpu : -1;
    if (cluster_) {
        if (!inprocess_tp) {
            std::fprintf(stderr, "[deepseek4-cluster] a cluster rank needs the secondary "
                                 "expert owner (--expert-device)\n");
            return fail_hybrid_init();
        }
        // Without either file apply_expert_ownership keeps every expert, the
        // other rank's included, and the first route it masks fails.
        if (ds4_cluster_is_dense_owner(*cluster_) && cfg_.expert_placement_path.empty() &&
            cfg_.protected_experts_path.empty()) {
            std::fprintf(stderr, "[deepseek4-cluster] rank 0 of a dense-owner split needs its "
                                 "expert placement (--ds4-expert-placement)\n");
            return fail_hybrid_init();
        }
        const char * hotness_env = std::getenv("LUCE_DS4_HOTNESS_CSV");
        const std::string hotness_csv = hotness_env ? hotness_env : "";
        if (!ds4_cluster_build_placement(*cluster_->cfg, w_,
                                         hotness_csv.empty() ? nullptr : &hotness_csv,
                                         *cluster_, &err)) {
            std::fprintf(stderr, "[deepseek4-cluster] placement failed: %s\n", err.c_str());
            return fail_hybrid_init();
        }
    }
    struct HostSpillGuard {
        int gpu = -1;
        void reset() {
            if (gpu >= 0) {
                ggml_backend_cuda_set_host_spill(gpu, 0, 0);
                gpu = -1;
            }
        }
        ~HostSpillGuard() { reset(); }
    } host_spill_guard{host_spill_gpu};
    if (!apply_expert_ownership(inprocess_tp, host_spill_gpu, hybrid_cfg)) {
        return fail_hybrid_init();
    }
    if (vision_) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
        hipDeviceProp_t primary_properties{}, cold_properties{};
        if (hipGetDeviceProperties(&primary_properties, cfg_.device.gpu) != hipSuccess ||
            hipGetDeviceProperties(&cold_properties, tp.secondary_gpu) != hipSuccess) {
            std::fprintf(stderr, "[deepseek4] cannot classify image owner memory domains\n");
            return fail_hybrid_init();
        }
        const bool unified = std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
        const uint64_t resident_workspace =
            (vision::detail::hip_bias_launches(backend_) || vision::detail::hip_av_launches(backend_))
            ? vision::detail::hip_bias_workspace(backend_) : 0;
        if (resident_workspace > vision::SCRATCH_RESERVATION) return fail_hybrid_init();
        constexpr uint64_t mib = 1024ULL * 1024;
        vision::ImageAdmissionReserves reserves;
        reserves.primary_domain = primary_properties.integrated || unified
            ? vision::ImageMemoryDomain::HostShared : vision::ImageMemoryDomain::Dedicated;
        reserves.cold_domain = cold_properties.integrated || unified
            ? vision::ImageMemoryDomain::HostShared : vision::ImageMemoryDomain::Dedicated;
        reserves.duplicate_hot_on_cold = env_flag_enabled("LUCE_MOE_DUPLICATE_HOT_ON_COLD");
        DeepSeek4PrimaryKvPlan kv_plan;
        if (!deepseek4_plan_primary_kv_bytes(
                w_, max_ctx, cfg_.paged_attention, cfg_.max_concurrency,
                cfg_.kv_pool_tokens > 0 ? (uint64_t) cfg_.kv_pool_tokens : 0,
                /*with_vision=*/true, cfg_.prefill_mode, kv_plan)) {
            std::fprintf(stderr, "[deepseek4] failed to plan KV memory for image admission\n");
            return fail_hybrid_init();
        }
        reserves.primary_future_bytes = kv_plan.required_bytes +
            vision::SCRATCH_RESERVATION - resident_workspace + (256 + 512) * mib;
        reserves.cold_future_bytes = 512 * mib;
        reserves.cold_runtime_reservation_bytes = 2048 * mib;
        reserves.max_chunk_tokens = 1024;
        // The image gate retains one request through preprocessing and serving.
        // These are named headroom reservations; admission also accounts for
        // exact selected storage, copy growth, and shared physical host RAM.
        reserves.host_request_bytes = 4096 * mib;
        reserves.host_loader_overhead_bytes = 1024 * mib;
        reserves.host_runtime_bytes = 512 * mib;
        vision::ImageAdmissionReport report;
        const bool admitted = vision::check_deepseek4_image_admission(
            w_, moe_placement_, hybrid_cfg, backend_, expert_backend_, reserves, report, err);
        std::fprintf(stderr,
            "[deepseek4] image memory admission: primary required/free=%.3f/%.3f GiB "
            "cold required/free=%.3f/%.3f GiB host+UMA required/available=%.3f/%.3f GiB "
            "cold activation estimate/reservation=%.3f/%.3f GiB result=%s\n",
            gib(report.primary_required_bytes), gib(report.primary_free_bytes),
            gib(report.cold_required_bytes), gib(report.cold_free_bytes),
            gib(report.host_required_bytes), gib(report.host_available_bytes),
            gib(report.cold_activation_estimate_bytes), gib(report.cold_runtime_reservation_bytes),
            admitted ? "admitted" : err.c_str());
        if (!admitted) return fail_hybrid_init();
        image_reserves_ = reserves;
#else
        return fail_hybrid_init();
#endif
    }
    if (!build_deepseek4_moe_hybrid_storage_from_file_with_mmap(
            cfg_.model_path, backend_, w_, moe_placement_, &hybrid_cfg,
            *hybrid, &err, expert_backend_)) {
        std::fprintf(stderr, "[deepseek4] failed to build hybrid expert storage: %s\n", err.c_str());
        return fail_hybrid_init();
    }
    // Keep host spill active while registering mixed/LUT-VQ companion slabs so
    // variable-length LUT-VQ code slabs (~114 GiB) follow the same carve + locked
    // host-memory admission policy as the expert scale tensors.
    if (same_runtime_tp && has_mix_experts &&
        !register_deepseek4_moe_hybrid_mix_tables(
            cfg_.model_path, w_, *hybrid, &err)) {
        std::fprintf(stderr,
                     "[deepseek4] failed to register hybrid mixed experts: %s\n",
                     err.c_str());
        return fail_hybrid_init();
    }
    // Only the expert stacks (and their companion slabs) go to host memory;
    // everything allocated later stays in the carve.
    host_spill_guard.reset();
    if (const size_t spilled = ggml_backend_cuda_host_spill_bytes(host_spill_gpu)) {
        std::fprintf(stderr, "[deepseek4] device %d: %.2f GiB of secondary experts in locked host memory\n",
                     host_spill_gpu, spilled / 1073741824.0);
    }

    // The physical placement is shared by both phases. Decode may own only a
    // subset so its fast main branch does not outrun and then wait on the peer;
    // prefill continues to consume every resident expert.
    if (!moe_decode_placement_.empty()) {
        if (!moe_decode_placement_.matches(
                w_.n_layer, w_.n_expert, w_.n_expert_used)) {
            std::fprintf(stderr,
                         "[deepseek4] decode placement dimensions are invalid\n");
            return fail_hybrid_init();
        }
        for (int il = 0; il < w_.n_layer; ++il) {
            MoeHybridLayerStorage & layer = hybrid->layers[(size_t) il];
            layer.decode_hot_local_by_global.assign(
                (size_t) w_.n_expert, -1);
            layer.decode_cold_local_by_global.assign(
                (size_t) w_.n_expert, -1);
            std::vector<uint8_t> decode_hot((size_t) w_.n_expert, 0);
            for (int32_t expert :
                    moe_decode_placement_.hot_expert_ids[(size_t) il]) {
                if (expert < 0 || expert >= w_.n_expert ||
                    layer.hot_local_by_global[(size_t) expert] < 0) {
                    std::fprintf(stderr,
                                 "[deepseek4] decode owner expert %d in layer "
                                 "%d is not resident\n",
                                 (int) expert, il);
                    return fail_hybrid_init();
                }
                decode_hot[(size_t) expert] = 1;
            }
            for (int expert = 0; expert < w_.n_expert; ++expert) {
                const int32_t hot =
                    layer.hot_local_by_global[(size_t) expert];
                const int32_t cold =
                    layer.cold_local_by_global[(size_t) expert];
                if (decode_hot[(size_t) expert]) {
                    layer.decode_hot_local_by_global[(size_t) expert] = hot;
                } else if (cold >= 0) {
                    layer.decode_cold_local_by_global[(size_t) expert] = cold;
                } else if (hot >= 0) {
                    // A resident-only expert cannot move to the secondary
                    // owner, so retain it on the primary during decode.
                    layer.decode_hot_local_by_global[(size_t) expert] = hot;
                } else {
                    std::fprintf(stderr,
                                 "[deepseek4] decode expert %d in layer %d "
                                 "has no resident owner\n",
                                 expert, il);
                    return fail_hybrid_init();
                }
            }
        }
    }

    if (env_flag_enabled("LUCE_DS4_DECODE_ALL_COLD")) {
        for (int il = 0; il < w_.n_layer; ++il) {
            MoeHybridLayerStorage & layer = hybrid->layers[(size_t) il];
            if (layer.cold_local_by_global.size() !=
                (size_t) w_.n_expert ||
                std::any_of(layer.cold_local_by_global.begin(),
                            layer.cold_local_by_global.end(),
                            [](int32_t local) { return local < 0; })) {
                std::fprintf(stderr,
                             "[deepseek4] decode-all-cold requires a full "
                             "secondary expert stack (layer=%d)\n", il);
                return fail_hybrid_init();
            }
            layer.decode_hot_local_by_global.assign(
                (size_t) w_.n_expert, -1);
            layer.decode_cold_local_by_global =
                layer.cold_local_by_global;
        }
        std::fprintf(stderr,
                     "[deepseek4] speculative verifier routes all experts "
                     "to the duplicated secondary stack\n");
    }
    if (hybrid->has_mmap() && hybrid->streams_cold_experts()) {
        const size_t max_expert_bytes = ds4_largest_expert_bytes(*hybrid);
        if (max_expert_bytes == 0) {
            std::fprintf(stderr, "[deepseek4] failed to compute streaming expert size\n");
            return fail_hybrid_init();
        }
        if (!stream_engine_.init(backend_, max_expert_bytes, &err)) {
            std::fprintf(stderr, "[deepseek4] failed to init cold-expert stream engine: %s\n",
                         err.c_str());
            return fail_hybrid_init();
        }
        std::fprintf(stderr,
                     "[deepseek4] cold-expert stream engine ready: pinned=%.1f MiB scratch=%.1f MiB\n",
                     stream_engine_.pinned_bytes() / 1024.0 / 1024.0,
                     stream_engine_.scratch_bytes() / 1024.0 / 1024.0);
        hybrid->stream_engine = &stream_engine_;

        // The device cache for streamed experts is sized last, after every
        // other allocation (init_streamed_expert_tier).
        stream_cache_device_ = inprocess_tp && tp.secondary_backend == local_kind
            ? tp.secondary_gpu : cfg_.device.gpu;
    }

    if (cluster_ && ds4_cluster_dense_mode(*cluster_)) {
        for (MoeHybridLayerStorage & layer : hybrid->layers) layer.skip_unowned_routes = true;
    }
    moe_hybrid_ = std::move(hybrid);
    w_.moe_hybrid = true;
    // 2K long-context prefill chunks are qualified on the R9700 (gfx1201)
    // target with Strix Halo (gfx1151) cold experts; other placements keep
    // the 1K guard against a fragmented attention-arena replacement.
    hybrid_long_context_chunk_ =
        tp.secondary_gpu != cfg_.device.gpu &&
                is_gfx_device(cfg_.device.gpu, "gfx1201") &&
                is_gfx_device(tp.secondary_gpu, "gfx1151")
            ? kDs4QualifiedLongContextChunk
            : kDs4DefaultLongContextChunk;
    int total_cold = 0, total_streamed = 0;
    for (const MoeHybridLayerStorage & layer : moe_hybrid_->layers) {
        total_streamed += layer.n_streamed;
        if (layer.down_cold || layer.gate_up_cold) total_cold += (int) layer.cold_expert_ids.size();
    }
    const char * cold_backend =
        moe_hybrid_->cold_backend_kind == MoeHybridColdBackend::Gpu  ? "gpu"
        : moe_hybrid_->cold_backend_kind == MoeHybridColdBackend::None ? "none"
                                                                       : "cpu";
    std::fprintf(stderr, "[deepseek4] hybrid experts ready: hot=%d cold=%d streamed=%d cold_backend=%s\n",
                 moe_placement_.total_hot, total_cold, total_streamed, cold_backend);
    return true;
}

// Dense-owner mode (--cluster-dense-rank 0), expert-only rank: one GPU holds
// this rank's whole expert share (owned + replicated) through the cluster
// shard loader, with cold owner None. No uniform hot set, no full-model or
// mixed-precision reload, no second owner and no three-tier ownership.
bool DeepSeek4Backend::init_expert_only_shard() {
    std::string err;
    const char * hotness_env = std::getenv("LUCE_DS4_HOTNESS_CSV");
    const std::string hotness_csv = hotness_env ? hotness_env : "";
    if (!ds4_cluster_build_placement(*cluster_->cfg, w_,
                                     hotness_csv.empty() ? nullptr : &hotness_csv,
                                     *cluster_, &err)) {
        std::fprintf(stderr, "[deepseek4-cluster] placement failed: %s\n", err.c_str());
        return false;
    }
    // The share must fit in what this GPU's allocations can take now, net
    // of the dense weights already loaded (ggml_backend_cuda_get_device_room:
    // on an integrated GPU its own VRAM left plus the RAM available, as
    // check_device_headroom measures it, not the runtime's total), less the
    // KV cache, the warm-up, the device headroom and the vision reserve the
    // single-box budget charges.
    const int max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192;
    Ds4HybridBudgetInfo budget;
    Ds4ExpertMemoryInfo share;
    size_t room = 0, total = 0;
    ggml_backend_cuda_get_device_room(cfg_.device.gpu, &room, &total);
    if (total == 0 || !compute_ds4_expert_memory_info(w_, &cluster_->rank_placement, share, &err)) {
        std::fprintf(stderr, "[deepseek4-cluster] expert-only rank %d: cannot size its expert "
                     "share: %s\n", cluster_->rank(),
                     total == 0 ? "could not query GPU memory" : err.c_str());
        return false;
    }
    budget.kv_bytes = estimate_ds4_cache_bytes(w_, max_ctx);
    budget.safety_bytes = std::max<uint64_t>(budget.safety_bytes, ds4_device_headroom_bytes(cfg_.device.gpu));
    const uint64_t retained_workspace = vision_ &&
        (vision::detail::hip_bias_launches(backend_) || vision::detail::hip_av_launches(backend_))
        ? vision::detail::hip_bias_workspace(backend_) : 0;
    budget.expert_budget = vision::remaining_expert_budget(
        room, /*core=*/0, budget.kv_bytes, budget.warm_bytes, budget.safety_bytes,
        vision_ ? vision::SCRATCH_RESERVATION : 0, retained_workspace);
    const uint64_t cap_bytes = expert_budget_bytes_from_env();
    if (cap_bytes > 0 && cap_bytes < budget.expert_budget) budget.expert_budget = cap_bytes;
    if (share.hot_bytes > budget.expert_budget) {
        std::fprintf(stderr, "[deepseek4-cluster] expert-only rank %d: its %d experts need %.2f GiB "
                     "on device %d, %.2f GiB are available (%.2f GiB room after the dense weights, "
                     "less a %d-token KV cache of %.2f GiB, %.2f GiB warm-up and %.2f GiB headroom%s)%s; "
                     "give this rank fewer experts or lower --max-ctx\n",
                     cluster_->rank(), share.total_hot, gib(share.hot_bytes), cfg_.device.gpu,
                     gib(budget.expert_budget), gib(room), max_ctx, gib(budget.kv_bytes),
                     gib(budget.warm_bytes), gib(budget.safety_bytes),
                     vision_ ? " and the vision reserve" : "",
                     cap_bytes > 0 && cap_bytes == budget.expert_budget ? ", capped by LUCE_EXPERT_BUDGET_MB" : "");
        return false;
    }
    w_.mixed_mmq_policy = gfx1151_mix_mmq_prefill_policy(cfg_.device.gpu, cfg_.prefill_mode);
    auto hybrid = std::make_shared<MoeHybridStorage>();
    if (!ds4_cluster_init_experts(cfg_.model_path, backend_, w_, *cluster_, *hybrid, &err)) {
        std::fprintf(stderr, "[deepseek4-cluster] expert-only rank %d: expert shard load failed: "
                     "%s\n", cluster_->rank(), err.c_str());
        return false;
    }
    for (MoeHybridLayerStorage & layer : hybrid->layers) layer.skip_unowned_routes = true;
    moe_hybrid_ = std::move(hybrid);
    w_.moe_hybrid = true;
    // The 1K guard protects a target's attention arena, which this rank
    // never builds; rank 0's value then sets the agreed chunk.
    hybrid_long_context_chunk_ = kDs4QualifiedLongContextChunk;
    return true;
}

// Reinstate with the expert tier kept: loads what lives on the target (dense
// weights, the vision encoder, the hot expert stacks) on the placement fixed at
// first load, and reattaches the streaming engine. The cold stacks, their host
// spill and the streamed expert cache never left the expert device. unpark()
// rebuilds the rest (routing tables, Engram, the cache, the drafter) as after
// any reload.
bool DeepSeek4Backend::reload_target_beside_expert_tier() {
    Ds4StageClock clock;
    TargetLoadPlan plan;
    plan.skip_expert_tensors = true;
    plan.load_ds4_image_bias = !cfg_.mmproj_path.empty();
    if (!load_deepseek4_gguf_partial(cfg_.model_path, backend_, plan, w_)) {
        std::fprintf(stderr, "[deepseek4] reinstate: dense weights failed to load: %s (%s)\n",
                     cfg_.model_path.c_str(), luce_last_error());
        return false;
    }
    clock.lap("dense");
    if (!load_vision()) return false;
    clock.lap("vision");
    MoeHybridStorage & hybrid = *moe_hybrid_;
    std::string err;
    if (!rematerialize_deepseek4_moe_hybrid_hot_experts(cfg_.model_path, backend_, w_, hybrid, &err)) {
        std::fprintf(stderr, "[deepseek4] reinstate: hot experts failed to load: %s\n", err.c_str());
        return false;
    }
    clock.lap("hot experts");
    // The registry puts each decode table on the device that owns its tensor,
    // and takes the current device for a tensor in host memory: the cold stacks
    // spilled to locked memory belong to the expert device, but the hot-stack
    // upload left the target current. An expert device in the other runtime
    // has no tables here (the first load registers none for it either).
    if (expert_gpu_same_runtime_) {
        int prev_device = -1;
        if (cudaGetDevice(&prev_device) != cudaSuccess || cudaSetDevice(expert_gpu_) != cudaSuccess) {
            std::fprintf(stderr, "[deepseek4] reinstate: cannot select expert device %d\n", expert_gpu_);
            return false;
        }
        const bool tables = register_deepseek4_moe_hybrid_mix_tables(
            cfg_.model_path, w_, hybrid, &err, /*register_cold=*/false);
        (void) cudaSetDevice(prev_device);
        if (!tables) {
            std::fprintf(stderr, "[deepseek4] reinstate: expert decode tables failed: %s\n", err.c_str());
            return false;
        }
    }
    clock.lap("decode tables");
    if (hybrid.has_mmap() && hybrid.streams_cold_experts()) {
        if (!stream_engine_.init(backend_, ds4_largest_expert_bytes(hybrid), &err)) {
            std::fprintf(stderr, "[deepseek4] reinstate: cold-expert stream engine failed: %s\n", err.c_str());
            return false;
        }
        hybrid.stream_engine = &stream_engine_;
    }
    clock.lap("stream engine");
    w_.moe_hybrid = true;
    w_.mixed_mmq_policy = hybrid.mixed_mmq_policy;
    std::fprintf(stderr, "[deepseek4] target reload stages (s): %s\n", clock.line.c_str());
    return true;
}

void DeepSeek4Backend::print_ready_banner() const {
    std::printf("[deepseek4-daemon] ready layers=%d ctx=%d experts=%d/%d\n",
                w_.n_layer,
                cfg_.paged_attention ? (int)paged_cache_.plan.max_ctx
                                     : cache_.max_ctx,
                w_.n_expert_used, w_.n_expert);
    if (image_capable_) std::printf("[deepseek4] image input ready mmproj=%s\n", cfg_.mmproj_path.c_str());
    std::fflush(stdout);
}

// Frees the target model's device state: cache, weights, expert tiers and
// their backends. Prefix snapshots live in system memory; a park drops them,
// a release for model switching keeps them (the cache geometry they need is
// configured, not derived from the expert placement a reload recomputes).
// With `keep_expert_tier` the expert device keeps its tier: the cold stacks
// with their locked host spill, the streamed expert cache, the expert maps and
// the file mapping they read, and the placement all of them were sized for.
void DeepSeek4Backend::release_target_state(bool keep_snapshots, bool keep_expert_tier) {
    maybe_save_routing_stats();
    if (!keep_snapshots) {
        for (int i = 0; i < PREFIX_SLOTS; ++i) {
            snapshot_free(i);
            snapshot_drop_displaced(i);
        }
    }
    last_logits_.clear();
    last_logits_pos_ = -1;
    free_deepseek4_cache(cache_); live_tokens_.clear(); live_tokens_valid_ = false; live_source_gen_ = 0; live_source_pos_ = 0;
    expert_runtime_.reset();
    if (!keep_expert_tier) expert_cache_.destroy();
    stream_engine_.destroy();
    if (keep_expert_tier) {
        moe_hybrid_->stream_engine = nullptr;
        moe_hybrid_->release_hot_experts();
    } else {
        moe_hybrid_.reset();
        if (expert_backend_) {
            ggml_backend_free(expert_backend_);
            expert_backend_ = nullptr;
        }
        moe_placement_ = {};
        moe_decode_placement_ = {};
    }
    release_vision();
    free_deepseek4_weights(w_);
    parked_ = true;
}

// ── Residency (model switching) ─────────────────────────────────────────
// One request at a time (no paged serving). With its experts split between
// the target and an expert device (R9700 + Strix Halo), a release of the
// target keeps the expert tier where it is, so a reinstate uploads only the
// target's part; a release that names the expert device frees everything.
// The prefix snapshots stay in system memory either way.

bool DeepSeek4Backend::expert_tier_keepable() const {
    // A cluster rank's placement is agreed with its peers at load.
    if (!moe_hybrid_ || !expert_backend_ || cluster_) return false;
    const MoeHybridStorage & hybrid = *moe_hybrid_;
    return expert_gpu_ >= 0 && expert_gpu_ != cfg_.device.gpu &&
           hybrid.cold_backend == expert_backend_ &&
           hybrid.cold_backend_kind == MoeHybridColdBackend::Gpu &&
           hybrid.materialized_cold_experts && hybrid.materialized_hot_experts && hybrid.has_mmap() &&
           (stream_cache_device_ < 0 || stream_cache_device_ == expert_gpu_);
}

// The expert tier's buffers: the cold stacks (with their locked host spill) and
// the streamed expert cache.
size_t DeepSeek4Backend::expert_tier_bytes() const {
    if (!moe_hybrid_) return 0;
    size_t bytes = 0;
    for (const MoeHybridLayerStorage & layer : moe_hybrid_->layers) {
        if (layer.cold_buf) bytes += ggml_backend_buffer_get_size(layer.cold_buf);
    }
    if (expert_cache_.ready()) bytes += (size_t) expert_cache_.n_slots() * expert_cache_.slot_bytes();
    if (moe_hybrid_->cold_lora) bytes += moe_hybrid_->cold_lora->buffer_bytes();
    return bytes;
}

ModelBackend::Residency DeepSeek4Backend::residency() const {
    Residency r;
    auto add = [&r](int gpu) {
        if (gpu >= 0 && std::find(r.gpus.begin(), r.gpus.end(), gpu) == r.gpus.end()) r.gpus.push_back(gpu);
    };
    add(cfg_.device.gpu);
    add(stream_cache_device_);
    // The expert, drafter and vision devices, kept through a release: a
    // reinstate takes them back, so peers must free them first.
    for (int gpu : used_gpus_) add(gpu);
    const bool keepable = expert_tier_keepable();
    if (cfg_.paged_attention) {
        r.reason = "deepseek4: needs --max-concurrency 1 (paged serving does not release)";
    } else if (!backend_) {
        r.reason = "deepseek4: not loaded";
    } else {
        r.supported = true;
        if (keepable) r.keepable.push_back(expert_gpu_);
    }
    const bool kept = released_ && expert_tier_kept();
    for (int gpu : r.gpus) {
        if (released_ && !(kept && gpu == expert_gpu_)) r.released.push_back(gpu);
    }
    r.bytes.assign(r.gpus.size(), 0);
    if (!released_) {
        const MemoryReport m = memory_report();
        if (!m.cache.host) {
            r.bytes[0] = m.cache.kv_bytes + m.cache.recurrent_bytes + m.cache.other_bytes;
        }
        if (!parked_ && w_.lora) {
            r.bytes[0] += w_.lora->buffer_bytes();
        }
    }
    if (keepable && (!released_ || kept)) {
        const size_t i = (size_t) (std::find(r.gpus.begin(), r.gpus.end(), expert_gpu_) - r.gpus.begin());
        r.bytes[i] += expert_tier_bytes();
    }
    return r;
}

void DeepSeek4Backend::release_device_thread_scratch(bool keep_expert_tier) {
    dspark_release_thread_caches();
    auto release_gpu = [](int gpu) {
        if (gpu < 0) return;
        luce_copy_stream_release_device(gpu);
#ifdef LUCE_HAVE_GPU_SAMPLER
        geometric_sampler_release_device(gpu);
#endif
    };
    release_gpu(cfg_.device.gpu);
    for (int gpu : used_gpus_) {
        if (gpu == cfg_.device.gpu) continue;
        if (keep_expert_tier && gpu == expert_gpu_) continue;
        release_gpu(gpu);
    }
}

bool DeepSeek4Backend::release_gpus(const std::vector<int> & gpus, std::string & error) {
    const Residency r = residency();
    if (!r.supported) {
        error = r.reason;
        return false;
    }
    auto named = [&](int gpu) { return gpus.empty() || std::find(gpus.begin(), gpus.end(), gpu) != gpus.end(); };
    const bool keepable = expert_tier_keepable();
    const bool tier_named = keepable && named(expert_gpu_);
    bool target_named = false;
    for (int gpu : r.gpus) {
        if ((!keepable || gpu != expert_gpu_) && named(gpu)) target_named = true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto seconds = [&t0] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    // A release only reduces what is held: everything, then the expert tier,
    // then nothing. GPUs the model holds nothing on are a no-op.
    if (released_) {
        if (!expert_tier_kept() || !tier_named) return true;
        ggml_backend_synchronize(expert_backend_);
        release_device_thread_scratch(/*keep_expert_tier=*/false);
        release_target_state(/*keep_snapshots=*/true);
        ggml_backend_cuda_release_device(backend_);
        std::printf("[residency] deepseek4 released its expert tier in %.2f s\n", seconds());
        std::fflush(stdout);
        return true;
    }
    if (!target_named && !tier_named) return true;
    ggml_backend_synchronize(backend_);
    if (expert_backend_) ggml_backend_synchronize(expert_backend_);
    const bool keep_tier = keepable && !tier_named && !parked_;
    release_device_thread_scratch(keep_tier);
    if (spec_drafter_) release_spec_drafter(/*mark_parked=*/true);
    if (pflash_drafter_loaded_) release_pflash_drafter();
    if (!parked_) release_target_state(/*keep_snapshots=*/true, keep_tier);
    if (keep_tier) {
        // Trim the kept expert tier's pool without tearing down its device state.
        ds4_trim_device_pools(backend_, moe_hybrid_.get());
    }
    ggml_backend_cuda_release_device(backend_);
    released_ = true;
    std::printf("[residency] deepseek4 released %s in %.2f s\n",
                keep_tier ? "its target GPU, keeping the expert tier," : "its GPUs", seconds());
    std::fflush(stdout);
    return true;
}

bool DeepSeek4Backend::reinstate(std::string & error) {
    if (!released_) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const bool kept = expert_tier_kept();
    if (!unpark(ParkTarget::All)) {
        error = "deepseek4: reload failed";
        // unpark() may have restored the drafter or the target, or kept the
        // expert tier, before a later check failed: free all of it, so the
        // model holds nothing while released.
        release_device_thread_scratch(/*keep_expert_tier=*/false);
        if (spec_drafter_) release_spec_drafter(/*mark_parked=*/true);
        if (pflash_drafter_loaded_ || pflash_drafter_ctx_.backend) release_pflash_drafter();
        if (!parked_ || moe_hybrid_ || expert_backend_ || vision_) {
            release_target_state(/*keep_snapshots=*/true);
        }
        ggml_backend_cuda_release_device(backend_);
        return false;
    }
    released_ = false;
    std::printf("[residency] deepseek4 reinstated%s in %.2f s\n", kept ? " beside its expert tier" : "",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::fflush(stdout);
    return true;
}

bool DeepSeek4Backend::park(ParkTarget target) {
    const bool want_draft = park_target_includes_draft_model(target);
    const bool want_target_model = park_target_includes_target_model(target);

    if (want_draft && spec_drafter_) {
        release_spec_drafter(/*mark_parked=*/true);
        std::printf("[deepseek4] DSpark drafter parked (VRAM released)\n");
        std::fflush(stdout);
    }
    if (want_draft && pflash_drafter_loaded_) {
        release_pflash_drafter();
        std::printf("[deepseek4] PFlash drafter parked (VRAM released)\n");
        std::fflush(stdout);
    }
    if (!want_target_model || parked_) return true;
    if (cfg_.paged_attention) {
        std::fprintf(stderr,
            "[deepseek4] target park is unavailable while paged serving owns "
            "live graph and slot state\n");
        return false;
    }

    release_target_state(/*keep_snapshots=*/false);
    if (spec_drafter_) {
        std::printf("[deepseek4] target parked (target VRAM released; "
                    "DSpark drafter retained)\n");
    } else {
        std::printf("[deepseek4] target parked (target VRAM released)\n");
    }
    std::fflush(stdout);
    return true;
}

bool DeepSeek4Backend::unpark(ParkTarget target) {
    const bool want_draft = park_target_includes_draft_model(target);
    const bool want_target_model = park_target_includes_target_model(target);
    const bool tier_kept = expert_tier_kept();
    const ChunkPlan plan_before = chunk_plan();
    Ds4StageClock clock;

    auto unwind_target_unpark = [&](bool drop_cache, bool drop_runtime) {
        if (drop_cache) {
            free_deepseek4_cache(cache_);
            live_tokens_.clear();
            live_tokens_valid_ = false;
            live_source_gen_ = 0;
            live_source_pos_ = 0;
        }
        release_vision();
        free_deepseek4_weights(w_);
        if (drop_runtime) expert_runtime_.reset();
        expert_cache_.destroy();
        stream_engine_.destroy();
        moe_hybrid_.reset();
        if (expert_backend_) {
            ggml_backend_free(expert_backend_);
            expert_backend_ = nullptr;
        }
        moe_placement_ = {};
        moe_decode_placement_ = {};
    };

    if (want_target_model && parked_) {
        const bool loaded = load_model();
        clock.lap("model");
        if (!loaded || !apply_routing_adjustments() || !init_engram()) {
            std::fprintf(stderr, "[deepseek4] unpark: failed to restore target model\n");
            unwind_target_unpark(/*drop_cache=*/false, /*drop_runtime=*/false);
            return false;
        }

        clock.lap("routing+engram");
        const int max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192;
        if (!create_deepseek4_cache(backend_, w_, max_ctx, cache_)) {
            std::fprintf(stderr,
                         "[deepseek4] unpark: failed to recreate KV cache (ctx=%d)\n",
                         max_ctx);
            unwind_target_unpark(/*drop_cache=*/true, /*drop_runtime=*/false);
            return false;
        }

        if (env_flag_enabled("LUCE_DS4_MOE_TP") &&
            !init_moe_tensor_parallel()) {
            unwind_target_unpark(/*drop_cache=*/true, /*drop_runtime=*/true);
            return false;
        }

        parked_ = false;
        clock.lap("cache");
        std::printf("[deepseek4] target unparked (VRAM restored)\n");
        std::fflush(stdout);
    }
    if (!validate_prefill_mode()) {
        unwind_target_unpark(/*drop_cache=*/false, /*drop_runtime=*/false);
        return false;
    }

    if (want_draft && spec_drafter_parked_) {
        if (parked_) {
            std::fprintf(stderr,
                         "[deepseek4] unpark: restore target before DSpark drafter\n");
            return false;
        }
        if (!load_spec_drafter()) {
            std::fprintf(stderr, "[deepseek4] unpark: failed to restore DSpark drafter\n");
            return false;
        }
    }
    clock.lap("drafter");
    // A restored target sizes its streamed expert tier last again.
    if (moe_hybrid_ && !expert_cache_.ready() && !init_streamed_expert_tier()) return false;
    // The same post-load checks as init(): a restore that no longer fits fails.
    if (moe_hybrid_ && (!check_device_headroom(tier_kept) || !size_hybrid_prefill_chunk())) return false;
    if (!draft_swap_.host && !setup_draft_swap()) return false;
    if (!keep_cluster_chunk_plan(plan_before)) return false;
    cache_.prefill_mode = cfg_.prefill_mode;
    cache_.max_request_images = cfg_.max_request_images;
    clock.lap("checks");
    std::fprintf(stderr, "[deepseek4] unpark stages (s): %s\n", clock.line.c_str());
    return true;
}

int deepseek4_hybrid_prefill_chunk_tokens(
        int requested_chunk,
        int context_end,
        int current_cap,
        int long_context_default) {
    constexpr int long_context_begin = 4096;
    // LUCE_DS4_LONG_CONTEXT_CHUNK overrides the placement's default.
    static const int long_context_override = [] {
        const char * raw = std::getenv("LUCE_DS4_LONG_CONTEXT_CHUNK");
        if (!raw || !*raw) return 0;
        char * end = nullptr;
        const long parsed = std::strtol(raw, &end, 10);
        return end && end != raw && *end == '\0' && parsed > 0 &&
                       parsed <= DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS
            ? (int) parsed
            : 0;
    }();
    const int long_context_chunk = long_context_override > 0
        ? long_context_override
        : std::max(1, long_context_default);
    int bounded = std::max(1, requested_chunk);
    if (current_cap > 0) {
        bounded = std::min(bounded, current_cap);
    }
    return context_end > long_context_begin
        ? std::min(bounded, long_context_chunk)
        : bounded;
}

int deepseek4_hybrid_prefill_step_tokens(
        int configured_chunk,
        int position,
        int remaining_tokens) {
    // Late-context pressure bound: below this position full-width chunks
    // are used; at/above it chunks shrink to late_context_chunk. 32768 is
    // the conservative default (the 2K attention arena needs ~1.19 GiB at
    // ~80K and hits a fragmentation cliff on a 10.2 GB budget); operators
    // with more headroom may raise it (LUCE_DS4_LATE_CONTEXT_BEGIN).
    const int late_context_begin = deepseek4_late_context_begin();
    constexpr int late_context_chunk = 1024;
    if (remaining_tokens <= 0) return 0;

    int bounded = std::min(std::max(1, configured_chunk), remaining_tokens);
    // Lower-residency expert placements have enough primary VRAM to retain a
    // full 2K attention arena even at the context limit. Allow qualification
    // runs for those placements to bypass the conservative pressure bound.
    if (env_flag_enabled("LUCE_DS4_DISABLE_ADAPTIVE_PREFILL")) {
        return bounded;
    }
    // Stop exactly on the boundary so a non-aligned prefix or restored
    // snapshot cannot carry one oversized attention arena into the late
    // context region.
    if (position < late_context_begin &&
        position + bounded > late_context_begin) {
        return late_context_begin - position;
    }
    return position >= late_context_begin
        ? std::min(bounded, late_context_chunk)
        : bounded;
}
int DeepSeek4Backend::do_prefill(const std::vector<int32_t> & tokens,
                                  const DaemonIO & io,
                                  int kv_offset,
                                  int snap_slot,
                                  int snap_pos,
                                  const DeepSeek4ImagePrompt * images,
                                  int prefix_tokens,
                                  const std::vector<int> & restore_points) {
    // A cancelled or failed request returns before logging its counts: start
    // this one's from zero.
    reset_route_counts();
    // Image prompts capture DSpark features from their text chunks only: the
    // image graph takes no capture hooks (see the chunking below).
    const bool capture_spec = spec_enabled_ && spec_drafter_;
    const InferencePhase phase = deepseek4_roctx_prefill_phase(
        prefill_attention_mode_name(cache_.prefill_mode));
    const DeepSeek4RoctxPhaseScope roctx_phase(phase);
    const DeepSeek4RoctxRange roctx_range(
        "ds4.prefill",
        {phase, static_cast<int>(tokens.size()), 0, w_.n_layer, cfg_.device.gpu});
    // The native affine MMQ loader is a large-prefill optimization. DSpark's
    // fused verifier contains wider HC-expanded FP2 matmuls whose MMQ variant
    // is not yet qualified. Keep the opt-in active throughout prefill, then
    // disable it on every exit before speculative decode begins.
    AffineMmqPrefillScope affine_mmq_scope(
        spec_enabled_ && spec_drafter_ != nullptr);
    PackedFp3DecodeScope packed_fp3_decode_scope(
        spec_enabled_ && spec_drafter_ != nullptr);
    // The all-hot layer-range path supports causal chunked prefill. The
    // optimized graph snapshots the previous raw SWA window, attends over
    // that snapshot plus the current ubatch, and commits only the final SWA
    // tail. Learned compressor boundaries are emitted inside the same graph.
    //
    // Mixed hot/cold hybrid execution still has single-token HC semantics, so
    // retain the reference path there.  --chunk 1 is the explicit fallback.
    const int requested_chunk = cfg_.chunk > 0 ? cfg_.chunk : w_.n_swa;
    const int n_total = prefix_tokens > 0
        ? std::min(prefix_tokens, (int)tokens.size()) : (int)tokens.size();
    // A long prompt routes to most streamed experts: load them in bulk mode
    // (direct reads, recycled within half the slot pool) so the decode that
    // follows keeps its slots and the page cache.
    constexpr int kBulkPrefillTokens = 256;
    struct BulkLoads {
        MoeStreamedExpertCache * cache = nullptr;
        ~BulkLoads() { if (cache) cache->set_bulk(false); }
    } bulk_loads;
    if (expert_cache_.ready() && n_total >= kBulkPrefillTokens) {
        expert_cache_.set_bulk(true);
        bulk_loads.cache = &expert_cache_;
    }
    // Bound the layer-major graph to the topology validated by the prefill
    // kernels. Smaller tail chunks use the same scheduler or its reference
    // fallback.
    const int layer_major_cap = vision_
        ? std::min(1024, DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS)
        : DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS;
    // Mixed-owner prefill batches on the layer-range path, which mixes the
    // hyper-connections per token: sparse, or dense attention there. Dense
    // prefill through the host hybrid step stays token by token; batching it
    // would skip per-token HC post-mixing and corrupt the hidden state.
    // The expert-only rank of a dense-owner split has its experts split
    // across processes, as --expert-device splits rank 0's: it plans and runs
    // every chunk the way rank 0 does.
    const bool layer_range_hybrid =
        moe_hybrid_ && (expert_runtime_.compute || expert_backend_ ||
                        (cluster_ && moe_hybrid_->cold_backend_kind == MoeHybridColdBackend::None));
    const bool hybrid_batch_supported =
        !moe_hybrid_ || cache_.prefill_mode == PrefillAttentionMode::Sparse ||
        (cache_.prefill_mode == PrefillAttentionMode::Dense && layer_range_hybrid);
    const int base_chunk =
        !hybrid_batch_supported ||
        (cache_.prefill_mode == PrefillAttentionMode::Exact &&
         spec_drafter_ != nullptr)
        ? 1
        : std::max(1, std::min(requested_chunk,
                               layer_major_cap));
    const bool bound_hybrid_scratch =
        moe_hybrid_ && hybrid_batch_supported &&
        cache_.prefill_mode != PrefillAttentionMode::Exact;
    // With vision loaded, a text prompt that is one band runs it whole: only
    // long prompts' bands need the vision bound's memory.
    const bool short_prompt = !images && !cluster_ && hybrid_short_prompt_rows_ > 0 &&
        kv_offset + n_total <= hybrid_short_prompt_rows_ + w_.n_swa;
    const int chunk = bound_hybrid_scratch
        ? short_prompt
            ? hybrid_short_prompt_rows_
            : deepseek4_hybrid_prefill_chunk_tokens(
                  base_chunk, kv_offset + n_total,
                  hybrid_prefill_chunk_cap_, hybrid_long_context_chunk_)
        : base_chunk;
    if (chunk < base_chunk && !short_prompt) {
        hybrid_prefill_chunk_cap_ = hybrid_prefill_chunk_cap_ > 0
            ? std::min(hybrid_prefill_chunk_cap_, chunk)
            : chunk;
    }
    if (chunk < base_chunk && !short_prompt) {
        std::fprintf(stderr,
                     "[deepseek4] hybrid prefill scratch bound: "
                     "chunk %d->%d for context_end=%d (sticky)\n",
                     base_chunk, chunk, kv_offset + n_total);
    }
    int pos = kv_offset;
    const int image_capacity = std::min(1024,
        deepseek4_hybrid_prefill_chunk_tokens(layer_major_cap, kv_offset + n_total, 0,
                                              hybrid_long_context_chunk_));
    const bool save_snapshot =
        snap_slot >= 0 && snap_slot < PREFIX_SLOTS &&
        snap_pos > kv_offset && snap_pos <= kv_offset + n_total &&
        !(images && images->splits_image(uint64_t(snap_pos)));
    if (images) {
        if (images->splits_image(uint64_t(kv_offset)) ||
            !images->matches_suffix(tokens, size_t(kv_offset))) return -1;
        for (int offset = 0; offset < n_total;) {
            const int at = kv_offset + offset;
            const int proposed = deepseek4_hybrid_prefill_step_tokens(chunk, at, n_total - offset);
            const int count = vision::atomic_image_chunk(images->spans(), uint64_t(at),
                proposed, uint64_t(n_total - offset), image_capacity);
            bool has_images = false;
            std::string error;
            if (!count || !deepseek4_validate_image_batch(w_, cache_, moe_hybrid_.get(),
                    tokens.data() + offset, count, at, images->spans(), has_images, error)) {
                std::fprintf(stderr, "[deepseek4] image chunk admission failed: %s\n",
                             error.empty() ? "complete image exceeds configured chunk capacity" : error.c_str());
                return -1;
            }
            offset += count;
        }
    }
    // New sequence: clear the cache buffer so compressor state double-buffers
    // and compressed-KV rows start from zeros, exactly like a fresh server.
    // Without this, the first flush windows of a request pool over the
    // previous request's leftover state rows and outputs from the 2nd/3rd
    // request on can drift by a token or two.
    if (kv_offset == 0) {
        cache_has_images_ = images != nullptr;
        reset_deepseek4_cache(cache_);
        live_tokens_.clear();
        live_tokens_valid_ = (images == nullptr);
        live_source_gen_ = 0;
        live_source_pos_ = 0;
    } else if (images != nullptr || cache_has_images_) {
        if (images) cache_has_images_ = true;
        live_tokens_.clear();
        live_tokens_valid_ = false;
        live_source_gen_ = 0;
        live_source_pos_ = 0;
    }
    last_logits_.clear();
    last_logits_pos_ = -1;
    int spec_final_from = n_total;
    int spec_snap_from = n_total;
    int spec_snap_to = 0;
    int spec_old_rows_for_final = 0;
    if (capture_spec) {
        const int feat_row = spec_drafter_->n_target_layers * w_.n_embd;
        const int snap_tokens = save_snapshot ? snap_pos - kv_offset : n_total;
        spec_final_from = std::max(0, n_total - w_.n_swa);
        if (save_snapshot) {
            spec_snap_from = std::max(0, snap_tokens - w_.n_swa);
            spec_snap_to = snap_tokens;
        }
        if (kv_offset == 0 || feat_row <= 0 ||
            spec_feat_window_.size() % (size_t) feat_row != 0) {
            spec_feat_window_.clear();
        } else {
            // Preserve enough restored rows for both the requested checkpoint
            // and the final prompt tail. The live vector is trimmed after
            // prefill; the snapshot copy is independently trimmed at save.
            const size_t old_rows = spec_feat_window_.size() / (size_t) feat_row;
            spec_old_rows_for_final = std::max(0, w_.n_swa - n_total);
            const int old_rows_for_snap = save_snapshot
                ? std::max(0, w_.n_swa - snap_tokens) : 0;
            const size_t keep_rows = std::min(
                old_rows,
                (size_t) std::max(spec_old_rows_for_final,
                                  old_rows_for_snap));
            if (old_rows > keep_rows) {
                const size_t drop_floats = (old_rows - keep_rows) * (size_t) feat_row;
                const size_t keep_floats = keep_rows * (size_t) feat_row;
                std::memmove(spec_feat_window_.data(),
                             spec_feat_window_.data() + drop_floats,
                             keep_floats * sizeof(float));
                spec_feat_window_.resize(keep_floats);
            }
        }
    }
    const bool timing = env_flag_enabled("LUCE_DS4_TIMING");
    const auto phase_t0 = Clock::now();
    DeepSeek4StepTelemetry tel_acc;
    int steps = 0;
    bool capture_band_scratch_released = false;

    bool snapshot_saved = false;
    bool late_context_chunk_logged = false;
    const int late_begin = deepseek4_late_context_begin();
    const int early_chunk = (!short_prompt && !images && !cluster_ &&
                             bound_hybrid_scratch &&
                             hybrid_early_context_chunk_cap_ > chunk)
        ? deepseek4_hybrid_prefill_chunk_tokens(
              base_chunk, kv_offset + n_total,
              hybrid_early_context_chunk_cap_, hybrid_long_context_chunk_)
        : chunk;
    // Decoder SWA bounded replay (bounded_replay_cut). Prompts that save a
    // snapshot before their end, or whose unsplit SWA tail exceeds the fitted
    // end-position memory cap, keep the standard chunked path.
    const int replay_cut = bounded_replay_cut();  // the last layer every prompt row runs
    const int replay_from = n_total - w_.n_swa;  // prompt index of the first replay row
    if (env_flag_enabled("LUCE_DS41_DECODER_BOUNDED_REPLAY")) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            std::fprintf(stderr, "[deepseek4] decoder bounded replay requested: cut=%d n_swa=%d n_layer=%d\n",
                         replay_cut, w_.n_swa, w_.n_layer);
        }
    }
    const int replay_tail_rows = n_total - replay_from;
    const int replay_tail_cap = bound_hybrid_scratch
        ? ((kv_offset + n_total <= late_begin) ? early_chunk : chunk)
        : DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS;
    const std::string residual_dump_path = deepseek4_residual_dump_path();
    const bool want_residual_dump = !residual_dump_path.empty();
    const bool replay = !want_residual_dump &&
        bounded_replay_runs(images != nullptr || prefill_replay_off_) &&
        replay_from >= DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS &&
        replay_tail_rows <= replay_tail_cap &&
        !(save_snapshot && snap_pos < kv_offset + n_total);
    DeepSeek4LayerMajorTail replay_tail;
    struct ReplayFloorReset {
        DeepSeek4Cache * cache = nullptr;
        ~ReplayFloorReset() {
            if (cache) for (DeepSeek4LayerCache & lc : cache->layers) lc.swa_floor = 0;
        }
    } replay_floor_reset;
    if (replay) {
        replay_floor_reset.cache = &cache_;
        std::fprintf(stderr,
                     "[deepseek4] decoder bounded replay: %d rows through layers 0-%d, "
                     "last %d through all %d (floor=%d)\n",
                     replay_from, replay_cut, n_total - replay_from, w_.n_layer,
                     kv_offset + replay_from);
    }
    // The size of the chunk at prompt offset i (position pos): the scratch
    // bound, then every boundary a snapshot, a restore or a DSpark capture
    // needs.
    const auto plan_chunk = [&](int i, int pos, bool snapshot_saved) {
        const int chunk_for_pos = pos < late_begin ? early_chunk : chunk;
        int n_tok = bound_hybrid_scratch
            ? deepseek4_hybrid_prefill_step_tokens(chunk_for_pos, pos, n_total - i)
            : std::min(chunk_for_pos, n_total - i);
        // Hard early/late memory boundary: never allow an early-sized chunk to
        // cross late_begin even when LUCE_DS4_DISABLE_ADAPTIVE_PREFILL=1.
        if (bound_hybrid_scratch && early_chunk > chunk &&
            pos < late_begin && pos + n_tok > late_begin) {
            n_tok = late_begin - pos;
        }
        // Keep the final heterogeneous band large enough for expert-major
        // execution. A tiny (<512) remainder falls back to grouped
        // mul_mat_id; the qualified affine MMQ path is deliberately disabled
        // there and a full 256-expert duplicate stack makes that tail far more
        // expensive than slightly rebalancing the preceding chunk.
        const int tail_tokens = n_total - (i + n_tok);
        if (moe_hybrid_ && capture_spec && !replay &&
            tail_tokens > 0 && tail_tokens < 512 &&
            n_tok >= 1024 - tail_tokens) {
            n_tok -= 512 - tail_tokens;
        }
        // A snapshot must represent an exact token boundary. Split a batched
        // prefill chunk when the requested boundary falls inside it.
        if (save_snapshot && !snapshot_saved &&
            snap_pos > pos && snap_pos < pos + n_tok) {
            n_tok = snap_pos - pos;
        }
        // A batched chunk's numerics depend on where it starts. Start one at
        // every position a later request may restore from, so the chunks after
        // a restore are exactly the ones a cold prefill of the prompt runs.
        n_tok = kv_offset > 0 && i == 0
            ? restored_prefill_first_tokens(pos, n_tok, restore_points)
            : restore_safe_prefill_tokens(pos, n_tok, restore_points);
        // The replay rows start a chunk of their own.
        if (replay && i < replay_from && i + n_tok > replay_from) {
            n_tok = replay_from - i;
        }
        if (capture_spec) {
            const bool batch_final_capture =
                supports_batched_spec_feature_capture(
                    w_.moe_hybrid, cache_.prefill_mode, n_tok);
            n_tok = capture_safe_prefill_tokens(
                i, n_tok, spec_final_from, batch_final_capture,
                save_snapshot && !snapshot_saved,
                spec_snap_from, spec_snap_to);
        }
        // The replay rows run as one batch: a split could leave a piece too
        // small for the batched attention that models the floor.
        if (replay && i >= replay_from) n_tok = n_total - i;

        return n_tok;
    };
    // A chunk that needs no logits and no DSpark capture only moves the
    // prompt forward: consecutive ones run as one whole-prompt layer-major
    // pass (deepseek4_prefill_layer_major), which reads each streamed expert
    // once instead of once per chunk.
    const bool layer_major_prompt =
        layer_range_hybrid && !images && cache_.prefill_mode == PrefillAttentionMode::Dense;
    const auto plain_chunk = [&](int i, int n_tok, bool snapshot_saved) {
        const bool at_snap = save_snapshot && !snapshot_saved && kv_offset + i + n_tok >= snap_pos;
        const bool capture = capture_spec &&
            (i + n_tok > spec_final_from ||
             (!snapshot_saved && i < spec_snap_to && i + n_tok > spec_snap_from));
        return n_tok >= DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS && i + n_tok < n_total && !at_snap && !capture;
    };
    // The bands of a pass that a pass sized to the device left for the next.
    std::vector<int> pass_rest;
    // Cluster: only rank 0 sees a client cancel, and every chunk is
    // collective, so the prompt is read to the end; the cancel reaches the
    // other ranks in the first Decision or the seed flags, as in decode.
    const bool whole_prompt = cluster_ != nullptr;
    for (int i = 0; i < n_total;) {
        if (!whole_prompt && io.is_cancelled()) return pos;

        if (layer_major_prompt) {
            std::vector<int> bands;
            bands.swap(pass_rest);
            const bool rest = !bands.empty();
            int span = 0;
            for (int n : bands) span += n;
            while (!rest && i + span < n_total) {
                const int n = plan_chunk(i + span, pos + span, snapshot_saved);
                if (!plain_chunk(i + span, n, snapshot_saved)) break;
                if (!bands.empty() && span + n > DS4_LAYER_MAJOR_PROMPT_SPAN) break;
                bands.push_back(n);
                span += n;
            }
            // Two bands or more run layer-major, as does one with the replay
            // tail or one split off a pass that ran layer-major.
            const bool layer_major = bands.size() >= 2 || (!bands.empty() && (replay || rest));
            // A pass whose residual does not fit on the device runs with it on
            // the host and without the pipeline, much slower, and later passes
            // find less free memory than the first. Run the leading bands that
            // fit, and the rest as the next pass: a split never changes which
            // bands run layer-major, or how. Cluster ranks plan their passes
            // alike, so they keep whole passes; a dense-owner split takes
            // rank 0's count, as rank 1 holds no residual.
            const bool cluster_ranks = cache_.cluster_rt && cache_.cluster_rt->size() > 1;
            const bool dense_split = cluster_ranks && ds4_cluster_dense_mode(*cache_.cluster_rt);
            if (layer_major && bands.size() > 2 && (!cluster_ranks || dense_split)) {
                const int tail_if_last = replay && i + span == replay_from &&
                    n_total - replay_from >= DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS ? n_total - replay_from : 0;
                int run = deepseek4_layer_major_pass_bands(
                    bands, tail_if_last, deepseek4_layer_major_device_rows(cfg_.device.gpu, w_));
                if (dense_split) {
                    std::vector<int32_t> runs;
                    std::string err;
                    if (!ds4_cluster_allgather_i32(*cache_.cluster_rt, backend_, run, runs, &err)) {
                        std::fprintf(stderr, "[deepseek4-cluster] pass agreement failed: %s\n", err.c_str());
                        return -1;
                    }
                    run = runs[0];
                }
                pass_rest.assign(bands.begin() + run, bands.end());
                bands.resize((size_t) run);
                for (int n : pass_rest) span -= n;
            }
            // The replay rows ride along as the pass's last band for layers
            // [0, cut]; the chunk below then runs only the layers past it.
            const bool with_tail = replay && !bands.empty() &&
                i + span == replay_from && n_total - replay_from >= DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS;
            const int tail_rows = with_tail ? n_total - replay_from : 0;
            // The tail joins the last band when it fits the fitted cap at the
            // merged end position (one weight read per layer for both), else
            // it is a band of its own. Guard bands.back() strictly under with_tail.
            bool tail_merged = false;
            if (with_tail) {
                const int last_band_start = pos + span - bands.back();
                const int last_band_cap = bound_hybrid_scratch
                    ? ((last_band_start + bands.back() + tail_rows <= late_begin) ? early_chunk : chunk)
                    : DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS;
                tail_merged =
                    bands.back() + tail_rows <= last_band_cap &&
                    bands.back() + tail_rows <= DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS;
            }
            if (tail_merged) bands.back() += tail_rows;
            else if (with_tail) bands.push_back(tail_rows);
            if (layer_major) {
                const int pass_rows = span + tail_rows;
                std::vector<float> embed((size_t) w_.n_embd * (size_t) pass_rows);
                if (!w_.embedder.embed(tokens.data() + i, pass_rows, embed.data())) return -1;
                DeepSeek4StepTelemetry step_tel;
                replay_tail = DeepSeek4LayerMajorTail{};
                replay_tail.rows = tail_rows;
                if (!deepseek4_prefill_layer_major(
                        backend_, cfg_.device.gpu, w_, cache_, embed.data(), tokens.data() + i, pos,
                        bands, timing ? &step_tel : nullptr, moe_hybrid_.get(),
                        expert_runtime_.compute ? &expert_runtime_ : nullptr, routing_stats_.get(),
                        replay ? replay_cut + 1 : -1, with_tail ? &replay_tail : nullptr)) {
                    std::fprintf(stderr, "[deepseek4] prefill step failed at pos=%d\n", pos);
                    live_tokens_.clear();
                    live_tokens_valid_ = false;
                    live_source_gen_ = 0;
                    live_source_pos_ = 0;
                    return -1;
                }
                if (with_tail) {
                    // The tail's rows have run layers [0, cut]; the chunk
                    // below runs the rest from their residual.
                    if (tail_merged) bands.back() -= tail_rows;
                    else bands.pop_back();
                    cache_.cur_pos = pos + span;
                    std::fprintf(stderr, "[deepseek4] replay single pass: %d tail rows %s the last band\n",
                                 tail_rows, tail_merged ? "merged into" : "after");
                }
                std::fprintf(stderr, "[deepseek4] layer-major prefill: %d tokens in %zu bands at pos=%d\n",
                             span, bands.size(), pos);
                if (timing) {
                    add_step_tel(tel_acc, step_tel);
                    steps += (int) bands.size();
                }
                if (live_tokens_valid_ && !images && pos <= (int) live_tokens_.size()) {
                    live_tokens_.resize((size_t) pos);
                    live_tokens_.insert(live_tokens_.end(), tokens.data() + i, tokens.data() + i + span);
                } else {
                    live_tokens_.clear();
                    live_tokens_valid_ = false;
                }
                if (pos < live_source_pos_) live_source_pos_ = pos;
                pos += span;
                i += span;
                continue;
            }
        }

        int n_tok = plan_chunk(i, pos, snapshot_saved);
        if (!late_context_chunk_logged && n_tok < chunk &&
            pos >= 32768 && n_total - i >= chunk) {
            late_context_chunk_logged = true;
            std::fprintf(stderr,
                         "[deepseek4] late-context prefill pressure bound: "
                         "chunk %d->%d at pos=%d\n",
                         chunk, n_tok, pos);
        }
        bool chunk_has_image = false;
        if (images) {
            n_tok = vision::atomic_image_chunk(images->spans(), uint64_t(pos), n_tok,
                                               uint64_t(n_total - i), image_capacity);
            if (!n_tok) return -1;
            // An image batch cannot capture DSpark features, so end it at its
            // last image: the text after the image then prefills (and
            // captures) as ordinary chunks.
            const uint64_t last_image_end =
                vision::last_image_end_in(images->spans(), uint64_t(pos), uint64_t(pos + n_tok));
            chunk_has_image = last_image_end != 0;
            if (chunk_has_image && capture_spec && last_image_end < uint64_t(pos + n_tok)) {
                n_tok = int(last_image_end - uint64_t(pos));
            }
            // The drafter reads the newest rows as one contiguous window, so
            // rows from before an image cannot sit next to rows after it.
            if (chunk_has_image) spec_feat_window_.clear();
        }

        // Bulk prompt graphs and the final DSpark feature-capture graph have
        // different HC/owner arena shapes. Once all earlier chunks are
        // complete, retire their reusable prefill arenas before entering the
        // final capture band. Keeping both generations resident can cost more
        // than 300 MiB and needlessly makes the highest-throughput expert
        // placement fail only on the last chunk.
        const bool entering_final_capture_band =
            capture_spec && i > 0 &&
            i + n_tok > spec_final_from;
        if (entering_final_capture_band &&
            !capture_band_scratch_released) {
            deepseek4_release_prefill_scratch(cache_, moe_hybrid_.get());
            capture_band_scratch_released = true;
            std::fprintf(stderr,
                         "[deepseek4] released bulk prefill scratch before "
                         "final DSpark capture band\n");
        }

        // Embed tokens
        std::vector<float> embed((size_t) w_.n_embd * n_tok);
        const auto embed_t0 = Clock::now();
        const bool embedded = images
            ? images->embed_chunk(w_.embedder, size_t(pos), n_tok, embed.data(),
                                  [&] { return io.is_cancelled(); })
            : w_.embedder.embed(tokens.data() + i, n_tok, embed.data());
        if (!embedded) return -1;
        DeepSeek4StepTelemetry step_tel;
        if (timing) step_tel.embed_us = elapsed_us(embed_t0, Clock::now());

        // Only the terminal chunk (or an exact snapshot boundary) feeds a
        // sampler.  Avoid streaming the 129K-vocabulary output projection
        // through every earlier long-prefill chunk.
        const bool at_snap_boundary =
            save_snapshot && !snapshot_saved && pos + n_tok >= snap_pos;
        const bool need_logits = i + n_tok >= n_total || at_snap_boundary;
        std::vector<float> logits;
        bool ok = false;
        std::vector<float> hc_state;
        Ds4VerifyHooks spec_hooks;
        std::vector<float> spec_cap;
        Ds4VerifyHooks * hp = nullptr;
        const bool capture_final = i + n_tok > spec_final_from;
        const bool capture_snapshot =
            !snapshot_saved && i < spec_snap_to &&
            i + n_tok > spec_snap_from;
        if (capture_spec && !chunk_has_image &&
            (capture_final || capture_snapshot)) {
            spec_hooks.capture_layer_ids = &spec_drafter_->capture_layer_ids;
            spec_hooks.capture_out = &spec_cap;
            int capture_begin = n_tok;
            int capture_end = 0;
            if (capture_final) {
                capture_begin = std::min(
                    capture_begin, std::max(0, spec_final_from - i));
                capture_end = n_tok;
            }
            if (capture_snapshot) {
                capture_begin = std::min(
                    capture_begin, std::max(0, spec_snap_from - i));
                capture_end = std::max(
                    capture_end, std::min(n_tok, spec_snap_to - i));
            }
            spec_hooks.capture_token_begin = capture_begin;
            spec_hooks.capture_token_end = capture_end;
            hp = &spec_hooks;
        }
        // DSpark consumes the final SWA-width target features directly. Keep
        // the high-throughput native affine MMQ on bulk chunks, but evaluate
        // any feature-capture band through the established affine fallback so
        // an experimental expert kernel cannot poison the speculative handoff.
        static const bool affine_capture_enabled =
            env_flag_enabled("LUCE_CUDA_MMQ_FP2_AFFINE_CAPTURE");
        affine_mmq_scope.set_enabled(hp == nullptr || affine_capture_enabled);
        const bool replay_chunk = replay && i >= replay_from;
        for (int il = replay_cut + 1; replay_chunk && il < w_.n_layer; ++il) {
            cache_.layers[(size_t) il].swa_floor = kv_offset + replay_from;
        }
        const bool tail_chunk = replay_chunk && replay_tail.rows == n_tok && i == replay_from;
        DeepSeek4LayerMajorBand tail_band;
        if (tail_chunk) {
            tail_band.staggered_pre = &replay_tail.pre;
            tail_band.selection_first = replay_tail.selection_first;
            tail_band.selection_columns = replay_tail.selection_columns;
            cache_.layer_major_band = &tail_band;
        }
        const bool dump_this_chunk = want_residual_dump && (i + n_tok >= n_total) && !tail_chunk;
        DeepSeek4ResidualDump residual_dump;
        DeepSeek4ResidualDump * residual_dump_ptr = dump_this_chunk ? &residual_dump : nullptr;
        if (layer_range_hybrid) {
            ok = deepseek4_step_layer_range(
                backend_, cfg_.device.gpu, w_, cache_, hc_state,
                tail_chunk ? replay_tail.residual.data() : embed.data(), n_tok, pos,
                tail_chunk ? replay_cut + 1 : 0, w_.n_layer, need_logits ? &logits : nullptr,
                tokens.data() + i,
                timing ? &step_tel : nullptr,
                /*allow_decode_graph_reuse=*/true, hp,
                moe_hybrid_.get(),
                expert_runtime_.compute ? &expert_runtime_ : nullptr,
                routing_stats_.get(), images ? images->spans() : vision::ImageSpanView{},
                residual_dump_ptr);
        } else if (moe_hybrid_) {
            ok = deepseek4_step(backend_, cfg_.device.gpu, w_, cache_, embed.data(), n_tok, pos, logits,
                                moe_hybrid_.get(), tokens.data() + i,
                                &stream_engine_,
                                timing ? &step_tel : nullptr,
                                routing_stats_.get(),
                                hp,
                                expert_runtime_.compute ? &expert_runtime_ : nullptr,
                                need_logits,
                                residual_dump_ptr);
        } else {
            ok = deepseek4_step_layer_range(backend_, cfg_.device.gpu, w_, cache_, hc_state,
                                            embed.data(), n_tok, pos,
                                            0, w_.n_layer,
                                            need_logits ? &logits : nullptr,
                                            tokens.data() + i,
                                            timing ? &step_tel : nullptr,
                                            cache_.prefill_mode != PrefillAttentionMode::Sparse, hp,
                                            /*moe_hybrid=*/nullptr, /*expert_runtime=*/nullptr,
                                            /*routing_stats=*/nullptr,
                                            images ? images->spans() : vision::ImageSpanView{},
                                            residual_dump_ptr);
        }
        if (ok && residual_dump_ptr) {
            std::string dump_err;
            if (!residual_dump.write_to_file(residual_dump_path, &dump_err)) {
                std::fprintf(stderr, "[deepseek4] residual dump failed: %s\n",
                             dump_err.c_str());
            }
        }
        cache_.layer_major_band = nullptr;
        if (tail_chunk) replay_tail = DeepSeek4LayerMajorTail{};
        for (int il = replay_cut + 1; replay_chunk && il < w_.n_layer; ++il) {
            cache_.layers[(size_t) il].swa_floor = 0;
        }
        if (ok && hp && !spec_cap.empty()) {
            const int feat_row = spec_drafter_->n_target_layers * w_.n_embd;
            for (int t = 0; t < n_tok; ++t) {
                const int token_index = i + t;
                const bool keep_for_final = token_index >= spec_final_from;
                const bool keep_for_snapshot =
                    !snapshot_saved && token_index >= spec_snap_from &&
                    token_index < spec_snap_to;
                if (!keep_for_final && !keep_for_snapshot) continue;
                spec_feat_window_.insert(spec_feat_window_.end(),
                    spec_cap.begin() + (size_t) t * feat_row,
                    spec_cap.begin() + (size_t) (t + 1) * feat_row);
            }
        }
        if (!ok) {
            std::fprintf(stderr, "[deepseek4] prefill step failed at pos=%d\n", pos);
            live_tokens_.clear();
            live_tokens_valid_ = false;
            live_source_gen_ = 0;
            live_source_pos_ = 0;
            return -1;
        }
        if (timing) {
            add_step_tel(tel_acc, step_tel);
            steps++;
        }
        if (need_logits) {
            last_logits_ = std::move(logits);
        }
        if (live_tokens_valid_ && !images && pos <= (int) live_tokens_.size()) {
            live_tokens_.resize((size_t) pos);
            live_tokens_.insert(live_tokens_.end(), tokens.data() + i, tokens.data() + i + n_tok);
        } else {
            live_tokens_.clear();
            live_tokens_valid_ = false;
        }
        if (pos < live_source_pos_) live_source_pos_ = pos;
        pos += n_tok;
        last_logits_pos_ = cache_.cur_pos;
        i += n_tok;
        if (save_snapshot && !snapshot_saved && pos == snap_pos) {
            snapshot_saved = snapshot_save(snap_slot);
            if (!snapshot_saved) {
                std::fprintf(stderr,
                             "[deepseek4] failed to save snapshot slot=%d pos=%d\n",
                             snap_slot, snap_pos);
            } else if (capture_spec) {
                // Discard checkpoint-only rows once their snapshot is saved.
                // Retain just the already-captured prefix of the final SWA
                // window, so distant checkpoints do not bridge a huge gap in
                // host feature memory.
                const int processed = i;
                const int final_new_rows =
                    std::max(0, processed - spec_final_from);
                keep_spec_feature_tail(
                    spec_feat_window_,
                    (size_t) spec_old_rows_for_final +
                    (size_t) final_new_rows);
            }
        }
        // Completed chunks retain model/KV/HC state in backend buffers, not
        // in the CUDA operator pool. Growing context-dependent temporaries
        // can strand smaller legacy-pool blocks across successive chunks.
        // Retire captured executables/memos and only returned pool blocks at
        // this synchronized boundary; leave reusable gallocr arenas intact.
        if (vision_ && bound_hybrid_scratch && n_tok >= 512 &&
            kv_offset + n_total > 4096 &&
            moe_hybrid_->cold_backend &&
            moe_hybrid_->cold_backend != backend_) {
            ggml_backend_synchronize(backend_);
            ggml_backend_synchronize(moe_hybrid_->cold_backend);
            ggml_backend_cuda_trim_pool(backend_);
            ggml_backend_cuda_trim_pool(moe_hybrid_->cold_backend);
        }
    }
    keep_spec_feature_tail(spec_feat_window_,
                           (size_t) std::max(0, w_.n_swa));
    if (timing && capture_spec &&
        !spec_feat_window_.empty()) {
        size_t nonfinite = 0;
        double square_sum = 0.0;
        float min_value = std::numeric_limits<float>::infinity();
        float max_value = -std::numeric_limits<float>::infinity();
        for (float value : spec_feat_window_) {
            if (!std::isfinite(value)) {
                ++nonfinite;
                continue;
            }
            square_sum += (double) value * (double) value;
            min_value = std::min(min_value, value);
            max_value = std::max(max_value, value);
        }
        const size_t finite = spec_feat_window_.size() - nonfinite;
        std::fprintf(stderr,
                     "[deepseek4] prefill DSpark feature tail: values=%zu "
                     "nonfinite=%zu rms=%.4f min=%.4f max=%.4f\n",
                     spec_feat_window_.size(), nonfinite,
                     finite ? std::sqrt(square_sum / (double) finite) : 0.0,
                     finite ? min_value : 0.0f,
                     finite ? max_value : 0.0f);
    }
    if (timing) {
        log_deepseek4_step_telemetry("prefill", n_total, steps, elapsed_s(phase_t0), tel_acc);
    }
    // Prompts wider than one verify step (DS4_CONSERVATIVE_VERIFY_MAX_TOKENS)
    // ran a layer-major prefill; its arenas are not reused by decode or
    // verify graphs, so retire them here regardless of the decode mode.
    if (n_total > DS4_CONSERVATIVE_VERIFY_MAX_TOKENS) {
        deepseek4_release_prefill_scratch(cache_, moe_hybrid_.get());
    }
    log_route_counts("prefill");
    return pos;
}

bool DeepSeek4Backend::do_decode(int committed, int n_gen,
                                  const std::vector<int32_t> & history_prefix,
                                  std::vector<int32_t> & out_tokens,
                                  const DaemonIO & io,
                                  ThinkingBudget & budget) {
    const DeepSeek4RoctxPhaseScope roctx_phase(InferencePhase::Decode);
    const bool timing = env_flag_enabled("LUCE_DS4_TIMING");
    const auto phase_t0 = Clock::now();
    DeepSeek4StepTelemetry tel_acc;
    int steps = 0;
    const bool process_logits = sampler_.needs_logit_processing();
    std::vector<int32_t> history;
    if (process_logits) {
        history = history_prefix;
        if (n_gen > 0) {
            history.reserve(history.size() + (size_t)n_gen);
        }
    }

    // Cluster lockstep: rank 0 samples and
    // broadcasts every token with its stop flags; workers adopt them, so all
    // ranks leave the loop on the same step for the same reason.
    const bool cluster = cluster_active();
    const bool worker = cluster_worker();
    const uint64_t cluster_req = hooks_ ? hooks_->current_request() : 0;

    for (int generated = 0; generated < n_gen; generated++) {
        if (!cluster && io.is_cancelled()) break;

        // Get last logits and sample
        std::vector<float> logits;
        if (generated == 0 && !last_logits_.empty()) {
            logits = last_logits_;
        } else {
            std::vector<float> embed(w_.n_embd);
            int32_t tok_to_eval = out_tokens.empty() ? 0 : out_tokens.back();
            const auto embed_t0 = Clock::now();
            w_.embedder.embed(&tok_to_eval, 1, embed.data());
            DeepSeek4StepTelemetry step_tel;
            if (timing) step_tel.embed_us = elapsed_us(embed_t0, Clock::now());

            const int pos = std::max(0, committed + generated - 1);
            bool ok = false;
            if (moe_hybrid_ && (expert_runtime_.compute || expert_backend_ || (cluster_ && moe_hybrid_->cold_backend_kind == MoeHybridColdBackend::None))) {
                std::vector<float> hc_state;
                ok = deepseek4_step_layer_range(
                    backend_, cfg_.device.gpu, w_, cache_, hc_state,
                    embed.data(), 1, pos,
                    0, w_.n_layer, &logits,
                    &tok_to_eval,
                    timing ? &step_tel : nullptr,
                    /*allow_decode_graph_reuse=*/true, nullptr,
                    moe_hybrid_.get(),
                    expert_runtime_.compute ? &expert_runtime_ : nullptr,
                    routing_stats_.get());
            } else if (moe_hybrid_) {
                ok = deepseek4_step(backend_, cfg_.device.gpu, w_, cache_, embed.data(), 1,
                                    pos, logits,
                                    moe_hybrid_.get(), &tok_to_eval,
                                    &stream_engine_,
                                    timing ? &step_tel : nullptr,
                                    routing_stats_.get(),
                                    nullptr,
                                    expert_runtime_.compute ? &expert_runtime_ : nullptr);
            } else {
                std::vector<float> hc_state;
                ok = deepseek4_step_layer_range(backend_, cfg_.device.gpu, w_, cache_, hc_state,
                                                embed.data(), 1, pos,
                                                0, w_.n_layer, &logits,
                                                &tok_to_eval,
                                                timing ? &step_tel : nullptr);
            }
            if (!ok) {
                std::fprintf(stderr, "[deepseek4] decode step failed\n");
                return false;
            }
            if (timing) {
                add_step_tel(tel_acc, step_tel);
                steps++;
            }
        }

        int32_t next_token = 0;
        uint8_t decision_flags = 0;
        const auto sample_t0 = Clock::now();
        if (worker) {
            // Workers never sample: the head's token arrives in DecisionMsg.
            std::string err;
            if (!hooks_->decide_next_token(cluster_req, (uint32_t) generated,
                                           logits.data(), w_.n_vocab, sampler_,
                                           /*is_eos_candidate_unused=*/false,
                                           next_token, decision_flags, &err)) {
                std::fprintf(stderr, "[deepseek4] cluster decision missing at step %d: %s\n",
                             generated, err.c_str());
                return false;
            }
            if (next_token < 0 || next_token >= w_.n_vocab) {
                std::fprintf(stderr, "[deepseek4] cluster decision token %d out of range at step %d\n",
                             next_token, generated);
                return false;
            }
        } else if (process_logits) {
            next_token = sample_logits(logits.data(), w_.n_vocab, sampler_,
                                       history, sampler_rng_);
        } else {
            float max_val = logits[0];
            for (int i = 1; i < w_.n_vocab; i++) {
                if (logits[i] > max_val) {
                    max_val = logits[i];
                    next_token = i;
                }
            }
        }
        if (timing) tel_acc.sample_us += elapsed_us(sample_t0, Clock::now());

        // Account only output tokens, before recording their emitted values
        // in penalty history. The controller also covers the first seed. In a
        // cluster the head alone checks cancel (it travels in the decision
        // flags) and applies the budget: a worker's token already carries both.
        if (!cluster && io.is_cancelled()) break;
        if (!worker) next_token = budget.apply(next_token).token;

        if (process_logits) {
            history.push_back(next_token);
        }
        if (generated > 0) {
            // The forward above advanced cache_ through the previously
            // emitted token. Retain its logits so a later manual/continued
            // snapshot can resume at exactly cache_.cur_pos.
            last_logits_ = std::move(logits);
            last_logits_pos_ = cache_.cur_pos;
        }
        out_tokens.push_back(next_token);
        const auto emit_t0 = Clock::now();
        io.emit(next_token);
        if (timing) tel_acc.emit_us += elapsed_us(emit_t0, Clock::now());

        const bool eos = deepseek4_is_eos_tok(next_token, w_);
        if (cluster && !worker) {
            // Head: publish the decision. Cancel is only ever evaluated here
            // (workers have no client) and travels in the flags.
            const bool cancel = io.is_cancelled();
            const bool is_final = eos || cancel || generated + 1 >= n_gen;
            decision_flags = cluster::make_decision_flags(
                eos, /*stop=*/false, cancel, budget.forced_close(), is_final);
            std::string err;
            if (!hooks_->decide_next_token(cluster_req, (uint32_t) generated,
                                           logits.data(), w_.n_vocab, sampler_,
                                           /*is_eos_candidate_unused=*/eos,
                                           next_token, decision_flags, &err)) {
                std::fprintf(stderr, "[deepseek4] cluster decision broadcast failed at step %d: %s\n",
                             generated, err.c_str());
                return false;
            }
        }
        if (cluster) {
            // Every rank leaves the loop on the same step for the same reason.
            if (decision_flags & (cluster::kDecisionEos | cluster::kDecisionStop |
                                  cluster::kDecisionCancel)) {
                break;
            }
            continue;
        }
        if (eos) {
            break;
        }
    }
    if (timing) {
        log_deepseek4_step_telemetry("decode", (int)out_tokens.size(), steps, elapsed_s(phase_t0), tel_acc);
    }
    log_route_counts("decode");
    return true;
}

GenerateResult DeepSeek4Backend::generate_impl(const GenerateRequest & req,
                                                const DaemonIO & io) {
    return generate_from_state(req, io, 0);
}

GenerateResult DeepSeek4Backend::generate_from_state(
        const GenerateRequest & req, const DaemonIO & io, int kv_offset) {
    GenerateResult result;
    if (cluster_) cache_.cluster_rt = cluster_.get();
    const bool cluster = cluster_active();
    DaemonIO out_io = io.with_token_callback(req.on_token);
    auto t0 = Clock::now();
    sampler_ = req.sampler;
    if (req.do_sample) {
        sampler_rng_.seed(request_rng_seed(sampler_));
    }

    if (kv_offset < 0 || kv_offset > (int) req.prompt.size()) {
        result.fail(GenerateErrorCode::PrefillFailed,
                    "restored prefix exceeds prompt length");
        return result;
    }

    const auto image_handle = std::dynamic_pointer_cast<const DeepSeek4ImagePrompt>(req.images);
    const DeepSeek4ImagePrompt * images = image_handle.get();
    // A streaming encode may still be running when generation ends early:
    // stop it, so the encoder moves on to the next request.
    struct ImageStreamStop {
        const DeepSeek4ImagePrompt * images;
        ~ImageStreamStop() { if (images) images->cancel_stream(); }
    } image_stream_stop{images};
    // The images the prefill still embeds: none when a restored snapshot
    // already holds every image block, and the rest of the prompt is text.
    const DeepSeek4ImagePrompt * prefill_images = images;
    if (req.images) {
        if (!images || images->owner_ != this || !images->matches(req.prompt) ||
            images->splits_image(uint64_t(kv_offset)) ||
            req.prompt.size() + uint64_t(std::max(0, req.n_gen)) > uint64_t(cache_.max_ctx) ||
            // Two-GPU serving needs its in-process second owner; one GPU has neither.
            (moe_hybrid_ && !expert_backend_) || expert_runtime_.compute) {
            result.fail(GenerateErrorCode::PrefillFailed, "image request binding, context, or execution mode is invalid");
            return result;
        }
        if (!images->has_image_from(uint64_t(kv_offset))) prefill_images = nullptr;
    }
    if (prefill_images) {
        std::string error;
        const auto encode_t0 = Clock::now();
        const bool encoded = materialize_images(image_handle, out_io, error);
        if (encoded && !vision_backend_) {
            std::fprintf(stderr, "[deepseek4] images encoded in %.0f ms on the target GPU\n",
                         elapsed_s(encode_t0) * 1000.0);
        }
        if (!encoded) {
            if (out_io.is_cancelled()) { result.succeed(); return result; }
            result.fail(GenerateErrorCode::PrefillFailed, error.empty() ? "image materialization failed" : error);
            return result;
        }
    } else if (!req.images && image_capable_ &&
               std::any_of(req.prompt.begin(), req.prompt.end(), [&](int32_t token) {
                   return token < 0 || token >= w_.n_vocab ||
                          token == vision::ImageTokenizerContract{}.marker;
               })) {
        result.fail(GenerateErrorCode::PrefillFailed, "unbound image marker or invalid prompt token");
        return result;
    }

    // Prefill only the suffix that is not already represented by a restored
    // snapshot. An exact full-prompt hit can decode immediately from the
    // logits and speculative feature window saved with the cache state.
    int committed = kv_offset;
    // With decoder SWA bounded replay, a snapshot inside the prompt splits
    // the prefill at it: the part before ends at the snapshot (where replay
    // completes the state the snapshot keeps) and the rest continues from
    // there, both with replay, exactly as a later request that restores the
    // snapshot would run. A prompt that saves no such snapshot runs whole.
    const int prompt_end = (int) req.prompt.size();
    const bool split_at_snapshot = bounded_replay_runs(prefill_images != nullptr) && req.snap_slot >= 0 &&
        req.snap_pos > kv_offset && req.snap_pos < prompt_end;
    // An image prompt on the layer-range hybrid's dense prefill runs its text
    // on the layer-major path and only each image block on the image path:
    // text rows see an image only through the KV it leaves, and its routing
    // bias, attention mask and Engram gate apply to its own rows. Bounded
    // replay stays off throughout, as on the image path.
    const bool image_split = prefill_images && moe_hybrid_ &&
        (expert_runtime_.compute || expert_backend_) &&
        cache_.prefill_mode == PrefillAttentionMode::Dense;
    const auto run_image_split = [&]() {
        struct ReplayOff {
            bool & flag;
            explicit ReplayOff(bool & f) : flag(f) { flag = true; }
            ~ReplayOff() { flag = false; }
        } replay_off{prefill_replay_off_};
        const auto run = [&](int begin, int end, const DeepSeek4ImagePrompt * imgs) {
            const std::vector<int32_t> part(req.prompt.begin() + begin, req.prompt.begin() + end);
            const bool snap_here = req.snap_slot >= 0 && req.snap_pos > begin && req.snap_pos <= end;
            return do_prefill(part, out_io, begin, snap_here ? req.snap_slot : -1,
                              snap_here ? req.snap_pos : 0, imgs, /*prefix_tokens=*/0,
                              req.restore_points);
        };
        int at = kv_offset;
        const vision::ImageSpanView spans = prefill_images->spans();
        for (size_t i = 0; i < spans.size && at < prompt_end; ++i) {
            const int begin = (int) spans.data[i].block_begin;
            const int end = (int) spans.data[i].block_end;
            if (end <= at) continue;
            if (begin > at) {
                const int done = run(at, begin, nullptr);
                if (done != begin) return done;
            }
            const int done = run(begin, end, prefill_images);
            if (done != end) return done;
            at = end;
        }
        return at < prompt_end ? run(at, prompt_end, nullptr) : at;
    };
    const auto run_prefill = [&]() {
        if (image_split) return run_image_split();
        if (split_at_snapshot) {
            const std::vector<int32_t> head(req.prompt.begin() + kv_offset,
                                            req.prompt.begin() + req.snap_pos);
            const int at = do_prefill(head, out_io, kv_offset, req.snap_slot, req.snap_pos,
                                      nullptr, /*prefix_tokens=*/0, req.restore_points);
            if (at != req.snap_pos) return at;
            const std::vector<int32_t> rest(req.prompt.begin() + req.snap_pos, req.prompt.end());
            return do_prefill(rest, out_io, req.snap_pos, /*snap_slot=*/-1, /*snap_pos=*/0,
                              nullptr, /*prefix_tokens=*/0, req.restore_points);
        }
        if (kv_offset == 0) {
            return do_prefill(req.prompt, out_io, 0,
                              req.snap_slot, req.snap_pos, prefill_images,
                              /*prefix_tokens=*/0, req.restore_points);
        }
        if (kv_offset < prompt_end) {
            std::vector<int32_t> suffix(req.prompt.begin() + kv_offset,
                                        req.prompt.end());
            return do_prefill(suffix, out_io, kv_offset,
                              req.snap_slot, req.snap_pos, prefill_images,
                              /*prefix_tokens=*/0, req.restore_points);
        }
        return kv_offset;
    };
    // The longest single prefill of this request (a split runs two).
    const int prefill_tokens = split_at_snapshot
        ? std::max(req.snap_pos - kv_offset, prompt_end - req.snap_pos)
        : prompt_end - kv_offset;
    // Prefills this long gain more from the drafter's memory than the ~1.4 s
    // its weights take to come back (R9700 + Gorgon Halo: even at ~10K
    // tokens, a win from 15K).
    constexpr int kDraftSwapMinPrompt = 10240;
    if (draft_swap_.host && !draft_swap_.out && prefill_tokens > kDraftSwapMinPrompt &&
        draft_swap_out()) {
        hybrid_prefill_chunk_cap_ = draft_swap_.cap_without;
    }
    // Every disposable prefill and decode arena, and the pools' cached blocks.
    const auto release_prefill_arenas = [&] {
        deepseek4_release_retry_scratch(cache_, moe_hybrid_.get());
        ds4_trim_device_pools(backend_, moe_hybrid_.get());
    };
    // A fresh prompt's first bulk chunk retires the previous request's decode
    // and verify graphs before it allocates (deepseek4_step_layer_range, at
    // position 0 only). A restored prompt would prefill beside them and run
    // out of device memory where a fresh one fits.
    constexpr int kBulkPrefillTokens = 512;
    if (kv_offset > 0 && prefill_tokens >= kBulkPrefillTokens) release_prefill_arenas();
    committed = run_prefill();
    // A pipelined hybrid prefill that ran out of device memory is retried
    // once from the request's starting state with every disposable arena
    // retired and the pipeline off (one band in flight, the same bands, so
    // the same numerics), instead of failing the request. Other prefills
    // fail as before. A cluster rank does not retry on its own: the ranks
    // run every prefill chunk together.
    if (committed < 0 && moe_hybrid_ && deepseek4_prefill_pipeline_bands() > 0 &&
        !cache_.pipeline_off && !out_io.is_cancelled() && !images && !cluster_ &&
        (kv_offset == 0 || prefill_retry_slot_ >= 0)) {
        release_prefill_arenas();
        cache_.pipeline_off = true;
        const bool restored = kv_offset == 0 ||
            snapshot_restore(prefill_retry_slot_, prefill_retry_rows_slot_);
        std::fprintf(stderr, "[deepseek4] prefill failed; retrying once from pos %d with the pipeline off%s\n",
                     kv_offset, restored ? "" : " (snapshot restore failed)");
        if (restored) committed = run_prefill();
        // The first recovery is the expected one (the one-time allocations
        // of the first long request): turn the pipeline back on once. A
        // later failure keeps it off.
        if (committed >= 0 && !pipeline_retry_recovered_) {
            cache_.pipeline_off = false;
            pipeline_retry_recovered_ = true;
        }
    }
    if (draft_swap_.out && committed < 0 && cluster_) {
        // A cluster rank whose prompt failed (most often a dead peer) leaves
        // the drafter out: bringing it back waits on a stream that may sit
        // behind the aborted exchange for good. The ranks' drafters would
        // differ from here on, so end the cluster, as a failed swap-in does.
        if (cluster_->comm) cluster_->comm->abort();
    } else if (draft_swap_.out) {
        // Keep any sticky reduction of the swapped-out chunk, then bring the
        // drafter back before decode. A failed swap-in decodes this request
        // without the drafter and the next request tries again; a cluster rank
        // fails the request instead, since every rank must draft alike.
        draft_swap_.cap_without = hybrid_prefill_chunk_cap_;
        hybrid_prefill_chunk_cap_ = draft_swap_.cap_with;
        deepseek4_release_prefill_scratch(cache_, moe_hybrid_.get());
        if (!draft_swap_in()) {
            if (cluster_) {
                // The other ranks have theirs back, so the ranks' prompt
                // chunks would differ from here on: end the cluster.
                if (cluster_->comm) cluster_->comm->abort();
                result.fail(GenerateErrorCode::PrefillFailed, "DSpark drafter swap-in failed");
                return result;
            }
            std::fprintf(stderr, "[deepseek4] draft swap: this request decodes without DSpark\n");
        }
    }
    if (committed < 0) {
        // Otherwise its arenas stay, and every later restored prompt (which
        // never reaches the position-0 cleanup) fails on them.
        release_prefill_arenas();
        result.fail(GenerateErrorCode::PrefillFailed);
        return result;
    }
    result.prefill_s = elapsed_s(t0);

    // Cluster: the other ranks go on to decode; the cancel travels in the
    // first Decision or the seed flags (do_prefill).
    if (out_io.is_cancelled() && !cluster_) {
        result.succeed();
        maybe_save_routing_stats();
        return result;
    }

    if (req.n_gen <= 0) {
        result.succeed();
        maybe_save_routing_stats();
        return result;
    }

    // Decode
    auto t1 = Clock::now();
    ThinkingBudget budget(req.budget_hook, req.n_gen);
    // DSpark shares the seed's controller, including a close forced on the
    // seed itself. LUCE_DS4_SPEC_HOOK=0 remains an explicit AR override.
    const bool budget_requires_ar = !req.budget_hook.close_token_ids.empty() &&
        env_flag_disabled("LUCE_DS4_SPEC_HOOK");
    // Sampling and penalties run through DSpark as speculative sampling
    // (deepseek4_spec_sampling.h): drafts stay greedy and each is kept with
    // the target sampler's probability, so tokens follow the request's sampler.
    // LUCE_DS4_SPEC_SAMPLING=0 routes these requests through AR instead.
    const bool spec_sampling = sampler_.needs_logit_processing();
    const bool sampling_requires_ar = spec_sampling &&
        env_flag_disabled("LUCE_DS4_SPEC_SAMPLING");
    // A drafter was loaded and the operator asked for spec decode, but this
    // request routes to AR anyway: a forced AR retry, a thinking budget, or
    // sampling with LUCE_DS4_SPEC_SAMPLING=0. Say why, once, since the startup
    // log still says "spec-decode ENABLED" and a silent AR fallback reads as a
    // spec-engagement regression.
    if (spec_enabled_ && spec_drafter_ && req.n_gen > 0 &&
        (req.force_ar_decode || budget_requires_ar || sampling_requires_ar)) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr,
                "[deepseek4] DSpark spec loaded but this request decodes AR: "
                "force_ar=%d stop_tokens=%d sampling=%d (temp=%.2f rep_pen=%.2f "
                "freq_pen=%.2f pres_pen=%.2f; LUCE_DS4_SPEC_SAMPLING=0 sends sampled requests to AR)\n",
                req.force_ar_decode ? 1 : 0, budget_requires_ar ? 1 : 0,
                sampling_requires_ar ? 1 : 0, sampler_.temp,
                sampler_.rep_pen, sampler_.freq_pen, sampler_.pres_pen);
        }
    }
    // An image prompt whose last image leaves no captured text rows gives the
    // drafter no context to start from; decode that request plainly.
    const bool image_without_draft_context = req.images && spec_feat_window_.empty();
    if (spec_enabled_ && spec_drafter_ && !draft_swap_.out && req.n_gen > 0 &&
        !image_without_draft_context &&
        !req.force_ar_decode && !budget_requires_ar && !sampling_requires_ar) {
        if (last_logits_.empty()) {
            result.fail(GenerateErrorCode::DecodeFailed, "spec: no prefill logits");
            return result;
        }
        int seed = 0;
        std::optional<DSparkSpecSampling> spec_sampler;
        if (spec_sampling) {
            // The seed is the first sampled token, drawn like the AR loop draws it.
            spec_sampler.emplace();
            spec_sampler->cfg = sampler_;
            spec_sampler->history = req.prompt;
            spec_sampler->rng = &sampler_rng_;
            seed = sample_logits(last_logits_.data(), w_.n_vocab, sampler_,
                                 spec_sampler->history, sampler_rng_);
        } else {
            float mv = last_logits_[0];
            for (int i = 1; i < w_.n_vocab; i++) if (last_logits_[i] > mv) { mv = last_logits_[i]; seed = i; }
        }
        if (!cluster && out_io.is_cancelled()) {
            result.succeed();
            maybe_save_routing_stats();
            return result;
        }
        if (!cluster_worker()) seed = budget.apply(seed).token;
        uint8_t seed_flags = 0;
        if (cluster) {
            // The seed is this request's first generated token, and every rank
            // must emit the same one: rank 0 decides and the workers adopt its
            // token. The flags also carry the head's cancel state, because a
            // worker has no client to ask.
            const bool seed_eos = deepseek4_is_eos_tok(seed, w_);
            int32_t seed_tok = seed;
            if (!cluster_worker()) {
                seed_flags = cluster::make_decision_flags(
                    seed_eos, /*stop=*/false, out_io.is_cancelled(), budget.forced_close(),
                    /*is_final=*/seed_eos || req.n_gen <= 1);
            }
            std::string err;
            if (!hooks_->decide_next_token(hooks_->current_request(), /*step=*/0,
                                           last_logits_.data(), w_.n_vocab, sampler_,
                                           seed_eos, seed_tok, seed_flags, &err)) {
                result.fail(GenerateErrorCode::DecodeFailed,
                            "cluster: DSpark seed exchange failed: " + err);
                return result;
            }
            if (seed_tok < 0 || seed_tok >= w_.n_vocab) {
                result.fail(GenerateErrorCode::DecodeFailed,
                            "cluster: DSpark seed token out of range");
                return result;
            }
            seed = seed_tok;
        }
        if (spec_sampler) spec_sampler->history.push_back(seed);
        if (env_flag_enabled("LUCE_DS4_TIMING")) {
            size_t nonfinite_logits = 0;
            for (float value : last_logits_) {
                nonfinite_logits += !std::isfinite(value);
            }
            std::fprintf(stderr,
                         "[deepseek4] speculative handoff: seed=%d "
                         "seed_logit=%.6f nonfinite_logits=%zu\n",
                         seed, last_logits_[(size_t) seed],
                         nonfinite_logits);
        }
        std::vector<int32_t> gen;
        gen.push_back(seed);
        out_io.emit(seed);
        float accept_rate = 0.0f;
        bool spec_ran = false;
        // Cluster: the head's seed decision says whether the request already
        // ends here; a worker must not consult its own (never cancelled) IO.
        const bool seed_ends_request = cluster
            ? cluster::decision_terminates(seed_flags)
            : (out_io.is_cancelled() || deepseek4_is_eos_tok(seed, w_));
        if (!seed_ends_request && req.n_gen > 1) {
            const int feat_row = spec_drafter_->n_target_layers * w_.n_embd;
            const int win_len = feat_row > 0 ? (int) (spec_feat_window_.size() / feat_row) : 0;
            std::vector<int32_t> spec_toks;
            size_t spec_sent = 0;
            bool spec_stopped = false;
            spec_ran = true;
            // The DSpark API does not return the final target logits. Once it
            // advances the target cache, reject post-decode snapshots rather
            // than pairing that state with stale prefill logits.
            last_logits_pos_ = -1;
            if (!run_deepseek4_dspark_spec_decode(
                    backend_, cfg_.device.gpu, w_, cache_, *spec_drafter_, committed, seed,
                    req.n_gen - 1, budget,
                    win_len > 0 ? spec_feat_window_.data() : nullptr, win_len,
                    spec_toks, &accept_rate,
                    [&out_io, &spec_sent, &spec_stopped](int32_t tok) {
                        out_io.emit(tok);
                        ++spec_sent;
                        spec_stopped = out_io.is_cancelled();
                        return !spec_stopped;
                    },
                    (expert_runtime_.compute || expert_backend_ ||
                     (cluster_ && moe_hybrid_ && moe_hybrid_->cold_backend_kind == MoeHybridColdBackend::None))
                        ? moe_hybrid_.get() : nullptr,
                    expert_runtime_.compute ? &expert_runtime_ : nullptr,
                    routing_stats_.get(),
                    spec_sampler ? &*spec_sampler : nullptr,
                    // A cluster head stops through its draft broadcast, never
                    // on a local check the workers cannot see.
                    cluster ? std::function<bool()>{}
                            : std::function<bool()>([&out_io]() { return out_io.is_cancelled(); }),
                    cluster ? hooks_ : nullptr)) {
                result.fail(GenerateErrorCode::DecodeFailed,
                            "DSpark speculative decode failed");
                return result;
            }
            // A cluster head counts the rest of the block it stopped in, but
            // its result holds only what was sent.
            if (spec_stopped && spec_toks.size() > spec_sent) {
                result.cluster_unsent = spec_toks.size() - spec_sent;
                spec_toks.resize(spec_sent);
            }
            gen.insert(gen.end(), spec_toks.begin(), spec_toks.end());
        }
        result.succeed();
        result.tokens = std::move(gen);
        result.decode_s = elapsed_s(t1);
        result.accept_rate = accept_rate;
        result.spec_decode_ran = spec_ran;
        result.budget_forced_close = budget.forced_close();
        std::fprintf(stderr, "[deepseek4] DSpark decode: %zu tok in %.3fs (%.1f tok/s) accept_rate=%.2f\n",
                     result.tokens.size(), result.decode_s,
                     result.decode_s > 0 ? result.tokens.size() / result.decode_s : 0.0, accept_rate);
        log_route_counts("decode");
        maybe_save_routing_stats();
        return result;
    }
    std::vector<int32_t> gen_tokens;
    gen_tokens.reserve(req.n_gen);

    if (!do_decode(committed, req.n_gen, req.prompt, gen_tokens, out_io,
                   budget)) {
        result.fail(GenerateErrorCode::DecodeFailed);
        return result;
    }

    result.succeed();
    result.tokens = std::move(gen_tokens);
    result.decode_s = elapsed_s(t1);
    result.budget_forced_close = budget.forced_close();
    maybe_save_routing_stats();
    return result;
}

// ── Snapshots ───────────────────────────────────────────────────────────

bool DeepSeek4Backend::snapshot_save(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS || !snap_backend_ ||
        cache_.cur_pos <= 0 || last_logits_pos_ != cache_.cur_pos ||
        w_.n_vocab <= 0 ||
        last_logits_.size() != (size_t) w_.n_vocab) {
        return false;
    }

    const size_t token_bytes =
        (!cache_has_images_ && live_tokens_valid_ &&
         (int) live_tokens_.size() >= cache_.cur_pos)
            ? (size_t) cache_.cur_pos * sizeof(int32_t) : 0;
    const size_t need_bytes = snapshot_bytes_estimate(cache_.cur_pos) + token_bytes;
    const size_t old_bytes =
        (snapshots_[slot].buf ? ggml_backend_buffer_get_size(snapshots_[slot].buf) : 0) +
        (snapshot_aux_[slot].last_logits.capacity() +
         snapshot_aux_[slot].spec_feat_window.capacity()) * sizeof(float) +
        snapshot_aux_[slot].tokens.capacity() * sizeof(int32_t);
    const size_t net_need = need_bytes > old_bytes ? (need_bytes - old_bytes) : 0;
    const size_t spare = live_snapshot_spare_bytes();
    if (spare != SIZE_MAX && net_need > spare) {
        std::fprintf(stderr,
                     "[deepseek4] snapshot skipped slot=%d pos=%d: need=%zu old=%zu spare=%zu\n",
                     slot, cache_.cur_pos, need_bytes, old_bytes, spare);
        return false;
    }

    snapshot_free(slot);

    // Host-side decode state travels inside the snapshot context as well, so
    // the ondisk prefix cache can persist and rebind it (see snapshot_adopt).
    std::vector<float> feat_tail;
    try {
        feat_tail = spec_feat_window_;
        keep_spec_feature_tail(feat_tail, (size_t) std::max(0, w_.n_swa));
    } catch (const std::bad_alloc &) {
        return false;
    }
    DeepSeek4SnapshotAux aux_in;
    aux_in.logits = last_logits_.data();
    aux_in.n_logits = last_logits_.size();
    aux_in.spec_feat = feat_tail.empty() ? nullptr : feat_tail.data();
    aux_in.n_spec_feat = feat_tail.size();
    if (!deepseek4_snapshot_save(cache_, snap_backend_, snapshots_[slot], &aux_in, backend_)) {
        return false;
    }

    try {
        auto & aux = snapshot_aux_[slot];
        aux.last_logits = last_logits_;
        aux.last_logits.shrink_to_fit();
        aux.spec_feat_window = std::move(feat_tail);
        aux.spec_feat_window.shrink_to_fit();
        aux.gen = next_snap_gen_++;
        aux.has_images = cache_has_images_;
        if (!cache_has_images_ && live_tokens_valid_ && (int) live_tokens_.size() >= cache_.cur_pos) {
            std::vector<int32_t>(live_tokens_.begin(), live_tokens_.begin() + cache_.cur_pos)
                .swap(aux.tokens);
            aux.tokens.shrink_to_fit();
            aux.has_tokens = true;
        } else {
            std::vector<int32_t>().swap(aux.tokens);
            aux.has_tokens = false;
        }
        live_source_gen_ = aux.gen;
        live_source_pos_ = cache_.cur_pos;
        aux.used = true;
    } catch (const std::bad_alloc &) {
        snapshot_free(slot);
        return false;
    }

    const size_t core_bytes = snapshots_[slot].buf
        ? ggml_backend_buffer_get_size(snapshots_[slot].buf) : 0;
    const size_t aux_bytes =
        (snapshot_aux_[slot].last_logits.size() +
         snapshot_aux_[slot].spec_feat_window.size()) * sizeof(float);
    std::fprintf(stderr,
                 "[deepseek4] snapshot saved slot=%d pos=%d size=%.1f MiB\n",
                 slot, snapshots_[slot].cur_pos,
                 (double) (core_bytes + aux_bytes) / (1024.0 * 1024.0));
    return true;
}

void DeepSeek4Backend::snapshot_free(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return;
    if (batch_engine_) {
        batch_engine_->on_snapshot_changed(slot);
    }
    free_deepseek4_snapshot(snapshots_[slot]);
    const uint64_t next_gen = next_snap_gen_++;
    snapshot_aux_[slot] = SnapshotAux{};
    snapshot_aux_[slot].gen = next_gen;
}

bool DeepSeek4Backend::snapshot_used(int slot) const {
    if (slot < 0 || slot >= PREFIX_SLOTS) return false;
    const auto & snap = snapshots_[slot];
    const auto & aux = snapshot_aux_[slot];
    if (snap.ctx == nullptr || snap.buf == nullptr || snap.cur_pos <= 0 || !aux.used) {
        return false;
    }
    if (cfg_.paged_attention) {
        return true;
    }
    return w_.n_vocab > 0 && aux.last_logits.size() == (size_t) w_.n_vocab;
}

int DeepSeek4Backend::snapshot_cur_pos(int slot) const {
    if (slot < 0 || slot >= PREFIX_SLOTS) return 0;
    return snapshots_[slot].cur_pos;
}

// Host bytes of a snapshot of `cache` at `tokens` positions, with `aux`'s
// sidecar when given.
static size_t ds4_declared_snapshot_bytes(const DeepSeek4Cache & cache, const DeepSeek4Weights & w,
                                          ggml_backend_t snap_backend, int tokens,
                                          const DeepSeek4SnapshotAux * aux) {
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() *
                  (deepseek4_snapshot_tensor_count(cache.n_layer, aux != nullptr) + 4) + 4096;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return 0;
    DeepSeek4Snapshot layout;
    size_t bytes = 0;
    if (deepseek4_snapshot_declare_at(ctx, cache, tokens, w.compress_ratios,
                                      0, cache.n_layer, nullptr, aux, layout)) {
        bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(
            ctx, ggml_backend_get_default_buffer_type(snap_backend));
    }
    ggml_free(ctx);
    return bytes;
}

size_t DeepSeek4Backend::staged_checkpoint_bytes(int tokens) const {
    if (!cfg_.paged_attention || !snap_backend_ || tokens <= 0) return 0;
    static constexpr DeepSeek4SnapshotAux kPagedAux{nullptr, 0, nullptr, 0};
    size_t buf_bytes = 0;
    if (paged_cache_.buf) {
        buf_bytes = deepseek4_paged_snapshot_bytes_estimate(
            w_, paged_cache_, tokens, &kPagedAux, /*state_only=*/false);
    } else if (cache_.ctx) {
        buf_bytes = ds4_declared_snapshot_bytes(cache_, w_, snap_backend_, tokens, &kPagedAux);
    }
    const int max_ctx = paged_cache_.buf ? paged_cache_.plan.max_ctx
                                         : (cache_.ctx ? cache_.max_ctx : 0);
    const size_t clamped_tokens = static_cast<size_t>(std::min(tokens, std::max(0, max_ctx)));
    return buf_bytes ? (buf_bytes + clamped_tokens * sizeof(int32_t)) : 0;
}

size_t DeepSeek4Backend::staged_checkpoint_state_bytes() const {
    if (!cfg_.paged_attention || !snap_backend_) return 0;
    static constexpr DeepSeek4SnapshotAux kPagedAux{nullptr, 0, nullptr, 0};
    if (paged_cache_.buf) {
        return deepseek4_paged_snapshot_bytes_estimate(
            w_, paged_cache_, 0, &kPagedAux, /*state_only=*/true);
    }
    return cache_.ctx ? ds4_declared_snapshot_bytes(cache_, w_, snap_backend_, 0, &kPagedAux) : 0;
}

size_t DeepSeek4Backend::snapshot_bytes_estimate(int tokens) const {
    return snapshot_bytes(tokens, /*rows=*/true);
}

size_t DeepSeek4Backend::snapshot_state_bytes_estimate(int tokens) const {
    // Cluster workers hold their own share of a snapshot; the head keeps
    // those whole.
    return cluster_ ? 0 : snapshot_bytes(tokens, /*rows=*/false);
}

bool DeepSeek4Backend::snapshot_drop_kv(int slot) {
    if (cluster_ || cfg_.paged_attention || !snapshot_used(slot)) return false;
    // Compaction allocates the state-only buffer before freeing the full snapshot.
    const size_t state_buf_bytes = snapshot_bytes(snapshots_[slot].cur_pos, /*rows=*/false);
    const size_t spare = live_snapshot_spare_bytes();
    if (spare != SIZE_MAX && state_buf_bytes > spare) {
        return false;
    }
    return deepseek4_snapshot_drop_rows(snapshots_[slot]);
}

bool DeepSeek4Backend::snapshot_state_only(int slot) const {
    return slot >= 0 && slot < PREFIX_SLOTS && snapshots_[slot].state_only;
}

size_t DeepSeek4Backend::snapshot_bytes(int tokens, bool rows) const {
    // Paged serving keeps no single-sequence snapshots.
    if (cfg_.paged_attention || !cache_.ctx || !snap_backend_ || tokens <= 0) {
        return 0;
    }
    // snapshot_save() stores the last logits and at most n_swa rows of DSpark
    // features, in the snapshot buffer and again in snapshot_aux_.
    const size_t n_logits = (size_t) std::max(0, w_.n_vocab);
    const size_t n_features = spec_drafter_
        ? (size_t) std::min(tokens, std::max(0, w_.n_swa)) *
              (size_t) spec_drafter_->n_target_layers * (size_t) w_.n_embd
        : 0;
    static const float kDeclared = 0.0f;  // declare reads sizes, never data
    DeepSeek4SnapshotAux aux;
    aux.logits = n_logits ? &kDeclared : nullptr;
    aux.n_logits = n_logits;
    aux.spec_feat = n_features ? &kDeclared : nullptr;
    aux.n_spec_feat = n_features;
    // Without its rows a snapshot is the layout of an empty prompt.
    const size_t bytes = ds4_declared_snapshot_bytes(
        cache_, w_, snap_backend_, rows ? tokens : 0, &aux);
    return bytes ? bytes + (n_logits + n_features) * sizeof(float) : 0;
}

namespace {

// Adds one cache buffer to `out`: K/V rows, compressor and HC state, and the
// rest of the allocation.
template <typename Layers>
void add_deepseek4_cache_memory(ModelBackend::MemoryReport::Cache & out,
                                const Layers & layers,
                                const ggml_tensor * hc_state,
                                ggml_backend_buffer_t buf) {
    const auto bytes = [](const ggml_tensor * t) {
        return t ? (uint64_t) ggml_nbytes(t) : (uint64_t) 0;
    };
    uint64_t kv = 0;
    uint64_t recurrent = bytes(hc_state);
    for (const auto & layer : layers) {
        kv += bytes(layer.raw_kv) + bytes(layer.comp_kv) + bytes(layer.index_comp_kv);
        recurrent += bytes(layer.attn_compressor.state_kv) +
                     bytes(layer.attn_compressor.state_score) +
                     bytes(layer.indexer_compressor.state_kv) +
                     bytes(layer.indexer_compressor.state_score);
    }
    const uint64_t allocated = ggml_backend_buffer_get_size(buf);
    out.kv_bytes += kv;
    out.recurrent_bytes += recurrent;
    out.other_bytes += allocated > kv + recurrent ? allocated - kv - recurrent : 0;
}

}  // namespace

ModelBackend::MemoryReport DeepSeek4Backend::memory_report() const {
    MemoryReport report;
    const bool paged = paged_cache_.buf != nullptr;
    if (paged || cache_.buf) {
        report.available = true;
        report.cache.host = ggml_backend_buffer_is_host(paged ? paged_cache_.buf : cache_.buf);
        if (paged) {
            report.cache.capacity_tokens = paged_cache_.plan.max_ctx;
            add_deepseek4_cache_memory(report.cache, paged_cache_.layers, nullptr,
                                       paged_cache_.buf);
        } else {
            report.cache.capacity_tokens = cache_.max_ctx;
            report.cache.live_tokens = cache_.cur_pos;
        }
        // The single-request cache: the whole cache in classic serving, image
        // slot 0's staging cache in paged serving, beside the other slots' ones.
        if (cache_.buf) {
            add_deepseek4_cache_memory(report.cache, cache_.layers, cache_.hc_state,
                                       cache_.buf);
            report.cache.other_bytes += deepseek4_cache_index_selection_bytes(cache_);
        }
        for (const auto & staging : image_staging_caches_) {
            if (!staging || !staging->buf) continue;
            add_deepseek4_cache_memory(report.cache, staging->layers,
                                       staging->hc_state, staging->buf);
            report.cache.other_bytes += deepseek4_cache_index_selection_bytes(*staging);
        }
        // DSpark reads its feature window and the last logits from host vectors.
        // Trimming a vector keeps its allocation, so count capacity, not size.
        report.cache.host_state_bytes =
            (last_logits_.capacity() + spec_feat_window_.capacity()) * sizeof(float);
        if (batch_engine_) {
            report.cache.host_state_bytes += batch_engine_->offload_host_bytes();
            batch_engine_->append_live_slots(report.cache.slots);
        }
        for (int slot = 0; slot < PREFIX_SLOTS; ++slot) {
            if (displaced_snapshots_[slot].buf) {
                report.cache.host_state_bytes +=
                    ggml_backend_buffer_get_size(displaced_snapshots_[slot].buf);
            }
        }
    }
    for (int slot = 0; slot < PREFIX_SLOTS; ++slot) {
        const auto & snap = snapshots_[slot];
        if (!snap.ctx || !snap.buf) continue;
        const auto & aux = snapshot_aux_[slot];
        const uint64_t host_copies =
            (aux.last_logits.capacity() + aux.spec_feat_window.capacity()) *
            sizeof(float) +
            aux.tokens.capacity() * sizeof(int32_t);
        report.snapshots.push_back({slot, snap.cur_pos,
                                    ggml_backend_buffer_get_size(snap.buf),
                                    ggml_backend_buffer_is_host(snap.buf),
                                    host_copies});
    }
    return report;
}

static OwnedSnapshot take_deepseek4_snapshot(DeepSeek4Snapshot & snap) {
    if (!snap.ctx || !snap.buf || snap.state_only || !snap.owns_storage ||
        !snap.meta_snap || !snap.last_logits_snap || !snap.spec_feat_snap) {
        free_deepseek4_snapshot(snap);
        return {};
    }
    // Zero-copy transfer of the host ggml context and buffer out of the slot.
    OwnedSnapshot out(snap.ctx, snap.buf, snap.cur_pos, -1);
    snap.ctx = nullptr;
    snap.buf = nullptr;
    snap.owns_storage = false;
    snap = DeepSeek4Snapshot{};
    return out;
}

ModelBackend::SnapshotRef DeepSeek4Backend::snapshot_ref(int slot) const {
    SnapshotRef ref;
    if (!snapshot_used(slot)) return ref;
    const auto & snap = snapshots_[slot];
    // A state-only snapshot is not a whole state to write or copy.
    ref.pooled = snap.state_only;
    // Only snapshots that carry the serialization sidecar are exportable.
    if (!snap.meta_snap || !snap.last_logits_snap || !snap.spec_feat_snap) {
        return ref;
    }
    ref.ctx = snap.ctx;
    ref.buf = snap.buf;
    ref.cur_pos = snap.cur_pos;
    ref.last_tok = -1;  // DeepSeek resumes from stored logits, not a seed token
    return ref;
}

OwnedSnapshot DeepSeek4Backend::snapshot_detach(int slot) {
    if (!snapshot_used(slot)) return {};
    if (batch_engine_) {
        batch_engine_->on_snapshot_changed(slot);
    }
    OwnedSnapshot out = take_deepseek4_snapshot(snapshots_[slot]);
    const uint64_t next_gen = next_snap_gen_++;
    snapshot_aux_[slot] = SnapshotAux{};
    snapshot_aux_[slot].gen = next_gen;
    return out;
}

OwnedSnapshot DeepSeek4Backend::snapshot_take_displaced(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return {};
    return take_deepseek4_snapshot(displaced_snapshots_[slot]);
}

void DeepSeek4Backend::snapshot_drop_displaced(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return;
    free_deepseek4_snapshot(displaced_snapshots_[slot]);
}

bool DeepSeek4Backend::snapshot_adopt(int slot, ggml_context * ctx,
                                      ggml_backend_buffer_t buf, int cur_pos,
                                      int32_t last_tok) {
    (void) last_tok;
    if (slot < 0 || slot >= PREFIX_SLOTS || !ctx || !buf || cur_pos <= 0) {
        return false;
    }
    auto reject = [&](const std::string & why) {
        std::fprintf(stderr,
                     "[deepseek4] snapshot adopt slot=%d pos=%d rejected: %s\n",
                     slot, cur_pos, why.c_str());
        return false;
    };

    // Structural rebind, then a full type/shape check against the geometry
    // the loaded weights imply. The live cache may be absent while the
    // target is parked; its capacity is checked when it exists and again by
    // deepseek4_snapshot_restore().
    DeepSeek4Snapshot snap;
    DeepSeek4SnapshotBindInfo info;
    if (!deepseek4_snapshot_bind(ctx, buf, nullptr, /*take_ownership=*/false, snap, &info)) {
        return reject("bind failed");
    }
    if (info.cur_pos != cur_pos) return reject("position mismatch");
    if (cfg_.paged_attention) {
        if (info.n_vocab != 0) return reject("paged snapshot vocab mismatch");
        if (w_.n_vocab > 0 && snap.meta_snap) {
            const int64_t tail_off = kDeepSeek4SnapMetaBase + 2 * (int64_t) info.n_layer;
            if (ggml_nelements(snap.meta_snap) >= tail_off + kDeepSeek4SnapMetaTail) {
                int32_t tail[kDeepSeek4SnapMetaTail] = {};
                ggml_backend_tensor_get(snap.meta_snap, tail,
                                        (size_t) tail_off * sizeof(int32_t),
                                        sizeof(tail));
                for (int j = 0; j < kDeepSeek4SnapMetaTail; ++j) {
                    if (tail[j] < -1 || tail[j] >= w_.n_vocab) {
                        return reject("engram token id out of range");
                    }
                }
            }
        }
    } else {
        if (info.n_vocab != w_.n_vocab) return reject("vocab mismatch");
    }
    const bool have_cache = cache_.ctx && cache_.layers.size() == (size_t) w_.n_layer;
    const int max_ctx_check = cfg_.paged_attention
        ? (paged_cache_.buf ? paged_cache_.plan.max_ctx : 0)
        : (have_cache ? cache_.max_ctx : 0);
    std::string why;
    if (!deepseek4_snapshot_validate(w_, max_ctx_check, snap, &why)) {
        return reject(why);
    }

    const size_t new_buf_bytes = ggml_backend_buffer_get_size(buf);
    const size_t old_slot_bytes =
        (snapshots_[slot].buf ? ggml_backend_buffer_get_size(snapshots_[slot].buf) : 0) +
        (snapshot_aux_[slot].last_logits.capacity() +
         snapshot_aux_[slot].spec_feat_window.capacity()) * sizeof(float) +
        snapshot_aux_[slot].tokens.capacity() * sizeof(int32_t);
    const bool load_aux_vecs = !cfg_.paged_attention;
    const size_t new_aux_bytes = load_aux_vecs
        ? ((size_t) info.n_vocab + (size_t) info.n_spec_feat) * sizeof(float)
        : 0;
    const size_t spare = live_snapshot_spare_bytes();
    if (spare != SIZE_MAX) {
        const size_t allow = snapshot_allowance_bytes();
        const size_t existing_other = resident_snapshot_bytes() - old_slot_bytes;
        if (allow == 0 || new_aux_bytes > spare ||
            (new_buf_bytes > old_slot_bytes && spare == 0) ||
            existing_other + new_aux_bytes > allow) {
            return reject("snapshot headroom exhausted");
        }
    }

    SnapshotAux aux;
    try {
        if (load_aux_vecs) {
            aux.last_logits.resize((size_t) info.n_vocab);
            ggml_backend_tensor_get(snap.last_logits_snap, aux.last_logits.data(), 0,
                                    aux.last_logits.size() * sizeof(float));
            aux.spec_feat_window.resize((size_t) info.n_spec_feat);
            if (info.n_spec_feat > 0) {
                ggml_backend_tensor_get(snap.spec_feat_snap, aux.spec_feat_window.data(),
                                        0, aux.spec_feat_window.size() * sizeof(float));
            }
        }
        aux.gen = next_snap_gen_++;
        aux.tokens.clear();
        aux.has_tokens = false;
        aux.used = true;
    } catch (const std::bad_alloc &) {
        return reject("out of memory");
    }

    snapshot_free(slot);
    snap.owns_storage = true;  // ownership of ctx/buf transfers on success
    snapshots_[slot] = snap;
    snapshot_aux_[slot] = std::move(aux);
    std::fprintf(stderr,
                 "[deepseek4] snapshot adopted slot=%d pos=%d size=%.1f MiB\n",
                 slot, cur_pos,
                 (double) ggml_backend_buffer_get_size(buf) / (1024.0 * 1024.0));
    return true;
}

bool DeepSeek4Backend::snapshot_restore(int slot, int rows_slot) {
    if (!snapshot_used(slot)) return false;
    const DeepSeek4Snapshot * rows_from =
        snapshots_[slot].state_only && rows_slot != slot && snapshot_used(rows_slot)
            ? &snapshots_[rows_slot] : nullptr;

    std::vector<float> restored_logits;
    std::vector<float> restored_features;
    try {
        restored_logits = snapshot_aux_[slot].last_logits;
        restored_features = snapshot_aux_[slot].spec_feat_window;
    } catch (const std::bad_alloc &) {
        return false;
    }

    int skip_tokens = 0;
    const auto & aux = snapshot_aux_[slot];
    if (!cache_has_images_ && !aux.has_images) {
        if (live_tokens_valid_ && aux.has_tokens) {
            const int max_cmp = std::min({cache_.cur_pos, snapshots_[slot].cur_pos,
                                          (int) live_tokens_.size(), (int) aux.tokens.size()});
            int lcp = 0;
            while (lcp < max_cmp && live_tokens_[(size_t) lcp] == aux.tokens[(size_t) lcp]) {
                ++lcp;
            }
            skip_tokens = std::max(skip_tokens, lcp);
        }
        if (live_source_gen_ != 0 && live_source_gen_ == aux.gen) {
            skip_tokens = std::max(skip_tokens, std::min({live_source_pos_, cache_.cur_pos, snapshots_[slot].cur_pos}));
        }
    }
    if (!deepseek4_snapshot_restore(snapshots_[slot], cache_, rows_from, backend_,
                                    skip_tokens, &w_.compress_ratios)) {
        live_tokens_.clear();
        live_tokens_valid_ = false;
        live_source_gen_ = 0;
        live_source_pos_ = 0;
        return false;
    }
    last_logits_ = std::move(restored_logits);
    spec_feat_window_ = std::move(restored_features);
    last_logits_pos_ = cache_.cur_pos;
    cache_has_images_ = aux.has_images;
    if (aux.has_tokens) {
        live_tokens_ = aux.tokens;
        live_tokens_valid_ = true;
    } else {
        live_tokens_.clear();
        live_tokens_valid_ = false;
    }
    live_source_gen_ = aux.gen;
    live_source_pos_ = cache_.cur_pos;
    return true;
}

GenerateResult DeepSeek4Backend::restore_and_generate_impl(
        int slot, const GenerateRequest & req, const DaemonIO & io) {
    GenerateResult result;
    if (!snapshot_used(slot)) {
        result.fail(GenerateErrorCode::InvalidSnapshotSlot);
        return result;
    }

    const int snap_pos = snapshot_cur_pos(slot);
    if (snap_pos > (int) req.prompt.size()) {
        std::fprintf(stderr,
                     "[pc] DeepSeek snapshot longer than prompt "
                     "(snap=%d > prompt=%zu) -- fresh prefill fallback\n",
                     snap_pos, req.prompt.size());
        return generate_impl(req, io);
    }
    if (!snapshot_restore(slot, req.restore_kv_slot)) {
        result.fail(GenerateErrorCode::BackendSpecific, "snapshot restore");
        return result;
    }
    prefill_retry_slot_ = slot;
    prefill_retry_rows_slot_ = req.restore_kv_slot;
    result = generate_from_state(req, io, snap_pos);
    prefill_retry_slot_ = -1;
    prefill_retry_rows_slot_ = -1;
    if (result.ok()) result.restored_prefix_tokens = snap_pos;
    return result;
}

ModelBackend::CompressResult DeepSeek4Backend::compress(
        const CompressRequest & req) {
    const auto results = compress_batch({req});
    return results.empty() ? CompressResult{} : results.front();
}

std::vector<ModelBackend::CompressResult> DeepSeek4Backend::compress_batch(
        const std::vector<CompressRequest> & requests) {
    bool was_parked = false;
    PFlashWindow window;
    window.tag = "deepseek4-pflash";
    // Parking releases target/cache buffers, including the expert backend.
    // Drain their queued work before releasing any of those dependencies.
    window.drain = [this] {
        if (backend_) ggml_backend_synchronize(backend_);
        if (spec_backend_) ggml_backend_synchronize(spec_backend_);
        if (expert_backend_) ggml_backend_synchronize(expert_backend_);
    };
    window.park = [&] {
        was_parked = parked_;
        return parked_ || park(ParkTarget::TargetModel);
    };
    window.unpark = [&] { return was_parked || unpark(ParkTarget::TargetModel); };
    window.release = [this] { release_pflash_drafter(); };
    window.shared_backends = {backend_, spec_backend_, expert_backend_};
    window.engine_max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 0;
    return pflash_compress_batch(pflash_drafter_ctx_, pflash_drafter_loaded_, requests, window);
}

bool DeepSeek4Backend::handle_compress(const std::string & line,
                                       const DaemonIO & io) {
    // Legacy wire format has no GPU/residency fields: retain backend-local
    // GPU 0 and KeepLoaded. HTTP uses the typed API for those controls.
    CompressRequest req;
    if (!pflash_parse_compress_line(line, req)) {
        std::fprintf(stderr, "[deepseek4-pflash] bad compress arguments\n");
        io.emit(-1);
        return false;
    }
    CompressResult result = compress(req);
    if (!result.ok) {
        std::fprintf(stderr, "[deepseek4-pflash] compression failed\n");
        io.emit(-1);
        return false;
    }
    for (int32_t token : result.compressed_ids) io.emit(token);
    io.emit(-1);
    return true;
}

void DeepSeek4Backend::release_pflash_drafter() {
    // A failed load can own a backend even before the loaded flag is set.
    luce::common::free_drafter(pflash_drafter_ctx_);
    pflash_drafter_loaded_ = false;
}

void DeepSeek4Backend::free_drafter() {
    // Keep the configured path so request-scoped residency and an explicit
    // later `unpark draft` can restore the DSpark model.
    release_spec_drafter(/*mark_parked=*/true);
    release_pflash_drafter();
}

void DeepSeek4Backend::maybe_save_routing_stats() {
    if (!routing_stats_ || routing_stats_out_path_.empty()) return;
    std::string err;
    if (!routing_stats_->save_csv(routing_stats_out_path_, &err)) {
        std::fprintf(stderr, "[deepseek4] failed to save routing stats %s: %s\n",
                     routing_stats_out_path_.c_str(), err.c_str());
    }
}

void DeepSeek4Backend::shutdown() {
    cache_.cluster_rt = nullptr;
    hooks_ = nullptr;
    if (cluster_) cluster_->free_scratch();   // device scratch belongs to backend_
    release_vision();
    maybe_save_routing_stats();
    free_drafter();
    for (int i = 0; i < PREFIX_SLOTS; i++) {
        snapshot_free(i);
        snapshot_drop_displaced(i);
    }
    batch_engine_.reset();
    free_deepseek4_paged_cache(paged_cache_);
    for (auto & cache : image_staging_caches_) free_deepseek4_cache(*cache);
    image_staging_caches_.clear();
    free_deepseek4_cache(cache_); live_tokens_.clear(); live_tokens_valid_ = false; live_source_gen_ = 0; live_source_pos_ = 0;
    expert_runtime_.reset();
    expert_cache_.destroy();
    stream_engine_.destroy();
    moe_hybrid_.reset();
    if (expert_backend_) {
        ggml_backend_free(expert_backend_);
        expert_backend_ = nullptr;
    }
    routing_stats_.reset();
    routing_stats_out_path_.clear();
    moe_placement_ = {};
    moe_decode_placement_ = {};
    release_vision();
    if (vision_backend_) { ggml_backend_free(vision_backend_); vision_backend_ = nullptr; }
    free_deepseek4_weights(w_);
    if (snap_backend_) { ggml_backend_free(snap_backend_); snap_backend_ = nullptr; }
    if (backend_) { ggml_backend_free(backend_); backend_ = nullptr; }
}

}  // namespace luce::common
