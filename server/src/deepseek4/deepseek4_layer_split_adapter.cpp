// DeepSeek4 layer-split adapter implementation.
//
// Splits DS4 layers across CUDA and AMD Halo GPUs. The first shard handles
// embedding + layers [0, split), the second handles layers [split, 43) + output.
// HC state is transferred between shards at the boundary.

#include "deepseek4_layer_split_adapter.h"
#include "deepseek4_roctx.h"
#include "deepseek4_internal.h"
#include "deepseek4_snapshot.h"
#include "common/layer_split_runtime.h"
#include "common/lora.h"
#include "common/gguf_inspect.h"
#include "common/platform_env.h"

#include "ggml-alloc.h"
#include "ggml-cuda.h"
#if defined(GGML_USE_CUDA)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace luce::common {

namespace {

using SplitClock = std::chrono::steady_clock;

static uint64_t split_elapsed_us(SplitClock::time_point start,
                                 SplitClock::time_point end) {
    return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
}


static int env_int(const char * name, int fallback) {
    const char * value = std::getenv(name);
    if (!value || !value[0]) return fallback;
    return std::atoi(value);
}

static double split_ms(uint64_t us) {
    return (double)us / 1000.0;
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
    dst.hc_post_attn_us += src.hc_post_attn_us;
    dst.hc_pre_ffn_us += src.hc_pre_ffn_us;
    dst.ffn_build_us += src.ffn_build_us;
    dst.ffn_compute_us += src.ffn_compute_us;
    dst.ffn_read_us += src.ffn_read_us;
    dst.hc_post_ffn_us += src.hc_post_ffn_us;
    dst.output_us += src.output_us;
}

static void log_split_tel(const char * phase,
                          int n_tokens,
                          const DeepSeek4StepTelemetry & local_tel,
                          uint64_t remote_forward_us,
                          uint64_t total_us) {
    std::fprintf(stderr,
        "[deepseek4-split-timing] %s tokens=%d total=%.1fms local=%.1fms remote=%.1fms "
        "embed=%.1fms hc_pre=%.1fms hc_pre_build=%.1fms hc_pre_input=%.1fms hc_pre_compute=%.1fms "
        "attn_build=%.1fms attn_compute=%.1fms attn_read=%.1fms "
        "ffn_build=%.1fms ffn_compute=%.1fms ffn_read=%.1fms hc_post=%.1fms output=%.1fms\n",
        phase, n_tokens, split_ms(total_us), split_ms(local_tel.total_us), split_ms(remote_forward_us),
        split_ms(local_tel.embed_us),
        split_ms(local_tel.hc_pre_attn_us + local_tel.hc_pre_ffn_us),
        split_ms(local_tel.hc_pre_build_us),
        split_ms(local_tel.hc_pre_input_us),
        split_ms(local_tel.hc_pre_compute_us),
        split_ms(local_tel.attn_build_us),
        split_ms(local_tel.attn_compute_us),
        split_ms(local_tel.attn_read_us),
        split_ms(local_tel.ffn_build_us),
        split_ms(local_tel.ffn_compute_us),
        split_ms(local_tel.ffn_read_us),
        split_ms(local_tel.hc_post_attn_us + local_tel.hc_post_ffn_us),
        split_ms(local_tel.output_us));
}

} // namespace

DeepSeek4LayerSplitAdapter::DeepSeek4LayerSplitAdapter(
        DeepSeek4LayerSplitAdapterConfig cfg)
    : cfg_(std::move(cfg)) {
    snapshots_.resize(PREFIX_SLOTS);
}

DeepSeek4LayerSplitAdapter::~DeepSeek4LayerSplitAdapter() {
    shutdown();
}

int DeepSeek4LayerSplitAdapter::estimate_cuda_layers_from_free_bytes(
        size_t free_bytes) {
    const uint64_t fixed_overhead = 2ULL * 1024 * 1024 * 1024;  // 2 GiB for KV cache + overhead
    // Estimate per-layer size from the model file. DS4 has 43 layers + embed/output.
    // Use file size if available, otherwise use conservative 1.9 GiB estimate.
    uint64_t per_layer_bytes = 1900ULL * 1024 * 1024;  // ~1.9 GiB default

    if ((uint64_t) free_bytes <= fixed_overhead) {
        return 1;
    }

    const uint64_t available = (uint64_t) free_bytes - fixed_overhead;
    const int max_layers = (int) (available / per_layer_bytes);
    return std::max(1, std::min(max_layers, 42));
}

size_t DeepSeek4LayerSplitAdapter::hc_state_elements(
        const DeepSeek4Weights & weights) {
    return (size_t) weights.n_hc * (size_t) weights.n_embd;
}

const float * DeepSeek4LayerSplitAdapter::local_shard_input(
        size_t shard_index,
        const std::vector<float> & token_embeddings,
        const std::vector<float> & hc_state) {
    return shard_index == 0 ? token_embeddings.data() : hc_state.data();
}

int DeepSeek4LayerSplitAdapter::compute_auto_split_layers() const {
    // Check env override first
    int override_layers = env_int("LUCE_DS4_CUDA_LAYERS", -1);
    if (override_layers > 0) {
        return override_layers;
    }

    size_t free_bytes = 0, total_bytes = 0;
#if defined(GGML_USE_CUDA)
    int gpu = cfg_.device.gpu;
    if (gpu < 0) gpu = 0;
    const cudaError_t set_device_err = cudaSetDevice(gpu);
    const cudaError_t mem_info_err =
        set_device_err == cudaSuccess
            ? cudaMemGetInfo(&free_bytes, &total_bytes)
            : set_device_err;
    if (mem_info_err != cudaSuccess) {
        free_bytes = 20ULL * 1024 * 1024 * 1024;
        total_bytes = 24ULL * 1024 * 1024 * 1024;
    }
#else
    // Fallback: assume 24GB GPU, 80% usable
    free_bytes = 20ULL * 1024 * 1024 * 1024;
    total_bytes = 24ULL * 1024 * 1024 * 1024;
#endif

    // DS4 layer memory estimation:
    // Per layer (for IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8 quantization):
    //   MoE experts: 256 experts × 3 matrices × (4096 × 2048) in IQ2_XXS ~ 1.5GB
    //   Attention (MLA): Q/KV projections + output in Q8 ~ 200MB
    //   Shared expert + HC + router + compressor ~ 100MB
    //   Total per layer ~ 1.9 GiB
    //
    // Plus fixed costs:
    //   Embedding: ~500MB
    //   Output head: ~500MB
    //   KV cache per layer: ~2MB at 8K ctx
    //   Safety margin: 1GB

    if ((uint64_t) free_bytes <= 2ULL * 1024 * 1024 * 1024) {
        std::fprintf(stderr, "[deepseek4-split] insufficient CUDA memory (%.1f GiB free)\n",
                     (double)free_bytes / (1024.0 * 1024.0 * 1024.0));
        return 1;  // Minimum 1 layer on CUDA
    }

    const int max_layers = estimate_cuda_layers_from_free_bytes(free_bytes);

    std::fprintf(stderr, "[deepseek4-split] auto-split: CUDA free=%.1f GiB, "
                 "estimated %d layers on CUDA, %d on Halo\n",
                 (double)free_bytes / (1024.0 * 1024.0 * 1024.0),
                 max_layers, 43 - max_layers);
    return max_layers;
}

bool DeepSeek4LayerSplitAdapter::load_shard_loras() {
    if (cfg_.loras.empty()) return true;
    if (shards_.empty()) return false;
    std::vector<LoraShardTarget> lora_shards;
    lora_shards.reserve(shards_.size());
    for (size_t i = 0; i < shards_.size(); ++i) {
        auto & shard = shards_[i];
        const bool is_last = (i + 1 == shards_.size());
        lora_shards.push_back(LoraShardTarget{
            build_deepseek4_lora_target_map(shard.weights, shard.layer_begin,
                                            shard.layer_end, is_last),
            shard.backend,
            &shard.weights.lora,
        });
    }
    const std::string expected_arch =
        shards_.front().weights.arch.empty() ? "deepseek4" : shards_.front().weights.arch;
    std::string lora_err;
    if (!load_lora_adapters_sharded(cfg_.loras, expected_arch, lora_shards,
                                    lora_digests_, lora_err)) {
        std::fprintf(stderr, "[deepseek4-split] LoRA load failed: %s\n",
                     lora_err.c_str());
        return false;
    }
    return true;
}

bool DeepSeek4LayerSplitAdapter::init() {
    if (cfg_.target_path.empty()) {
        std::fprintf(stderr, "[deepseek4-split] target_path is empty\n");
        return false;
    }
    if (!cfg_.loras.empty()) {
        const char * dense_tp = std::getenv("LUCE_DS4_DENSE_TP_MASK");
        if (dense_tp && std::atoi(dense_tp) > 0) {
            std::fprintf(stderr,
                "[deepseek4-split] --lora is not supported with LUCE_DS4_DENSE_TP_MASK\n");
            return false;
        }
    }

    // Determine layer split configuration
    DevicePlacement device = cfg_.device;
    if (!device.is_layer_split()) {
        // Auto-compute split: CUDA gets first N layers, Halo gets the rest
        int cuda_layers = compute_auto_split_layers();
        int local_gpu = device.gpu >= 0 ? device.gpu : 0;
        if (cuda_layers >= 43) {
            // All layers on CUDA — single shard, no split needed
            device.layer_split_gpus = {local_gpu};
            device.layer_split_weights = {1.0};
        } else {
            device.layer_split_gpus = {local_gpu, 0};
            device.layer_split_weights = {(double)cuda_layers, (double)(43 - cuda_layers)};
        }
    }

    // When remote_target_shard is configured, use mixed (IPC) path only if
    // there are actually remote layers to offload.
    if (cfg_.remote_target_shard.enabled() && device.layer_split_gpus.size() > 1) {
        return init_mixed_target_split_full(device);
    }
    if (cfg_.remote_target_shard.enabled()) {
        std::fprintf(stderr,
                     "[deepseek4-split] remote target shard configured but no remote layers selected; "
                     "using single-shard target path\n");
    }

    // Single-shard path: all layers on one GPU (monolithic)
    if (device.layer_split_gpus.size() <= 1) {
        shards_.resize(1);
        auto & shard = shards_[0];
        shard.gpu = device.layer_split_gpus.empty() ? 0 : device.layer_split_gpus[0];
        shard.layer_begin = 0;
        shard.layer_end = 43;
        shard.backend = ggml_backend_cuda_init(shard.gpu);
        if (!shard.backend) {
            std::fprintf(stderr, "[deepseek4-split] CUDA backend init failed gpu=%d\n", shard.gpu);
            return false;
        }

        const int max_ctx = device.max_ctx > 0 ? device.max_ctx : 8192;
        TargetLoadPlan plan;
        plan.layer_begin = 0;
        plan.layer_end = 43;
        plan.load_output = true;

        if (!load_deepseek4_gguf_partial(cfg_.target_path, shard.backend, plan, shard.weights)) {
            std::fprintf(stderr, "[deepseek4-split] failed to load single shard\n");
            return false;
        }
        if (!load_shard_loras()) {
            return false;
        }
        if (!create_deepseek4_cache(shard.backend, shard.weights, max_ctx, shard.cache)) {
            std::fprintf(stderr, "[deepseek4-split] failed to create cache\n");
            return false;
        }
        hc_state_.resize(hc_state_elements(shard.weights), 0.0f);
        std::fprintf(stderr, "[deepseek4-split] single shard: gpu=%d layers=[0,43) (+output)\n", shard.gpu);
        return true;
    }

    // Multi-GPU local path (multiple CUDA GPUs available)
    LayerSplitRuntimeInit runtime_cfg;
    runtime_cfg.target_path = cfg_.target_path.c_str();
    runtime_cfg.device = &device;
    runtime_cfg.log_prefix = "deepseek4-split";

    if (!init_layer_split_runtime(runtime_cfg, shards_, snapshot_backends_)) {
        std::fprintf(stderr, "[deepseek4-split] init_layer_split_runtime failed\n");
        return false;
    }

    // Load weights for each shard before attaching LoRAs and allocating caches.
    const int max_ctx = device.max_ctx > 0 ? device.max_ctx : 8192;
    for (size_t i = 0; i < shards_.size(); ++i) {
        auto & shard = shards_[i];
        const bool is_last = (i == shards_.size() - 1);

        TargetLoadPlan plan;
        plan.layer_begin = shard.layer_begin;
        plan.layer_end = shard.layer_end;
        // First shard needs tok_embd for embedding; last shard needs output head.
        // load_output loads all global tensors; tok_embd stays on CPU anyway.
        plan.load_output = (i == 0 || is_last);

        if (!load_deepseek4_gguf_partial(cfg_.target_path, shard.backend, plan, shard.weights)) {
            std::fprintf(stderr, "[deepseek4-split] failed to load shard %zu (layers %d-%d)\n",
                         i, shard.layer_begin, shard.layer_end);
            return false;
        }
    }
    if (!load_shard_loras()) {
        return false;
    }
    for (size_t i = 0; i < shards_.size(); ++i) {
        auto & shard = shards_[i];
        const bool is_last = (i == shards_.size() - 1);

        if (!create_deepseek4_cache(shard.backend, shard.weights, max_ctx, shard.cache)) {
            std::fprintf(stderr, "[deepseek4-split] failed to create cache for shard %zu\n", i);
            return false;
        }

        std::fprintf(stderr, "[deepseek4-split] shard %zu: gpu=%d layers=[%d,%d) %s\n",
                     i, shard.gpu, shard.layer_begin, shard.layer_end,
                     is_last ? "(+output)" : "");
    }

    // Initialize HC state (4 streams × n_embd)
    if (!shards_.empty()) {
        hc_state_.resize(hc_state_elements(shards_[0].weights), 0.0f);
    }

    std::fprintf(stderr, "[deepseek4-split] initialized with %zu local shards\n", shards_.size());
    return true;
}

bool DeepSeek4LayerSplitAdapter::init_mixed_target_split_full(const DevicePlacement & device) {
    if (!cfg_.loras.empty()) {
        std::fprintf(stderr,
            "[deepseek4-split] --lora is not supported with remote target shard IPC\n");
        return false;
    }
    // Mixed target split: local CUDA shard + remote Halo shard via IPC daemon.
    // Only the first shard runs locally; remaining layers handled by remote daemon.

    const auto info = inspect_gguf_model_info(cfg_.target_path.c_str());
    const int n_layer = info.n_layer;
    if (n_layer <= 0) {
        std::fprintf(stderr, "[deepseek4-split] failed to inspect target layer count\n");
        return false;
    }

    const auto ranges = compute_layer_ranges(
        n_layer, (int)device.layer_split_gpus.size(),
        device.layer_split_weights);
    if (ranges.size() != device.layer_split_gpus.size()) {
        std::fprintf(stderr, "[deepseek4-split] bad layer split\n");
        return false;
    }

    // Initialize only the local (first) shard
    shards_.resize(1);
    auto & local_shard = shards_[0];
    local_shard.gpu = device.layer_split_gpus[0];
    local_shard.layer_begin = ranges[0].begin;
    local_shard.layer_end = ranges[0].end;
    local_shard.backend = ggml_backend_cuda_init(local_shard.gpu);
    if (!local_shard.backend) {
        std::fprintf(stderr, "[deepseek4-split] local backend init failed gpu=%d\n",
                     local_shard.gpu);
        return false;
    }

    // Load weights for local shard
    const int max_ctx = device.max_ctx > 0 ? device.max_ctx : 8192;
    TargetLoadPlan plan;
    plan.layer_begin = local_shard.layer_begin;
    plan.layer_end = local_shard.layer_end;
    // load_output=true so we get token_embd (needed for embedding on first shard).
    // output_norm/output weights are loaded but unused — small cost relative to layers.
    plan.load_output = (local_shard.layer_begin == 0);

    if (!load_deepseek4_gguf_partial(cfg_.target_path, local_shard.backend, plan, local_shard.weights)) {
        std::fprintf(stderr, "[deepseek4-split] failed to load local shard layers [%d,%d)\n",
                     local_shard.layer_begin, local_shard.layer_end);
        return false;
    }

    if (!create_deepseek4_cache(local_shard.backend, local_shard.weights, max_ctx, local_shard.cache)) {
        std::fprintf(stderr, "[deepseek4-split] failed to create local cache\n");
        return false;
    }

    std::fprintf(stderr, "[deepseek4-split] local shard: gpu=%d layers=[%d,%d)\n",
                 local_shard.gpu, local_shard.layer_begin, local_shard.layer_end);

    // Initialize HC state
    hc_state_.resize(hc_state_elements(local_shard.weights), 0.0f);

    // Launch remote IPC daemon for remaining layers
    std::vector<int> remote_gpus;
    std::vector<int> remote_layer_begins;
    std::vector<int> remote_layer_ends;
    for (size_t i = 1; i < device.layer_split_gpus.size(); ++i) {
        remote_gpus.push_back(device.layer_split_gpus[i]);
        remote_layer_begins.push_back(ranges[i].begin);
        remote_layer_ends.push_back(ranges[i].end);
    }
    if (remote_gpus.empty() || remote_layer_begins.empty() || remote_layer_ends.empty()) {
        std::fprintf(stderr,
                     "[deepseek4-split] mixed target split requires at least one remote shard\n");
        return false;
    }

    TargetShardIpcLaunchConfig launch_cfg;
    launch_cfg.mode = BackendIpcMode::DeepSeek4TargetShard;
    launch_cfg.bin = cfg_.remote_target_shard.ipc_bin;
    launch_cfg.target_path = cfg_.target_path;
    launch_cfg.gpus = remote_gpus;
    launch_cfg.layer_begins = remote_layer_begins;
    launch_cfg.layer_ends = remote_layer_ends;
    launch_cfg.max_ctx = max_ctx;
    launch_cfg.hidden = local_shard.weights.n_embd * local_shard.weights.n_hc;  // full HC state
    launch_cfg.vocab = local_shard.weights.n_vocab;
    launch_cfg.max_tokens = std::max(1, max_ctx);
    launch_cfg.work_dir = cfg_.remote_target_shard.work_dir;

    if (!remote_target_shard_.start(launch_cfg)) {
        std::fprintf(stderr, "[deepseek4-split] failed to start remote target shard layers=[%d,%d)\n",
                     remote_layer_begins.front(), remote_layer_ends.back());
        return false;
    }

    std::fprintf(stderr, "[deepseek4-split] remote shard: layers=[%d,%d) via IPC daemon\n",
                 remote_layer_begins.front(), remote_layer_ends.back());

    // Snapshot backends for local shard only
    auto shard_metas = layer_split_shard_metas(shards_);
    if (!init_layer_split_snapshot_backends(shard_metas, snapshot_backends_, "deepseek4-split")) {
        return false;
    }

    std::fprintf(stderr, "[deepseek4-split] initialized mixed split: %d local + %d remote layers\n",
                 local_shard.layer_end - local_shard.layer_begin,
                 remote_layer_ends.back() - remote_layer_begins.front());
    return true;
}

bool DeepSeek4LayerSplitAdapter::init_mixed_target_split() {
    // Legacy — unused now, mixed init is done via init_mixed_target_split_full()
    return false;
}

void DeepSeek4LayerSplitAdapter::begin_request(const GenerateRequest & req) {
    sampler_ = req.sampler;
    if (req.do_sample) {
        sampler_rng_.seed(request_rng_seed(sampler_));
    }
}

void DeepSeek4LayerSplitAdapter::reset_request_state() {
    cur_pos_ = 0;
    last_tok_ = -1;
    std::fill(hc_state_.begin(), hc_state_.end(), 0.0f);

    // Reset the backing tensors as well as their logical positions. The
    // compressor uses double-buffered state, so merely rewinding the counters
    // lets a new request pool over rows left by the previous request.
    for (auto & shard : shards_) {
        reset_deepseek4_cache(shard.cache);
    }

    if (remote_target_shard_.active() &&
        !remote_target_shard_.reset_request_state()) {
        std::fprintf(stderr,
                     "[deepseek4-split] remote shard reset_request_state failed\n");
    }

    prefill_last_logits_.clear();
    live_tokens_.clear();
    live_tokens_valid_ = true;
    live_source_gen_ = 0;
    live_source_pos_ = 0;
}

bool DeepSeek4LayerSplitAdapter::run_forward(
        const std::vector<int32_t> & tokens,
        int base_pos,
        int & last_tok,
        std::vector<float> * logits_out) {
    if (shards_.empty() || tokens.empty()) return false;

    const bool timing = env_flag_enabled("LUCE_DS4_TIMING");
    const auto forward_t0 = SplitClock::now();
    const int n_tokens = (int)tokens.size();
    const int n_embd = shards_[0].weights.n_embd;

    // Embed tokens on first shard
    auto & first_shard = shards_[0];
    std::vector<float> embed((size_t)n_embd * n_tokens);
    const auto embed_t0 = SplitClock::now();
    if (!first_shard.weights.embedder.embed(tokens.data(), n_tokens, embed.data())) {
        std::fprintf(stderr, "[deepseek4-split] embedding failed on first shard\n");
        return false;
    }
    DeepSeek4StepTelemetry tel_acc;
    if (timing) tel_acc.embed_us = split_elapsed_us(embed_t0, SplitClock::now());

    // If using mixed target split (remote Halo shard), delegate to that path
    if (use_mixed_target_split()) {
        return run_mixed_forward(tokens, base_pos, last_tok, logits_out);
    }

    // Local multi-GPU path: run each shard's layers sequentially
    // Pass HC state between shards at boundaries
    for (size_t si = 0; si < shards_.size(); ++si) {
        auto & shard = shards_[si];
        const bool is_last = (si == shards_.size() - 1);
        std::vector<float> * shard_logits = is_last ? logits_out : nullptr;
        DeepSeek4StepTelemetry step_tel;
        const float * shard_input = local_shard_input(si, embed, hc_state_);

        if (!deepseek4_step_layer_range(
                shard.backend, shard.gpu, shard.weights, shard.cache,
                hc_state_, shard_input, n_tokens, base_pos,
                shard.layer_begin, shard.layer_end,
                shard_logits, tokens.data(), timing ? &step_tel : nullptr)) {
            std::fprintf(stderr, "[deepseek4-split] forward failed on shard %zu\n", si);
            live_tokens_.clear();
            live_tokens_valid_ = false;
            live_source_gen_ = 0;
            live_source_pos_ = 0;
            return false;
        }
        if (timing) add_step_tel(tel_acc, step_tel);
    }

    if (base_pos == 0) {
        live_tokens_.assign(tokens.begin(), tokens.end());
        live_tokens_valid_ = true;
        live_source_gen_ = 0;
        live_source_pos_ = 0;
    } else {
        if (live_tokens_valid_ && base_pos <= (int) live_tokens_.size()) {
            live_tokens_.resize((size_t) base_pos);
            live_tokens_.insert(live_tokens_.end(), tokens.begin(), tokens.end());
        } else {
            live_tokens_.clear();
            live_tokens_valid_ = false;
        }
        if (base_pos < live_source_pos_) {
            live_source_pos_ = base_pos;
        }
    }
    cur_pos_ = base_pos + n_tokens;
    if (logits_out && !logits_out->empty()) {
        const auto best = std::max_element(logits_out->begin(), logits_out->end());
        last_tok = (int)std::distance(logits_out->begin(), best);
        prefill_last_logits_ = *logits_out;
    } else {
        last_tok = tokens.back();
    }
    last_tok_ = last_tok;

    if (timing) {
        const uint64_t total_us = split_elapsed_us(forward_t0, SplitClock::now());
        log_split_tel("local-forward", n_tokens, tel_acc, 0, total_us);
    }
    return true;
}

bool DeepSeek4LayerSplitAdapter::run_mixed_forward(
        const std::vector<int32_t> & tokens,
        int base_pos,
        int & last_tok,
        std::vector<float> * logits_out) {
    if (!use_mixed_target_split() || tokens.empty()) return false;

    const bool timing = env_flag_enabled("LUCE_DS4_TIMING");
    const auto forward_t0 = SplitClock::now();
    const int n_tokens = (int)tokens.size();
    const int n_embd = shards_[0].weights.n_embd;

    // Run local shard (first N layers on CUDA)
    auto & local_shard = shards_[0];
    std::vector<float> embed((size_t)n_embd * n_tokens);
    const auto embed_t0 = SplitClock::now();
    if (!local_shard.weights.embedder.embed(tokens.data(), n_tokens, embed.data())) {
        std::fprintf(stderr, "[deepseek4-split] embedding failed on local shard\n");
        return false;
    }
    DeepSeek4StepTelemetry local_tel;
    if (timing) local_tel.embed_us = split_elapsed_us(embed_t0, SplitClock::now());

    // Run only the local shard's layer range, getting hidden state output
    std::vector<float> hidden_out;
    if (!deepseek4_step_layer_range(local_shard.backend, local_shard.gpu, local_shard.weights,
                                     local_shard.cache, hc_state_,
                                     embed.data(), n_tokens, base_pos,
                                     local_shard.layer_begin, local_shard.layer_end,
                                     &hidden_out, tokens.data(), timing ? &local_tel : nullptr)) {
        std::fprintf(stderr, "[deepseek4-split] local shard forward failed\n");
        return false;
    }

    // Send boundary activation (hidden state) to remote shard
    TargetShardForwardRequest req;
    req.base_pos = base_pos;
    req.n_tokens = n_tokens;
    req.boundary_activation = &hidden_out;
    req.token_ids = &tokens;
    req.want_logits = (logits_out != nullptr);
    req.semantic_phase = deepseek4_roctx_current_phase();

    TargetShardForwardResponse resp;
    std::vector<float> remote_logits;
    if (logits_out) resp.logits_out = &remote_logits;

    const auto remote_t0 = SplitClock::now();
    if (!remote_target_shard_.forward(req, resp)) {
        std::fprintf(stderr, "[deepseek4-split] remote shard forward failed\n");
        return false;
    }
    const uint64_t remote_forward_us = split_elapsed_us(remote_t0, SplitClock::now());

    if (base_pos == 0) {
        live_tokens_.assign(tokens.begin(), tokens.end());
        live_tokens_valid_ = true;
        live_source_gen_ = 0;
        live_source_pos_ = 0;
    } else {
        if (live_tokens_valid_ && base_pos <= (int) live_tokens_.size()) {
            live_tokens_.resize((size_t) base_pos);
            live_tokens_.insert(live_tokens_.end(), tokens.begin(), tokens.end());
        } else {
            live_tokens_.clear();
            live_tokens_valid_ = false;
        }
        if (base_pos < live_source_pos_) {
            live_source_pos_ = base_pos;
        }
    }
    cur_pos_ = base_pos + n_tokens;
    last_tok = resp.last_tok >= 0 ? resp.last_tok : tokens.back();
    last_tok_ = last_tok;

    if (logits_out && !remote_logits.empty()) {
        *logits_out = std::move(remote_logits);
        prefill_last_logits_ = *logits_out;
    }

    if (timing) {
        const uint64_t total_us = split_elapsed_us(forward_t0, SplitClock::now());
        log_split_tel("mixed-forward", n_tokens, local_tel, remote_forward_us, total_us);
    }
    return true;
}

bool DeepSeek4LayerSplitAdapter::prefill(
        const std::vector<int32_t> & prompt,
        int base_pos,
        int & last_tok) {
    const InferencePhase phase = shards_.empty()
        ? InferencePhase::Exact
        : deepseek4_roctx_prefill_phase(
            prefill_attention_mode_name(shards_.front().cache.prefill_mode));
    const DeepSeek4RoctxPhaseScope roctx_phase(phase);
    const int n_layers = shards_.empty() ? -1 : shards_.front().weights.n_layer;
    const DeepSeek4RoctxRange roctx_range(
        "ds4.prefill",
        {phase, static_cast<int>(prompt.size()), 0, n_layers,
         cfg_.device.gpu});
    const int chunk_size = cfg_.chunk > 0 ? cfg_.chunk : 512;
    const int n_prompt = (int)prompt.size();

    for (int offset = 0; offset < n_prompt; offset += chunk_size) {
        const int chunk_end = std::min(offset + chunk_size, n_prompt);
        std::vector<int32_t> chunk(prompt.begin() + offset,
                                    prompt.begin() + chunk_end);

        std::vector<float> * logits_out =
            (chunk_end >= n_prompt) ? &prefill_last_logits_ : nullptr;

        if (!run_forward(chunk, base_pos + offset, last_tok, logits_out)) {
            return false;
        }
    }
    return true;
}

bool DeepSeek4LayerSplitAdapter::decode_ar(
        int last_tok_in,
        int committed,
        ThinkingBudget & budget,
        const std::vector<int32_t> & history_prefix,
        std::vector<int32_t> & out_tokens,
        const DaemonIO & io) {
    const DeepSeek4RoctxPhaseScope roctx_phase(InferencePhase::Decode);
    if (shards_.empty()) return false;

    const DeepSeek4Weights & w = shards_[0].weights;
    const int vocab = w.n_vocab;
    auto is_eos = [&w](int tok) -> bool {
        return deepseek4_is_eos_tok(tok, w);
    };

    LayerSplitForwardStep forward_one = [this](
            const std::vector<int32_t> & tokens,
            int committed_pos,
            int & next_tok,
            std::vector<float> * logits_out) -> bool {
        const int kv_pos = std::max(0, committed_pos - 1);
        std::vector<float> greedy_logits;
        std::vector<float> * target_logits =
            logits_out ? logits_out : (!use_mixed_target_split() ? &greedy_logits : nullptr);
        return run_forward(tokens, kv_pos, next_tok, target_logits);
    };

    return run_layer_split_ar_decode(
        last_tok_in, committed, budget, vocab,
        prefill_last_logits_, sampler_, sampler_rng_,
        history_prefix,
        forward_one, is_eos, out_tokens, io);
}

namespace {

// Adapter-level tensors stored next to the shard snapshots in the merged
// context: hc_state / prefill logits vectors and a small I32 meta.
constexpr int kDs4SplitMetaVersion = 1;
constexpr int kDs4SplitMetaLen = 6;  // version, n_shards, cur_pos, last_tok, hc_len, logits_len
const char * const kDs4SplitMetaName   = "ls_meta";
const char * const kDs4SplitHcName     = "ls_hc_state";
const char * const kDs4SplitLogitsName = "ls_prefill_logits";

std::string ds4_split_prefix(size_t shard_idx) {
    return "ls" + std::to_string(shard_idx) + "_";
}

ggml_tensor * ds4_split_new_vec(ggml_context * ctx, const char * name, size_t len) {
    // Variable length in ne[1] (normalized by the ondisk layout fingerprint).
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, (int64_t) std::max<size_t>(1, len));
    if (t) ggml_set_name(t, name);
    return t;
}

void ds4_split_set_vec(ggml_tensor * t, const std::vector<float> & v) {
    if (!v.empty()) ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
}

}  // namespace

// One merged host context per slot holds every shard snapshot (prefixed
// ls<shard>_) plus the adapter-level tensors. The shard snapshots alias that
// context (owns_storage=false); the slot owns it. The same context is what
// the ondisk prefix cache serializes, so there is no second copy.
size_t DeepSeek4LayerSplitAdapter::split_snapshot_ctx_bytes() const {
    size_t n_tensors = 3;
    for (const auto & shard : shards_) {
        n_tensors += deepseek4_snapshot_tensor_count(shard.cache.n_layer, /*with_aux=*/true);
    }
    return ggml_tensor_overhead() * (n_tensors + 8) + 4096;
}

bool DeepSeek4LayerSplitAdapter::declare_split_snapshot(
        ggml_context * ctx, int tokens, size_t logits_len,
        std::vector<DeepSeek4Snapshot> & shard_snaps,
        ggml_tensor *& meta, ggml_tensor *& hc, ggml_tensor *& logits) const {
    // Shard snapshots carry an (empty) aux sidecar so each one has the meta
    // tensor deepseek4_snapshot_bind() needs after an ondisk reload.
    const DeepSeek4SnapshotAux empty_aux;
    shard_snaps.assign(shards_.size(), DeepSeek4Snapshot{});
    for (size_t i = 0; i < shards_.size(); ++i) {
        const auto & shard = shards_[i];
        const std::string prefix = ds4_split_prefix(i);
        bool declared = false;
        if (tokens < 0) {
            declared = deepseek4_snapshot_declare(
                ctx, shard.cache, prefix.c_str(), &empty_aux, shard_snaps[i]);
        } else {
            // A shard's cache spans every model layer, but only its own
            // range gains compressed rows.
            declared = deepseek4_snapshot_declare_at(
                ctx, shard.cache, tokens, shard.weights.compress_ratios,
                shard.layer_begin, shard.layer_end, prefix.c_str(), &empty_aux,
                shard_snaps[i]);
        }
        if (!declared) return false;
        shard_snaps[i].owns_storage = false;
    }
    meta = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kDs4SplitMetaLen);
    hc = ds4_split_new_vec(ctx, kDs4SplitHcName, hc_state_.size());
    logits = ds4_split_new_vec(ctx, kDs4SplitLogitsName, logits_len);
    if (!meta || !hc || !logits) return false;
    ggml_set_name(meta, kDs4SplitMetaName);
    return true;
}

size_t DeepSeek4LayerSplitAdapter::snapshot_bytes_estimate(int tokens) const {
    // A mixed split keeps part of every snapshot in the remote shard process.
    if (shards_.empty() || tokens <= 0 || use_mixed_target_split()) return 0;
    // Before the first request no logits exist yet; a saved snapshot holds
    // one row of vocabulary logits.
    size_t logits_len = prefill_last_logits_.size();
    if (logits_len == 0) {
        for (const auto & shard : shards_) {
            logits_len = std::max(logits_len, (size_t) std::max(0, shard.weights.n_vocab));
        }
    }
    ggml_init_params ip{};
    ip.mem_size = split_snapshot_ctx_bytes();
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return 0;
    std::vector<DeepSeek4Snapshot> shard_snaps;
    ggml_tensor * meta = nullptr;
    ggml_tensor * hc = nullptr;
    ggml_tensor * logits = nullptr;
    size_t bytes = 0;
    if (declare_split_snapshot(ctx, tokens, logits_len, shard_snaps, meta, hc, logits)) {
        bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(
            ctx, ggml_backend_cpu_buffer_type());
    }
    ggml_free(ctx);
    // snapshot_save() also keeps host copies of the HC state and logits.
    return bytes ? bytes + (hc_state_.size() + logits_len) * sizeof(float) : 0;
}

bool DeepSeek4LayerSplitAdapter::snapshot_save(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS || shards_.empty()) return false;
    if (hc_state_.size() > (size_t) std::numeric_limits<int>::max() ||
        prefill_last_logits_.size() > (size_t) std::numeric_limits<int>::max()) {
        return false;
    }
    auto & snap = snapshots_[(size_t) slot];
    snapshot_free(slot);
    snap.shards.assign(shards_.size(), DeepSeek4Snapshot{});

    ggml_init_params ip{};
    ip.mem_size = split_snapshot_ctx_bytes();
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;

    auto fail = [&]() {
        for (auto & shard_snap : snap.shards) shard_snap = DeepSeek4Snapshot{};
        ggml_free(ctx);
        return false;
    };

    ggml_tensor * meta = nullptr;
    ggml_tensor * hc = nullptr;
    ggml_tensor * logits = nullptr;
    if (!declare_split_snapshot(ctx, /*tokens=*/-1, prefill_last_logits_.size(),
                                snap.shards, meta, hc, logits)) {
        return fail();
    }

    ggml_backend_buffer_t buf =
        ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    if (!buf) return fail();
    ggml_backend_buffer_clear(buf, 0);

    // From here on the slot owns ctx/buf; snapshot_free() releases them and
    // the remote shard's slot together on every later failure path.
    snap.ctx = ctx;
    snap.buf = buf;
    const DeepSeek4SnapshotAux empty_aux;
    for (size_t i = 0; i < shards_.size(); ++i) {
        snap.shards[i].ctx = ctx;
        snap.shards[i].buf = buf;
        if (!deepseek4_snapshot_fill(shards_[i].cache, &empty_aux, snap.shards[i],
                                     shards_[i].backend, /*sync_backend=*/false)) {
            for (size_t j = 0; j <= i; ++j) {
                if (shards_[j].backend) ggml_backend_synchronize(shards_[j].backend);
            }
            snapshot_free(slot);
            return false;
        }
    }
    for (size_t i = 0; i < shards_.size(); ++i) {
        if (shards_[i].backend) ggml_backend_synchronize(shards_[i].backend);
    }
    if (use_mixed_target_split() && !remote_target_shard_.snapshot_save(slot)) {
        snapshot_free(slot);
        return false;
    }

    const int32_t m[kDs4SplitMetaLen] = {
        kDs4SplitMetaVersion, (int32_t) shards_.size(), cur_pos_, last_tok_,
        (int32_t) hc_state_.size(), (int32_t) prefill_last_logits_.size(),
    };
    ggml_backend_tensor_set(meta, m, 0, sizeof(m));
    ds4_split_set_vec(hc, hc_state_);
    ds4_split_set_vec(logits, prefill_last_logits_);

    snap.cur_pos = cur_pos_;
    snap.last_tok = last_tok_;
    snap.hc_state = hc_state_;
    snap.prefill_last_logits = prefill_last_logits_;
    snap.gen = next_snap_gen_++;
    if (live_tokens_valid_ && (int) live_tokens_.size() >= cur_pos_) {
        snap.tokens.assign(live_tokens_.begin(), live_tokens_.begin() + cur_pos_);
        snap.has_tokens = true;
    } else {
        snap.tokens.clear();
        snap.has_tokens = false;
    }
    live_source_gen_ = snap.gen;
    live_source_pos_ = cur_pos_;
    snap.used = true;
    return true;
}

ModelBackend::MemoryReport DeepSeek4LayerSplitAdapter::memory_report() const {
    ModelBackend::MemoryReport report;
    const auto bytes = [](const ggml_tensor * t) {
        return t ? static_cast<uint64_t>(ggml_nbytes(t)) : static_cast<uint64_t>(0);
    };
    ggml_backend_buffer_t first_buf = nullptr;
    for (const auto & shard : shards_) {
        const auto & cache = shard.cache;
        if (!cache.buf) continue;
        if (!first_buf) first_buf = cache.buf;
        uint64_t kv = 0;
        uint64_t recurrent = bytes(cache.hc_state);
        for (const auto & layer : cache.layers) {
            kv += bytes(layer.raw_kv) + bytes(layer.comp_kv) + bytes(layer.index_comp_kv);
            recurrent += bytes(layer.attn_compressor.state_kv) +
                         bytes(layer.attn_compressor.state_score) +
                         bytes(layer.indexer_compressor.state_kv) +
                         bytes(layer.indexer_compressor.state_score);
        }
        const uint64_t allocated = static_cast<uint64_t>(ggml_backend_buffer_get_size(cache.buf));
        report.cache.kv_bytes += kv;
        report.cache.recurrent_bytes += recurrent;
        report.cache.other_bytes +=
            (allocated > kv + recurrent ? allocated - kv - recurrent : 0) +
            deepseek4_cache_index_selection_bytes(cache);
    }
    if (first_buf) {
        report.available = true;
        report.cache.host = ggml_backend_buffer_is_host(first_buf);
        report.cache.capacity_tokens = shards_.front().cache.max_ctx;
        report.cache.live_tokens = cur_pos_;
        report.cache.host_state_bytes =
            (hc_state_.capacity() + prefill_last_logits_.capacity()) * sizeof(float) +
            live_tokens_.capacity() * sizeof(int32_t);
    }
    for (size_t slot = 0; slot < snapshots_.size(); ++slot) {
        const auto & snap = snapshots_[slot];
        if (!snap.used || !snap.ctx || !snap.buf) continue;
        // Every shard snapshot in snap.shards aliases the single merged CPU
        // buffer snap.buf; count snap.buf once.
        const uint64_t host_copy =
            (snap.hc_state.capacity() + snap.prefill_last_logits.capacity()) * sizeof(float) +
            snap.tokens.capacity() * sizeof(int32_t);
        report.snapshots.push_back({static_cast<int>(slot), snap.cur_pos,
                                    static_cast<uint64_t>(ggml_backend_buffer_get_size(snap.buf)),
                                    ggml_backend_buffer_is_host(snap.buf),
                                    host_copy});
    }
    return report;
}

ModelBackend::SnapshotRef DeepSeek4LayerSplitAdapter::snapshot_ref(int slot) const {
    ModelBackend::SnapshotRef ref;
    // Remote (IPC) shards are not part of the merged context: memory-only.
    if (!snapshot_used(slot) || use_mixed_target_split()) return ref;
    const auto & snap = snapshots_[(size_t) slot];
    ref.ctx = snap.ctx;
    ref.buf = snap.buf;
    ref.cur_pos = snap.cur_pos;
    ref.last_tok = snap.last_tok;
    return ref;
}

bool DeepSeek4LayerSplitAdapter::snapshot_adopt(int slot, ggml_context * ctx,
                                                ggml_backend_buffer_t buf,
                                                int cur_pos, int32_t last_tok) {
    if (slot < 0 || slot >= PREFIX_SLOTS || slot >= (int) snapshots_.size() ||
        !ctx || !buf || cur_pos <= 0 || shards_.empty() ||
        use_mixed_target_split()) {
        return false;
    }
    auto reject = [&](const std::string & why) {
        std::fprintf(stderr,
                     "[deepseek4-split] snapshot adopt slot=%d pos=%d rejected: %s\n",
                     slot, cur_pos, why.c_str());
        return false;
    };

    ggml_tensor * meta = ggml_get_tensor(ctx, kDs4SplitMetaName);
    ggml_tensor * hc = ggml_get_tensor(ctx, kDs4SplitHcName);
    ggml_tensor * logits = ggml_get_tensor(ctx, kDs4SplitLogitsName);
    if (!meta || meta->type != GGML_TYPE_I32 || ggml_nelements(meta) != kDs4SplitMetaLen ||
        !hc || hc->type != GGML_TYPE_F32 || !logits || logits->type != GGML_TYPE_F32) {
        return reject("missing adapter meta");
    }
    int32_t m[kDs4SplitMetaLen] = {0};
    ggml_backend_tensor_get(meta, m, 0, sizeof(m));
    if (m[0] != kDs4SplitMetaVersion) return reject("meta version");
    if (m[1] != (int32_t) shards_.size()) return reject("shard count mismatch");
    if (m[2] != cur_pos) return reject("position mismatch");
    if (m[4] < 0 || m[5] < 0 || ggml_nelements(hc) < std::max(1, m[4]) ||
        ggml_nelements(logits) < std::max(1, m[5])) {
        return reject("hc/logits length");
    }

    Snapshot adopted;
    adopted.shards.assign(shards_.size(), DeepSeek4Snapshot{});
    for (size_t i = 0; i < shards_.size(); ++i) {
        DeepSeek4SnapshotBindInfo info;
        const std::string pfx = ds4_split_prefix(i);
        if (!deepseek4_snapshot_bind(ctx, buf, pfx.c_str(), /*take_ownership=*/false,
                                     adopted.shards[i], &info)) {
            return reject("shard " + std::to_string(i) + ": bind failed");
        }
        if (info.cur_pos != cur_pos) return reject("shard " + std::to_string(i) + ": position mismatch");
        std::string why;
        if (!deepseek4_snapshot_validate(shards_[i].weights, shards_[i].cache.max_ctx,
                                         adopted.shards[i], &why,
                                         shards_[i].layer_begin, shards_[i].layer_end)) {
            return reject("shard " + std::to_string(i) + ": " + why);
        }
    }
    try {
        adopted.hc_state.resize((size_t) m[4]);
        if (m[4] > 0) {
            ggml_backend_tensor_get(hc, adopted.hc_state.data(), 0,
                                    adopted.hc_state.size() * sizeof(float));
        }
        adopted.prefill_last_logits.resize((size_t) m[5]);
        if (m[5] > 0) {
            ggml_backend_tensor_get(logits, adopted.prefill_last_logits.data(), 0,
                                    adopted.prefill_last_logits.size() * sizeof(float));
        }
    } catch (const std::bad_alloc &) {
        return reject("out of memory");
    }
    adopted.cur_pos = cur_pos;
    adopted.last_tok = (m[3] != -1) ? m[3] : last_tok;
    adopted.used = true;
    adopted.ctx = ctx;
    adopted.buf = buf;
    adopted.gen = next_snap_gen_++;
    adopted.tokens.clear();
    adopted.has_tokens = false;

    snapshot_free(slot);
    snapshots_[(size_t) slot] = std::move(adopted);
    std::fprintf(stderr,
                 "[deepseek4-split] snapshot adopted slot=%d pos=%d size=%.1f MiB\n",
                 slot, cur_pos,
                 (double) ggml_backend_buffer_get_size(buf) / (1024.0 * 1024.0));
    return true;
}

void DeepSeek4LayerSplitAdapter::snapshot_free(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return;
    auto & snap = snapshots_[slot];
    for (auto & shard_snap : snap.shards) {
        free_deepseek4_snapshot(shard_snap);  // aliases: releases nothing
    }
    if (snap.buf) { ggml_backend_buffer_free(snap.buf); snap.buf = nullptr; }
    if (snap.ctx) { ggml_free(snap.ctx); snap.ctx = nullptr; }
    snap.cur_pos = 0;
    snap.last_tok = -1;
    std::vector<float>{}.swap(snap.hc_state);
    std::vector<float>{}.swap(snap.prefill_last_logits);
    std::vector<int32_t>{}.swap(snap.tokens);
    snap.has_tokens = false;
    snap.gen = 0;
    snap.used = false;
    if (snap.shards.size() != shards_.size()) snap.shards.resize(shards_.size());
    if (use_mixed_target_split()) {
        remote_target_shard_.snapshot_free(slot);
    }
}

bool DeepSeek4LayerSplitAdapter::snapshot_used(int slot) const {
    if (slot < 0 || slot >= PREFIX_SLOTS) return false;
    const auto & snap = snapshots_[slot];
    if (!snap.used || snap.cur_pos < 0 || !snap.ctx || !snap.buf ||
        snap.shards.size() != shards_.size()) {
        return false;
    }
    for (const auto & shard_snap : snap.shards) {
        if (!shard_snap.ctx) return false;
    }
    return true;
}

int DeepSeek4LayerSplitAdapter::snapshot_cur_pos(int slot) const {
    if (slot < 0 || slot >= PREFIX_SLOTS) return 0;
    return snapshots_[slot].cur_pos;
}

bool DeepSeek4LayerSplitAdapter::snapshot_restore(int slot) {
    if (!snapshot_used(slot)) return false;
    const auto & snap = snapshots_[slot];
    int skip_tokens = 0;
    if (live_tokens_valid_ && snap.has_tokens) {
        const int max_cmp = std::min({cur_pos_, snap.cur_pos, (int) live_tokens_.size(), (int) snap.tokens.size()});
        int lcp = 0;
        while (lcp < max_cmp && live_tokens_[(size_t) lcp] == snap.tokens[(size_t) lcp]) {
            ++lcp;
        }
        skip_tokens = std::max(skip_tokens, lcp);
    }
    if (live_source_gen_ != 0 && live_source_gen_ == snap.gen) {
        skip_tokens = std::max(skip_tokens, std::min({live_source_pos_, cur_pos_, snap.cur_pos}));
    }
    for (size_t i = 0; i < shards_.size(); ++i) {
        if (snap.shards[i].cur_pos != snap.cur_pos ||
            !deepseek4_snapshot_restore(snap.shards[i], shards_[i].cache, nullptr,
                                        shards_[i].backend, skip_tokens,
                                        &shards_[i].weights.compress_ratios,
                                        /*sync_backend=*/false)) {
            for (size_t j = 0; j <= i; ++j) {
                if (shards_[j].backend) ggml_backend_synchronize(shards_[j].backend);
            }
            live_tokens_.clear();
            live_tokens_valid_ = false;
            live_source_gen_ = 0;
            live_source_pos_ = 0;
            return false;
        }
    }
    for (size_t i = 0; i < shards_.size(); ++i) {
        if (shards_[i].backend) ggml_backend_synchronize(shards_[i].backend);
    }
    if (use_mixed_target_split() && !remote_target_shard_.snapshot_restore(slot)) {
        live_tokens_.clear();
        live_tokens_valid_ = false;
        live_source_gen_ = 0;
        live_source_pos_ = 0;
        return false;
    }
    cur_pos_ = snap.cur_pos;
    last_tok_ = snap.last_tok;
    hc_state_ = snap.hc_state;
    prefill_last_logits_ = snap.prefill_last_logits;
    if (snap.has_tokens) {
        live_tokens_ = snap.tokens;
        live_tokens_valid_ = true;
    } else {
        live_tokens_.clear();
        live_tokens_valid_ = false;
    }
    live_source_gen_ = snap.gen;
    live_source_pos_ = snap.cur_pos;
    return true;
}

void DeepSeek4LayerSplitAdapter::shutdown() {
    for (int i = 0; i < PREFIX_SLOTS; ++i) snapshot_free(i);
    auto shard_metas = layer_split_shard_metas(shards_);
    free_layer_split_snapshot_backends(shard_metas, snapshot_backends_);
    remote_target_shard_.close();
    for (auto & shard : shards_) {
        free_deepseek4_cache(shard.cache);
        free_deepseek4_weights(shard.weights);
        if (shard.backend) {
            ggml_backend_free(shard.backend);
            shard.backend = nullptr;
        }
    }
    shards_.clear();
    lora_digests_.clear();
}

}  // namespace luce::common
