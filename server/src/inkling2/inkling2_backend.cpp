// Inkling2Backend — ModelBackend implementation for Inkling 2 / Inkling 2 Mini.

#include "inkling2_backend.h"
#include "inkling2_2dsd_draft.h"
#include "inkling2_2dsd_executor.h"
#include "inkling2_2dsd_graph.h"
#include "inkling2_top_cands.h"
#include "inkling2_seq_engine.h"

#include "common/peer_access.h"
#include "common/sampled_verify.h"
#include "common/sampler.h"
#ifdef LUCE_HAVE_GPU_SAMPLER
#include "common/geometric_sampler_cuda.h"
#endif
#include "pflash/pflash_window.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <utility>

namespace luce::common {

namespace {

static ggml_backend_t init_gpu_backend(int gpu_id) {
    ggml_backend_t b = ggml_backend_cuda_init(gpu_id);
    if (!b) {
        std::fprintf(stderr, "[inkling2] failed to initialize GPU backend %d\n", gpu_id);
    }
    return b;
}

static void free_snapshot(Inkling2Snapshot & s) {
    if (s.buf) { ggml_backend_buffer_free(s.buf); s.buf = nullptr; }
    if (s.ctx) { ggml_free(s.ctx); s.ctx = nullptr; }
    s.k_cache.clear();
    s.v_cache.clear();
    s.conv_state.clear();
    s.dspark_k.clear();
    s.dspark_v.clear();
    s.last_taps = nullptr;
    s.logits.clear();
    s.cur_pos = 0;
    s.dspark_ctx_pos = 0;
    s.used = false;
}

static bool try_build_exact_cands_2dsd(const int32_t * rc,
                                       const SamplerCfg & sampler,
                                       std::vector<std::pair<int32_t, float>> & out_probs,
                                       double & out_cum) {
    const int cnt = rc[0];
    if (cnt <= 0 || cnt > 256) return false;
    float gmax = 0.0f, Z = 0.0f;
    std::memcpy(&gmax, &rc[1], sizeof(float));
    std::memcpy(&Z,    &rc[2], sizeof(float));
    if (!(Z > 0.0f) || !std::isfinite(Z)) return false;
    struct Cand { float v; int32_t id; };
    Cand cands[256];
    for (int j = 0; j < cnt; ++j) {
        std::memcpy(&cands[j].v, &rc[4 + 2 * j], sizeof(float));
        cands[j].id = rc[4 + 2 * j + 1];
        if (!std::isfinite(cands[j].v)) return false;
    }
    std::sort(cands, cands + cnt, [](const Cand & a, const Cand & b) {
        return a.v > b.v || (a.v == b.v && a.id < b.id);
    });
    const int k_lim = (sampler.top_k > 0 && sampler.top_k < cnt) ? sampler.top_k : cnt;
    const float inv_t = 1.0f / std::max(sampler.temp, 1e-6f);
    out_probs.clear();
    out_probs.reserve((size_t) k_lim);
    out_cum = 0.0;
    for (int j = 0; j < k_lim; ++j) {
        const float p = std::exp((cands[j].v - gmax) * inv_t) / Z;
        out_probs.push_back({ cands[j].id, p });
        out_cum += p;
        if (sampler.top_p > 0.0f && sampler.top_p < 1.0f && out_cum >= sampler.top_p) {
            break;
        }
    }
    const bool exact_ok =
        (sampler.top_k > 0 && cnt >= sampler.top_k) ||
        (sampler.top_p > 0.0f && sampler.top_p < 1.0f && out_cum >= sampler.top_p) ||
        (out_cum >= 0.9995);
    return exact_ok && !out_probs.empty() && out_cum > 0.0;
}

} // namespace

Inkling2Backend::Inkling2Backend(Inkling2BackendConfig cfg)
    : cfg_(std::move(cfg)) {}

Inkling2Backend::~Inkling2Backend() {
    shutdown();
}

std::string Inkling2Backend::resolve_dspark_path() const {
    if (cfg_.verify_width == 1) return {};
    if (cfg_.draft_path.has_value()) {
        const std::string & p = *cfg_.draft_path;
        if (p == "0" || p == "off" || p == "none") return {};
        return p;
    }
    if (const char * env = std::getenv("LUCE_INKLING2_DSPARK")) {
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0) return {};
        if (*env) return std::string(env);
    }
    // Auto-discover `mtp.safetensors` alongside the GGUF file.
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir = fs::path(cfg_.model_path).parent_path();
    const fs::path cand = dir / "mtp.safetensors";
    if (fs::is_regular_file(cand, ec)) {
        return cand.string();
    }
    return {};
}

size_t Inkling2Backend::pflash_reserve(ggml_backend_t device, int ctx) const {
    if (cfg_.pflash_gpu < 0 || !device ||
        ggml_backend_cuda_get_device_id(device) != cfg_.pflash_gpu) {
        return 0;
    }
    return cfg_.pflash_bytes + (size_t) std::max(0, ctx) * cfg_.pflash_bytes_per_token;
}

bool Inkling2Backend::load_all() {
    if (!backend_) {
        backend_ = init_gpu_backend(cfg_.device.gpu);
        if (!backend_) return false;
    }
    if (cfg_.expert_device.has_value() && !expert_backend_) {
        expert_backend_ = init_gpu_backend(cfg_.expert_device->gpu);
        if (expert_backend_) {
            g_peer_access_opt_in = true;
            enable_peer_access_pair(cfg_.device.gpu, cfg_.expert_device->gpu);
        }
    }
    if (!snap_backend_) {
        snap_backend_ = ggml_backend_cpu_init();
    }

    std::string err;
    if (!load_inkling2_gguf(cfg_.model_path, backend_, expert_backend_, weights_, err)) {
        std::fprintf(stderr, "[inkling2] %s\n", err.c_str());
        return false;
    }

    if (!cfg_.loras.empty()) {
        const auto target_map = build_inkling2_lora_target_map(weights_);
        const std::string arch = weights_.is_loop ? "inkling2_loop" : "inkling2";
        if (!load_or_reload_lora_adapters(cfg_.loras, arch, target_map, backend_,
                                          weights_.lora, lora_digests_, err)) {
            std::fprintf(stderr, "[inkling2] %s\n", err.c_str());
            return false;
        }
    }

    // Load bundled DSpark speculator (`mtp.safetensors`) or 2DSD drafter directory if found/requested.
    const std::string dspark_path = resolve_dspark_path();
    if (!dspark_path.empty()) {
        std::string derr;
        if (is_inkling2_2dsd_drafter_path(dspark_path)) {
            if (!load_inkling2_2dsd_drafter(dspark_path, backend_, weights_, derr)) {
                std::fprintf(stderr, "[inkling2] warning: 2DSD drafter load failed (%s); continuing in AR mode\n", derr.c_str());
            }
        } else if (!load_inkling2_dspark_safetensors(dspark_path, backend_, weights_, derr)) {
            std::fprintf(stderr, "[inkling2] warning: DSpark load failed (%s); continuing in AR mode\n", derr.c_str());
        }
    }

    // Resolve chunk size (default 1024 for 3-pass loop prefill efficiency; honor explicit --chunk).
    chunk_ = cfg_.chunk > 0
           ? cfg_.chunk
           : (weights_.is_loop && weights_.n_passes == 3 ? 1024 : 512);
    ggml_type kv_type = GGML_TYPE_Q8_0;
    if (cfg_.cache_type_k != GGML_TYPE_COUNT) {
        kv_type = cfg_.cache_type_k;
    } else if (const char * env_kv = std::getenv("LUCE_INKLING2_KV_TYPE")) {
        if (std::strcmp(env_kv, "f16") == 0 || std::strcmp(env_kv, "F16") == 0) kv_type = GGML_TYPE_F16;
    }
    // Match create_inkling2_cache() so auto-fit prices the exact KV storage type allocated.
    kv_type = (kv_type == GGML_TYPE_F16 || kv_type == GGML_TYPE_Q8_0) ? kv_type : GGML_TYPE_Q8_0;

    const int n_seq_slots = (cfg_.max_concurrency > 1 && weights_.draft_mode == Inkling2DraftMode::TwoDSD && weights_.twodsd.loaded)
        ? std::min(cfg_.max_concurrency, 8)
        : 1;

    // Determine max_ctx (reuse frozen first-load layout on reinstate so host-RAM
    // prefix snapshots remain valid; otherwise auto-fit when <= 0 or fit_ctx).
    int max_ctx = fitted_max_ctx_;
    if (max_ctx <= 0) {
        max_ctx = cfg_.device.max_ctx;
        if (max_ctx <= 0) {
            max_ctx = weights_.context_length > 0 ? std::min(weights_.context_length, 65536) : 32768;
        }
        if (cfg_.device.fit_ctx) {
            // Fit context comfortably to available memory (with Split-KV when expert_backend is present),
            // leaving room for a resident PFlash drafter when it shares a GPU with the model.
            size_t tfree = 0, ttotal = 0;
            ggml_backend_cuda_get_device_memory(cfg_.device.gpu, &tfree, &ttotal);
            size_t efree = 0, etotal = 0;
            if (expert_backend_) {
                ggml_backend_cuda_get_device_memory(cfg_.expert_device->gpu, &efree, &etotal);
            }
            const bool pflash_on_target =
                cfg_.pflash_gpu >= 0 && cfg_.pflash_gpu == cfg_.device.gpu;
            const bool pflash_on_expert =
                expert_backend_ && cfg_.pflash_gpu >= 0 &&
                cfg_.pflash_gpu == cfg_.expert_device->gpu && !pflash_on_target;
            const bool is_2dsd = (weights_.draft_mode == Inkling2DraftMode::TwoDSD && weights_.twodsd.loaded);
            const size_t n_global = is_2dsd
                ? (weights_.global_slots.size() + 2) // +2 extra coda depth planes for L23
                : weights_.global_slots.size();
            const size_t kv_row_b = ggml_row_size(kv_type, weights_.head_dim);
            const size_t global_kv_b = n_global * 2 * weights_.n_head_kv * kv_row_b;
            const size_t draft_kv_b = is_2dsd
                ? ((size_t) weights_.twodsd.n_layer * 2 * weights_.twodsd.n_head_kv * weights_.twodsd.head_dim * 2)
                : (weights_.dspark.loaded
                    ? ((size_t) weights_.dspark.n_layer * 2 * weights_.n_head_kv * weights_.head_dim * 2)
                    : 0);
            const size_t global_kv_slots_b = global_kv_b * (size_t) n_seq_slots;
            const size_t target_only_b = draft_kv_b * (size_t) n_seq_slots + (pflash_on_target ? cfg_.pflash_bytes_per_token : 0);
            const size_t expert_only_b = pflash_on_expert ? cfg_.pflash_bytes_per_token : 0;
            const size_t total_b = global_kv_slots_b + target_only_b + expert_only_b;

            const size_t reserve = (size_t) 9 << 29; // 4.5 GiB for graph workspaces, wavefront & SWA
            const size_t t_res = reserve + (pflash_on_target ? cfg_.pflash_bytes : 0);
            const size_t e_res = reserve + (pflash_on_expert ? cfg_.pflash_bytes : 0);
            const size_t target_usable = (tfree > t_res ? tfree - t_res : 0);
            const size_t expert_usable = (expert_backend_ && efree > e_res ? efree - e_res : 0);
            if (total_b > 0) {
                size_t fit = (size_t) max_ctx;
                if (is_2dsd || !expert_backend_) {
                    // 2DSD keeps all 60 planes on target_backend (Split-KV disabled).
                    const size_t t_b = global_kv_slots_b + target_only_b;
                    if (t_b > 0) {
                        fit = std::min<size_t>(fit, target_usable / t_b);
                    }
                } else {
                    // Leave 256-token rounding slack on expert_usable so rounding local_toks down
                    // to a multiple of 256 in create_inkling2_cache() cannot exceed expert VRAM.
                    const size_t round_slack = (size_t) 256 * global_kv_b;
                    const size_t split_expert = expert_usable > round_slack ? (expert_usable - round_slack) : 0;
                    fit = std::min<size_t>(fit, (target_usable + split_expert) / total_b);
                    // Target GPU must still hold all target-only KV (e.g. DSpark draft KV) plus a
                    // local global KV slice [0, local_cap). Reserve at least 25% of target_usable
                    // (and >= 4096 tokens) for the fast target-local slice so typical prompts stay
                    // 100% on the target GPU without PCIe hops.
                    if (target_only_b > 0) {
                        const size_t min_local_global = std::max(
                            (size_t) 4096 * global_kv_b,
                            target_usable / 4);
                        const size_t target_for_only = target_usable > min_local_global
                            ? (target_usable - min_local_global)
                            : 0;
                        fit = std::min<size_t>(fit, target_for_only / target_only_b);
                    }
                }
                if (expert_only_b > 0) {
                    fit = std::min<size_t>(fit, expert_usable / expert_only_b);
                }
                max_ctx = std::max(4096, (int) ((fit / 256) * 256));
            }
        }
        fitted_max_ctx_ = max_ctx;
    }

    if (!create_inkling2_cache(backend_, expert_backend_, weights_, max_ctx, chunk_, kv_type, cache_, err,
                               fitted_remote_split_pos_, pflash_reserve(backend_, max_ctx), n_seq_slots)) {
        std::fprintf(stderr, "[inkling2] %s\n", err.c_str());
        return false;
    }
    if (fitted_remote_split_pos_ < 0) {
        fitted_remote_split_pos_ = cache_.remote_split_pos;
    }

    if (n_seq_slots > 1) {
        if (!seq_engine_) {
            seq_engine_ = std::make_unique<Inkling2SeqEngine>(
                backend_, weights_, cache_, n_seq_slots, chunk_);
        } else if (!static_cast<Inkling2SeqEngine *>(seq_engine_.get())->reinstate_device_state(chunk_)) {
            std::fprintf(stderr, "[inkling2] failed to reinstate Inkling2SeqEngine device state\n");
            return false;
        }
    }

    return true;
}

void Inkling2Backend::release_device_state(bool keep_plan) {
    if (seq_engine_) {
        static_cast<Inkling2SeqEngine *>(seq_engine_.get())->release_device_state();
    }
    if (backend_) ggml_backend_synchronize(backend_);
    if (expert_backend_) ggml_backend_synchronize(expert_backend_);
    last_logits_.clear();
    free_drafter();
    free_inkling2_cache(cache_);
    free_inkling2_weights(weights_, keep_plan);
    auto release_thread_scratch = [](int gpu) {
        if (gpu < 0) return;
        luce_copy_stream_release_device(gpu);
#ifdef LUCE_HAVE_GPU_SAMPLER
        geometric_sampler_release_device(gpu);
#endif
    };
    release_thread_scratch(cfg_.device.gpu);
    if (cfg_.expert_device.has_value()) release_thread_scratch(cfg_.expert_device->gpu);
    if (backend_) ggml_backend_cuda_release_device(backend_);
    if (expert_backend_) ggml_backend_cuda_release_device(expert_backend_);
}

void Inkling2Backend::release_all() {
    for (auto & s : snapshots_) free_snapshot(s);
    release_device_state(/*keep_plan=*/false);
}

bool Inkling2Backend::init() {
    if (!load_all()) {
        release_all();
        return false;
    }
    warm_up();
    return true;
}

void Inkling2Backend::warm_up() {
    if (cache_.max_ctx < 256) return;
    const int n_pre = 65;
    std::vector<int32_t> tok(n_pre, 0);
    const bool cap_taps = weights_.dspark.loaded;

    // 1. Warm T>=64 prefill path (MMQ X=64, clip_qr_prefill, sconv_parallel_vec4, prefill_wmma, CUDA pool).
    inkling2_forward(backend_, weights_, cache_, tok.data(), n_pre, 0,
                     /*verify=*/false, /*need_logits=*/false, /*capture_taps=*/cap_taps,
                     /*allow_split=*/false);

    // 2. Warm & capture T=1 decode_ws HIP graph (2 passes so capture + replay are hot;
    //    inkling2_forward(..., !verify, cap_taps) already commits taps to DSpark KV cache).
    for (int pass = 0; pass < 2; ++pass) {
        inkling2_forward(backend_, weights_, cache_, tok.data(), 1, n_pre + pass,
                         /*verify=*/false, /*need_logits=*/false, /*capture_taps=*/cap_taps,
                         /*allow_split=*/false);
    }

    // 3. Warm & capture all persistent DSpark draft slots {1, 3, max_vw-1} and verify widths {2..max_vw}.
    if (cap_taps) {
        const int max_vw = std::min(kInkling2MaxVerify, weights_.dspark.block_size);
        const int v_pos = n_pre + 2;
        std::vector<int32_t> drafts;
        const int buckets[3] = {1, 3, std::max(1, max_vw - 1)};
        for (int b : buckets) {
            if (b > max_vw - 1) continue;
            for (int pass = 0; pass < 2; ++pass) {
                inkling2_dspark_draft(backend_, weights_, cache_, 0, v_pos, b, drafts, b);
            }
        }
        const bool allow_vsplit = !weights_.target_has_all_experts;
        for (int vw = 2; vw <= max_vw; ++vw) {
            for (int pass = 0; pass < 2; ++pass) {
                inkling2_forward(backend_, weights_, cache_, tok.data(), vw, v_pos,
                                 /*verify=*/true, /*need_logits=*/false, /*capture_taps=*/true,
                                 /*allow_split=*/allow_vsplit);
            }
            inkling2_verify_rollback(backend_, weights_, cache_, v_pos, 1);
        }
    }

    reset_inkling2_cache(cache_);
    last_logits_.clear();
}

void Inkling2Backend::shutdown() {
    release_all();
    seq_engine_.reset();
    if (snap_backend_)   { ggml_backend_free(snap_backend_); snap_backend_ = nullptr; }
    if (expert_backend_) { ggml_backend_free(expert_backend_); expert_backend_ = nullptr; }
    if (backend_)        { ggml_backend_free(backend_); backend_ = nullptr; }
}

void Inkling2Backend::print_ready_banner() const {
    const auto & w = weights_;
    std::string spec_str = "off";
    if (w.draft_mode == Inkling2DraftMode::TwoDSD && w.twodsd.loaded) {
        const auto tdcfg = inkling2_2dsd_default_config(w.n_passes, w.twodsd.block_size);
        const char * sname = (tdcfg.stage == Inkling2TwoDSDStage::Stage1) ? "stage1"
                           : (tdcfg.stage == Inkling2TwoDSDStage::Stage2a) ? "stage2a" : "stage2b";
        char buf[112];
        std::snprintf(buf, sizeof(buf), "2dsd(%s,k=%d,conf=%.2f,slots=%d)",
                      sname, tdcfg.k, tdcfg.draft_confidence, cache_.tree.n_seq_slots);
        spec_str = buf;
    } else if (w.dspark.loaded) {
        spec_str = "on(block=8)";
    }
    std::printf(
        "[inkling2-daemon] ready arch=%s phys=%d eff=%d (core=[%d,%d)x%d) "
        "experts=%d/%d kv=%s ctx=%d chunk=%d dspark=%s dual_gpu=%s\n",
        w.is_loop ? "inkling2_loop" : "inkling2",
        w.n_layer_phys, w.n_layer_eff, w.core_start, w.core_end, w.n_passes,
        w.n_expert_used, w.n_expert, ggml_type_name(cache_.kv_type),
        cache_.max_ctx, chunk_,
        spec_str.c_str(),
        (w.expert_backend && w.split_exp > 0) ? "on" : "off");
    std::fflush(stdout);
}

bool Inkling2Backend::park(ParkTarget target) {
    if (target != ParkTarget::TargetModel && target != ParkTarget::All) return false;
    if (released_) return false;
    if (parked_) return true;
    // Prefix snapshots live in host RAM: they survive a park, as they survive
    // release_gpus, so a PFlash pass does not drop the prefix cache.
    release_device_state(/*keep_plan=*/true);
    parked_ = true;
    return true;
}

bool Inkling2Backend::unpark(ParkTarget target) {
    if (target != ParkTarget::TargetModel && target != ParkTarget::All) return false;
    if (!parked_) return true;
    if (!load_all()) {
        release_all();
        return false;
    }
    parked_ = false;
    return true;
}

ModelBackend::Residency Inkling2Backend::residency() const {
    Residency r;
    r.gpus.push_back(cfg_.device.gpu);
    if (cfg_.expert_device.has_value()) r.gpus.push_back(cfg_.expert_device->gpu);
    if (!backend_) {
        r.reason = "inkling2: not initialized";
        return r;
    }
    r.supported = true;
    auto buf_size = [](ggml_backend_buffer_t b) -> size_t {
        return b ? ggml_backend_buffer_get_size(b) : 0;
    };
    if (released_ || parked_) {
        r.released = r.gpus;
        r.bytes.assign(r.gpus.size(), 0);
        return r;
    }
    const size_t target_bytes =
        buf_size(weights_.buf) + buf_size(weights_.derived_buf) +
        (weights_.lora ? weights_.lora->buffer_bytes() : 0) +
        buf_size(weights_.dspark.buf) + buf_size(weights_.twodsd.buf) +
        buf_size(cache_.buf) + buf_size(cache_.dspark_kv_buf);
    r.bytes.push_back(target_bytes);
    if (cfg_.expert_device.has_value()) {
        const size_t expert_bytes =
            buf_size(weights_.expert_buf) + buf_size(cache_.remote_buf);
        r.bytes.push_back(expert_bytes);
    }
    return r;
}

bool Inkling2Backend::release_gpus(const std::vector<int> & gpus, std::string & error) {
    if (!backend_) {
        error = "inkling2: not initialized";
        return false;
    }
    if (parked_) {
        error = "inkling2: parked";
        return false;
    }
    auto touches = [&](int gpu) {
        return gpus.empty() || std::find(gpus.begin(), gpus.end(), gpu) != gpus.end();
    };
    const bool hit_target = touches(cfg_.device.gpu);
    const bool hit_expert = cfg_.expert_device.has_value() && touches(cfg_.expert_device->gpu);
    const bool hit_drafter = drafter_loaded_ && touches(drafter_ctx_.gpu);
    if (!hit_target && !hit_expert) {
        if (hit_drafter) free_drafter();
        return true;
    }
    if (released_) {
        if (hit_drafter) free_drafter();
        return true;
    }
    release_device_state(/*keep_plan=*/true);
    released_ = true;
    return true;
}

bool Inkling2Backend::reinstate(std::string & error) {
    if (!released_) return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (!load_all()) {
        release_device_state(/*keep_plan=*/false);
        released_ = true;
        error = "inkling2: reinstate load failed";
        return false;
    }
    released_ = false;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[inkling2] reinstated in %.2f s\n", secs);
    return true;
}

// ─── PFlash Prefill Compression ─────────────────────────────────────────

ModelBackend::CompressResult Inkling2Backend::compress(const CompressRequest & req) {
    const auto results = compress_batch({req});
    return results.empty() ? CompressResult{} : results.front();
}

std::vector<ModelBackend::CompressResult> Inkling2Backend::compress_batch(
        const std::vector<CompressRequest> & requests) {
    bool was_parked = false;
    PFlashWindow window;
    window.tag = "inkling2-pflash";
    window.drain = [this] {
        if (backend_) ggml_backend_synchronize(backend_);
        if (expert_backend_) ggml_backend_synchronize(expert_backend_);
    };
    window.park = [&] {
        was_parked = parked_;
        return park(ParkTarget::TargetModel);
    };
    // A parked model reloads at its planned size, and the next park frees the
    // drafter anyway: free it first so it never holds the memory the model
    // needs back, whatever the drafter residency.
    window.unpark = [&] {
        if (was_parked) return true;
        free_drafter();
        return unpark(ParkTarget::TargetModel);
    };
    window.release = [this] { free_drafter(); };
    window.shared_backends = {backend_, expert_backend_};
    window.engine_max_ctx = cache_.max_ctx > 0 ? cache_.max_ctx : cfg_.device.max_ctx;
    return pflash_compress_batch(drafter_ctx_, drafter_loaded_, requests, window);
}

bool Inkling2Backend::handle_compress(const std::string & line, const DaemonIO & io) {
    CompressRequest req;
    if (!pflash_parse_compress_line(line, req) || req.drafter_path.empty()) {
        std::fprintf(stderr, "[inkling2-pflash] bad compress arguments\n");
        io.emit(-1);
        return false;
    }
    const CompressResult result = compress(req);
    for (int32_t token : result.compressed_ids) io.emit(token);
    io.emit(-1);
    return result.ok;
}

void Inkling2Backend::free_drafter() {
    if (!drafter_loaded_ && !drafter_ctx_.backend) return;
    luce::common::free_drafter(drafter_ctx_);
    drafter_loaded_ = false;
}

// ─── Prefix Snapshots (Host RAM) ────────────────────────────────────────
size_t Inkling2Backend::snapshot_bytes_estimate(int tokens) const {
    if (!cache_.buf) return 0;
    const int n_tok = std::clamp(tokens, 0, cache_.max_ctx);
    const size_t kv_row_b = ggml_row_size(cache_.kv_type, weights_.head_dim);
    size_t total = 0;
    for (int il = 0; il < weights_.n_layer_eff; ++il) {
        const bool is_swa = weights_.layers[weights_.phys_layer_for_slot(il)].is_swa;
        const int rows = is_swa ? cache_.swa_cap : n_tok;
        total += (size_t) rows * 2 * weights_.n_head_kv * kv_row_b;
        total += ggml_nbytes(cache_.conv_state[il]);
    }
    if (weights_.dspark.loaded) {
        total += (size_t) weights_.dspark.n_layer * 2 * n_tok * weights_.dspark.n_head_kv * weights_.dspark.head_dim * 2;
        total += (size_t) weights_.n_embd * 4 * sizeof(float);
    }
    return total;
}

bool Inkling2Backend::snapshot_save(int slot) {
    if (slot < 0 || slot >= kMaxSlots || parked_ || released_ || cache_.cur_pos <= 0) return false;
    // Skip snapshots when 2DSD 60-plane tree cache is active or state spilled into remote Split-KV pool
    if (cache_.tree.active || (cache_.remote_backend && cache_.cur_pos > cache_.global_local_cap)) return false;

    if (backend_) ggml_backend_synchronize(backend_);
    if (expert_backend_ && expert_backend_ != backend_) ggml_backend_synchronize(expert_backend_);

    Inkling2Snapshot & s = snapshots_[slot];
    free_snapshot(s);

    const int pos = cache_.cur_pos;
    const int n_slots = weights_.n_layer_eff;
    const size_t n_tensors = (size_t) n_slots * 3 + (weights_.dspark.loaded ? (size_t) weights_.dspark.n_layer * 2 + 1 : 0) + 4;
    struct ggml_init_params gp = { n_tensors * ggml_tensor_overhead() + 4096, nullptr, true };
    s.ctx = ggml_init(gp);
    if (!s.ctx) return false;

    s.k_cache.resize(n_slots, nullptr);
    s.v_cache.resize(n_slots, nullptr);
    s.conv_state.resize(n_slots, nullptr);
    for (int il = 0; il < n_slots; ++il) {
        const bool is_swa = weights_.layers[weights_.phys_layer_for_slot(il)].is_swa;
        const int rows = is_swa ? cache_.swa_cap : pos;
        s.k_cache[il]    = ggml_new_tensor_3d(s.ctx, cache_.kv_type, weights_.head_dim, rows, weights_.n_head_kv);
        s.v_cache[il]    = ggml_new_tensor_3d(s.ctx, cache_.kv_type, weights_.head_dim, rows, weights_.n_head_kv);
        s.conv_state[il] = ggml_dup_tensor(s.ctx, cache_.conv_state[il]);
    }
    if (weights_.dspark.loaded) {
        const int dl = weights_.dspark.n_layer;
        s.dspark_k.resize(dl, nullptr);
        s.dspark_v.resize(dl, nullptr);
        for (int i = 0; i < dl; ++i) {
            s.dspark_k[i] = ggml_new_tensor_3d(s.ctx, GGML_TYPE_F16, weights_.dspark.head_dim, pos, weights_.dspark.n_head_kv);
            s.dspark_v[i] = ggml_new_tensor_3d(s.ctx, GGML_TYPE_F16, weights_.dspark.head_dim, pos, weights_.dspark.n_head_kv);
        }
        s.last_taps = ggml_dup_tensor(s.ctx, cache_.last_taps_dev);
    }

    s.buf = ggml_backend_alloc_ctx_tensors(s.ctx, snap_backend_);
    if (!s.buf) { free_snapshot(s); return false; }

    auto copy_kv_to_host = [](ggml_tensor * src, ggml_tensor * dst, int rows) {
        const size_t row_bytes = (size_t) rows * src->nb[1];
        for (int64_t h = 0; h < src->ne[2]; ++h) {
            ggml_backend_tensor_get(src, (char *) dst->data + (size_t) h * dst->nb[2], (size_t) h * src->nb[2], row_bytes);
        }
    };
    for (int il = 0; il < n_slots; ++il) {
        const bool is_swa = weights_.layers[weights_.phys_layer_for_slot(il)].is_swa;
        const int rows = is_swa ? cache_.swa_cap : pos;
        copy_kv_to_host(cache_.k_cache[il], s.k_cache[il], rows);
        copy_kv_to_host(cache_.v_cache[il], s.v_cache[il], rows);
        ggml_backend_tensor_get(cache_.conv_state[il], s.conv_state[il]->data, 0, ggml_nbytes(s.conv_state[il]));
    }
    if (weights_.dspark.loaded) {
        for (int i = 0; i < weights_.dspark.n_layer; ++i) {
            copy_kv_to_host(cache_.dspark_k[i], s.dspark_k[i], pos);
            copy_kv_to_host(cache_.dspark_v[i], s.dspark_v[i], pos);
        }
        ggml_backend_tensor_get(cache_.last_taps_dev, s.last_taps->data, 0, ggml_nbytes(s.last_taps));
    }

    s.cur_pos = pos;
    s.dspark_ctx_pos = cache_.dspark_ctx_pos;
    s.logits = last_logits_;
    s.used = true;
    return true;
}

void Inkling2Backend::snapshot_free(int slot) {
    if (slot >= 0 && slot < kMaxSlots) free_snapshot(snapshots_[slot]);
}

bool Inkling2Backend::snapshot_used(int slot) const {
    return slot >= 0 && slot < kMaxSlots && snapshots_[slot].used;
}

int Inkling2Backend::snapshot_cur_pos(int slot) const {
    return snapshot_used(slot) ? snapshots_[slot].cur_pos : 0;
}

ModelBackend::MemoryReport Inkling2Backend::memory_report() const {
    MemoryReport report =
        memory_report_for(cache_, snapshots_.data(), kMaxSlots);
    if (report.available) {
        if (seq_engine_) report.cache.live_tokens = -1;
        report.cache.host_state_bytes =
            (uint64_t) (last_logits_.capacity() * sizeof(float));
    }
    return report;
}

ModelBackend::MemoryReport Inkling2Backend::memory_report_for(
        const Inkling2Cache & cache, const Inkling2Snapshot * snapshots,
        int n_snapshots) {
    MemoryReport report;
    const auto bytes = [](const ggml_tensor * t) {
        return t ? (uint64_t) ggml_nbytes(t) : (uint64_t) 0;
    };
    if (cache.buf) {
        report.available = true;
        report.cache.host = ggml_backend_buffer_is_host(cache.buf);
        report.cache.capacity_tokens = cache.max_ctx;
        report.cache.live_tokens = cache.tree.n_seq_slots > 1
            ? -1
            : (cache.tree.active ? cache.tree.prefix_len : cache.cur_pos);

        uint64_t allocated = ggml_backend_buffer_get_size(cache.buf);
        if (cache.remote_buf) {
            allocated += ggml_backend_buffer_get_size(cache.remote_buf);
        }
        if (cache.dspark_kv_buf) {
            allocated += ggml_backend_buffer_get_size(cache.dspark_kv_buf);
        }

        // When cache.tree.active is true, k_cache/v_cache/conv_state are zero-copy
        // aliases (alias_ctx) into tree.prefix_* inside cache.buf.
        if (cache.tree.active) {
            for (const ggml_tensor * t : cache.tree.prefix_k) report.cache.kv_bytes += bytes(t);
            for (const ggml_tensor * t : cache.tree.prefix_v) report.cache.kv_bytes += bytes(t);
            for (const ggml_tensor * t : cache.tree.tree_k) report.cache.kv_bytes += bytes(t);
            for (const ggml_tensor * t : cache.tree.tree_v) report.cache.kv_bytes += bytes(t);
            for (const ggml_tensor * t : cache.tree.prefix_conv) report.cache.recurrent_bytes += bytes(t);
            for (const ggml_tensor * t : cache.tree.draft_k) report.cache.draft_feature_bytes += bytes(t);
            for (const ggml_tensor * t : cache.tree.draft_v) report.cache.draft_feature_bytes += bytes(t);
            report.cache.draft_feature_bytes += bytes(cache.tree.node_features);
        } else {
            for (const ggml_tensor * t : cache.k_cache) report.cache.kv_bytes += bytes(t);
            for (const ggml_tensor * t : cache.v_cache) report.cache.kv_bytes += bytes(t);
            for (const ggml_tensor * t : cache.remote_k) report.cache.kv_bytes += bytes(t);
            for (const ggml_tensor * t : cache.remote_v) report.cache.kv_bytes += bytes(t);
            for (const ggml_tensor * t : cache.conv_state) report.cache.recurrent_bytes += bytes(t);
            for (const ggml_tensor * t : cache.dspark_k) report.cache.draft_feature_bytes += bytes(t);
            for (const ggml_tensor * t : cache.dspark_v) report.cache.draft_feature_bytes += bytes(t);
        }

        const uint64_t named = report.cache.kv_bytes + report.cache.recurrent_bytes +
                               report.cache.draft_feature_bytes;
        report.cache.other_bytes = allocated > named ? allocated - named : 0;
    }

    for (int slot = 0; slot < n_snapshots; ++slot) {
        const auto & s = snapshots[slot];
        if (!s.used || !s.ctx || !s.buf) continue;
        report.snapshots.push_back({
            slot,
            s.cur_pos,
            ggml_backend_buffer_get_size(s.buf),
            ggml_backend_buffer_is_host(s.buf),
            (uint64_t) (s.logits.capacity() * sizeof(float))
        });
    }
    return report;
}

GenerateResult Inkling2Backend::restore_and_generate_impl(int slot,
                                                          const GenerateRequest & req,
                                                          const DaemonIO & io) {
    if (!snapshot_used(slot) || parked_ || released_) {
        return generate_impl(req, io);
    }
    const Inkling2Snapshot & s = snapshots_[slot];
    if (s.cur_pos > (int) req.prompt.size() ||
        (s.cur_pos == (int) req.prompt.size() && s.logits.empty()) ||
        (cache_.remote_backend && s.cur_pos > cache_.global_local_cap)) {
        return generate_impl(req, io);
    }

    if (backend_) ggml_backend_synchronize(backend_);
    if (expert_backend_ && expert_backend_ != backend_) ggml_backend_synchronize(expert_backend_);

    auto copy_kv_to_dev = [](ggml_tensor * src, ggml_tensor * dst, int rows) {
        const size_t row_bytes = (size_t) rows * dst->nb[1];
        for (int64_t h = 0; h < dst->ne[2]; ++h) {
            ggml_backend_tensor_set(dst, (const char *) src->data + (size_t) h * src->nb[2], (size_t) h * dst->nb[2], row_bytes);
        }
    };
    const int n_slots = weights_.n_layer_eff;
    for (int il = 0; il < n_slots; ++il) {
        const bool is_swa = weights_.layers[weights_.phys_layer_for_slot(il)].is_swa;
        const int rows = is_swa ? cache_.swa_cap : s.cur_pos;
        copy_kv_to_dev(s.k_cache[il], cache_.k_cache[il], rows);
        copy_kv_to_dev(s.v_cache[il], cache_.v_cache[il], rows);
        ggml_backend_tensor_set(cache_.conv_state[il], s.conv_state[il]->data, 0, ggml_nbytes(s.conv_state[il]));
    }
    if (weights_.dspark.loaded && s.last_taps) {
        for (int i = 0; i < weights_.dspark.n_layer; ++i) {
            copy_kv_to_dev(s.dspark_k[i], cache_.dspark_k[i], s.cur_pos);
            copy_kv_to_dev(s.dspark_v[i], cache_.dspark_v[i], s.cur_pos);
        }
        ggml_backend_tensor_set(cache_.last_taps_dev, s.last_taps->data, 0, ggml_nbytes(s.last_taps));
    }
    cache_.cur_pos = s.cur_pos;
    cache_.dspark_ctx_pos = s.dspark_ctx_pos;
    last_logits_ = s.logits;

    return run(req, io, s.cur_pos);
}

GenerateResult Inkling2Backend::generate_impl(const GenerateRequest & req,
                                              const DaemonIO & io) {
    last_logits_.clear();
    if (!parked_ && !released_) reset_inkling2_cache(cache_);
    return run(req, io, 0);
}

// ─── Prefill + DSpark Speculative Decode Loop ───────────────────────────
GenerateResult Inkling2Backend::run(const GenerateRequest & req, const DaemonIO & raw_io, int restored) {
    GenerateResult result;
    result.restored_prefix_tokens = restored;
    const DaemonIO io = raw_io.with_token_callback(req.on_token);

    if (parked_ || released_) {
        result.fail(GenerateErrorCode::ModelParked,
                    released_ ? "inkling2 GPUs are released" : "inkling2 target is parked");
        return result;
    }
    if (req.prompt.empty()) {
        result.fail(GenerateErrorCode::PrefillFailed, "empty prompt");
        return result;
    }
    if ((int64_t) req.prompt.size() + std::max(0, req.n_gen) > cache_.max_ctx) {
        result.fail(GenerateErrorCode::ContextOverflow, "inkling2 request exceeds max_ctx");
        return result;
    }

    const int max_vw = weights_.dspark.loaded
        ? std::min(kInkling2MaxVerify, weights_.dspark.block_size)
        : 1;
    int vw = cfg_.verify_width;
    if (const char * evw = std::getenv("LUCE_INKLING2_VERIFY_WIDTH")) {
        const int v = std::atoi(evw);
        if (v >= 1 && v <= max_vw) vw = v;
    }
    const bool use_dspark = weights_.dspark.loaded && !req.force_ar_decode && vw != 1 && req.n_gen > 2;
    const bool is_dual = (weights_.expert_backend && weights_.split_exp > 0) &&
                         (!weights_.target_has_all_experts || kInkling2SplitMinT <= max_vw);
    const int ctx_range = SpecWidthCostMemory::range((int64_t) req.prompt.size());
    const bool long_ctx_range = (ctx_range >= 2);
    // Shared cost-aware AdaptiveSpecWidth controller over widths 2..max_vw
    // using kPrefixSurvival (so rejections pull unreached deeper prefixes down)
    // and context-aware cost shapes calibrated to MoE + multiq scaling.
    const bool fixed_vw = (vw >= 2 && vw <= max_vw);
    const bool adaptive_vw = use_dspark && !fixed_vw &&
        (std::getenv("LUCE_INKLING2_ADAPTIVE_VW") == nullptr ||
         std::atoi(std::getenv("LUCE_INKLING2_ADAPTIVE_VW")) != 0);
    std::vector<float> cost_shape((size_t) max_vw + 1, 0.0f);
    if (adaptive_vw) {
        if (long_ctx_range) {
            // Long context (>= 8K): T=1 ~ 18ms, T=2..8 scales strongly with MoE active experts + multiq
            static constexpr float kLongShape[9] = {0.f, 18.0f, 23.0f, 27.0f, 31.5f, 37.5f, 44.5f, 52.5f, 61.5f};
            for (int w = 1; w <= max_vw; ++w) {
                cost_shape[(size_t) w] = (w <= 8) ? kLongShape[w] : (kLongShape[8] + 9.0f * (float)(w - 8));
            }
        } else if (is_dual && !weights_.target_has_all_experts) {
            // Dual-GPU verify when experts aren't all target-resident: T=5..6 MMVQ, T=7..8 gfx1151 MMQ
            static constexpr float kDualShortShape[9] = {0.f, 11.5f, 15.0f, 17.0f, 19.0f, 22.0f, 23.5f, 27.0f, 30.5f};
            for (int w = 1; w <= max_vw; ++w) {
                cost_shape[(size_t) w] = (w <= 8) ? kDualShortShape[w] : (kDualShortShape[8] + 3.5f * (float)(w - 8));
            }
        } else {
            static constexpr float kShortShape[9] = {0.f, 11.8f, 14.2f, 16.2f, 18.2f, 20.2f, 22.2f, 24.2f, 26.2f};
            for (int w = 1; w <= max_vw; ++w) {
                cost_shape[(size_t) w] = (w <= 8) ? kShortShape[w] : (kShortShape[8] + 2.0f * (float)(w - 8));
            }
        }
        const bool same_regime = (spec_last_range_ >= 0) && ((spec_last_range_ >= 2) == long_ctx_range);
        if (!spec_width_init_ || spec_width_.max_width() != max_vw || spec_dual_mode_ != is_dual || !same_regime) {
            spec_width_ = AdaptiveSpecWidth(max_vw, /*min_width=*/2, /*enabled=*/true);
            spec_width_.set_acceptance_model(AdaptiveSpecWidth::AcceptanceModel::kPrefixSurvival);
            spec_width_init_ = true;
        }
        spec_width_.set_relative_costs(cost_shape, AdaptiveSpecWidth::CostSeed::kShape);
        spec_dual_mode_ = is_dual;
        spec_last_range_ = ctx_range;

        const int mode_init = is_dual ? 1 : 0;
        if (spec_range_measured_[mode_init][ctx_range]) {
            (is_dual ? spec_costs_dual_ : spec_costs_single_).load(spec_width_, (int64_t) req.prompt.size());
        } else {
            // Do not borrow short-ctx measurements into long-ctx (or vice versa), avoiding 1.25x outlier clamp
            spec_width_.set_measured_costs({});
        }
    }

    const bool is_greedy = sample_logits_is_argmax(req.sampler);
    // ─── 2DSD Path (Greedy & Lossless Stochastic temp > 0 via GPU subop 32) ──
    const bool use_2dsd = (weights_.draft_mode == Inkling2DraftMode::TwoDSD) &&
                          weights_.twodsd.loaded && cache_.tree.active &&
                          !req.force_ar_decode && vw != 1 && req.n_gen > 2 && restored == 0;
    if (use_2dsd) {
        const auto t_pre0 = std::chrono::steady_clock::now();
        int pos_2d = 0;
        int32_t first_tok = -1;
        std::vector<float> first_logits;
        std::vector<float> * first_logits_ptr = is_greedy ? nullptr : &first_logits;
        const int n_prompt_2d = (int) req.prompt.size();
        // Tail-only drafter prefix KV window (2048 tokens):
        // skips drafter K/V projection on early prompt chunks and keeps drafter FlashAttention O(1).
        constexpr int kDraftWindow2DSD = 2048;
        cache_.tree.draft_pref_start = (n_prompt_2d > kDraftWindow2DSD)
            ? (n_prompt_2d - kDraftWindow2DSD)
            : 0;

        const int wf_chunk_2d = (n_prompt_2d >= 2048 && cache_.swa_cap >= 2048) ? std::max(chunk_, 1024) : chunk_;
        const bool use_2dsd_wf = weights_.is_loop && weights_.n_passes == 3 &&
            !cache_.remote_backend && n_prompt_2d > wf_chunk_2d;
        if (use_2dsd_wf) {
            if (io.is_cancelled()) {
                result.fail(GenerateErrorCode::Cancelled, "cancelled during 2dsd prefill");
                return result;
            }
            if (!inkling2_2dsd_prefill_wavefront(backend_, weights_, cache_, req.prompt.data(),
                                                 n_prompt_2d, 0, wf_chunk_2d, first_tok, first_logits_ptr)) {
                result.fail(GenerateErrorCode::PrefillFailed, "inkling2 2dsd wavefront prefill failed");
                return result;
            }
            pos_2d = n_prompt_2d;
            if (io.observer) io.observer("prefill_chunk", { pos_2d, n_prompt_2d });
        }
        while (pos_2d < n_prompt_2d) {
            if (io.is_cancelled()) {
                result.fail(GenerateErrorCode::Cancelled, "cancelled during 2dsd prefill");
                return result;
            }
            const int end = std::min(n_prompt_2d, pos_2d + chunk_);
            const int n   = end - pos_2d;
            const bool is_last = (end == n_prompt_2d);
            if (!inkling2_2dsd_prefill_chunk(backend_, weights_, cache_, req.prompt.data() + pos_2d, n, pos_2d, is_last,
                                             first_tok, is_last ? first_logits_ptr : nullptr)) {
                result.fail(GenerateErrorCode::PrefillFailed, "inkling2 2dsd prefill failed");
                return result;
            }
            pos_2d = end;
            if (io.observer) io.observer("prefill_chunk", { pos_2d, n_prompt_2d });
        }
        const auto t_pre1 = std::chrono::steady_clock::now();
        result.prefill_s = std::chrono::duration<double>(t_pre1 - t_pre0).count();

        if (req.n_gen <= 0) {
            result.succeed();
            return result;
        }

        // Exact stochastic sampling state (used only when !is_greedy; zero overhead for greedy!)
        const bool use_fast_gpu_2d = !is_greedy && req.sampler.temp > 0.0f &&
            req.sampler.rep_pen <= 1.0f && req.sampler.freq_pen == 0.0f &&
            req.sampler.pres_pen == 0.0f && req.sampler.constraint == nullptr;
        const float fast_temp_2d = use_fast_gpu_2d ? req.sampler.temp : 0.0f;
        const int n_vocab_2d = weights_.n_vocab_unpadded;
        std::mt19937_64 rng_2d(request_rng_seed(req.sampler));
        std::vector<int32_t> history_2d;
        std::vector<float> scratch_2d;
        if (!is_greedy) {
            history_2d = req.prompt;
            scratch_2d.resize((size_t) n_vocab_2d);
            if (!first_logits.empty()) {
                std::memcpy(scratch_2d.data(), first_logits.data(), (size_t) n_vocab_2d * sizeof(float));
                first_tok = sample_logits(scratch_2d.data(), n_vocab_2d, req.sampler, history_2d, rng_2d);
            }
        }
        ThinkingBudget budget(req.budget_hook, req.n_gen);
        bool cancelled = false;
        auto commit_2d = [&](int32_t & tok) -> bool {
            tok = budget.apply(tok).token;
            result.budget_forced_close = budget.forced_close();
            result.tokens.push_back(tok);
            if (!is_greedy) history_2d.push_back(tok);
            io.emit(tok);
            if (io.is_cancelled()) {
                cancelled = true;
                return false;
            }
            return tok != weights_.eos_id && tok != weights_.eos_chat_id && (int) result.tokens.size() < req.n_gen;
        };

        Inkling2TwoDSDAdvanceSampleOut last_sample;
        last_sample.fast_temp = fast_temp_2d;

        class GpuTwoDSDRunner final : public Inkling2TwoDSDRunner {
        public:
            GpuTwoDSDRunner(ggml_backend_t b, const Inkling2Weights & w, Inkling2Cache & c, bool split,
                            Inkling2TwoDSDAdvanceSampleOut * sample_out)
                : b_(b), w_(w), c_(c), split_(split), sample_out_(sample_out) {}
            int prefix_length() const override { return c_.tree.prefix_len; }
            int max_nodes() const override { return c_.tree.max_nodes; }
            int max_ctx() const override { return c_.max_ctx; }
            bool advance_nodes(const std::vector<Inkling2TwoDSDNodeDesc> & nodes,
                               uint32_t readout_mask,
                               std::vector<int> & out_rows,
                               std::vector<int32_t> & out_argmax) override {
                return inkling2_2dsd_advance_nodes(b_, w_, c_, nodes, readout_mask, split_,
                                                   out_rows, out_argmax, sample_out_);
            }
            bool commit_nodes(const int * slots, int n) override {
                return inkling2_2dsd_commit_nodes(b_, w_, c_, slots, n);
            }
            bool draft_batch(const std::vector<Inkling2TwoDSDDraftReq> & reqs,
                             std::vector<Inkling2TwoDSDDraftOut> & out) override {
                return inkling2_2dsd_draft_batch(b_, w_, c_, reqs, out);
            }
        private:
            ggml_backend_t b_;
            const Inkling2Weights & w_;
            Inkling2Cache & c_;
            bool split_;
            Inkling2TwoDSDAdvanceSampleOut * sample_out_;
        };

        Inkling2TwoDSDSamplerHooks sample_hooks;
        if (!is_greedy) {
            sample_hooks.capture = [&](int row_idx, Inkling2TwoDSDDepthRSample & out) {
                out.top_cands.clear();
                out.logits.clear();
                if (use_fast_gpu_2d && (size_t) (row_idx + 1) * 516 <= last_sample.top_cands.size()) {
                    const int32_t * rc = last_sample.top_cands.data() + (size_t) row_idx * 516;
                    std::vector<std::pair<int32_t, float>> tmp_probs;
                    double tmp_cum = 0.0;
                    if (try_build_exact_cands_2dsd(rc, req.sampler, tmp_probs, tmp_cum)) {
                        out.top_cands.assign(rc, rc + 516);
                        return;
                    }
                }
                // Rare flat high-temperature row or active penalties/grammar: fetch only this 1 row
                if (last_sample.logits_dev) {
                    out.logits.resize((size_t) n_vocab_2d);
                    ggml_backend_tensor_get(last_sample.logits_dev, out.logits.data(),
                        (size_t) row_idx * n_vocab_2d * sizeof(float), (size_t) n_vocab_2d * sizeof(float));
                }
            };
            sample_hooks.sample = [&](const Inkling2TwoDSDDepthRSample & payload, int32_t greedy_tok) -> int32_t {
                if (payload.top_cands.size() >= 516) {
                    std::vector<std::pair<int32_t, float>> probs;
                    double cum = 0.0;
                    if (try_build_exact_cands_2dsd(payload.top_cands.data(), req.sampler, probs, cum)) {
                        std::uniform_real_distribution<double> u01(0.0, cum);
                        const double r = u01(rng_2d);
                        double acc = 0.0;
                        for (size_t j = 0; j < probs.size(); ++j) {
                            acc += probs[j].second;
                            if (r <= acc || j + 1 == probs.size()) return probs[j].first;
                        }
                    }
                }
                if (!payload.logits.empty()) {
                    std::memcpy(scratch_2d.data(), payload.logits.data(), (size_t) n_vocab_2d * sizeof(float));
                    return sample_logits(scratch_2d.data(), n_vocab_2d, req.sampler, history_2d, rng_2d);
                }
                return greedy_tok;
            };
        }

        const auto td_cfg = inkling2_2dsd_default_config(weights_.n_passes, weights_.twodsd.block_size);
        const bool is_dual_2dsd = (weights_.expert_backend && weights_.split_exp > 0);
        GpuTwoDSDRunner runner(backend_, weights_, cache_, is_dual_2dsd, is_greedy ? nullptr : &last_sample);
        Inkling2TwoDSDStats td_stats;
        std::string td_err;

        const auto t_dec0 = std::chrono::steady_clock::now();
        const bool ok_2d = inkling2_2dsd_run(runner, td_cfg, first_tok, req.n_gen, commit_2d,
                                             is_greedy ? nullptr : &sample_hooks, td_stats, td_err);
        const auto t_dec1 = std::chrono::steady_clock::now();

        if (backend_) ggml_backend_synchronize(backend_);
        if (expert_backend_ && expert_backend_ != backend_) ggml_backend_synchronize(expert_backend_);
        if (!ok_2d) {
            result.fail(GenerateErrorCode::DecodeFailed, td_err);
            return result;
        }
        if (cancelled) {
            result.fail(GenerateErrorCode::Cancelled, "cancelled during 2dsd decode");
            return result;
        }
        result.spec_decode_ran = (td_stats.target_calls > 0);
        result.decode_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
        result.accept_rate = td_stats.draft_slots > 0 ? (double) td_stats.commit_draft / (double) td_stats.draft_slots : 0.0;
        result.succeed();
        return result;
    }
    // Exact GPU top-candidate fast path for standard stochastic sampling (temp > 0, no penalties/grammar):
    // Extracts <=256 candidates + exact full-vocab Z on GPU in ~20 us (cuts non-greedy CPU stall from 17 ms -> 0.02 ms!).
    const bool use_fast_gpu_sample = !is_greedy && req.sampler.temp > 0.0f &&
        req.sampler.min_p <= 0.0f &&
        req.sampler.rep_pen <= 1.0f && req.sampler.freq_pen == 0.0f &&
        req.sampler.pres_pen == 0.0f && req.sampler.constraint == nullptr;
    const float fast_temp = use_fast_gpu_sample ? req.sampler.temp : 0.0f;
    const int n_vocab = weights_.n_vocab_unpadded;
    const bool use_stochastic_dspark = use_dspark &&
        weights_.dspark.markov_rank == 256 &&
        stochastic_spec_eligible(req.sampler);

    int pos = restored;
    std::vector<float> logits = last_logits_;
    int32_t greedy_tok = -1;

    // ─── Prefill (3-Pass Wavefront Loop-Fused when >= 2 chunks, else chunked) ──
    const auto t_pre0 = std::chrono::steady_clock::now();
    // Target-local prefix [pos, wf_end) can always run 3-Pass Wavefront Prefill on target_backend;
    // any tail beyond global_local_cap continues seamlessly through Split-KV inkling2_forward below.
    const int wf_end = cache_.remote_backend
        ? std::min((int) req.prompt.size(), cache_.global_local_cap)
        : (int) req.prompt.size();
    const int wf_rem = std::max(0, wf_end - pos);
    // Wavefront Prefill uses the resolved chunk_ (default 1024 for 3-pass loop, or explicit --chunk).
    const int swa_slack = cache_.swa_cap - weights_.swa_window;
    const int wf_chunk = std::min(chunk_, swa_slack);
    const bool use_wavefront = weights_.is_loop && weights_.n_passes == 3 &&
        req.snap_slot < 0 && wf_chunk >= 32 && (wf_rem >= wf_chunk * 2);
    if (use_wavefront) {
        const bool wf_covers_all = (wf_end == (int) req.prompt.size());
        Inkling2ForwardOut r = inkling2_prefill_wavefront(
            backend_, weights_, cache_, req.prompt.data() + pos, wf_rem, pos, wf_chunk,
            /*need_logits=*/wf_covers_all && !is_greedy, /*capture_taps=*/weights_.dspark.loaded);
        if (!r.ok) {
            result.fail(GenerateErrorCode::PrefillFailed, "inkling2 wavefront prefill failed");
            return result;
        }
        pos += wf_rem;
        if (!r.greedy.empty()) greedy_tok = r.greedy.back();
        if (!r.logits.empty()) {
            logits.assign(r.logits.end() - n_vocab, r.logits.end());
            last_logits_ = logits;
        }
    }
    while (pos < (int) req.prompt.size()) {
        if (io.is_cancelled()) {
            result.fail(GenerateErrorCode::Cancelled, "cancelled during prefill");
            return result;
        }
        int end = std::min((int) req.prompt.size(), pos + chunk_);
        if (req.snap_slot >= 0 && req.snap_pos > pos && req.snap_pos < end) {
            end = req.snap_pos;
        }
        const int n = end - pos;
        const bool is_last_chunk = (end == (int) req.prompt.size());
        const bool need_l = is_last_chunk && !is_greedy;

        Inkling2ForwardOut r = inkling2_forward(
            backend_, weights_, cache_, req.prompt.data() + pos, n, pos,
            /*verify=*/false, /*need_logits=*/need_l || (req.snap_slot >= 0 && req.snap_pos == end),
            /*capture_taps=*/weights_.dspark.loaded);
        if (!r.ok) {
            result.fail(GenerateErrorCode::PrefillFailed, "inkling2 prefill forward failed");
            return result;
        }
        pos += n;
        if (!r.greedy.empty()) greedy_tok = r.greedy.back();
        if (!r.logits.empty()) {
            logits.assign(r.logits.end() - n_vocab, r.logits.end());
            last_logits_ = logits;
        }
        if (req.snap_slot >= 0 && req.snap_pos == pos) {
            snapshot_save(req.snap_slot);
        }
        if (io.observer) {
            io.observer("prefill_chunk", {pos, (int) req.prompt.size()});
        }
    }
    const auto t_pre1 = std::chrono::steady_clock::now();
    result.prefill_s = std::chrono::duration<double>(t_pre1 - t_pre0).count();

    if (req.n_gen <= 0) {
        result.succeed();
        return result;
    }

    std::mt19937_64 rng(request_rng_seed(req.sampler));
    std::vector<int32_t> history = req.prompt;
    auto sample_row = [&](const float * row) -> int32_t {
        return (int32_t) sample_logits(row, n_vocab, req.sampler, history, rng);
    };
    // Exact fast sampler over GPU-extracted top-256 candidates + exact full-vocab Z (auto-fallback to full row if needed!)
    std::vector<float> fallback_row;
    std::vector<std::pair<double, int32_t>> fast_cands;
    auto sample_row_fast = [&](const Inkling2ForwardOut & fr, int row_idx) -> int32_t {
        if (!fr.top_cands.empty()) {
            const int32_t * rc = fr.top_cands.data() + (size_t) row_idx * kInkling2TopCandsRow;
            if (inkling2_top_cands_weights(rc, n_vocab, req.sampler, fast_cands)) {
                double cum = 0.0;
                for (const auto & c : fast_cands) cum += c.first;
                std::uniform_real_distribution<double> u01(0.0, cum);
                double r = u01(rng);
                double acc = 0.0;
                for (size_t j = 0; j < fast_cands.size(); ++j) {
                    acc += fast_cands[j].first;
                    if (r <= acc || j + 1 == fast_cands.size()) return fast_cands[j].second;
                }
            }
            // Rare fallback (flat high-temperature distribution): fetch only this single row
            if (fr.logits_dev) {
                fallback_row.resize((size_t) n_vocab);
                ggml_backend_tensor_get(fr.logits_dev, fallback_row.data(),
                    (size_t) row_idx * n_vocab * sizeof(float), (size_t) n_vocab * sizeof(float));
                return sample_row(fallback_row.data());
            }
        }
        return sample_row(fr.logits.data() + (size_t) row_idx * n_vocab);
    };
    ThinkingBudget budget(req.budget_hook, req.n_gen);

    bool cancelled = false;
    auto commit = [&](int32_t & tok) -> bool {
        tok = budget.apply(tok).token;
        result.budget_forced_close = budget.forced_close();
        result.tokens.push_back(tok);
        history.push_back(tok);
        io.emit(tok);
        if (io.is_cancelled()) {
            cancelled = true;
            return false;
        }
        return tok != weights_.eos_id && tok != weights_.eos_chat_id && (int) result.tokens.size() < req.n_gen;
    };

    const auto t_dec0 = std::chrono::steady_clock::now();
    int32_t next_tok = (is_greedy && greedy_tok >= 0) ? greedy_tok : sample_row(logits.data());
    bool more = commit(next_tok);

    long long total_drafts = 0;
    long long total_accepted = 0;
    long long spec_steps = 0;
    long long pos_hits[kInkling2MaxVerify] = {};
    long long pos_tries[kInkling2MaxVerify] = {};
    int vw_hist[kInkling2MaxVerify + 1] = {};
    double draft_s_total = 0.0;

    // Automatic Dual-GPU Thermal / Contention Guard:
    // Because target GPU holds all 128 experts, if Dual-GPU step latency degrades
    // sharply above its steady baseline for 2 consecutive steps (e.g. APU thermal
    // throttle or contention), seamlessly drop to target-only verify.
    bool allow_dual_split = is_dual;
    int dual_slow_streak = 0;
    double dual_fast_ms = 0.0;

    // Prefix-survival EMA for AR (vw=1) utility floor check (step costs come from spec_width_.measured_costs())
    std::vector<double> surv_ema((size_t) max_vw, (double) AdaptiveSpecWidth::kSurvivalPrior);
    int ar_cooldown = 0;
    int ar_probe_guard = 0;

    // ─── Decode Loop: DSpark Block-8 Speculative or Fast AR ─────────────
    while (more) {
        const int rem_gen = req.n_gen - (int) result.tokens.size();
        const int rem_ctx = cache_.max_ctx - pos - 1;
        const int step_max_vw = std::min({max_vw, rem_gen, rem_ctx + 1});
        const int cur_range = SpecWidthCostMemory::range((int64_t) pos);
        const int mode_idx = allow_dual_split ? 1 : 0;
        const double ar_est_ms = ar_measured_[mode_idx][cur_range]
            ? ar_step_ms_[mode_idx][cur_range]
            : (cur_range >= 2 ? 18.0 : 11.8);

        int cur_vw = !use_dspark ? 1
            : fixed_vw ? std::min(vw, step_max_vw)
            : adaptive_vw ? spec_width_.next_width_cost_aware({}, step_max_vw)
            : step_max_vw;
        if (adaptive_vw && cur_vw >= 2) {
            if (ar_cooldown > 0) {
                --ar_cooldown;
                cur_vw = 1;
                if (ar_cooldown == 0) {
                    ar_probe_guard = (cur_range >= 2) ? 2 : 4;
                }
            } else if (ar_probe_guard > 0) {
                --ar_probe_guard;
            } else if (spec_steps >= 8) {
                const auto & mc = spec_width_.measured_costs();
                double best_spec_tps = 0.0;
                double e_commit = 1.0;
                double s_prev = 1.0;
                for (int w = 2; w <= step_max_vw; ++w) {
                    const double s = std::min(s_prev, surv_ema[(size_t) (w - 1)]);
                    s_prev = s;
                    e_commit += s;
                    const float m = ((size_t) w < mc.size()) ? mc[(size_t) w] : std::numeric_limits<float>::quiet_NaN();
                    const double c_ms = (std::isfinite(m) && m > 0.0f) ? (double) m : (double) cost_shape[(size_t) w];
                    if (c_ms > 0.0) {
                        best_spec_tps = std::max(best_spec_tps, e_commit / c_ms);
                    }
                }
                const double ar_tps = 1.0 / ar_est_ms;
                const double fallback_ratio = (cur_range >= 2) ? 0.98 : 0.90;
                if (best_spec_tps > 0.0 && best_spec_tps < ar_tps * fallback_ratio) {
                    cur_vw = 1;
                    ar_cooldown = (cur_range >= 2) ? 15 : 8;
                }
            }
        }
        const int k_draft = (use_dspark && cur_vw >= 2) ? (cur_vw - 1) : 0;

        if (k_draft >= 1) {
            // 1. Draft k_draft speculative tokens with DSpark (stochastic Leviathan or greedy HIP graph).
            const auto tstep0 = std::chrono::steady_clock::now();
            const auto td0 = tstep0;
            std::vector<int32_t> drafts;
            std::vector<std::vector<std::pair<float, int>>> draft_dists;
            // 3 persistent draft graph slots {1, 3, 7}: fast vw=2..4 with zero rebuild churn!
            const int draft_bucket = adaptive_vw ? ((k_draft <= 1) ? 1 : ((k_draft <= 3) ? 3 : (max_vw - 1))) : 0;
            bool step_stochastic = false;
            bool draft_ok = false;
            if (use_stochastic_dspark) {
                draft_ok = inkling2_dspark_draft_stochastic(
                    backend_, weights_, cache_, next_tok, pos, k_draft,
                    req.sampler, rng, drafts, draft_dists, draft_bucket);
                step_stochastic = draft_ok && draft_dists.size() == drafts.size();
            }
            if (!draft_ok) {
                step_stochastic = false;
                draft_ok = inkling2_dspark_draft(
                    backend_, weights_, cache_, next_tok, pos, k_draft, drafts, draft_bucket);
            }
            const auto td1 = std::chrono::steady_clock::now();
            draft_s_total += std::chrono::duration<double>(td1 - td0).count();

            if (draft_ok && !drafts.empty()) {
                result.spec_decode_ran = true;
                const int n_d = (int) drafts.size();
                if (io.observer) io.observer("draft", drafts);

                // 2. Verify [next_tok, draft_0, ..., draft_{n_d-1}] in ONE parallel target forward!
                std::vector<int32_t> verify_ids(1 + n_d);
                verify_ids[0] = next_tok;
                for (int i = 0; i < n_d; ++i) verify_ids[1 + i] = drafts[i];

                Inkling2ForwardOut vr = inkling2_forward(
                    backend_, weights_, cache_, verify_ids.data(), 1 + n_d, pos,
                    /*verify=*/true, /*need_logits=*/!is_greedy, /*capture_taps=*/true,
                    /*allow_split=*/allow_dual_split, /*fast_sample_temp=*/fast_temp);
                if (!vr.ok) {
                    result.fail(GenerateErrorCode::DecodeFailed, "inkling2 verify forward failed");
                    return result;
                }

                // 3. Exact rejection / acceptance check (lossless Leviathan stochastic or greedy/sampled)
                int n_accepted = 0;
                int32_t bonus_tok = -1;
                if (step_stochastic) {
                    std::vector<std::pair<float, int>> p_dist;
                    std::uniform_real_distribution<double> u01(0.0, 1.0);
                    auto build_target_dist = [&](int row_idx) {
                        p_dist.clear();
                        if (!vr.top_cands.empty() && use_fast_gpu_sample) {
                            const int32_t * rc = vr.top_cands.data() + (size_t) row_idx * kInkling2TopCandsRow;
                            if (inkling2_top_cands_weights(rc, n_vocab, req.sampler, fast_cands) &&
                                !fast_cands.empty()) {
                                double Z = 0.0;
                                for (const auto & c : fast_cands) Z += c.first;
                                if (Z > 0.0 && std::isfinite(Z)) {
                                    p_dist.reserve(fast_cands.size());
                                    for (const auto & c : fast_cands) {
                                        p_dist.push_back({(float) (c.first / Z), (int) c.second});
                                    }
                                    return;
                                }
                            }
                        }
                        const float * row_ptr = nullptr;
                        if (!vr.top_cands.empty() && vr.logits_dev) {
                            fallback_row.resize((size_t) n_vocab);
                            ggml_backend_tensor_get(vr.logits_dev, fallback_row.data(),
                                (size_t) row_idx * n_vocab * sizeof(float), (size_t) n_vocab * sizeof(float));
                            row_ptr = fallback_row.data();
                        } else if (!vr.logits.empty()) {
                            row_ptr = vr.logits.data() + (size_t) row_idx * n_vocab;
                        }
                        if (row_ptr) {
                            sampler_distribution(row_ptr, n_vocab, req.sampler, history, p_dist);
                        }
                    };
                    for (int i = 0; i <= n_d; ++i) {
                        build_target_dist(i);
                        if (i < n_d) {
                            int32_t target_tok = -1;
                            const bool acc = !p_dist.empty() &&
                                stochastic_spec_accept_or_residual(
                                    drafts[i], p_dist, draft_dists[(size_t) i], n_vocab, rng, target_tok);
                            if (target_tok < 0) {
                                target_tok = sample_row_fast(vr, i);
                            }
                            int32_t emit_tok = target_tok;
                            more = commit(emit_tok);
                            if (!more) {
                                bonus_tok = emit_tok;
                                n_accepted = i;
                                break;
                            }
                            if (acc && emit_tok == drafts[i]) {
                                ++n_accepted;
                                continue;
                            }
                            bonus_tok = emit_tok;
                            break;
                        } else {
                            int32_t emit_tok = !p_dist.empty()
                                ? sampler_draw(p_dist, u01(rng))
                                : sample_row_fast(vr, i);
                            more = commit(emit_tok);
                            bonus_tok = emit_tok;
                        }
                    }
                } else {
                    for (int i = 0; i <= n_d; ++i) {
                        int32_t target_tok = is_greedy
                            ? vr.greedy[i]
                            : sample_row_fast(vr, i);
                        if (i < n_d) {
                            int32_t emit_tok = target_tok;
                            more = commit(emit_tok);
                            if (!more) {
                                bonus_tok = emit_tok;
                                n_accepted = i; // committed through verify_ids[i]
                                break;
                            }
                            if (emit_tok == drafts[i]) {
                                ++n_accepted;
                                continue;
                            } else {
                                bonus_tok = emit_tok;
                                break;
                            }
                        } else {
                            // All n_d drafts accepted -> emit the bonus token at row n_d!
                            int32_t emit_tok = target_tok;
                            more = commit(emit_tok);
                            bonus_tok = emit_tok;
                        }
                    }
                }

                const int retained = n_accepted + 1; // verify_ids[0 .. n_accepted] are committed
                // 4. Exact O(1)-launch conv rollback + commit accepted taps to DSpark KV!
                if (!inkling2_verify_rollback(backend_, weights_, cache_, pos, retained)) {
                    result.fail(GenerateErrorCode::DecodeFailed, "inkling2 conv rollback failed");
                    return result;
                }
                ggml_tensor * taps_dev = cache_.verify_ws[1 + n_d].taps_out;
                if (taps_dev) {
                    inkling2_dspark_commit_taps(backend_, weights_, cache_, taps_dev, pos, retained);
                }

                for (int i = 0; i < n_d; ++i) {
                    pos_tries[i]++;
                    if (i < n_accepted) pos_hits[i]++;
                }

                // Shared AdaptiveSpecWidth + Dual-GPU Thermal Guard update:
                const double step_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tstep0).count();
                if (adaptive_vw) {
                    spec_width_.observe(retained, 1 + n_d, (float) step_ms);
                    for (int d = 1; d < max_vw; ++d) {
                        if (d <= n_d) {
                            const double sample = (n_accepted >= d) ? 1.0 : 0.0;
                            surv_ema[(size_t) d] = 0.80 * surv_ema[(size_t) d] + 0.20 * sample;
                        } else if (n_accepted < n_d) {
                            surv_ema[(size_t) d] = 0.80 * surv_ema[(size_t) d];
                        }
                    }
                }
                if (allow_dual_split && weights_.target_has_all_experts && spec_steps >= 2 && step_ms < 120.0) {
                    if (dual_fast_ms <= 0.0 || step_ms < dual_fast_ms) {
                        dual_fast_ms = step_ms;
                    }
                    const double trip_ms = std::max(30.0, dual_fast_ms * 1.45);
                    if (step_ms > trip_ms) {
                        if (++dual_slow_streak >= 2) {
                            if (adaptive_vw) {
                                spec_costs_dual_.store(spec_width_, (int64_t) pos);
                                spec_range_measured_[1][ctx_range] = true;
                                if (spec_range_measured_[0][ctx_range]) {
                                    spec_costs_single_.load(spec_width_, (int64_t) pos);
                                }
                            }
                            allow_dual_split = false;
                        }
                    } else {
                        dual_slow_streak = 0;
                    }
                }

                pos += retained;
                next_tok = bonus_tok;
                total_drafts += n_d;
                total_accepted += n_accepted;
                ++spec_steps;
                if (1 + n_d <= kInkling2MaxVerify) ++vw_hist[1 + n_d];
                if (io.observer) io.observer("accept", {n_accepted, n_d});
                continue;
            }
        }

        // Autoregressive fallback / T=1 decode (zero PCIe hops on R9700!)
        const auto tar0 = std::chrono::steady_clock::now();
        Inkling2ForwardOut r = inkling2_forward(
            backend_, weights_, cache_, &next_tok, 1, pos,
            /*verify=*/false, /*need_logits=*/!is_greedy, /*capture_taps=*/weights_.dspark.loaded,
            /*allow_split=*/false, /*fast_sample_temp=*/fast_temp);
        if (!r.ok) {
            result.fail(GenerateErrorCode::DecodeFailed, "inkling2 AR decode failed");
            return result;
        }
        const double ar_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tar0).count();
        if (ar_ms > 0.0 && ar_ms < 100.0) {
            const int cr = SpecWidthCostMemory::range((int64_t) pos);
            ar_step_ms_[mode_idx][cr] = ar_measured_[mode_idx][cr]
                ? (0.80 * ar_step_ms_[mode_idx][cr] + 0.20 * ar_ms)
                : ar_ms;
            ar_measured_[mode_idx][cr] = true;
        }
        pos += 1;
        next_tok = is_greedy ? r.greedy[0] : sample_row_fast(r, 0);
        more = commit(next_tok);
    }

    if (adaptive_vw && spec_steps > 0) {
        (allow_dual_split ? spec_costs_dual_ : spec_costs_single_).store(
            spec_width_, (int64_t) req.prompt.size());
        spec_range_measured_[allow_dual_split ? 1 : 0][ctx_range] = true;
    }

    // Drain async backend streams (e.g. trailing rollback / dspark commit ops) before
    // returning to callers that may run cudaStreamPerThread snapshot/reset transfers.
    if (backend_) ggml_backend_synchronize(backend_);
    if (expert_backend_ && expert_backend_ != backend_) ggml_backend_synchronize(expert_backend_);

    if (cancelled) {
        result.fail(GenerateErrorCode::Cancelled, "cancelled during decode");
        return result;
    }

    const auto t_dec1 = std::chrono::steady_clock::now();
    result.decode_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
    result.accept_rate = total_drafts > 0 ? (double) total_accepted / (double) total_drafts : 0.0;
    if (spec_steps > 0) {
        std::fprintf(stderr,
            "[inkling2] decode: %zu tok in %.3f s (%.1f tok/s), dspark steps=%lld accepted=%lld/%lld (%.2f/step, %.1f%%), draft=%.3f s | vw=[2:%d 3:%d 4:%d 5:%d 6:%d 7:%d 8:%d] | pos_acc=[%.0f%% %.0f%% %.0f%% %.0f%% %.0f%% %.0f%% %.0f%%]\n",
            result.tokens.size(), result.decode_s,
            result.decode_s > 0 ? result.tokens.size() / result.decode_s : 0.0,
            spec_steps, total_accepted, total_drafts,
            (double) (total_accepted + spec_steps) / (double) spec_steps,
            100.0 * result.accept_rate, draft_s_total,
            vw_hist[2], vw_hist[3], vw_hist[4], vw_hist[5], vw_hist[6], vw_hist[7], vw_hist[8],
            pos_tries[0] ? 100.0 * pos_hits[0] / pos_tries[0] : 0.0,
            pos_tries[1] ? 100.0 * pos_hits[1] / pos_tries[1] : 0.0,
            pos_tries[2] ? 100.0 * pos_hits[2] / pos_tries[2] : 0.0,
            pos_tries[3] ? 100.0 * pos_hits[3] / pos_tries[3] : 0.0,
            pos_tries[4] ? 100.0 * pos_hits[4] / pos_tries[4] : 0.0,
            pos_tries[5] ? 100.0 * pos_hits[5] / pos_tries[5] : 0.0,
            pos_tries[6] ? 100.0 * pos_hits[6] / pos_tries[6] : 0.0);
    }
    result.succeed();
    return result;
}

} // namespace luce::common
