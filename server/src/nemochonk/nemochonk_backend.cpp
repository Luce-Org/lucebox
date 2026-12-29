// NemochonkBackend implementation: serial prefill/decode with two-device
// scheduler (dense weights on target, routed experts on expert device).
#include "nemochonk_backend.h"
#include "nemochonk_batch_engine.h"
#include "nemochonk_hot.h"

#include "common/peer_access.h"
#include "common/platform_env.h"
#include "common/sampled_verify.h"
#include "common/sampler.h"
#ifdef LUCE_HAVE_DRAFT_TOPK
#include "common/geometric_draft_topk_cuda.h"
#endif
#ifdef LUCE_HAVE_GPU_SAMPLER
#include "common/geometric_sampler_cuda.h"
#endif
#include "common/snapshot_backend.h"
#include "pflash/pflash_window.h"
#include "qwen4exp/qwen4exp_recall.h"

#include "ggml-cuda.h"
#include "ggml-cuda-gdn-chain.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace luce::common {

namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

bool backend_profile_enabled() {
    static const bool enabled = env_flag_enabled("NEMOCHONK_PROFILE");
    return enabled;
}

bool mtp_debug_enabled() {
    return env_flag_enabled("NEMOCHONK_MTP_DEBUG");
}

bool prompt_overflows(const GenerateRequest & req, int max_ctx) {
    const int64_t prompt = (int64_t) req.prompt.size();
    const int64_t tail = req.n_gen > 1 ? (int64_t) req.n_gen - 1 : 0;
    return prompt > (int64_t) max_ctx || prompt + tail > (int64_t) max_ctx;
}

void compute_pflash_reserves(const NemochonkBackendConfig & cfg, int max_ctx,
                             size_t & target_reserve, size_t & expert_reserve,
                             bool drafter_already_resident = false) {
    const size_t weights_bytes = drafter_already_resident ? 0 : cfg.pflash_bytes;
    const size_t pflash_total = weights_bytes +
                                cfg.pflash_bytes_per_token * (size_t) std::max(0, max_ctx);
    target_reserve = (cfg.pflash_gpu >= 0 && cfg.pflash_gpu == cfg.device.gpu && pflash_total > 0)
        ? pflash_total : 0;
    expert_reserve = (cfg.pflash_gpu >= 0 && cfg.expert_device &&
                      cfg.pflash_gpu == cfg.expert_device->gpu && pflash_total > 0)
        ? pflash_total : 0;
}

}  // namespace

NemochonkBackend::NemochonkBackend(NemochonkBackendConfig cfg)
    : cfg_(std::move(cfg)) {}

NemochonkBackend::~NemochonkBackend() { shutdown(); }

bool NemochonkBackend::create_scheduler() {
    if (!cpu_backend_) cpu_backend_ = ggml_backend_cpu_init();
    if (!cpu_backend_) return false;
    ggml_backend_t backends[3];
    int n_backends = 0;
    backends[n_backends++] = backend_;
    if (expert_backend_) backends[n_backends++] = expert_backend_;
    // The scheduler requires the last backend to be the CPU backend.
    backends[n_backends++] = cpu_backend_;
    // Serial backend: keep the parallel scheduler's per-copy events (GPU-side
    // waits for cross-backend inputs) with a single input copy, which is faster
    // and uses less graph workspace than either parallel=4 copies or serial.
    // Env NEMOCHONK_PROFILE=1 prints per-forward/decode timing breakdowns.
    auto make_sched = [&]() -> ggml_backend_sched_t {
        ggml_backend_sched_t s = ggml_backend_sched_new(backends, nullptr, n_backends,
                                    kNemochonkGraphNodes, /*parallel=*/true, /*op_offload=*/false);
        if (!s) return nullptr;
        ggml_backend_sched_set_n_copies(s, 1);
        ggml_backend_sched_set_anchored_copies(s, true);
        ggml_backend_sched_set_late_cross_input_split(s, true);
        return s;
    };
    sched_ = make_sched();
    if (!sched_) return false;
    draft_sched_ = make_sched();
    if (!draft_sched_) return false;
    kv_sched_ = make_sched();
    if (!kv_sched_) return false;
    ggml_backend_cuda_set_copy_tail(backend_, true);
    if (expert_backend_) ggml_backend_cuda_set_copy_tail(expert_backend_, true);
    return true;
}

bool NemochonkBackend::init() {
    if (cfg_.model_path.empty()) {
        std::fprintf(stderr, "[nemochonk] empty model path\n");
        return false;
    }
    backend_ = ggml_backend_cuda_init(cfg_.device.gpu);
    if (!backend_) {
        std::fprintf(stderr, "[nemochonk] backend init failed for GPU %d\n", cfg_.device.gpu);
        return false;
    }
    if (cfg_.expert_device) {
        if (cfg_.expert_device->gpu == cfg_.device.gpu &&
            cfg_.expert_device->backend == cfg_.device.backend) {
            std::fprintf(stderr, "[nemochonk] expert device must differ from target device\n");
            return false;
        }
        expert_backend_ = ggml_backend_cuda_init(cfg_.expert_device->gpu);
        if (!expert_backend_) {
            std::fprintf(stderr, "[nemochonk] expert backend init failed for GPU %d\n",
                         cfg_.expert_device->gpu);
            return false;
        }
        if (!enable_peer_access_pair(cfg_.device.gpu, cfg_.expert_device->gpu)) {
            std::fprintf(stderr, "[nemochonk] peer access between GPU %d and %d unavailable; "
                         "cross-device copies stage through the host\n",
                         cfg_.device.gpu, cfg_.expert_device->gpu);
        }
    }
    // Prefix snapshots live in system RAM on discrete GPUs (CPU backend); on
    // unified memory the compute backend itself is host-accessible.
    snap_backend_ = create_snapshot_backend(backend_);
    if (!snap_backend_) {
        std::fprintf(stderr, "[nemochonk] snapshot backend init failed\n");
        return false;
    }

    // Load the vision projector first: when it lives on the target device,
    // the model loader's free-memory budget then leaves room for it instead
    // of placing expert layers over it.
    if (!cfg_.mmproj_path.empty() && !load_vision()) {
        return false;
    }

    const int max_ctx = cfg_.device.max_ctx > 0 ? cfg_.device.max_ctx : 8192;
    const int active_slots = std::clamp(cfg_.max_concurrency, 1, NemochonkBatchEngine::kSlots);
    kvflash_pool_tokens_ = nemochonk_resolve_kvflash_pool_request(max_ctx);
    size_t target_pflash_reserve = 0, expert_pflash_reserve = 0;
    compute_pflash_reserves(cfg_, max_ctx, target_pflash_reserve, expert_pflash_reserve);
    if (!load_nemochonk_model(cfg_.model_path, backend_, expert_backend_, max_ctx, w_,
                              /*caches_already_allocated=*/false, active_slots,
                              target_pflash_reserve, expert_pflash_reserve,
                              &placement_plan_, &kvflash_pool_tokens_)) {
        std::fprintf(stderr, "[nemochonk] model load failed: %s\n", luce_last_error());
        return false;
    }
    // Snapshot immutable image marker IDs once so request threads running
    // prepare_images() never race with unpark() reloading w_.
    img_id_ = w_.img_id;
    img_break_id_ = w_.img_break_id;
    img_end_id_ = w_.img_end_id;
    if (image_input_) {
        if (img_id_ < 0 || img_break_id_ < 0 || img_end_id_ < 0) {
            std::fprintf(stderr, "[vision] this model's vocabulary lacks [IMG]/[IMG_BREAK]/[IMG_END]\n");
            return false;
        }
        if (w_.n_embd != vision_config_.language_dimension) {
            std::fprintf(stderr, "[vision] projector width %d does not match model width %d\n",
                         vision_config_.language_dimension, w_.n_embd);
            return false;
        }
    }

    kvflash_host_budget_ = kvflash_pool_tokens_ > 0 ? nemochonk_make_kvflash_host_budget() : nullptr;
    if (!create_nemochonk_cache(backend_, w_, max_ctx, cache_, kvflash_pool_tokens_,
                                kvflash_host_budget_)) {
        std::fprintf(stderr, "[nemochonk] cache allocation failed (max_ctx=%d)\n", max_ctx);
        return false;
    }
    max_ctx_ = cache_.max_ctx;
    snapshot_bytes_ = nemochonk_snapshot_bytes_estimate(cache_, 1);
    has_expert_tier_ = (expert_backend_ != nullptr && w_.expert_buf != nullptr && w_.kept_target_plan.valid);
    if (cache_.kvflash) {
        std::printf("[nemochonk][kvflash] pool=%d tok (max_ctx=%d, slots=%d, recall=%s)\n",
                    cache_.pool_tokens, cache_.max_ctx, active_slots,
                    nemochonk_kvflash_recall_enabled(cache_) ? "dsa-indexer" : "lru");
    }
    chunk_ = cfg_.chunk > 0
        ? cfg_.chunk
        : nemochonk_prefill_chunk_for_pos(
              0, std::min(cache_.max_ctx, 4096), cache_.max_ctx, cache_.max_ctx_pad);
    if (const char * v = std::getenv("NEMOCHONK_PREFILL_CHUNK")) {
        if (v[0]) {
            const int ov = std::atoi(v);
            if (ov > 0) chunk_ = ov;
        }
    }
    chunk_ = std::max(1, std::min(chunk_, cache_.max_ctx));
    if (cache_.kvflash && chunk_ > cache_.pool_tokens / 2) {
        chunk_ = std::max(64, (cache_.pool_tokens / 2 / 64) * 64);
    }
    mtp_depth_ = 0;
    mtp_spec_ok_ = false;
    if (w_.mtp.present && cache_.mtp_k && cache_.verify_rollback_ok) {
        bool has_mxfp4_moe = false;
        for (const NemoChonkLayer & L : w_.layers) {
            if (L.ffn_kind == NemoChonkFfnKind::Moe && L.ffn_up_exps &&
                L.ffn_up_exps->type == GGML_TYPE_MXFP4) {
                has_mxfp4_moe = true;
                break;
            }
        }
        int d = (has_mxfp4_moe && w_.mtp.draft_output != nullptr) ? 3 : 2;
        if (const char * v = std::getenv("NEMOCHONK_MTP_DEPTH")) {
            d = std::atoi(v);
        }
        d = std::max(0, std::min(d, NEMOCHONK_MTP_MAX_DEPTH));
        mtp_depth_ = d;
        if (d > 0) mtp_spec_ok_ = true;
    }

    if (!create_scheduler()) {
        std::fprintf(stderr, "[nemochonk] scheduler creation failed\n");
        return false;
    }
    warmup_mtp_graphs();
    // Concurrent serving engine (each slot owns a cache and MTP state).
    {
        auto engine = std::make_unique<NemochonkBatchEngine>(*this, active_slots);
        if (!engine->init()) {
            std::fprintf(stderr, "[nemochonk] concurrent batch engine init failed\n");
            return false;
        }
        batch_engine_ = std::move(engine);
        std::printf("[nemochonk] concurrent serving: %d slot%s, max_ctx=%d\n",
                    active_slots, active_slots == 1 ? "" : "s", cache_.max_ctx);
        std::fflush(stdout);
    }
    std::printf("[nemochonk] loaded %s (%d layers, hidden=%d, vocab=%d, max_ctx=%d, chunk=%d, "
                "expert=%s)\n",
                cfg_.model_path.c_str(), w_.n_layer, w_.n_embd, w_.n_vocab,
                cache_.max_ctx, chunk_,
                cfg_.expert_device ? ("gpu:" + std::to_string(cfg_.expert_device->gpu)).c_str() : "none");
    std::fflush(stdout);
    return true;
}

BatchEngine * NemochonkBackend::batch_engine() {
    return batch_engine_.get();
}

void NemochonkBackend::print_ready_banner() const {
    std::printf("[nemochonk-daemon] ready (layers=%d hidden=%d vocab=%d max_ctx=%d chunk=%d kvflash=%d)\n",
                w_.n_layer, w_.n_embd, w_.n_vocab, cache_.max_ctx, chunk_,
                cache_.kvflash ? cache_.pool_tokens : 0);
    std::fflush(stdout);
}

ModelBackend::KvFlashStatus NemochonkBackend::kvflash_status() const {
    KvFlashStatus st;
    if (!cache_.kvflash) return st;
    const int active_slots = batch_engine_ ? batch_engine_->slot_count() : 1;
    st.active = true;
    st.per_slot_tokens = cache_.pool_tokens;
    st.pool_tokens = cache_.pool_tokens * active_slots;
    st.mode = 0;
    if (nemochonk_kvflash_recall_enabled(cache_)) {
        st.mode_label = "dsa-indexer";
    }
    st.think_rewind = 0;
    return st;
}

void NemochonkBackend::warmup_mtp_graphs() {
    // Warm the MTP verify and draft graphs so the first request does not pay
    // CUDA/HIP graph capture latency. The cache is cleared afterwards.
    if (!w_.mtp.present || !cache_.mtp_k || !cache_.verify_rollback_ok ||
        mtp_depth_ <= 0 || cache_.max_ctx < 128) {
        return;
    }
    const int warm_pos = 64;
    const int warm_n = std::max(2, std::min(mtp_depth_ + 1, NEMOCHONK_MTP_MAX_VERIFY));
    int32_t dummy_tok = 1;
    std::vector<float> emb((size_t) w_.n_embd);
    if (w_.embedder.embed(&dummy_tok, 1, emb.data())) {
        std::vector<float> v_embed((size_t) w_.n_embd * (size_t) warm_n);
        for (int t = 0; t < warm_n; ++t)
            std::memcpy(v_embed.data() + (size_t) t * w_.n_embd, emb.data(),
                        sizeof(float) * (size_t) w_.n_embd);
        std::vector<float> v_logits, v_hidden;
        for (int p = 0; p < 3; ++p) {
            nemochonk_graph_forward_ex(backend_, expert_backend_, sched_, w_, cache_,
                                       warm_pos, warm_n, v_embed.data(), true, true, true,
                                       v_logits, v_hidden);
        }
        std::vector<float> hidden((size_t) w_.n_embd, 0.0f);
        if (w_.tok_embd_gpu && w_.mtp.layer.expert_on_target) {
            int32_t chain_out[NEMOCHONK_MTP_MAX_DEPTH] = {};
            for (int p = 0; p < 3; ++p) {
                nemochonk_mtp_draft_chain(backend_, expert_backend_, w_, cache_,
                                          warm_pos, mtp_depth_, emb.data(), hidden.data(), chain_out);
            }
        }
        for (int p = 0; p < 3; ++p) {
            int32_t best = 0;
            std::vector<float> d_hidden;
            nemochonk_mtp_draft(backend_, expert_backend_, draft_sched_, w_, cache_,
                                warm_pos, emb.data(), hidden.data(), best, d_hidden, nullptr);
        }
    }
    if (backend_) ggml_backend_synchronize(backend_);
    ggml_backend_buffer_clear(cache_.buf, 0);
    if (cache_.kvflash) cache_.kvflash->reset();
    if (cache_.spec_slot0) {
        const int32_t slab = 0;
        ggml_backend_tensor_set(cache_.spec_slot0, &slab, 0, sizeof slab);
    }
    cache_.cur_pos = 0;
    cache_.mtp_cur_pos = 0;
    pending_h_.clear();
    last_logits_.clear();
}

bool NemochonkBackend::park(ParkTarget target) {
    if (target == ParkTarget::TargetModel || target == ParkTarget::All) {
        if (held_ != Held::all) {
            std::fprintf(stderr, "[nemochonk] park refused: model is released\n");
            return false;
        }
        if (!parked_) {
            // Wait for any in-flight GPU work before flushing deferred
            // checkpoints, destroying stable graphs, and freeing weight buffers.
            if (backend_) ggml_backend_synchronize(backend_);
            if (expert_backend_) ggml_backend_synchronize(expert_backend_);
            // Flush live-deferred checkpoints, clear live L1 slot state, and drop
            // every cached stable graph (serial and batch slot) before freeing
            // weight descriptors and device buffers; the graphs reference w_'s
            // ggml_tensor nodes and buffer pointers.
            if (batch_engine_) batch_engine_->invalidate_live_slots();
            clear_nemochonk_stable_graphs(cache_, backend_, expert_backend_);
            if (batch_engine_) batch_engine_->clear_stable_graphs();
            if (sched_) ggml_backend_sched_reset(sched_);
            if (draft_sched_) ggml_backend_sched_reset(draft_sched_);
            if (kv_sched_) ggml_backend_sched_reset(kv_sched_);
            if (vision_ && vision_backend_ == backend_) {
                vision_.reset();
            }
            // Snapshots are allocated on the host snapshot backend, never on
            // the target device, so parking cannot leave GPU-resident ones.
            free_nemochonk_weights(w_);
            w_.backend = backend_;
            w_.expert_backend = expert_backend_;
            if (backend_) ggml_backend_cuda_trim_pool(backend_);
            if (expert_backend_) ggml_backend_cuda_trim_pool(expert_backend_);
            parked_ = true;
            std::printf("[nemochonk] target parked\n");
            std::fflush(stdout);
        }
        return true;
    }
    return false;
}

bool NemochonkBackend::unpark(ParkTarget target) {
    if (target == ParkTarget::TargetModel || target == ParkTarget::All) {
        if (parked_) {
            if (!cfg_.mmproj_path.empty() && !vision_ && !load_vision()) {
                std::fprintf(stderr, "[nemochonk] unpark vision reload failed\n");
                return false;
            }
            const int max_ctx = max_ctx_ > 0 ? max_ctx_ : (cfg_.device.max_ctx > 0 ? cfg_.device.max_ctx : 8192);
            const int active_slots = std::clamp(cfg_.max_concurrency, 1, NemochonkBatchEngine::kSlots);
            const bool drafter_resident =
                pflash_drafter_loaded_ && cfg_.pflash_gpu >= 0 &&
                pflash_drafter_ctx_.gpu == cfg_.pflash_gpu;
            size_t target_pflash_reserve = 0, expert_pflash_reserve = 0;
            compute_pflash_reserves(cfg_, max_ctx, target_pflash_reserve, expert_pflash_reserve,
                                    drafter_resident);
            if (!load_nemochonk_model(cfg_.model_path, backend_, expert_backend_, max_ctx, w_,
                                      /*caches_already_allocated=*/true, active_slots,
                                      target_pflash_reserve, expert_pflash_reserve,
                                      &placement_plan_, &kvflash_pool_tokens_)) {
                std::fprintf(stderr, "[nemochonk] unpark reload failed: %s\n", luce_last_error());
                return false;
            }
            warmup_mtp_graphs();
            if (batch_engine_) batch_engine_->invalidate_live_slots();
            parked_ = false;
            std::printf("[nemochonk] target unparked\n");
            std::fflush(stdout);
        }
        return true;
    }
    return false;
}

int NemochonkBackend::vision_gpu() const {
    if (cfg_.mmproj_path.empty()) return -1;
    return cfg_.mmproj_gpu >= 0 ? cfg_.mmproj_gpu : cfg_.device.gpu;
}

bool NemochonkBackend::vision_on_separate_gpu() const {
    const int vg = vision_gpu();
    return vg >= 0 && vg != target_gpu() && vg != expert_gpu();
}

ModelBackend::Residency NemochonkBackend::residency() const {
    Residency r;
    const int tg = target_gpu();
    const int eg = expert_gpu();
    const int vg = vision_gpu();
    const bool sep_vision = vision_on_separate_gpu();

    r.gpus.push_back(tg);
    if (eg >= 0) r.gpus.push_back(eg);
    if (sep_vision) r.gpus.push_back(vg);

    if (!backend_) {
        r.reason = "nemochonk: not loaded";
    } else {
        r.supported = true;
        if (eg >= 0 && has_expert_tier_) {
            r.keepable.push_back(eg);
        }
        if (sep_vision) {
            r.keepable.push_back(vg);
        }
    }

    if (held_ != Held::all) r.released.push_back(tg);
    if (held_ == Held::none && eg >= 0) r.released.push_back(eg);
    if (sep_vision && !vision_) r.released.push_back(vg);

    const auto buf_size = [](ggml_backend_buffer_t b) -> size_t {
        return b ? ggml_backend_buffer_get_size(b) : 0;
    };
    size_t target_bytes = 0;
    size_t expert_bytes = 0;
    size_t vision_bytes = 0;
    if (held_ == Held::all) {
        target_bytes += buf_size(w_.buf);
        if (w_.hot) target_bytes += w_.hot->device_bytes();
        target_bytes += buf_size(cache_.buf);
        if (batch_engine_) target_bytes += batch_engine_->cache1_bytes();
    }
    expert_bytes += buf_size(w_.expert_buf) + buf_size(w_.kept_expert_buf);
    if (vision_) {
        const size_t vb = vision_->weight_bytes();
        if (sep_vision) {
            vision_bytes += vb;
        } else if (eg >= 0 && vision_backend_ == expert_backend_) {
            expert_bytes += vb;
        } else {
            target_bytes += vb;
        }
    }

    r.bytes.push_back(eg >= 0 ? target_bytes : (target_bytes + expert_bytes));
    if (eg >= 0) r.bytes.push_back(expert_bytes);
    if (sep_vision) r.bytes.push_back(vision_bytes);
    return r;
}

static void release_nemochonk_gpu_thread_scratch(int gpu) {
    if (gpu < 0) return;
    luce_copy_stream_release_device(gpu);
#ifdef LUCE_HAVE_DRAFT_TOPK
    geometric_draft_topk_release_device(gpu);
#endif
#ifdef LUCE_HAVE_GPU_SAMPLER
    geometric_sampler_release_device(gpu);
#endif
}

static void release_nemochonk_backend(ggml_backend_t backend, int gpu) {
    if (!backend) return;
    if (ggml_backend_is_cuda(backend)) {
        release_nemochonk_gpu_thread_scratch(gpu);
        ggml_backend_cuda_release_device(backend);
    } else {
        ggml_backend_synchronize(backend);
    }
}

void NemochonkBackend::release_device_state(bool keep_experts, bool release_vision) {
    if (backend_) ggml_backend_synchronize(backend_);
    if (!keep_experts && expert_backend_) ggml_backend_synchronize(expert_backend_);
    if (release_vision && vision_backend_owned_ && vision_backend_) {
        ggml_backend_synchronize(vision_backend_);
    }

    last_logits_.clear();
    pending_h_.clear();
    last_tok_ = -1;

    if (batch_engine_) {
        std::string ignored;
        batch_engine_->release_device_state(ignored);
    }
    free_nemochonk_cache(cache_, expert_backend_);
    if (sched_) {
        ggml_backend_sched_free(sched_);
        sched_ = nullptr;
    }
    if (draft_sched_) {
        ggml_backend_sched_free(draft_sched_);
        draft_sched_ = nullptr;
    }
    if (kv_sched_) {
        ggml_backend_sched_free(kv_sched_);
        kv_sched_ = nullptr;
    }
    if (release_vision && vision_) {
        vision_.reset();
    }
    free_nemochonk_weights(w_, keep_experts);
    release_nemochonk_backend(backend_, target_gpu());
    if (expert_backend_) {
        if (keep_experts) {
            if (ggml_backend_is_cuda(expert_backend_)) ggml_backend_cuda_trim_pool(expert_backend_);
        } else {
            release_nemochonk_backend(expert_backend_, expert_gpu());
        }
    }
    if (release_vision && vision_backend_owned_ && vision_backend_) {
        release_nemochonk_backend(vision_backend_, vision_gpu());
    }
}

bool NemochonkBackend::release_gpus(const std::vector<int> & gpus, std::string & error) {
    NemochonkReleaseInput in;
    in.target_gpu = target_gpu();
    in.expert_gpu = expert_gpu();
    in.vision_gpu = vision_gpu();
    in.vision_on_separate_gpu = vision_on_separate_gpu();
    in.held = held_;
    in.vision_resident = (vision_ != nullptr);
    in.has_experts = (expert_backend_ != nullptr &&
                      (w_.kept_expert_buf != nullptr ||
                       (w_.expert_buf != nullptr && w_.kept_target_plan.valid)));
    in.parked = parked_;
    in.active_slots = (batch_engine_ != nullptr && batch_engine_->has_active_slots());
    in.backend_loaded = (backend_ != nullptr);

    const NemochonkReleasePlan plan = nemochonk_plan_release(in, gpus);
    if (!plan.allowed) {
        error = plan.error;
        return false;
    }
    if (plan.noop) {
        return true;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const Residency before = residency();
    if (plan.release_target) {
        release_device_state(plan.keep_experts, plan.release_vision);
    } else if (plan.release_experts) {
        if (expert_backend_) ggml_backend_synchronize(expert_backend_);
        if (plan.release_vision && vision_backend_ == expert_backend_) {
            vision_.reset();
        }
        if (plan.release_vision && vision_backend_owned_ && vision_backend_) {
            ggml_backend_synchronize(vision_backend_);
            vision_.reset();
        }
        free_nemochonk_weights(w_, /*keep_experts=*/false);
        release_nemochonk_backend(expert_backend_, expert_gpu());
        if (plan.release_vision && vision_backend_owned_ && vision_backend_) {
            release_nemochonk_backend(vision_backend_, vision_gpu());
        }
    } else if (plan.release_vision) {
        if (vision_backend_owned_ && vision_backend_) {
            ggml_backend_synchronize(vision_backend_);
        }
        vision_.reset();
        if (vision_backend_owned_ && vision_backend_) {
            release_nemochonk_backend(vision_backend_, vision_gpu());
        }
    }

    held_ = plan.next_held;
    if (held_ == Held::experts && !w_.kept_expert_buf) {
        held_ = Held::none;
    }
    const Residency after = residency();
    std::vector<int> newly_released;
    for (int g : after.released) {
        if (std::find(before.released.begin(), before.released.end(), g) == before.released.end()) {
            newly_released.push_back(g);
        }
    }
    std::string what;
    if (newly_released.size() >= after.gpus.size() && !after.gpus.empty()) {
        what = "every device";
    } else if (plan.release_target && held_ == Held::experts && !plan.release_vision) {
        what = "the target device (the expert stacks stay)";
    } else {
        for (size_t i = 0; i < newly_released.size(); ++i) {
            if (i > 0) what += ", ";
            what += "GPU " + std::to_string(newly_released[i]);
        }
        if (what.empty()) what = "no devices";
    }
    std::fprintf(stderr, "[nemochonk] released %s in %.2f s\n",
                 what.c_str(), seconds_since(t0));
    return true;
}

bool NemochonkBackend::reinstate(std::string & error) {
    if (!backend_) {
        error = "nemochonk: not loaded";
        return false;
    }
    const bool need_vision = !cfg_.mmproj_path.empty() && !vision_;
    if (held_ == Held::all && !need_vision) return true;
    if (held_ == Held::all && need_vision) {
        if (!load_vision()) {
            error = "nemochonk: vision projector reload failed";
            return false;
        }
        return true;
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto fail = [&](const std::string & why) {
        error = "nemochonk: " + why;
        std::fprintf(stderr, "[nemochonk] reinstate failed: %s; nothing stays on the GPUs\n", why.c_str());
        release_device_state(/*keep_experts=*/false, /*release_vision=*/true);
        held_ = Held::none;
        return false;
    };

    if (need_vision && !load_vision()) {
        return fail("vision projector reload failed");
    }

    const int max_ctx = max_ctx_ > 0 ? max_ctx_ : (cfg_.device.max_ctx > 0 ? cfg_.device.max_ctx : 8192);
    const int active_slots = std::clamp(cfg_.max_concurrency, 1, NemochonkBatchEngine::kSlots);
    const bool drafter_resident =
        pflash_drafter_loaded_ && cfg_.pflash_gpu >= 0 &&
        pflash_drafter_ctx_.gpu == cfg_.pflash_gpu;
    size_t target_pflash_reserve = 0, expert_pflash_reserve = 0;
    compute_pflash_reserves(cfg_, max_ctx, target_pflash_reserve, expert_pflash_reserve,
                            drafter_resident);
    if (!load_nemochonk_model(cfg_.model_path, backend_, expert_backend_, max_ctx, w_,
                              /*caches_already_allocated=*/false, active_slots,
                              target_pflash_reserve, expert_pflash_reserve,
                              &placement_plan_,
                              kvflash_pool_tokens_ > 0 ? &kvflash_pool_tokens_ : nullptr)) {
        return fail(std::string("model load failed: ") + luce_last_error());
    }
    if (!create_nemochonk_cache(backend_, w_, max_ctx, cache_, kvflash_pool_tokens_,
                                kvflash_host_budget_)) {
        return fail("cache creation failed");
    }
    if (batch_engine_ && !batch_engine_->reinstate_device_state()) {
        return fail("concurrent batch engine cache creation failed");
    }
    if (!create_scheduler()) {
        return fail("scheduler creation failed");
    }
    warmup_mtp_graphs();
    has_expert_tier_ = (expert_backend_ != nullptr && w_.expert_buf != nullptr && w_.kept_target_plan.valid);
    held_ = Held::all;
    std::fprintf(stderr, "[nemochonk] reinstated in %.2f s\n", seconds_since(t0));
    return true;
}

void NemochonkBackend::reset_recurrent_state() {
    if (backend_) {
        ggml_backend_synchronize(backend_);
    }
    for (int il = 0; il < w_.n_layer; ++il) {
        if (cache_.state[il]) {
            ggml_backend_tensor_memset(cache_.state[il], 0, 0, ggml_nbytes(cache_.state[il]));
        }
        if (cache_.conv[il]) {
            ggml_backend_tensor_memset(cache_.conv[il], 0, 0, ggml_nbytes(cache_.conv[il]));
        }
    }
    if (backend_) {
        ggml_backend_synchronize(backend_);
    }
}

bool NemochonkBackend::forward_embed(const float * embed, int n_tokens, int pos0,
                                     std::vector<float> & logits) {
    std::vector<float> unused_hidden;
    return forward_embed_ex(embed, n_tokens, pos0, false, false, false, logits, unused_hidden);
}

bool NemochonkBackend::forward_embed_ex(const float * embed, int n_tokens, int pos0,
                                        bool all_logits, bool want_hidden, bool verify,
                                        std::vector<float> & logits, std::vector<float> & hidden) {
    if (!nemochonk_graph_forward_ex(backend_, expert_backend_, sched_, w_, cache_,
                                    pos0, n_tokens, embed, all_logits, want_hidden, verify,
                                    logits, hidden)) {
        std::fprintf(stderr, "[nemochonk] forward failed at pos0=%d n=%d: %s\n",
                     pos0, n_tokens, luce_last_error());
        return false;
    }
    return true;
}

bool NemochonkBackend::mtp_rollback(int total_rows, int retained_rows) {
    if (!cache_.verify_rollback_ok || retained_rows < 1 || retained_rows > total_rows) {
        return false;
    }
    const int r = w_.ssm_householder;
    std::vector<ggml_cuda_gdn_chain_commit_layer> layers;
    layers.reserve((size_t) w_.n_layer);
    for (int il = 0; il < w_.n_layer; ++il) {
        if (il < (int) cache_.spec_log.size() && cache_.spec_log[il] && cache_.state[il]) {
            layers.push_back({(const float *) cache_.spec_log[il]->data,
                              (const float *) cache_.state[il]->data,
                              (float *) cache_.state[il]->data});
        }
    }
    if (layers.empty()) return false;
    if (!ggml_backend_cuda_gdn_chain_commit(backend_, layers.data(), (int) layers.size(),
                                            w_.ssm_d_state, w_.ssm_n_group,
                                            (int64_t) total_rows * r, retained_rows * r)) {
        return false;
    }
    if (cache_.kvflash && retained_rows < total_rows) {
        cache_.kvflash->truncate((int64_t) cache_.cur_pos + retained_rows, /*refill=*/false);
    }
    if (ggml_backend_is_cuda(backend_)) {
        std::vector<ggml_cuda_copy_desc> copies;
        copies.reserve((size_t) w_.n_layer);
        for (int il = 0; il < w_.n_layer; ++il) {
            if (il < (int) cache_.spec_conv_rows.size() &&
                retained_rows - 1 < (int) cache_.spec_conv_rows[il].size() &&
                cache_.spec_conv_rows[il][retained_rows - 1] && cache_.conv[il]) {
                ggml_tensor * src = cache_.spec_conv_rows[il][retained_rows - 1];
                copies.push_back({src->data, cache_.conv[il]->data, ggml_nbytes(src)});
            }
        }
        if (!copies.empty()) {
            ggml_backend_cuda_copy_batch_async(backend_, copies.data(), (int) copies.size());
        }
    } else {
        for (int il = 0; il < w_.n_layer; ++il) {
            if (il < (int) cache_.spec_conv_rows.size() &&
                retained_rows - 1 < (int) cache_.spec_conv_rows[il].size() &&
                cache_.spec_conv_rows[il][retained_rows - 1] && cache_.conv[il]) {
                ggml_backend_tensor_copy_async(backend_, backend_,
                    cache_.spec_conv_rows[il][retained_rows - 1], cache_.conv[il]);
            }
        }
    }
    return true;
}

bool NemochonkBackend::prefill_range(const std::vector<int32_t> & tokens, int begin, int end,
                                     const std::vector<int> & restore_points,
                                     const DaemonIO & io, int snap_slot, int snap_pos,
                                     const NemochonkImageRows * images) {
    const int n_embd = w_.n_embd;
    std::vector<float> embed_buf;
    // Cold and restored prefills share boundaries: each restore point (and the
    // inline snapshot position) starts a new chunk in both. Points at or before
    // `begin` are already behind a resumed prefill; points at/past `end` add
    // nothing.
    std::vector<int> cuts;
    cuts.reserve(restore_points.size() + 2);
    for (int c : restore_points) {
        if (c > begin && c < end) cuts.push_back(c);
    }
    const bool pooled_recall = nemochonk_kvflash_recall_enabled(cache_) && end > cache_.pool_tokens;
    const int tail_pos = nemochonk_recall_tail_pos(cache_, begin, end);
    if (tail_pos > begin) cuts.push_back(tail_pos);
    // Exclude non-causal mid-tail cuts strictly inside (tail_pos, end) so
    // reusable snapshots never depend on tokens past their cache key.
    if (snap_slot >= 0 && tail_pos > 0 && snap_pos > tail_pos && snap_pos < end) {
        snap_slot = -1;
    }
    if (snap_slot >= 0 && snap_pos > begin && snap_pos < end) cuts.push_back(snap_pos);
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());

    NemochonkGdnStateSave tail_gdn;
    std::vector<float> tail_pending_h;
    bool tail_mtp_ok = mtp_spec_ok_;
    int tail_mtp_cur_pos = cache_.mtp_cur_pos;
    bool tail_saved = false;
    bool tail_done = false;
    int pos = begin;
    bool snap_saved = false;
    while (pos < end) {
        if (io.is_cancelled()) return false;
        if (tail_pos > 0 && !tail_done && !tail_saved && pos == tail_pos) {
            tail_saved = save_nemochonk_gdn_state(cache_, tail_gdn);
            tail_pending_h = pending_h_;
            tail_mtp_ok = mtp_spec_ok_;
            tail_mtp_cur_pos = cache_.mtp_cur_pos;
        }
        int limit = end;
        for (int c : cuts) {
            if (c > pos) {
                limit = std::min(limit, c);
                break;
            }
        }
        if (limit <= pos) limit = end;
        // Shrink chunks as the KV cache grows so the per-chunk masks, indexer
        // scores and top-k workspace stay bounded; short context is unchanged.
        int step = nemochonk_prefill_chunk_for_pos(
            pos, chunk_, cache_.max_ctx, cache_.max_ctx_pad,
            cache_.kvflash ? cache_.kvflash->resident_row_extent() : 0);
        int n = std::min(step, limit - pos);
        if (pooled_recall && !tail_done && pos + n >= end) {
            const int topk_bytes = cache_.n_attn * w_.indexer_top_k * (int) sizeof(int32_t);
            step = nemochonk_prefill_chunk_for_pos(
                pos, chunk_, cache_.max_ctx, cache_.max_ctx_pad,
                cache_.kvflash ? cache_.kvflash->resident_row_extent() : 0, topk_bytes);
            n = std::min(step, limit - pos);
        }
        embed_buf.resize((size_t) n_embd * n);
        if (!w_.embedder.embed(tokens.data() + pos, n, embed_buf.data())) {
            set_last_error("nemochonk: embedding failed");
            return false;
        }
        // Image rows replace the token embeddings at [IMG]/[IMG_BREAK]
        // positions; chunk boundaries may split an image span.
        if (images) images->overwrite(embed_buf.data(), pos, n, n_embd);
        const bool is_recall_capture = pooled_recall && !tail_done && (pos + n == end);
        std::vector<int32_t> recall_topk;
        std::vector<float> chunk_hidden;
        if (is_recall_capture) {
            if (!nemochonk_graph_forward_ex(backend_, expert_backend_, sched_, w_, cache_,
                                            pos, n, embed_buf.data(), false, mtp_spec_ok_, false,
                                            last_logits_, chunk_hidden, false, nullptr, nullptr,
                                            nullptr, 0, nullptr, nullptr, &recall_topk,
                                            /*recall_unmasked=*/true)) {
                return false;
            }
        } else if (!forward_embed_ex(embed_buf.data(), n, pos, false, mtp_spec_ok_, false,
                                     last_logits_, chunk_hidden)) {
            return false;
        }
        if (is_recall_capture) {
            const int moved = recall_topk.empty() ? 0
                : nemochonk_dsa_recall_prompt(cache_, recall_topk, n, w_.indexer_top_k, end);
            if (tail_pos > 0 && tail_saved && moved > 0 &&
                restore_nemochonk_gdn_state(cache_, tail_gdn)) {
                mtp_spec_ok_ = tail_mtp_ok;
                cache_.kvflash->truncate(tail_pos, /*refill=*/false);
                cache_.cur_pos = tail_pos;
                cache_.mtp_cur_pos = tail_mtp_cur_pos;
                pending_h_ = tail_pending_h;
                pos = tail_pos;
                tail_done = true;
                continue;
            }
            tail_done = true;
        }
        if (mtp_spec_ok_) {
            if (pos + n > cache_.mtp_max_ctx) {
                mtp_spec_ok_ = false;
                pending_h_.clear();
                cache_.mtp_cur_pos = 0;
            } else {
                std::vector<float> hidden_in((size_t) n_embd * n);
                if ((int) pending_h_.size() == n_embd) {
                    std::memcpy(hidden_in.data(), pending_h_.data(), sizeof(float) * n_embd);
                } else {
                    std::fill(hidden_in.begin(), hidden_in.begin() + n_embd, 0.0f);
                }
                for (int j = 1; j < n; ++j) {
                    std::memcpy(hidden_in.data() + (size_t) j * n_embd,
                                chunk_hidden.data() + (size_t) (j - 1) * n_embd,
                                sizeof(float) * n_embd);
                }
                if (!nemochonk_mtp_kv_update(backend_, expert_backend_, kv_sched_, w_, cache_,
                                             pos, n, embed_buf.data(), hidden_in.data())) {
                    std::fprintf(stderr, "[nemochonk-mtp] KV catch-up failed at pos=%d n=%d; disabling MTP\n", pos, n);
                    mtp_spec_ok_ = false;
                    pending_h_.clear();
                    cache_.mtp_cur_pos = 0;
                } else {
                    cache_.mtp_cur_pos = pos + n;
                    pending_h_.assign(chunk_hidden.end() - n_embd, chunk_hidden.end());
                    if (mtp_debug_enabled()) {
                        ggml_fp16_t tk[2] = {}, tv[2] = {}, ti[2] = {};
                        ggml_backend_tensor_get(cache_.mtp_k, tk, (size_t) pos * cache_.mtp_k->nb[1], sizeof(tk));
                        ggml_backend_tensor_get(cache_.mtp_v, tv, (size_t) pos * cache_.mtp_v->nb[1], sizeof(tv));
                        ggml_backend_tensor_get(cache_.mtp_indexer_k, ti, (size_t) pos * cache_.mtp_indexer_k->nb[1], sizeof(ti));
                        std::fprintf(stderr, "[mtp-debug] kv-update pos=%d k=%.4f,%.4f v=%.4f,%.4f idx=%.4f,%.4f h=%.4f,%.4f\n",
                                     pos,
                                     ggml_fp16_to_fp32(tk[0]), ggml_fp16_to_fp32(tk[1]),
                                     ggml_fp16_to_fp32(tv[0]), ggml_fp16_to_fp32(tv[1]),
                                     ggml_fp16_to_fp32(ti[0]), ggml_fp16_to_fp32(ti[1]),
                                     pending_h_[0], pending_h_[1]);
                    }
                }
            }
        }
        cache_.cur_pos = pos + n;
        last_tok_ = tokens[pos + n - 1];
        pos += n;
        if (snap_slot >= 0 && !snap_saved && pos == snap_pos) {
            cache_.mtp_cur_pos = (mtp_spec_ok_ && cache_.mtp_cur_pos == cache_.cur_pos)
                                     ? cache_.cur_pos
                                     : 0;
            const bool save_mtp = mtp_spec_ok_ && cache_.mtp_cur_pos == cache_.cur_pos;
            const float * lp = last_logits_.empty() ? nullptr : last_logits_.data();
            // save_nemochonk_snapshot builds a fresh snapshot before replacing
            // the slot, so a failure preserves the previous slot contents.
            if (save_nemochonk_snapshot(cache_, snap_backend_, snapshots_[snap_slot],
                                        lp, (int) last_logits_.size(), last_tok_,
                                        /*base_snap=*/nullptr, /*transfer=*/nullptr,
                                        save_mtp ? &pending_h_ : nullptr,
                                        /*capture_mtp=*/save_mtp,
                                        /*state_only=*/false)) {
                if (batch_engine_) batch_engine_->clear_deferred_checkpoint_ref(snap_slot);
                std::printf("[snap] inline slot=%d cur_pos=%d\n", snap_slot, snap_pos);
                std::fflush(stdout);
                snap_saved = true;
            } else {
                std::fprintf(stderr, "[nemochonk] inline snapshot save failed slot=%d pos=%d\n",
                             snap_slot, snap_pos);
            }
        }
        if (io.is_cancelled()) return false;
    }
    nemochonk_init_recall_state(cache_, end);
    return true;
}

bool NemochonkBackend::decode_loop(const GenerateRequest & req, const DaemonIO & io,
                                   ThinkingBudget & budget, GenerateResult & result,
                                   std::chrono::steady_clock::time_point t_decode_begin) {
    const int vocab = w_.n_vocab;
    if (last_logits_.size() != (size_t) vocab) {
        result.fail(GenerateErrorCode::DecodeFailed, "missing prefill logits");
        return false;
    }
    std::vector<float> embed_buf((size_t) w_.n_embd);
    const bool prof = backend_profile_enabled();
    const bool mtp_debug = mtp_debug_enabled();
    int debug_rounds = 0;
    double sample_ms = 0.0, embed_ms = 0.0;
    int forward_calls = 0;

    bool cancelled = false;
    auto fail_decode = [&](GenerateErrorCode code, const char * message) -> bool {
        result.decode_s = seconds_since(t_decode_begin);
        result.fail(code, message);
        return false;
    };
    // Emit one sampled token. Returns true while generation continues.
    auto emit_commit = [&](int32_t t) -> bool {
        result.budget_forced_close = budget.forced_close();
        result.tokens.push_back(t);
        io.emit(t);
        if (io.is_cancelled()) {
            cancelled = true;
            return false;
        }
        const bool is_eos = (w_.eos_id >= 0 && t == w_.eos_id) ||
                            (w_.eos_chat_id >= 0 && t == w_.eos_chat_id);
        if (is_eos && !req.ignore_eos) return false;
        if ((int) result.tokens.size() >= req.n_gen) return false;
        return true;
    };

    const auto t_s0 = std::chrono::steady_clock::now();
    int32_t tok = sample_logits(last_logits_.data(), vocab, sampler_,
                                result.tokens, sampler_rng_);
    tok = budget.apply(tok).token;
    if (prof) sample_ms += seconds_since(t_s0) * 1e3;
    bool cont = emit_commit(tok);
    if (cancelled) return fail_decode(GenerateErrorCode::Cancelled, "cancelled during decode");

    int32_t next_tok = tok;  // emitted, not yet processed by the target
    int pos = cache_.cur_pos;
    long long drafts_total = 0, accepted_total = 0, spec_steps = 0;
    double draft_s = 0.0, verify_s = 0.0, accept_s = 0.0, rollback_s = 0.0, catchup_s = 0.0;

    const bool spec_allowed = req.n_gen > 2 && !req.force_ar_decode && mtp_spec_ok_ &&
                              w_.mtp.present && cache_.mtp_k && cache_.verify_rollback_ok &&
                              mtp_depth_ > 0;
    const bool use_stochastic_spec =
        spec_allowed && !mtp_debug && stochastic_spec_eligible(sampler_);
    const bool use_gpu_greedy =
        spec_allowed && !mtp_debug && gpu_argmax_enabled() &&
        sample_logits_is_argmax(sampler_);
    constexpr int kSpecTopK = 64;
    const bool no_penalties = (sampler_.rep_pen <= 1.0f && sampler_.freq_pen == 0.0f && sampler_.pres_pen == 0.0f);
    const bool gpu_cand_ok = gpu_argmax_enabled();
    const bool draft_use_topk =
        use_stochastic_spec && no_penalties && gpu_cand_ok && vocab > kSpecTopK &&
        w_.mtp.layer.expert_on_target;
    const bool target_topk_eligible =
        (sampler_.min_p > 0.0f) || (sampler_.top_k > 0 && sampler_.top_k < kSpecTopK);
    const bool target_use_topk =
        use_stochastic_spec && no_penalties && gpu_cand_ok && target_topk_eligible &&
        vocab > kSpecTopK &&
        (!w_.output_expert || (w_.vocab_target > kSpecTopK && w_.vocab_expert > kSpecTopK));
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    if (spec_allowed) {
        nemochonk_draft_shortlist_reset(cache_, w_, req.prompt.data(), (int) req.prompt.size());
        nemochonk_draft_shortlist_observe(cache_, w_, &next_tok, 1);
    }
    auto run_ar_step = [&](int32_t tok_in, bool update_mtp) -> bool {
        if (cache_.cur_pos >= cache_.max_ctx) {
            return fail_decode(GenerateErrorCode::ContextOverflow, "context full during decode");
        }
        const auto t_e = std::chrono::steady_clock::now();
        if (!w_.embedder.embed(&tok_in, 1, embed_buf.data())) {
            return fail_decode(GenerateErrorCode::DecodeFailed, "embedding failed");
        }
        if (prof) embed_ms += seconds_since(t_e) * 1e3;
        std::vector<float> step_h;
        const bool want_h = update_mtp && mtp_spec_ok_;
        if (!nemochonk_decode_forward_one(backend_, expert_backend_, sched_, w_, cache_,
                                          cache_.cur_pos, embed_buf.data(), want_h,
                                          last_logits_, step_h)) {
            return fail_decode(GenerateErrorCode::DecodeFailed, luce_last_error());
        }
        if (want_h) {
            if (cache_.cur_pos + 1 > cache_.mtp_max_ctx ||
                (int) pending_h_.size() != w_.n_embd ||
                !nemochonk_mtp_kv_update(backend_, expert_backend_, kv_sched_, w_, cache_,
                                         cache_.cur_pos, 1, embed_buf.data(), pending_h_.data())) {
                mtp_spec_ok_ = false;
                pending_h_.clear();
                cache_.mtp_cur_pos = 0;
            } else {
                cache_.mtp_cur_pos = cache_.cur_pos + 1;
                pending_h_ = std::move(step_h);
            }
        } else {
            mtp_spec_ok_ = false;
            pending_h_.clear();
            cache_.mtp_cur_pos = 0;
        }
        last_tok_ = tok_in;
        ++forward_calls;
        cache_.cur_pos++;
        return true;
    };
    if (cont && spec_allowed) {
        while (cont) {
            const int remaining = req.n_gen - (int) result.tokens.size();
            if (remaining < 2 || pos + 1 > cache_.max_ctx ||
                pos + 1 > cache_.mtp_max_ctx ||
                pending_h_.size() != (size_t) w_.n_embd) {
                break;
            }
            const bool need_probe = nemochonk_should_decode_recall_probe(cache_);
            int k = need_probe ? 0 : std::min({
                mtp_depth_, remaining, NEMOCHONK_MTP_MAX_DEPTH,
                cache_.max_ctx - pos - 1, cache_.mtp_max_ctx - pos - 1});
            k = nemochonk_clamp_mtp_k(cache_, pos, k);
            if (k < 1) {
                if (!run_ar_step(next_tok, /*update_mtp=*/true)) return false;
                pos = cache_.cur_pos;
                const auto t_s = std::chrono::steady_clock::now();
                int32_t t = sample_logits(last_logits_.data(), vocab, sampler_,
                                          result.tokens, sampler_rng_);
                t = budget.apply(t).token;
                if (prof) sample_ms += seconds_since(t_s) * 1e3;
                cont = emit_commit(t);
                if (cancelled) return fail_decode(GenerateErrorCode::Cancelled, "cancelled during decode");
                next_tok = t;
                if (!mtp_spec_ok_) break;
                continue;
            }

            // Draft k tokens by chaining the MTP layer (single GPU chain graph for greedy).
            const auto td0 = std::chrono::steady_clock::now();
            std::vector<int32_t> dr((size_t) k);
            std::vector<std::vector<std::pair<float, int>>> draft_dists;
            std::vector<int32_t> draft_top_ids;
            std::vector<float> draft_top_vals;
            std::vector<int32_t> draft_hist;
            bool draft_ok = true;
            if (use_gpu_greedy && w_.tok_embd_gpu && w_.mtp.layer.expert_on_target) {
                std::vector<float> cur_embed((size_t) w_.n_embd);
                if (!w_.embedder.embed(&next_tok, 1, cur_embed.data()) ||
                    !nemochonk_mtp_draft_chain(backend_, expert_backend_, w_, cache_,
                                               pos, k, cur_embed.data(), pending_h_.data(),
                                               dr.data())) {
                    draft_ok = false;
                }
            } else {
                if (use_stochastic_spec) {
                    draft_dists.resize((size_t) k);
                    if (!no_penalties) {
                        const size_t keep = (size_t) std::max(0, sampler_.rep_window);
                        const size_t from = result.tokens.size() > keep ? result.tokens.size() - keep : 0;
                        draft_hist.assign(result.tokens.begin() + (std::ptrdiff_t) from, result.tokens.end());
                    }
                }
                std::vector<float> cur_hidden = pending_h_;
                std::vector<float> cur_embed((size_t) w_.n_embd), d_hidden, d_logits;
                int32_t feed = next_tok;
                for (int i = 0; i < k; ++i) {
                    int32_t best_tok = 0;
                    if (!w_.embedder.embed(&feed, 1, cur_embed.data()) ||
                        !nemochonk_mtp_draft(backend_, expert_backend_, draft_sched_, w_, cache_,
                                             pos + i, cur_embed.data(), cur_hidden.data(),
                                             best_tok, d_hidden,
                                             (mtp_debug || (use_stochastic_spec && !draft_use_topk)) ? &d_logits : nullptr,
                                             draft_use_topk ? kSpecTopK : 0,
                                             draft_use_topk ? &draft_top_ids : nullptr,
                                             draft_use_topk ? &draft_top_vals : nullptr)) {
                        draft_ok = false;
                        break;
                    }
                    if (mtp_debug && debug_rounds < 2 && i == 0) {
                        size_t bad = 0;
                        float lo = d_logits[0], hi = d_logits[0];
                        for (int v = 0; v < vocab; ++v) {
                            const float f = d_logits[(size_t) v];
                            if (!std::isfinite(f)) ++bad;
                            if (f < lo) lo = f;
                            if (f > hi) hi = f;
                        }
                        std::fprintf(stderr, "[mtp-debug] draft i=0 argmax=%d best=%.3f lo=%.3f hi=%.3f bad=%zu h0=%.4f h1=%.4f\n",
                                     best_tok, d_logits[(size_t) best_tok], lo, hi, bad, d_hidden[0], d_hidden[1]);
                    }
                    if (use_stochastic_spec) {
                        auto & q_dist = draft_dists[(size_t) i];
                        bool ok_q = false;
                        if (draft_use_topk && !draft_top_ids.empty()) {
                            ok_q = topk_sampler_distribution(draft_top_vals.data(), draft_top_ids.data(),
                                                             (int) draft_top_ids.size(), kSpecTopK, false,
                                                             vocab, sampler_, /*require_exact=*/false, q_dist);
                        } else if ((int) d_logits.size() == vocab) {
                            sampler_distribution(d_logits.data(), vocab, sampler_, draft_hist, q_dist);
                            ok_q = !q_dist.empty();
                        }
                        const int32_t chosen = ok_q ? sampler_draw(q_dist, unif(sampler_rng_)) : best_tok;
                        if (!ok_q) { q_dist.clear(); q_dist.push_back({1.0f, chosen}); }
                        dr[(size_t) i] = chosen;
                        feed = chosen;
                        if (!no_penalties) draft_hist.push_back(chosen);
                    } else {
                        dr[(size_t) i] = best_tok;
                        feed = best_tok;
                    }
                    cur_hidden.swap(d_hidden);
                }
            }
            draft_s += seconds_since(td0);
            if (!draft_ok) {
                mtp_spec_ok_ = false;
                break;
            }

            // Verify the seed + drafts in one target forward.
            const int T = k + 1;
            std::vector<int32_t> vt((size_t) T);
            vt[0] = next_tok;
            for (int i = 0; i < k; ++i) vt[(size_t) (i + 1)] = dr[(size_t) i];
            std::vector<float> v_embed((size_t) w_.n_embd * T);
            if (!w_.embedder.embed(vt.data(), T, v_embed.data())) {
                return fail_decode(GenerateErrorCode::DecodeFailed, "embedding failed");
            }
            std::vector<float> v_logits, v_hidden;
            std::vector<int32_t> greedy_toks((size_t) T, -1);
            std::vector<int32_t> target_top_ids;
            std::vector<float> target_top_vals;
            ggml_tensor * logits_t = nullptr;
            ggml_tensor * logits_e_t = nullptr;
            const auto tvf0 = std::chrono::steady_clock::now();
            if (!nemochonk_graph_forward_ex(backend_, expert_backend_, sched_, w_, cache_,
                                            pos, T, v_embed.data(), true, true, true,
                                            v_logits, v_hidden,
                                            !mtp_debug && !use_gpu_greedy && !target_use_topk,
                                            &logits_t,
                                            use_gpu_greedy ? greedy_toks.data() : nullptr,
                                            &logits_e_t,
                                            target_use_topk ? kSpecTopK : 0,
                                            target_use_topk ? &target_top_ids : nullptr,
                                            target_use_topk ? &target_top_vals : nullptr)) {
                return fail_decode(GenerateErrorCode::DecodeFailed, luce_last_error());
            }
            verify_s += seconds_since(tvf0);
            const auto tacc0 = std::chrono::steady_clock::now();

            if (mtp_debug && debug_rounds < 6) {
                std::fprintf(stderr, "[mtp-debug] round=%d pos=%d seed=%d drafts=[", debug_rounds, pos, next_tok);
                for (int di = 0; di < k; ++di) {
                    std::fprintf(stderr, "%s%d", di ? "," : "", dr[(size_t) di]);
                }
                std::fprintf(stderr, "] T=%d\n", T);
                for (int rr = 0; rr <= k; ++rr) {
                    const float * rowp = v_logits.data() + (size_t) rr * vocab;
                    int am = 0; float av = rowp[0];
                    for (int v = 1; v < vocab; ++v) if (rowp[(size_t) v] > av) { av = rowp[(size_t) v]; am = v; }
                    std::fprintf(stderr, "[mtp-debug]   row=%d argmax=%d val=%.3f\n", rr, am, av);
                }
                ++debug_rounds;
            }

            // Target samples row by row; emit while they match the drafts.
            int j = -1;
            int32_t final_tok = -1;
            int acc_this = 0;
            bool broke_early = false;
            std::vector<float> lazy_row;
            const float * last_row_ptr = nullptr;
            int last_row_idx = -1;
            auto fetch_row = [&](int r) -> const float * {
                last_row_idx = r;
                if (logits_t) {
                    lazy_row.resize((size_t) vocab);
                    if (logits_e_t) {
                        const size_t vt_n = (size_t) w_.vocab_target;
                        const size_t ve_n = (size_t) w_.vocab_expert;
                        ggml_backend_tensor_get(logits_t, lazy_row.data(),
                            (size_t) r * vt_n * sizeof(float), vt_n * sizeof(float));
                        ggml_backend_tensor_get(logits_e_t, lazy_row.data() + vt_n,
                            (size_t) r * ve_n * sizeof(float), ve_n * sizeof(float));
                    } else {
                        ggml_backend_tensor_get(logits_t, lazy_row.data(),
                            (size_t) r * (size_t) vocab * sizeof(float),
                            (size_t) vocab * sizeof(float));
                    }
                    last_row_ptr = lazy_row.data();
                    return last_row_ptr;
                }
                last_row_ptr = v_logits.data() + (size_t) r * vocab;
                return last_row_ptr;
            };
            if (use_stochastic_spec) {
                const bool has_target_top = target_use_topk && !target_top_ids.empty();
                const bool has_exp_top = has_target_top && (logits_e_t != nullptr);
                const int target_top_stride = has_exp_top ? 2 * kSpecTopK : kSpecTopK;
                std::vector<std::pair<float, int>> p_dist;
                auto build_target_dist = [&](int r) {
                    if (has_target_top &&
                        topk_sampler_distribution(
                            target_top_vals.data() + (size_t) r * (size_t) target_top_stride,
                            target_top_ids.data() + (size_t) r * (size_t) target_top_stride,
                            target_top_stride, kSpecTopK, has_exp_top,
                            vocab, sampler_, /*require_exact=*/true, p_dist)) {
                        return;
                    }
                    const float * row = fetch_row(r);
                    sampler_distribution(row, vocab, sampler_, result.tokens, p_dist);
                };
                for (int i = 0; i < k; ++i) {
                    const auto ts0 = std::chrono::steady_clock::now();
                    build_target_dist(i);
                    int32_t s = -1;
                    const bool keep = !p_dist.empty() &&
                        stochastic_spec_accept_or_residual(
                            dr[(size_t) i], p_dist, draft_dists[(size_t) i], vocab, sampler_rng_, s);
                    if (s < 0) {
                        s = sample_logits(fetch_row(i), vocab, sampler_, result.tokens, sampler_rng_);
                    }
                    s = budget.apply(s).token;
                    if (prof) sample_ms += seconds_since(ts0) * 1e3;
                    final_tok = s;
                    j = i;
                    if (keep && s == dr[(size_t) i]) {
                        ++acc_this;
                        const bool c = emit_commit(s);
                        if (cancelled) return fail_decode(GenerateErrorCode::Cancelled, "cancelled during decode");
                        if (!c) { cont = false; broke_early = true; break; }
                        continue;
                    }
                    const bool c = emit_commit(s);
                    if (cancelled) return fail_decode(GenerateErrorCode::Cancelled, "cancelled during decode");
                    cont = c;
                    broke_early = true;
                    break;
                }
                if (!broke_early) {
                    const auto ts0 = std::chrono::steady_clock::now();
                    build_target_dist(k);
                    int32_t s = !p_dist.empty()
                        ? sampler_draw(p_dist, unif(sampler_rng_))
                        : sample_logits(fetch_row(k), vocab, sampler_, result.tokens, sampler_rng_);
                    s = budget.apply(s).token;
                    if (prof) sample_ms += seconds_since(ts0) * 1e3;
                    final_tok = s;
                    j = k;
                    const bool c = emit_commit(s);
                    if (cancelled) return fail_decode(GenerateErrorCode::Cancelled, "cancelled during decode");
                    cont = c;
                }
            } else {
                for (int i = 0; i < k; ++i) {
                    const auto ts0 = std::chrono::steady_clock::now();
                    int32_t s = use_gpu_greedy
                        ? greedy_toks[(size_t) i]
                        : sample_logits(fetch_row(i), vocab, sampler_, result.tokens, sampler_rng_);
                    s = budget.apply(s).token;
                    if (prof) sample_ms += seconds_since(ts0) * 1e3;
                    if (mtp_debug && debug_rounds <= 6) {
                        std::fprintf(stderr, "[mtp-debug]   i=%d draft=%d sample=%d\n",
                                     i, dr[(size_t) i], s);
                    }
                    if (s == dr[(size_t) i]) {
                        final_tok = s;
                        j = i;
                        ++acc_this;
                        const bool c = emit_commit(s);
                        if (cancelled) return fail_decode(GenerateErrorCode::Cancelled, "cancelled during decode");
                        if (!c) { cont = false; broke_early = true; break; }
                        continue;
                    }
                    final_tok = s;
                    j = i;
                    const bool c = emit_commit(s);
                    if (cancelled) return fail_decode(GenerateErrorCode::Cancelled, "cancelled during decode");
                    cont = c;
                    broke_early = true;
                    break;
                }
                if (!broke_early) {
                    const auto ts0 = std::chrono::steady_clock::now();
                    int32_t s = use_gpu_greedy
                        ? greedy_toks[(size_t) k]
                        : sample_logits(fetch_row(k), vocab, sampler_, result.tokens, sampler_rng_);
                    s = budget.apply(s).token;
                    if (prof) sample_ms += seconds_since(ts0) * 1e3;
                    final_tok = s;
                    j = k;
                    const bool c = emit_commit(s);
                    if (cancelled) return fail_decode(GenerateErrorCode::Cancelled, "cancelled during decode");
                    cont = c;
                }
            }
            accepted_total += acc_this;
            accept_s += seconds_since(tacc0);

            // Keep only the accepted prefix of the verify batch's recurrent state.
            const auto troll0 = std::chrono::steady_clock::now();
            const int retained = j + 1;
            if (!mtp_rollback(T, retained)) {
                return fail_decode(GenerateErrorCode::DecodeFailed, "MTP verify rollback failed");
            }
            rollback_s += seconds_since(troll0);
            // Incremental MTP KV catch-up: position `pos` (r=0) was already written
            // by draft step 0 using the identical (next_tok, pending_h_), so only
            // refresh positions [pos + 1, pos + retained) when retained > 1.
            const auto tcatch0 = std::chrono::steady_clock::now();
            bool catch_ok = true;
            if (retained > 1) {
                catch_ok = nemochonk_mtp_kv_update(
                    backend_, expert_backend_, kv_sched_, w_, cache_,
                    pos + 1, retained - 1,
                    v_embed.data() + (size_t) w_.n_embd,
                    v_hidden.data());
            }
            catchup_s += seconds_since(tcatch0);

            cache_.cur_pos = pos + retained;
            cache_.mtp_cur_pos = catch_ok ? (pos + retained) : 0;
            if (!cont && last_row_idx != j) {
                fetch_row(j);
            }
            if (last_row_ptr && last_row_idx == j) {
                last_logits_.assign(last_row_ptr, last_row_ptr + vocab);
            }
            // Observe emitted tokens from this round for request-local shortlist admission.
            {
                const size_t n_round = (size_t) retained;
                if (result.tokens.size() >= n_round) {
                    nemochonk_draft_shortlist_observe(
                        cache_, w_,
                        result.tokens.data() + (result.tokens.size() - n_round),
                        (int) n_round);
                }
            }
            pending_h_.assign(v_hidden.begin() + (size_t) j * w_.n_embd,
                              v_hidden.begin() + (size_t) (j + 1) * w_.n_embd);
            last_tok_ = vt[(size_t) j];
            drafts_total += k;
            ++spec_steps;
            next_tok = final_tok;
            pos = cache_.cur_pos;
            cache_.decode_recall_accum += retained;
            if (!catch_ok) {
                std::fprintf(stderr, "[nemochonk-mtp] KV catch-up failed after verify; disabling MTP\n");
                mtp_spec_ok_ = false;
                pending_h_.clear();
                cache_.mtp_cur_pos = 0;
                break;
            }
        }
    }

    if (cancelled) return fail_decode(GenerateErrorCode::Cancelled, "cancelled during decode");

    // Autoregressive tail: process the already-emitted `next_tok`, then continue one token at a time.
    if (cont) {
        if (!run_ar_step(next_tok, /*update_mtp=*/false)) return false;

        while ((int) result.tokens.size() < req.n_gen) {
            const auto t_s = std::chrono::steady_clock::now();
            int32_t t = sample_logits(last_logits_.data(), vocab, sampler_,
                                      result.tokens, sampler_rng_);
            t = budget.apply(t).token;
            if (prof) sample_ms += seconds_since(t_s) * 1e3;
            const bool c = emit_commit(t);
            if (cancelled) return fail_decode(GenerateErrorCode::Cancelled, "cancelled during decode");
            if (!c) break;
            if (!run_ar_step(t, /*update_mtp=*/false)) return false;
        }
    }

    result.decode_s = seconds_since(t_decode_begin);
    result.spec_decode_ran = drafts_total > 0;
    result.accept_rate = drafts_total > 0 ? (float) accepted_total / (float) drafts_total : 0.0f;
    if (drafts_total > 0) {
        const double decoded = (double) result.tokens.size();
        std::fprintf(stderr,
            "[nemochonk-mtp] depth=%d drafts=%lld accepted=%lld rate=%.3f tokens_per_step=%.3f "
            "draft_ms=%.2f verify_ms=%.2f accept_ms=%.2f rollback_ms=%.2f catchup_ms=%.2f decode=%.2f tok/s\n",
            mtp_depth_, drafts_total, accepted_total,
            (double) accepted_total / (double) drafts_total,
            spec_steps > 0 ? decoded / (double) spec_steps : 0.0,
            spec_steps > 0 ? 1e3 * draft_s / (double) drafts_total : 0.0,
            spec_steps > 0 ? 1e3 * verify_s / (double) spec_steps : 0.0,
            spec_steps > 0 ? 1e3 * accept_s / (double) spec_steps : 0.0,
            spec_steps > 0 ? 1e3 * rollback_s / (double) spec_steps : 0.0,
            spec_steps > 0 ? 1e3 * catchup_s / (double) spec_steps : 0.0,
            result.decode_s > 0.0 ? decoded / result.decode_s : 0.0);
    }
    if (prof && forward_calls > 0) {
        std::fprintf(stderr,
            "[nemochonk-profile] decode steps=%d wall=%.2fms/step sample=%.3fms/step embed=%.3fms/step\n",
            forward_calls, result.decode_s * 1e3 / forward_calls,
            sample_ms / forward_calls, embed_ms / forward_calls);
    }
    return true;
}

GenerateResult NemochonkBackend::generate_impl(const GenerateRequest & req,
                                               const DaemonIO & io) {
    GenerateResult result;
    ThinkingBudget budget(req.budget_hook, req.n_gen);
    DaemonIO out_io = io.with_token_callback(req.on_token);
    sampler_ = req.sampler;
    sampler_rng_.seed(request_rng_seed(sampler_));
    last_logits_.clear();
    last_tok_ = -1;

    if (held_ != Held::all) {
        result.fail(GenerateErrorCode::ModelParked, "nemochonk model is released");
        out_io.emit(-1);
        return result;
    }
    if (req.prompt.empty()) {
        result.fail(GenerateErrorCode::PrefillFailed, "empty prompt");
        out_io.emit(-1);
        return result;
    }
    if (prompt_overflows(req, cache_.max_ctx)) {
        result.fail(GenerateErrorCode::ContextOverflow, "prompt and generation exceed context");
        out_io.emit(-1);
        return result;
    }

    NemochonkImageRows image_rows;
    const NemochonkImageRows * images = nullptr;
    if (req.images) {
        if (!image_input_ || !vision_) {
            result.fail(GenerateErrorCode::BackendSpecific, "this model was started without --mmproj");
            out_io.emit(-1);
            return result;
        }
        const auto * prompt = dynamic_cast<const NemochonkImagePrompt *>(req.images.get());
        std::string image_error = "image binding does not match the prompt";
        if (!prompt || prompt->owner != this || !prompt->matches(req.prompt) ||
            !encode_images(*prompt, image_rows, image_error)) {
            result.fail(GenerateErrorCode::BackendSpecific, image_error);
            out_io.emit(-1);
            return result;
        }
        images = &image_rows;
    }

    cache_.cur_pos = 0;
    cache_.mtp_cur_pos = 0;
    if (cache_.kvflash) cache_.kvflash->reset();
    cache_.recall_live_scores.clear();
    cache_.recall_prompt_chunks = 0;
    cache_.decode_recall_accum = 0;
    reset_recurrent_state();
    pending_h_.clear();
    mtp_spec_ok_ = w_.mtp.present && cache_.mtp_k && cache_.verify_rollback_ok && mtp_depth_ > 0;
    if (mtp_spec_ok_) pending_h_.assign((size_t) w_.n_embd, 0.0f);
    const auto t_pre0 = std::chrono::steady_clock::now();
    if (!prefill_range(req.prompt, 0, (int) req.prompt.size(), req.restore_points, out_io,
                       images ? -1 : req.snap_slot, images ? -1 : req.snap_pos, images)) {
        result.prefill_s = seconds_since(t_pre0);
        if (out_io.is_cancelled()) {
            result.fail(GenerateErrorCode::Cancelled, "cancelled during prefill");
        } else {
            result.fail(GenerateErrorCode::PrefillFailed, luce_last_error());
        }
        out_io.emit(-1);
        return result;
    }
    result.prefill_s = seconds_since(t_pre0);
    if (req.n_gen <= 0) {
        out_io.emit(-1);
        result.succeed();
        return result;
    }

    const auto t_dec0 = std::chrono::steady_clock::now();
    const bool ok = decode_loop(req, out_io, budget, result, t_dec0);
    out_io.emit(-1);
    if (!ok) return result;
    result.succeed();
    return result;
}

GenerateResult NemochonkBackend::restore_and_generate_impl(int slot,
                                                           const GenerateRequest & req,
                                                           const DaemonIO & io) {
    GenerateResult result;
    DaemonIO out_io = io.with_token_callback(req.on_token);
    if (held_ != Held::all) {
        result.fail(GenerateErrorCode::ModelParked, "nemochonk model is released");
        out_io.emit(-1);
        return result;
    }
    if (req.images) {
        // A snapshot is keyed by tokens, and image marker tokens do not
        // identify which image stood behind them.
        result.fail(GenerateErrorCode::BackendSpecific,
                    "image requests cannot resume from a snapshot");
        out_io.emit(-1);
        return result;
    }
    if (req.prompt.empty()) {
        result.fail(GenerateErrorCode::PrefillFailed, "empty prompt");
        out_io.emit(-1);
        return result;
    }
    if (prompt_overflows(req, cache_.max_ctx)) {
        result.fail(GenerateErrorCode::ContextOverflow, "prompt and generation exceed context");
        out_io.emit(-1);
        return result;
    }
    if (slot < 0 || slot >= PREFIX_SLOTS || !snapshot_used(slot)) {
        result.fail(GenerateErrorCode::InvalidSnapshotSlot);
        out_io.emit(-1);
        return result;
    }
    NemochonkSnapshot & snap = snapshots_[slot];
    if (snap.deferred && snap.live_slot >= 0 && batch_engine_) {
        batch_engine_->flush_deferred_slot(snap.live_slot, /*drop_on_fail=*/false);
    }
    // Any unusable snapshot re-runs cold prefill; report the true cut (0) so
    // the server never logs a cache hit for work that was recomputed.
    const auto cold_fallback = [&](const char * why) {
        std::fprintf(stderr,
                     "[nemochonk] restore slot=%d fallback cold prefill: %s (snap_pos=%d prompt=%zu)\n",
                     slot, why, snap.cur_pos, req.prompt.size());
        GenerateResult cold = generate_impl(req, io);
        cold.restored_prefix_tokens = 0;
        cold.restore_cut_reported = true;
        return cold;
    };
    if (!snap.ctx || !snap.buf) {
        return cold_fallback("snapshot payload missing");
    }
    if (snap.cur_pos < 0 || snap.cur_pos > cache_.max_ctx) {
        return cold_fallback("snapshot position out of range");
    }
    if (snap.cur_pos > (int) req.prompt.size()) {
        return cold_fallback("snapshot longer than prompt");
    }
    const int vocab = w_.n_vocab;
    const bool have_logits = (int) snap.logits.size() == vocab;
    if (snap.cur_pos == (int) req.prompt.size() && req.n_gen > 0 && !have_logits) {
        return cold_fallback("exact-length snapshot has no logits");
    }
    const NemochonkSnapshot * kv_source = nullptr;
    if (req.restore_kv_slot >= 0 && req.restore_kv_slot < PREFIX_SLOTS &&
        req.restore_kv_slot != slot) {
        NemochonkSnapshot & kv_snap = snapshots_[req.restore_kv_slot];
        if (kv_snap.deferred && kv_snap.live_slot >= 0 && batch_engine_) {
            batch_engine_->flush_deferred_slot(kv_snap.live_slot, /*drop_on_fail=*/false);
        }
        kv_source = &kv_snap;
    }
    std::vector<float> restored_pending_h;
    bool restored_has_mtp = false;
    if (!restore_nemochonk_snapshot(snap, cache_, kv_source,
                                    /*skip_kv=*/false, /*skip_mtp_kv=*/false,
                                    /*transfer=*/nullptr, &restored_pending_h,
                                    &restored_has_mtp)) {
        return cold_fallback("snapshot does not match live cache");
    }
    mtp_spec_ok_ = restored_has_mtp && w_.mtp.present && cache_.mtp_k &&
                   cache_.verify_rollback_ok && mtp_depth_ > 0 &&
                   restored_pending_h.size() == (size_t) w_.n_embd;
    if (mtp_spec_ok_) {
        pending_h_ = std::move(restored_pending_h);
    } else {
        pending_h_.clear();
        cache_.mtp_cur_pos = 0;
    }
    cache_.cur_pos = snap.cur_pos;
    last_logits_.clear();
    if (have_logits) last_logits_ = snap.logits;
    last_tok_ = snap.last_tok;

    ThinkingBudget budget(req.budget_hook, req.n_gen);
    sampler_ = req.sampler;
    sampler_rng_.seed(request_rng_seed(sampler_));

    result.restored_prefix_tokens = snap.cur_pos;
    result.restore_cut_reported = true;

    const auto t_pre0 = std::chrono::steady_clock::now();
    if (snap.cur_pos < (int) req.prompt.size()) {
        if (cache_.kvflash) {
            cache_.recall_live_scores.clear();
            cache_.recall_prompt_chunks = 0;
            cache_.kvflash->score_hook = nullptr;
        }
        if (!prefill_range(req.prompt, snap.cur_pos, (int) req.prompt.size(), req.restore_points,
                           out_io, req.snap_slot, req.snap_pos, nullptr)) {
            result.prefill_s = seconds_since(t_pre0);
            if (out_io.is_cancelled()) {
                result.fail(GenerateErrorCode::Cancelled, "cancelled during prefill");
            } else {
                result.fail(GenerateErrorCode::BackendSpecific, luce_last_error());
            }
            out_io.emit(-1);
            return result;
        }
    } else {
        nemochonk_init_recall_state(cache_, (int) req.prompt.size());
    }
    result.prefill_s = seconds_since(t_pre0);
    if (req.n_gen <= 0) {
        out_io.emit(-1);
        result.succeed();
        return result;
    }

    const auto t_dec0 = std::chrono::steady_clock::now();
    const bool ok = decode_loop(req, out_io, budget, result, t_dec0);
    out_io.emit(-1);
    if (!ok) return result;
    result.succeed();
    return result;
}

bool NemochonkBackend::snapshot_save(int slot) {
    if (held_ != Held::all || !cache_.buf || slot < 0 || slot >= PREFIX_SLOTS) return false;
    cache_.mtp_cur_pos = (mtp_spec_ok_ && cache_.mtp_cur_pos == cache_.cur_pos)
                             ? cache_.cur_pos
                             : 0;
    const bool save_mtp = mtp_spec_ok_ && cache_.mtp_cur_pos == cache_.cur_pos;
    const float * lp = last_logits_.empty() ? nullptr : last_logits_.data();
    if (!save_nemochonk_snapshot(cache_, snap_backend_, snapshots_[slot],
                                 lp, (int) last_logits_.size(), last_tok_,
                                 /*base_snap=*/nullptr, /*transfer=*/nullptr,
                                 save_mtp ? &pending_h_ : nullptr,
                                 /*capture_mtp=*/save_mtp,
                                 /*state_only=*/false)) {
        std::fprintf(stderr, "[nemochonk] snapshot save failed slot=%d pos=%d\n",
                     slot, cache_.cur_pos);
        return false;
    }
    if (batch_engine_) batch_engine_->clear_deferred_checkpoint_ref(slot);
    std::printf("[nemochonk] snapshot saved slot=%d pos=%d\n", slot, cache_.cur_pos);
    std::fflush(stdout);
    return true;
}

void NemochonkBackend::snapshot_flush_deferred() {
    if (batch_engine_) batch_engine_->flush_all_deferred_slots();
}

void NemochonkBackend::snapshot_free(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return;
    if (batch_engine_) batch_engine_->clear_deferred_checkpoint_ref(slot);
    free_nemochonk_snapshot(snapshots_[slot]);
}

bool NemochonkBackend::snapshot_used(int slot) const {
    if (slot < 0 || slot >= PREFIX_SLOTS) return false;
    return snapshots_[slot].ctx != nullptr || snapshots_[slot].deferred;
}

int NemochonkBackend::snapshot_cur_pos(int slot) const {
    if (!snapshot_used(slot)) return 0;
    return snapshots_[slot].cur_pos;
}

size_t NemochonkBackend::snapshot_state_bytes_estimate(int tokens) const {
    if (tokens <= 0) return 0;
    if (cache_.ctx) return nemochonk_snapshot_bytes_estimate(cache_, tokens, /*state_only=*/true);
    return batch_engine_ ? batch_engine_->estimate_prefix_state_bytes(tokens) : 0;
}

bool NemochonkBackend::snapshot_drop_kv(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS || cache_.kvflash != nullptr) return false;
    NemochonkSnapshot & snap = snapshots_[slot];
    if (snap.kvflash_snap.valid()) return false;
    if (snap.deferred && snap.live_slot >= 0 && batch_engine_) {
        if (!batch_engine_->flush_deferred_slot(snap.live_slot, /*drop_on_fail=*/false)) return false;
    }
    return drop_nemochonk_snapshot_rows(snap);
}

bool NemochonkBackend::snapshot_state_only(int slot) const {
    return slot >= 0 && slot < PREFIX_SLOTS && snapshot_used(slot) &&
           snapshots_[slot].state_only;
}

ModelBackend::SnapshotRef NemochonkBackend::snapshot_ref(int slot) const {
    SnapshotRef ref;
    if (slot < 0 || slot >= PREFIX_SLOTS) return ref;
    const NemochonkSnapshot & snap = snapshots_[slot];
    if (!snap.ctx || !snap.buf) return ref;
    ref.ctx = snap.ctx;
    ref.buf = snap.buf;
    ref.cur_pos = snap.cur_pos;
    ref.last_tok = snap.last_tok;
    ref.pooled = snap.state_only || (cache_.kvflash != nullptr) || snap.kvflash_snap.valid();
    return ref;
}

OwnedSnapshot NemochonkBackend::snapshot_detach(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return {};
    NemochonkSnapshot & snap = snapshots_[slot];
    if (cache_.kvflash != nullptr || snap.kvflash_snap.valid()) {
        snapshot_free(slot);
        return {};
    }
    if (snap.deferred && snap.live_slot >= 0 && batch_engine_) {
        batch_engine_->flush_deferred_slot(snap.live_slot, /*drop_on_fail=*/false);
    }
    if (!snap.ctx || !snap.buf || snap.state_only) {
        snapshot_free(slot);
        return {};
    }
    if (ggml_backend_buffer_is_host(snap.buf)) {
        if (batch_engine_) batch_engine_->clear_deferred_checkpoint_ref(slot);
        OwnedSnapshot out(snap.ctx, snap.buf, snap.cur_pos, snap.last_tok);
        snap.ctx = nullptr;
        snap.buf = nullptr;
        free_nemochonk_snapshot(snap);
        return out;
    }
    return ModelBackend::snapshot_detach(slot);
}

OwnedSnapshot NemochonkBackend::snapshot_take_displaced(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return {};
    NemochonkSnapshot & d = displaced_snapshots_[slot];
    if (d.ctx && d.buf && !d.state_only &&
        cache_.kvflash == nullptr && !d.kvflash_snap.valid() &&
        ggml_backend_buffer_is_host(d.buf)) {
        OwnedSnapshot out(d.ctx, d.buf, d.cur_pos, d.last_tok);
        d.ctx = nullptr;
        d.buf = nullptr;
        free_nemochonk_snapshot(d);
        return out;
    }
    free_nemochonk_snapshot(d);
    return {};
}

void NemochonkBackend::snapshot_drop_displaced(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return;
    free_nemochonk_snapshot(displaced_snapshots_[slot]);
}

bool NemochonkBackend::snapshot_adopt(int slot, ggml_context * ctx,
                                      ggml_backend_buffer_t buf, int cur_pos,
                                      int32_t last_tok) {
    if (held_ != Held::all || !cache_.buf || slot < 0 || slot >= PREFIX_SLOTS) return false;
    NemochonkSnapshot adopted;
    if (!adopt_nemochonk_snapshot(cache_, ctx, buf, cur_pos, last_tok, adopted)) {
        return false;
    }
    if (batch_engine_) batch_engine_->clear_deferred_checkpoint_ref(slot);
    free_nemochonk_snapshot(snapshots_[slot]);
    std::swap(snapshots_[slot], adopted);
    std::fprintf(stderr, "[nemochonk] snapshot adopted slot=%d pos=%d last_tok=%d\n",
                 slot, cur_pos, last_tok);
    return true;
}

size_t NemochonkBackend::snapshot_bytes_estimate(int tokens) const {
    if (tokens <= 0) return 0;
    return cache_.ctx ? nemochonk_snapshot_bytes_estimate(cache_, tokens, /*state_only=*/false)
                      : snapshot_bytes_;
}

namespace {

void add_nemochonk_cache_memory(const NemochonkCache & cache, int n_layer,
                                ModelBackend::MemoryReport::Cache & out) {
    if (!cache.buf) return;
    const auto bytes = [](const ggml_tensor * t) {
        return t ? static_cast<uint64_t>(ggml_nbytes(t)) : static_cast<uint64_t>(0);
    };
    uint64_t kv = 0;
    uint64_t recurrent = 0;
    for (int il = 0; il < n_layer; ++il) {
        if (il < static_cast<int>(cache.k.size()) && cache.k[static_cast<size_t>(il)]) {
            kv += bytes(cache.k[static_cast<size_t>(il)]) +
                  (il < static_cast<int>(cache.v.size()) ? bytes(cache.v[static_cast<size_t>(il)]) : 0) +
                  (il < static_cast<int>(cache.indexer_k.size()) ? bytes(cache.indexer_k[static_cast<size_t>(il)]) : 0);
        }
        if (il < static_cast<int>(cache.state.size()) && cache.state[static_cast<size_t>(il)]) {
            recurrent += bytes(cache.state[static_cast<size_t>(il)]) +
                         (il < static_cast<int>(cache.conv.size()) ? bytes(cache.conv[static_cast<size_t>(il)]) : 0);
        }
    }
    kv += bytes(cache.mtp_k) + bytes(cache.mtp_v) + bytes(cache.mtp_indexer_k);
    const uint64_t allocated = static_cast<uint64_t>(ggml_backend_buffer_get_size(cache.buf)) +
        (cache.draft_short_buf ? static_cast<uint64_t>(ggml_backend_buffer_get_size(cache.draft_short_buf)) : 0);
    const uint64_t named = kv + recurrent;
    out.kv_bytes += kv;
    out.recurrent_bytes += recurrent;
    out.other_bytes += allocated > named ? allocated - named : 0;
}

uint64_t nemochonk_cache_host_bytes(const NemochonkCache & cache) {
    return static_cast<uint64_t>(cache.draft_short_orig.capacity() * sizeof(int32_t) +
                                 cache.draft_short_l2g.capacity() * sizeof(int32_t) +
                                 cache.draft_short_g2l.capacity() * sizeof(int32_t) +
                                 cache.draft_short_dirty.capacity() * sizeof(int32_t) +
                                 cache.draft_short_dirty_mark.capacity() * sizeof(uint8_t));
}

}  // namespace

ModelBackend::MemoryReport NemochonkBackend::memory_report() const {
    MemoryReport report;
    std::unordered_set<const KvFlashHostChunk *> seen_host;
    if (cache_.buf) {
        report.available = true;
        report.cache.host = ggml_backend_buffer_is_host(cache_.buf);
        report.cache.capacity_tokens = cache_.max_ctx;
        report.cache.live_tokens = (batch_engine_ && batch_engine_->slot_count() > 1) ? -1 : cache_.cur_pos;
        add_nemochonk_cache_memory(cache_, w_.n_layer, report.cache);
        if (cache_.kvflash) {
            report.cache.host_state_bytes += static_cast<uint64_t>(cache_.kvflash->unique_host_bytes(seen_host));
        }
        if (batch_engine_ && batch_engine_->has_cache1()) {
            add_nemochonk_cache_memory(batch_engine_->cache1(), w_.n_layer, report.cache);
            if (batch_engine_->cache1().kvflash) {
                report.cache.host_state_bytes +=
                    static_cast<uint64_t>(batch_engine_->cache1().kvflash->unique_host_bytes(seen_host));
            }
        }
        report.cache.host_state_bytes +=
            (last_logits_.capacity() + pending_h_.capacity()) * sizeof(float) +
            nemochonk_cache_host_bytes(cache_);
        if (batch_engine_) {
            report.cache.host_state_bytes += batch_engine_->host_state_bytes();
            if (batch_engine_->has_cache1()) {
                report.cache.host_state_bytes += nemochonk_cache_host_bytes(batch_engine_->cache1());
            }
            batch_engine_->append_live_slots(report.cache.slots);
        }
        for (int slot = 0; slot < PREFIX_SLOTS; ++slot) {
            const NemochonkSnapshot & d = displaced_snapshots_[slot];
            if (d.buf) {
                report.cache.host_state_bytes += (uint64_t) ggml_backend_buffer_get_size(d.buf);
            }
            report.cache.host_state_bytes +=
                (uint64_t) ((d.logits.capacity() + d.pending_h.capacity()) * sizeof(float) +
                            d.tokens.capacity() * sizeof(int32_t) +
                            d.kvflash_snap.unique_host_bytes(seen_host));
        }
    }
    for (int slot = 0; slot < PREFIX_SLOTS; ++slot) {
        const NemochonkSnapshot & snap = snapshots_[slot];
        if (!snap.ctx && !snap.deferred) continue;
        MemoryReport::Snapshot s;
        s.slot = slot;
        s.tokens = snap.cur_pos;
        if (snap.deferred && !snap.ctx) {
            s.bytes = 0;
            s.host = false;
            s.host_copy_bytes = (uint64_t) (snap.tokens.capacity() * sizeof(int32_t));
            s.live_slot = snap.live_slot;
        } else if (snap.ctx && snap.buf) {
            s.bytes = (uint64_t) ggml_backend_buffer_get_size(snap.buf);
            s.host = ggml_backend_buffer_is_host(snap.buf);
            s.host_copy_bytes =
                (uint64_t) ((snap.logits.capacity() + snap.pending_h.capacity()) * sizeof(float) +
                            snap.tokens.capacity() * sizeof(int32_t) +
                            snap.kvflash_snap.unique_host_bytes(seen_host));
            s.live_slot = -1;
        } else {
            continue;
        }
        report.snapshots.push_back(s);
    }
    return report;
}

ModelBackend::CompressResult NemochonkBackend::compress(const CompressRequest & req) {
    const auto results = compress_batch({req});
    return results.empty() ? CompressResult{} : results.front();
}

std::vector<ModelBackend::CompressResult> NemochonkBackend::compress_batch(
        const std::vector<CompressRequest> & requests) {
    std::lock_guard<std::mutex> lk(pflash_drafter_mu_);
    bool was_parked = false;
    PFlashWindow window;
    window.tag = "nemochonk-pflash";
    window.drain = [this] {
        if (backend_) ggml_backend_synchronize(backend_);
        if (expert_backend_) ggml_backend_synchronize(expert_backend_);
    };
    window.park = [&] {
        was_parked = parked_;
        return parked_ || park(ParkTarget::TargetModel);
    };
    window.unpark = [&] { return was_parked || unpark(ParkTarget::TargetModel); };
    window.release = [this] { free_pflash_drafter_locked(); };
    window.shared_backends = {backend_};
    if (expert_backend_) window.shared_backends.push_back(expert_backend_);
    window.engine_max_ctx = cache_.max_ctx;
    window.engine_concurrency = batch_engine_ ? batch_engine_->slot_count() : 1;
    return pflash_compress_batch(pflash_drafter_ctx_, pflash_drafter_loaded_, requests, window);
}

bool NemochonkBackend::handle_compress(const std::string & line, const DaemonIO & io) {
    CompressRequest req;
    if (!pflash_parse_compress_line(line, req) || req.drafter_path.empty()) {
        std::fprintf(stderr, "[nemochonk-pflash] bad compress arguments\n");
        io.emit(-1);
        return false;
    }
    const CompressResult result = compress(req);
    for (int32_t token : result.compressed_ids) io.emit(token);
    io.emit(-1);
    return result.ok;
}

void NemochonkBackend::free_pflash_drafter_locked() {
    if (!pflash_drafter_loaded_ && !pflash_drafter_ctx_.backend) return;
    luce::common::free_drafter(pflash_drafter_ctx_);
    pflash_drafter_loaded_ = false;
    std::printf("[nemochonk-pflash] drafter freed\n");
    std::fflush(stdout);
}

void NemochonkBackend::free_drafter() {
    std::lock_guard<std::mutex> lk(pflash_drafter_mu_);
    free_pflash_drafter_locked();
}

void NemochonkBackend::shutdown() {
    free_drafter();
    batch_engine_.reset();
    vision_.reset();  // its projector buffer lives on vision_backend_
    if (vision_backend_owned_ && vision_backend_) {
        ggml_backend_free(vision_backend_);
    }
    vision_backend_ = nullptr;
    vision_backend_owned_ = false;
    for (int i = 0; i < PREFIX_SLOTS; ++i) {
        free_nemochonk_snapshot(snapshots_[i]);
        free_nemochonk_snapshot(displaced_snapshots_[i]);
    }
    free_nemochonk_cache(cache_, expert_backend_);
    free_nemochonk_weights(w_);
    if (sched_) {
        ggml_backend_sched_free(sched_);
        sched_ = nullptr;
    }
    if (draft_sched_) {
        ggml_backend_sched_free(draft_sched_);
        draft_sched_ = nullptr;
    }
    if (kv_sched_) {
        ggml_backend_sched_free(kv_sched_);
        kv_sched_ = nullptr;
    }
    free_snapshot_backend(snap_backend_, backend_);
    snap_backend_ = nullptr;
    if (cpu_backend_) {
        ggml_backend_free(cpu_backend_);
        cpu_backend_ = nullptr;
    }
    if (expert_backend_) {
        ggml_backend_free(expert_backend_);
        expert_backend_ = nullptr;
    }
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
}

}  // namespace luce::common
