// MuseGlimmerBatchEngine implementation — concurrent paged-attention serving
// and batched DFlash2 speculative decoding for Muse Glimmer 1.5 30B.

#include "muse_glimmer_batch_engine.h"
#include "muse_glimmer_backend.h"
#include "common/cuda_graph_overrides.h"
#include "common/ddtree.h"
#include "common/geometric_sampler_cuda.h"
#include "common/muse_kv_compact_cuda.h"
#include "common/paged_attention_config.h"
#include "common/sampled_verify.h"
#include "common/sampler.h"
#include "common/step_graph.h"

#include "ggml-cuda.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>

namespace luce::common {

namespace {

constexpr float kPreNormEps  = 1e-5f;
constexpr float kPostNormEps = 1e-8f;

ggml_tensor * mg_paged_norm_mul(ggml_context * ctx, ggml_tensor * x,
                                ggml_tensor * w, float eps, bool unfused) {
    ggml_tensor * n = ggml_rms_norm(ctx, x, eps);
    return ggml_mul(ctx, unfused ? ggml_cont(ctx, n) : n, w);
}

int muse_paged_kv_bucket(int kv_len, int max_ctx) {
    int b = 256;
    if (kv_len <= 256) b = 256;
    else if (kv_len <= 2048) b = ((kv_len + 255) / 256) * 256;
    else if (kv_len <= 16384) b = ((kv_len + 1023) / 1024) * 1024;
    else b = ((kv_len + 2047) / 2048) * 2048;
    return std::max(1, std::min(b, max_ctx));
}

bool use_muse_paged_weight_stack(ggml_backend_t backend) {
    static const int force = [] {
        const char * e = std::getenv("LUCE_MUSE_WEIGHT_STACKS");
        return e ? std::atoi(e) : -1;
    }();
    if (force >= 0) return force != 0;
    return ggml_backend_is_cuda(backend);
}

int32_t sample_device_or_host_row(
        ggml_backend_t backend,
        ggml_tensor * logits_t,
        int row,
        int vocab,
        const SamplerCfg & cfg,
        const std::vector<int32_t> & hist,
        std::mt19937_64 & rng,
        std::vector<float> & host_row) {
    if (!logits_t || row < 0 || row >= (int)logits_t->ne[1]) return -1;
#ifdef LUCE_HAVE_GPU_SAMPLER
    if (gpu_sampler_enabled() && logits_t->data && ggml_backend_is_cuda(backend) &&
        !cfg.constraint) {
        const float * d_row = static_cast<const float *>(logits_t->data) +
                              (size_t)row * (size_t)vocab;
        std::vector<int32_t> pen_hist;
        const bool has_pen = cfg.rep_pen > 1.0f || cfg.freq_pen != 0.0f || cfg.pres_pen != 0.0f;
        if (has_pen && !hist.empty() && cfg.rep_window > 0) {
            const size_t win = std::min<size_t>(hist.size(), (size_t)cfg.rep_window);
            pen_hist.assign(hist.end() - (ptrdiff_t)win, hist.end());
        }
        double r_u = 0.0;
        if (cfg.temp > 0.0f) {
            std::uniform_real_distribution<double> u(0.0, 1.0);
            r_u = u(rng);
        }
        void * stream = ggml_backend_cuda_enter_stream(backend);
        const int tok = geometric_sample_device_logits_cuda(
            d_row, vocab, cfg, pen_hist, r_u, stream);
        if (tok >= 0) return tok;
    }
#endif
    host_row.resize((size_t)vocab);
    const size_t row_bytes = sizeof(float) * (size_t)vocab;
    ggml_backend_tensor_get(logits_t, host_row.data(), (size_t)row * row_bytes, row_bytes);
    if (!cfg.needs_logit_processing()) {
        int32_t best_id = 0;
        float best_val = host_row[0];
        for (int i = 1; i < vocab; ++i) {
            if (host_row[(size_t)i] > best_val) {
                best_val = host_row[(size_t)i];
                best_id = i;
            }
        }
        return best_id;
    }
    return sample_logits(host_row.data(), vocab, cfg, hist, rng);
}

}  // namespace

struct MuseGlimmerBatchEngine::PagedStepGraph {
    ggml_backend_t backend = nullptr;
    int n_tokens = 0;
    int max_kv_len = 0;
    int gather_rows = 0;
    PagedOutMode out_mode = PagedOutMode::None;
    bool capture = false;
    bool tree_mode = false;
    int tree_width = 0;
    int n_tree_seqs = 0;
    bool use_stacks = false;
    bool use_4way_qkv = false;

    std::vector<uint8_t> arena;
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;

    ggml_tensor * inp = nullptr;             // [hidden, n_tokens] F32
    ggml_tensor * positions = nullptr;       // [n_tokens] I32
    ggml_tensor * full_write_rows = nullptr; // [n_tokens] I64
    ggml_tensor * swa_write_rows = nullptr;  // [n_tokens] I64
    ggml_tensor * active_slots = nullptr;    // [n_tokens] I32
    ggml_tensor * query_positions = nullptr; // [n_tokens] I32 (non-tree only)
    ggml_tensor * parent_ids = nullptr;      // [tree_width, n_tree_seqs] I32 (tree only)
    ggml_tensor * tree_sizes = nullptr;      // [n_tree_seqs] I32 (tree only)
    ggml_tensor * feat_idxs = nullptr;       // [n_tokens] I64 (optional)
    ggml_tensor * gather_idxs = nullptr;     // [gather_rows] I32 (Gather* modes)

    ggml_tensor * logits = nullptr;
    ggml_tensor * argmax_t = nullptr;

    std::vector<void *> saved_ptrs;
    std::vector<ggml_tensor *> owned_tensors;

    ~PagedStepGraph() {
        retire_cuda_graph_arena(backend, ctx, arena);
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
    }

    bool matches(int nt, int mkv, int gr, PagedOutMode om, bool cap,
                 bool tm, int tw, int nts, bool stacks, bool qkv4) const {
        return n_tokens == nt && max_kv_len == mkv && gather_rows == gr &&
               out_mode == om && capture == cap && tree_mode == tm &&
               tree_width == tw && n_tree_seqs == nts &&
               use_stacks == stacks && use_4way_qkv == qkv4;
    }

    void snapshot_node_ptrs() {
        if (!gf) return;
        const int n = ggml_graph_n_nodes(gf);
        saved_ptrs.resize((size_t)n);
        for (int i = 0; i < n; ++i) {
            saved_ptrs[(size_t)i] = ggml_graph_node(gf, i)->data;
        }
    }

    bool node_ptrs_changed() const {
        if (!gf) return false;
        const int n = ggml_graph_n_nodes(gf);
        if ((int)saved_ptrs.size() != n) return true;
        for (int i = 0; i < n; ++i) {
            if (saved_ptrs[(size_t)i] != ggml_graph_node(gf, i)->data) return true;
        }
        return false;
    }
};

MuseGlimmerBatchEngine::MuseGlimmerBatchEngine(
        MuseGlimmerBackend & backend,
        PagedKvPool & pool,
        int max_ctx,
        std::vector<PagedKvTensor> offload_tensors,
        bool target_is_uma)
    : b_(backend),
      pool_(pool),
      slots_(pool, max_ctx),
      offload_(slots_, pool, backend.backend_, std::move(offload_tensors)) {
    const int n_slots = slots_.slot_count();
    max_blocks_per_seq_ = b_.paged_cache_.max_blocks_per_seq;
    host_full_bt_.assign((size_t)max_blocks_per_seq_ * (size_t)n_slots, -1);
    host_kv_lens_.assign((size_t)n_slots, 0);
    slot_images_.resize((size_t)n_slots);
    slot_has_images_.assign((size_t)n_slots, 0);
    slot_suffix_.resize((size_t)n_slots);
    slot_draft_kv_.resize((size_t)n_slots);

    // Dense prefill step limits tuned for R9700 hipBLAS FP16 (N >= 1024 -> 1650+ tok/s)
    // and safe SWA ring headroom (swa_ring_tokens = 4096 -> chunks up to 2048).
    const int safe_chunk = std::min(
        std::max(b_.cfg_.chunk, 2048),
        std::max(512, b_.paged_cache_.swa_ring_tokens - b_.w_.swa_window));
    limits_cfg_.max_prefills = std::min(n_slots, 8);
    limits_cfg_.idle_prefill_chunk = target_is_uma ? std::min(safe_chunk, 1024) : safe_chunk;
    limits_cfg_.mixed_prefill_chunk = 512;
    limits_cfg_.idle_prefill_tokens = target_is_uma ? 2048 : std::max(safe_chunk, 2048);
    limits_cfg_.mixed_prefill_tokens = 1024;
    limits_cfg_.long_mixed_prefill_tokens = 2048;
    limits_cfg_.long_prefill_threshold = 768;
    limits_cfg_.prefill_quantum = 512;
    limits_cfg_.mixed_prefill_time_share = 0.5;
    limits_cfg_.time_share_prompt_tokens = 8192;

    sampled_verify_on_ = sampled_verify_switch(/*default_on=*/true);

    // Build flat head-plane pointer tables for 1-launch GPU tree promotion.
    const auto & pc = b_.paged_cache_;
    const int Hk = b_.w_.n_head_kv;
    for (int il = 0; il < b_.w_.n_layer; ++il) {
        if (!pc.k[il] || !pc.v[il]) continue;
        const bool is_swa = b_.w_.layers[il].is_swa;
        auto & dst_planes = is_swa ? swa_planes_ : full_planes_;
        if (is_swa) swa_plane_rb_ = pc.k[il]->nb[1];
        else        full_plane_rb_ = pc.k[il]->nb[1];
        for (int h = 0; h < Hk; ++h) {
            dst_planes.push_back(static_cast<char *>(pc.k[il]->data) + (size_t)h * pc.k[il]->nb[2]);
            dst_planes.push_back(static_cast<char *>(pc.v[il]->data) + (size_t)h * pc.v[il]->nb[2]);
        }
    }

    // Preallocate per-slot DraftKvState + dummy states when drafter is live.
    if (spec_enabled()) {
        for (int s = 0; s < n_slots; ++s) {
            (void)ensure_slot_draft_kv(s);
        }
        int max_dummies = 0;
        for (int k = 1; k <= n_slots; ++k) {
            max_dummies = std::max(max_dummies, chain_draft_bucket_width(k) - k);
        }
        for (int d = 0; d < max_dummies; ++d) {
            auto dummy = std::make_unique<DraftKvState>();
            if (draft_kv_init_batched(*dummy, b_.dw_, b_.draft_backend_, /*cap=*/1)) {
                dummy_draft_kv_.push_back(std::move(dummy));
            } else {
                draft_kv_free(*dummy);
                break;
            }
        }
        mask_embed_.resize((size_t)b_.w_.n_embd);
        const int32_t mid = b_.dw_.mask_token_id;
        mask_embed_ready_ = b_.w_.embedder.embed(&mid, 1, mask_embed_.data());
    }
}

MuseGlimmerBatchEngine::~MuseGlimmerBatchEngine() {
    release_draft_graphs();
    release_target_graphs();
}

void MuseGlimmerBatchEngine::release_target_graphs() {
    active_graph_ = nullptr;
    paged_graphs_.clear();
    if (shared_alloc_) {
        ggml_gallocr_free(shared_alloc_);
        shared_alloc_ = nullptr;
    }
    step_io_stage_.release();
}

void MuseGlimmerBatchEngine::release_draft_graphs() {
    batch_draft_graph_cache_.release_all();
    dflash2_selector_cache_.release();
    for (auto & st : slot_draft_kv_) {
        if (st) draft_kv_free(*st);
        st.reset();
    }
    for (auto & st : dummy_draft_kv_) {
        if (st) draft_kv_free(*st);
    }
    dummy_draft_kv_.clear();
    draft_io_stage_.release();
}

bool MuseGlimmerBatchEngine::spec_enabled() const {
    return !b_.draft_parked_ &&
           b_.dw_.fc != nullptr &&
           b_.draft_backend_ != nullptr &&
           b_.draft_backend_ == b_.backend_ &&
           b_.paged_cache_.target_feat_all != nullptr &&
           b_.paged_cache_.tree_scratch_stride > 0;
}

int MuseGlimmerBatchEngine::solo_tree_budget() const {
    static const int env_budget = []() {
        const char * e = std::getenv("LUCE_MUSE_TREE_BUDGET");
        return e ? std::max(1, std::min(31, std::atoi(e))) : 15;
    }();
    return std::min(env_budget, std::max(1, b_.paged_cache_.tree_scratch_stride - 1));
}

int MuseGlimmerBatchEngine::batched_chain_width(int n_lanes) const {
    int w = 8;
    if (n_lanes <= 1) w = std::min(b_.dw_.block_size, 16);
    else if (n_lanes <= 4) w = 8;
    else if (n_lanes == 5) w = 6;
    else w = 4;
    w = std::min(w, b_.dw_.block_size);
    w = std::min(w, b_.paged_cache_.tree_scratch_stride);
    if (const char * e = std::getenv("LUCE_MUSE_VERIFY_WIDTH")) {
        const int v = std::atoi(e);
        if (v > 0) w = std::min(w, v);
    }
    return std::max(2, w);
}

int MuseGlimmerBatchEngine::max_decode_tokens() const {
    if (!spec_enabled()) return 1;
    return std::max(1 + solo_tree_budget(), batched_chain_width(2));
}

DraftKvState * MuseGlimmerBatchEngine::ensure_slot_draft_kv(int slot) {
    if (!spec_enabled() || slot < 0 || slot >= (int)slot_draft_kv_.size()) return nullptr;
    const auto & pc = b_.paged_cache_;
    if ((size_t)slot >= pc.slot_mirrors.size() || !pc.slot_mirrors[(size_t)slot].target_feat) {
        return nullptr;
    }
    std::unique_ptr<DraftKvState> & st = slot_draft_kv_[(size_t)slot];
    if (st && st->mem_buf && st->built_for == (const void *)&b_.dw_) {
        return st.get();
    }
    if (st) draft_kv_free(*st);
    st = std::make_unique<DraftKvState>();
    const int cap = dflash_draft_context_cap(
        pc.slot_mirrors[(size_t)slot].cap, b_.cfg_.draft_ctx_max);
    if (!draft_kv_init_batched(*st, b_.dw_, b_.draft_backend_, cap)) {
        draft_kv_free(*st);
        st.reset();
        return nullptr;
    }
    st->built_for = (const void *)&b_.dw_;
    return st.get();
}

void MuseGlimmerBatchEngine::reset_slot_draft_kv(int slot) {
    if (slot >= 0 && slot < (int)slot_draft_kv_.size() && slot_draft_kv_[(size_t)slot]) {
        draft_kv_reset(*slot_draft_kv_[(size_t)slot]);
    }
}

void MuseGlimmerBatchEngine::clear_slot_images(int slot) {
    if (slot >= 0 && slot < (int)slot_images_.size()) {
        slot_images_[(size_t)slot] = SlotImages{};
        slot_has_images_[(size_t)slot] = 0;
    }
}

bool MuseGlimmerBatchEngine::upload_block_table_delta(
        int slot, int first_block, const int32_t * blocks, int count) {
    if (count <= 0) return true;
    if (slot < 0 || slot >= slots_.slot_count() ||
        first_block < 0 || first_block + count > max_blocks_per_seq_) {
        return false;
    }
    int32_t * dst_col = host_full_bt_.data() + (size_t)slot * (size_t)max_blocks_per_seq_;
    std::memcpy(dst_col + first_block, blocks, sizeof(int32_t) * (size_t)count);
    const size_t offset =
        ((size_t)slot * (size_t)max_blocks_per_seq_ + (size_t)first_block) * sizeof(int32_t);
    ggml_backend_tensor_set(b_.paged_cache_.full_block_table, blocks, offset,
                            sizeof(int32_t) * (size_t)count);
    return true;
}

bool MuseGlimmerBatchEngine::upload_full_block_table_slot(int slot) {
    if (slot < 0 || slot >= slots_.slot_count()) return false;
    const int32_t * src_col = host_full_bt_.data() + (size_t)slot * (size_t)max_blocks_per_seq_;
    const size_t col_bytes = (size_t)max_blocks_per_seq_ * sizeof(int32_t);
    ggml_backend_tensor_set(b_.paged_cache_.full_block_table, src_col,
                            (size_t)slot * col_bytes, col_bytes);
    return true;
}

bool MuseGlimmerBatchEngine::upload_kv_seq_lens() {
    ggml_backend_tensor_set(b_.paged_cache_.kv_seq_lens, host_kv_lens_.data(), 0,
                            sizeof(int32_t) * host_kv_lens_.size());
    return true;
}

bool MuseGlimmerBatchEngine::embed_tokens_for_slot(
        int slot, const int32_t * tokens, int first_pos, int count, float * dst) {
    if (!b_.w_.embedder.embed(tokens, count, dst)) return false;
    if (slot >= 0 && slot < (int)slot_has_images_.size() && slot_has_images_[(size_t)slot]) {
        slot_images_[(size_t)slot].rows.overwrite(dst, first_pos, count, b_.w_.n_embd);
    }
    return true;
}

BatchEngine::AdmitResult MuseGlimmerBatchEngine::admit(
        uint64_t request_id,
        const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler) {
    AdmitResult res = slots_.admit(request_id, prompt, sampler);
    if (res.status == AdmitResult::Status::admitted) {
        clear_slot_images(res.slot);
        reset_slot_draft_kv(res.slot);
        slot_suffix_[(size_t)res.slot].reset();
        host_kv_lens_[(size_t)res.slot] = 0;
        std::fill_n(host_full_bt_.data() + (size_t)res.slot * (size_t)max_blocks_per_seq_,
                    max_blocks_per_seq_, -1);
    }
    return res;
}

bool MuseGlimmerBatchEngine::supports_images() const {
    return b_.supports_images();
}

BatchEngine::AdmitResult MuseGlimmerBatchEngine::admit_images(
        uint64_t request_id,
        const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler,
        const ImagePromptHandle & images,
        const PrefixStorePlan * /*prefix*/) {
    AdmitResult refused;
    refused.status = AdmitResult::Status::failed;
    const auto * payload = dynamic_cast<const MuseGlimmerImagePrompt *>(images.get());
    if (!payload || payload->owner != &b_ || !payload->matches(prompt)) {
        refused.error = "image binding does not match this prompt";
        return refused;
    }
    AdmitResult res = admit(request_id, prompt, sampler);
    if (res.status != AdmitResult::Status::admitted) return res;
    MuseGlimmerImageRows rows;
    std::string err = "image encoding failed";
    if (!b_.encode_images(*payload, rows, err)) {
        retire(res.slot);
        refused.error = err;
        return refused;
    }
    SlotImages & si = slot_images_[(size_t)res.slot];
    si.payload = images;
    si.rows = std::move(rows);
    si.rows.prompt = payload;
    slot_has_images_[(size_t)res.slot] = 1;
    return res;
}

StepPlanLimits MuseGlimmerBatchEngine::step_plan_limits(int decode_rows) const {
    int active_prefills = 0;
    for (int s = 0; s < slots_.slot_count(); ++s) {
        if (slots_.is_prefilling(s)) ++active_prefills;
    }
    return plan_dense_step_limits(
        limits_cfg_, decode_rows,
        slots_.has_prefill_prompt_at_least(limits_cfg_.long_prefill_threshold),
        active_prefills);
}

bool MuseGlimmerBatchEngine::reserve_decode(const StepPlan & plan) {
    const StepPlanLimits limits = step_plan_limits((int)plan.decode.size());
    const bool pure_decode = plan.prefills.empty() && spec_enabled();
    int n_elig = 0;
    if (pure_decode) {
        for (const StepInput & in : plan.decode) {
            if (in.slot >= 0 && in.slot < slots_.slot_count() && in.allow_speculation &&
                chain_sampler_spec_capable(slots_.slot(in.slot).sampler, sampled_verify_on_)) {
                ++n_elig;
            }
        }
    }
    const int spec_w = (n_elig == 1 && plan.decode.size() == 1)
        ? (1 + solo_tree_budget())
        : (n_elig >= 1 ? batched_chain_width(n_elig) : 1);
    if (!build_decode_reserve_growth(
            plan, slots_, limits, b_.w_.n_vocab, step_scratch_,
            [&](size_t, const StepInput & in) {
                if (pure_decode && in.allow_speculation &&
                    chain_sampler_spec_capable(slots_.slot(in.slot).sampler, sampled_verify_on_)) {
                    return spec_w;
                }
                return 1;
            })) {
        return false;
    }
    return slots_.reserve_decode(step_scratch_.reserve_growth);
}

bool MuseGlimmerBatchEngine::offload_kv(int slot, size_t bytes, std::string & error) {
    return offload_.suspend(slot, bytes, error);
}

bool MuseGlimmerBatchEngine::restore_kv(int slot, std::string & error) {
    error.clear();
    if (slot < 0 || slot >= slots_.slot_count()) {
        error = "invalid slot for restore_kv";
        return false;
    }
    if (slots_.slot(slot).recomputing()) {
        if (!slots_.resume_recompute(slot)) return false;
        reset_slot_draft_kv(slot);
        slot_suffix_[(size_t)slot].reset();
        host_kv_lens_[(size_t)slot] = 0;
        std::fill_n(host_full_bt_.data() + (size_t)slot * (size_t)max_blocks_per_seq_,
                    max_blocks_per_seq_, -1);
        return true;
    }
    std::vector<int32_t> blocks;
    if (!offload_.restore(slot, blocks, error)) return false;
    int32_t * col = host_full_bt_.data() + (size_t)slot * (size_t)max_blocks_per_seq_;
    std::fill_n(col, max_blocks_per_seq_, -1);
    const int n = std::min((int)blocks.size(), max_blocks_per_seq_);
    for (int i = 0; i < n; ++i) col[i] = blocks[(size_t)i];
    if (!upload_full_block_table_slot(slot)) {
        error = "failed to upload restored block table";
        return false;
    }
    host_kv_lens_[(size_t)slot] = slots_.slot(slot).cur_pos;
    return true;
}

bool MuseGlimmerBatchEngine::evict_kv(int slot, int32_t pending_token, std::string & error) {
    error.clear();
    if (slot < 0 || slot >= slots_.slot_count()) {
        error = "invalid slot for evict_kv";
        return false;
    }
    if (!kv_recomputable(slot)) {
        error = "slot with images cannot be evicted for recompute";
        return false;
    }
    offload_.discard(slot);
    if (!slots_.evict_for_recompute(slot, pending_token)) {
        error = "evict_for_recompute failed";
        return false;
    }
    reset_slot_draft_kv(slot);
    slot_suffix_[(size_t)slot].reset();
    host_kv_lens_[(size_t)slot] = 0;
    std::fill_n(host_full_bt_.data() + (size_t)slot * (size_t)max_blocks_per_seq_,
                max_blocks_per_seq_, -1);
    return true;
}

bool MuseGlimmerBatchEngine::kv_recomputable(int slot) const {
    if (slot < 0 || slot >= (int)slot_has_images_.size()) return false;
    return slot_has_images_[(size_t)slot] == 0;
}

void MuseGlimmerBatchEngine::retire(int slot) {
    if (slot < 0 || slot >= slots_.slot_count()) return;
    offload_.discard(slot);
    slots_.retire(slot);
    clear_slot_images(slot);
    reset_slot_draft_kv(slot);
    slot_suffix_[(size_t)slot].reset();
    host_kv_lens_[(size_t)slot] = 0;
    std::fill_n(host_full_bt_.data() + (size_t)slot * (size_t)max_blocks_per_seq_,
                max_blocks_per_seq_, -1);
}

bool MuseGlimmerBatchEngine::token_is_eos(int32_t token) const {
    return token == b_.w_.eos_id || token == b_.w_.eot_id;
}

// ── Paged target graph builder & LRU cache ──────────────────────────────

MuseGlimmerBatchEngine::PagedStepGraph * MuseGlimmerBatchEngine::acquire_paged_graph(
        int n_tokens,
        int max_kv_len,
        int gather_rows,
        PagedOutMode out_mode,
        bool capture,
        bool tree_mode,
        int tree_width,
        int n_tree_seqs) {
    const auto & w = b_.w_;
    const auto & pc = b_.paged_cache_;
    const int hidden = w.n_embd;
    const int H = w.n_head;
    const int Hk = w.n_head_kv;
    const int D = w.head_dim;
    const bool norm_unfused = !b_.norm_fuse_;
    const bool use_stacks = use_muse_paged_weight_stack(b_.backend_);
    static const bool env_qkv_4way = [] {
        const char * e = std::getenv("LUCE_MUSE_QKV_4WAY");
        return e ? std::atoi(e) != 0 : true;
    }();
    static const int capture_shift = [] {
        const char * s = std::getenv("LUCE_MUSE_CAPTURE_SHIFT");
        return s ? std::atoi(s) : -1;
    }();
    static const bool reverse_capture = std::getenv("LUCE_MUSE_CAPTURE_REVERSE") != nullptr;

    const int launch_kv = muse_paged_kv_bucket(max_kv_len, pc.max_ctx);
    const bool want_capture = capture && pc.target_feat_all != nullptr && pc.n_capture_layers > 0;

    PagedStepGraph * sg = nullptr;
    for (size_t i = 0; i < paged_graphs_.size(); ++i) {
        if (paged_graphs_[i]->matches(n_tokens, launch_kv, gather_rows, out_mode,
                                      want_capture, tree_mode, tree_width, n_tree_seqs,
                                      use_stacks, env_qkv_4way)) {
            sg = paged_graphs_[i].get();
            if (i + 1 < paged_graphs_.size()) {
                auto u = std::move(paged_graphs_[i]);
                paged_graphs_.erase(paged_graphs_.begin() + (ptrdiff_t)i);
                paged_graphs_.push_back(std::move(u));
            }
            break;
        }
    }

    if (!sg) {
        auto built = std::make_unique<PagedStepGraph>();
        built->backend = b_.backend_;
        built->n_tokens = n_tokens;
        built->max_kv_len = launch_kv;
        built->gather_rows = gather_rows;
        built->out_mode = out_mode;
        built->capture = want_capture;
        built->tree_mode = tree_mode;
        built->tree_width = tree_width;
        built->n_tree_seqs = n_tree_seqs;
        built->use_stacks = use_stacks;
        built->use_4way_qkv = env_qkv_4way;

        const int n_cap = pc.n_capture_layers;
        const size_t capture_nodes = want_capture ? (size_t)n_cap * 16 : 0;
        const size_t graph_nodes = 8192 + capture_nodes + 1024;
        const size_t tensor_count = 16384 + capture_nodes;
        const size_t arena_size = ggml_tensor_overhead() * tensor_count
                                + ggml_graph_overhead_custom(graph_nodes, false)
                                + 65536;
        built->arena.resize(arena_size);

        ggml_init_params gp{};
        gp.mem_size = built->arena.size();
        gp.mem_buffer = built->arena.data();
        gp.no_alloc = true;
        ggml_context * ctx = ggml_init(gp);
        if (!ctx) return nullptr;
        built->ctx = ctx;

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, graph_nodes, false);
        built->gf = gf;

        built->inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_tokens);
        ggml_set_name(built->inp, "paged_inp");
        ggml_set_input(built->inp);

        built->positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(built->positions, "paged_pos");
        ggml_set_input(built->positions);

        built->full_write_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
        ggml_set_name(built->full_write_rows, "paged_full_wrows");
        ggml_set_input(built->full_write_rows);

        built->swa_write_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
        ggml_set_name(built->swa_write_rows, "paged_swa_wrows");
        ggml_set_input(built->swa_write_rows);

        built->active_slots = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(built->active_slots, "paged_active_slots");
        ggml_set_input(built->active_slots);

        if (tree_mode) {
            built->parent_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, tree_width, n_tree_seqs);
            ggml_set_name(built->parent_ids, "paged_parent_ids");
            ggml_set_input(built->parent_ids);

            built->tree_sizes = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tree_seqs);
            ggml_set_name(built->tree_sizes, "paged_tree_sizes");
            ggml_set_input(built->tree_sizes);
        } else {
            built->query_positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
            ggml_set_name(built->query_positions, "paged_qpos");
            ggml_set_input(built->query_positions);
        }

        if (want_capture) {
            built->feat_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
            ggml_set_name(built->feat_idxs, "paged_feat_idxs");
            ggml_set_input(built->feat_idxs);
        }

        if (out_mode == PagedOutMode::GatherArgmax || out_mode == PagedOutMode::GatherLogits) {
            built->gather_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, gather_rows);
            ggml_set_name(built->gather_idxs, "paged_gather_idxs");
            ggml_set_input(built->gather_idxs);
        }

        const int64_t q_dim = (int64_t)H * D;
        const int64_t kv_dim = (int64_t)Hk * D;
        const float kq_scale = 1.0f / std::sqrt((float)D);
        // Muse Glimmer normalizes token embeddings before layer 0 (matches muse_glimmer_backend.cpp).
        ggml_tensor * cur = ggml_rms_norm(ctx, built->inp, kPreNormEps);

        for (int il = 0; il < w.n_layer; ++il) {
            const auto & L = w.layers[il];

            ggml_tensor * normed = mg_paged_norm_mul(ctx, cur, L.attn_norm, kPreNormEps, norm_unfused);

            if (want_capture && built->feat_idxs) {
                for (int k = 0; k < n_cap; ++k) {
                    if (pc.capture_layer_ids[(size_t)k] + capture_shift != il) continue;
                    const size_t felt = ggml_element_size(pc.target_feat_all);
                    const int feat_slot = reverse_capture ? (n_cap - 1 - k) : k;
                    const int64_t total_feat_rows = pc.target_feat_all->ne[1];
                    ggml_tensor * feat_rows_k = ggml_view_2d(
                        ctx, pc.target_feat_all, hidden,
                        (int64_t)n_cap * total_feat_rows - feat_slot,
                        (size_t)hidden * felt,
                        (size_t)feat_slot * (size_t)hidden * felt);
                    ggml_tensor * cur_2d = ggml_reshape_2d(ctx, cur, hidden, n_tokens);
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, feat_rows_k, cur_2d, built->feat_idxs));
                    break;
                }
            }

            ggml_tensor * Q = nullptr;
            ggml_tensor * gate = nullptr;
            ggml_tensor * K = nullptr;
            ggml_tensor * V = nullptr;

            const bool use_4way = use_stacks && env_qkv_4way && L.wq_gate_kv &&
                ggml_backend_cuda_row_stack_inexact(b_.backend_, L.wq_gate_kv, q_dim, n_tokens) == nullptr &&
                ggml_backend_cuda_row_stack_inexact(b_.backend_, L.wq_gate_kv, kv_dim, n_tokens) == nullptr;
            if (use_4way) {
                ggml_tensor * qgkv = ggml_mul_mat(ctx, L.wq_gate_kv, normed);
                const size_t elt = ggml_element_size(qgkv);
                Q = ggml_view_3d(ctx, qgkv, D, H, n_tokens, (size_t)D * elt, qgkv->nb[1], 0);
                gate = ggml_view_2d(ctx, qgkv, q_dim, n_tokens, qgkv->nb[1], (size_t)q_dim * elt);
                K = ggml_view_3d(ctx, qgkv, D, Hk, n_tokens, (size_t)D * elt, qgkv->nb[1],
                                 (size_t)(2 * q_dim) * elt);
                V = ggml_view_3d(ctx, qgkv, D, Hk, n_tokens, (size_t)D * elt, qgkv->nb[1],
                                 (size_t)(2 * q_dim + kv_dim) * elt);
            } else {
                if (use_stacks && L.wq_gate &&
                    ggml_backend_cuda_row_stack_inexact(b_.backend_, L.wq_gate, q_dim, n_tokens) == nullptr) {
                    ggml_tensor * qg = ggml_mul_mat(ctx, L.wq_gate, normed);
                    const size_t elt = ggml_element_size(qg);
                    Q = ggml_view_3d(ctx, qg, D, H, n_tokens, (size_t)D * elt, qg->nb[1], 0);
                    gate = ggml_view_2d(ctx, qg, q_dim, n_tokens, qg->nb[1], (size_t)q_dim * elt);
                } else {
                    Q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.wq, normed), D, H, n_tokens);
                    gate = ggml_mul_mat(ctx, L.wqkv_gate, normed);
                }
                if (use_stacks && L.wkv &&
                    ggml_backend_cuda_row_stack_inexact(b_.backend_, L.wkv, kv_dim, n_tokens) == nullptr) {
                    ggml_tensor * kv = ggml_mul_mat(ctx, L.wkv, normed);
                    const size_t elt = ggml_element_size(kv);
                    K = ggml_view_3d(ctx, kv, D, Hk, n_tokens, (size_t)D * elt, kv->nb[1], 0);
                    V = ggml_view_3d(ctx, kv, D, Hk, n_tokens, (size_t)D * elt, kv->nb[1],
                                     (size_t)kv_dim * elt);
                } else {
                    K = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.wk, normed), D, Hk, n_tokens);
                    V = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.wv, normed), D, Hk, n_tokens);
                }
            }

            Q = mg_paged_norm_mul(ctx, Q, L.q_norm, kPreNormEps, norm_unfused);
            K = mg_paged_norm_mul(ctx, K, L.k_norm, kPreNormEps, norm_unfused);
            if (L.is_swa) {
                Q = ggml_rope_ext(ctx, Q, built->positions, nullptr,
                                  D, GGML_ROPE_TYPE_NORMAL, 0,
                                  w.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                K = ggml_rope_ext(ctx, K, built->positions, nullptr,
                                  D, GGML_ROPE_TYPE_NORMAL, 0,
                                  w.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            }

            // Permute K/V to [D, n_tokens, Hk] and scatter into 3D paged cache [D, total_rows, Hk].
            ggml_tensor * K_T = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
            ggml_tensor * V_T = ggml_cont(ctx, ggml_permute(ctx, V, 0, 2, 1, 3));
            ggml_tensor * wrows = L.is_swa ? built->swa_write_rows : built->full_write_rows;
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, pc.k[il], K_T, wrows));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, pc.v[il], V_T, wrows));

            ggml_tensor * Qfa = ggml_permute(ctx, Q, 0, 2, 1, 3);
            ggml_tensor * bt = L.is_swa ? pc.swa_block_table : pc.full_block_table;
            ggml_tensor * attn = nullptr;
            if (tree_mode) {
                const int scratch_base = L.is_swa ? pc.swa_tree_scratch_base : pc.full_tree_scratch_base;
                attn = ggml_paged_attn_ext_tree(
                    ctx, Qfa, pc.k[il], pc.v[il], bt, pc.kv_seq_lens,
                    built->active_slots, nullptr, kq_scale, PAGED_BLOCK_SIZE, launch_kv,
                    built->parent_ids, built->tree_sizes,
                    scratch_base, pc.tree_scratch_stride);
            } else {
                attn = ggml_paged_attn_ext(
                    ctx, Qfa, pc.k[il], pc.v[il], bt, pc.kv_seq_lens,
                    built->active_slots, built->query_positions,
                    kq_scale, PAGED_BLOCK_SIZE, launch_kv);
            }
            if (L.is_swa) {
                ggml_paged_attn_set_swa_window(attn, w.swa_window);
            }

            // GGML_OP_PAGED_ATTN outputs [D, n_tokens, H]; convert to [q_dim, n_tokens].
            if (n_tokens > 1) {
                attn = ggml_cont(ctx, ggml_permute(ctx, attn, 0, 2, 1, 3));
            }
            ggml_tensor * attn_2d = ggml_reshape_2d(ctx, attn, q_dim, n_tokens);
            gate = ggml_sigmoid(ctx, gate);
            attn_2d = ggml_mul_inplace(ctx, attn_2d, gate);

            ggml_tensor * attn_out = ggml_mul_mat(ctx, L.wo, attn_2d);
            ggml_tensor * post = mg_paged_norm_mul(ctx, attn_out, L.attn_post_norm, kPostNormEps, norm_unfused);
            ggml_tensor * ffn_inp = ggml_add(ctx, post, cur);
            ggml_tensor * ffn_in = mg_paged_norm_mul(ctx, ffn_inp, L.ffn_norm, kPreNormEps, norm_unfused);

            ggml_tensor * ffn_act = nullptr;
            if (use_stacks && L.ffn_gate_up &&
                ggml_backend_cuda_row_stack_inexact(b_.backend_, L.ffn_gate_up,
                                                    (int64_t)w.n_ff, n_tokens) == nullptr) {
                const int64_t n_ff = (int64_t)L.ffn_gate->ne[1];
                ggml_tensor * gu = ggml_mul_mat(ctx, L.ffn_gate_up, ffn_in);
                ggml_tensor * gate_v = ggml_view_2d(ctx, gu, n_ff, n_tokens, gu->nb[1], 0);
                ggml_tensor * up_v = ggml_view_2d(ctx, gu, n_ff, n_tokens, gu->nb[1],
                                                  (size_t)n_ff * ggml_element_size(gu));
                ffn_act = ggml_swiglu_split(ctx, gate_v, up_v);
            } else {
                ggml_tensor * gate_f = ggml_mul_mat(ctx, L.ffn_gate, ffn_in);
                ggml_tensor * up = ggml_mul_mat(ctx, L.ffn_up, ffn_in);
                ffn_act = ggml_glu_split(ctx, gate_f, up, GGML_GLU_OP_SWIGLU);
            }
            ggml_tensor * ffn_out = ggml_mul_mat(ctx, L.ffn_down, ffn_act);
            ggml_tensor * ffn_post = mg_paged_norm_mul(ctx, ffn_out, L.ffn_post_norm, kPostNormEps, norm_unfused);
            cur = ggml_add(ctx, ffn_inp, ffn_post);
        }

        if (out_mode != PagedOutMode::None) {
            ggml_tensor * out_hidden = cur;
            if (built->gather_idxs) {
                out_hidden = ggml_get_rows(ctx, cur, built->gather_idxs);
            }
            ggml_tensor * normed_out = mg_paged_norm_mul(ctx, out_hidden, w.out_norm, kPreNormEps, norm_unfused);
            ggml_tensor * logits = ggml_mul_mat(ctx, w.output, normed_out);
            const bool is_argmax = (out_mode == PagedOutMode::AllArgmax || out_mode == PagedOutMode::GatherArgmax);
            if (!is_argmax) {
                if (w.softcap > 0.0f) {
                    logits = ggml_scale(ctx, logits, w.logit_scale / w.softcap);
                    logits = ggml_tanh(ctx, logits);
                    logits = ggml_scale(ctx, logits, w.softcap);
                } else if (w.logit_scale != 1.0f) {
                    logits = ggml_scale(ctx, logits, w.logit_scale);
                }
                ggml_set_output(logits);
            }
            ggml_set_name(logits, "paged_logits");
            built->logits = logits;
            if (is_argmax) {
                ggml_tensor * argmax_t = ggml_argmax(ctx, logits);
                ggml_set_name(argmax_t, "paged_argmax");
                ggml_set_output(argmax_t);
                built->argmax_t = argmax_t;
                ggml_build_forward_expand(gf, argmax_t);
            } else {
                ggml_build_forward_expand(gf, logits);
            }
        }

        if (!shared_alloc_) {
            shared_alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(b_.backend_));
            if (!shared_alloc_) return nullptr;
        }
        collect_graph_owned_tensors(gf, built->owned_tensors);
        if (!rebind_shared_graph(shared_alloc_, gf, built->owned_tensors)) {
            std::fprintf(stderr, "[muse-glimmer-paged] graph alloc failed (n=%d kv=%d)\n",
                         n_tokens, launch_kv);
            active_graph_ = nullptr;
            return nullptr;
        }
        gf->uid = ggml_graph_next_uid();
        built->snapshot_node_ptrs();
        active_graph_ = built.get();

        if (paged_graphs_.size() >= kMaxPagedGraphs) {
            if (active_graph_ == paged_graphs_.front().get()) active_graph_ = nullptr;
            paged_graphs_.erase(paged_graphs_.begin());
        }
        sg = built.get();
        paged_graphs_.push_back(std::move(built));
    } else if (active_graph_ != sg) {
        bool ptrs_changed = false;
        if (!rebind_shared_graph(shared_alloc_, sg->gf, sg->owned_tensors, &ptrs_changed)) {
            std::fprintf(stderr, "[muse-glimmer-paged] graph realloc failed (n=%d)\n", n_tokens);
            active_graph_ = nullptr;
            return nullptr;
        }
        if (ptrs_changed || sg->node_ptrs_changed()) {
            sg->gf->uid = ggml_graph_next_uid();
            sg->snapshot_node_ptrs();
        }
        active_graph_ = sg;
    }

    return sg;
}

// ── Step entry point ────────────────────────────────────────────────────

BatchEngine::StepResult MuseGlimmerBatchEngine::step(const StepPlan & plan) {
    StepResult result;
    const StepPlanLimits limits = step_plan_limits((int)plan.decode.size());
    int planned_prefill_tokens = 0;
    if (const char * err = validate_step_plan(plan, slots_, limits, b_.w_.n_vocab,
                                              step_scratch_, &planned_prefill_tokens)) {
        result.error = err;
        result.state_clean = true;
        return result;
    }
    if (plan.decode.empty() && plan.prefills.empty()) {
        return result;
    }

    if (plan.prefills.empty() && !plan.decode.empty() && spec_enabled()) {
        if (run_spec_decode_step(plan, result)) {
            return result;
        }
        if (!result.error.empty() && !result.state_clean) {
            return result;
        }
        result = StepResult{};
    }

    run_ragged_step(plan, result);
    return result;
}

// ── Ragged prefill + AR decode step ─────────────────────────────────────

bool MuseGlimmerBatchEngine::run_ragged_step(
        const StepPlan & plan,
        StepResult & result) {
    const auto & w = b_.w_;
    const auto & pc = b_.paged_cache_;
    const int hidden = w.n_embd;
    const int vocab = w.n_vocab;
    const int n_cap = pc.n_capture_layers;
    const bool want_capture = spec_enabled();

    struct PrefillEntry {
        int slot = -1;
        int pos0 = 0;
        int chunk = 0;
        bool commit = false;
        int gather_idx = -1;
    };
    struct DecodeEntry {
        int slot = -1;
        int32_t token = -1;
        int pos = 0;
        int gather_idx = -1;
    };

    std::vector<PrefillEntry> prefills;
    std::vector<DecodeEntry> decodes;
    prefills.reserve(plan.prefills.size());
    decodes.reserve(plan.decode.size());

    BatchSlotManager::StagedAppends staged(
        slots_, staged_decode_scratch_, staged_prefill_scratch_,
        plan.decode.size(), plan.prefills.size());

    auto restore_kv_lens = [&]() {
        for (int s = 0; s < slots_.slot_count(); ++s) {
            host_kv_lens_[(size_t)s] = slots_.slot(s).cur_pos;
        }
    };

    int total_prefill = 0;
    int prefill_commits = 0;
    for (const PrefillSlice & ps : plan.prefills) {
        const BatchSlot & s = slots_.slot(ps.slot);
        const int remaining = s.prompt_len - s.cur_pos;
        const int chunk = std::min(ps.max_tokens, remaining);
        if (chunk <= 0) {
            result.error = "prefill slice has zero remaining tokens";
            result.state_clean = true;
            return false;
        }
        prefills.push_back({ps.slot, s.cur_pos, chunk, s.cur_pos + chunk == s.prompt_len, -1});
        total_prefill += chunk;
        if (s.cur_pos + chunk == s.prompt_len) ++prefill_commits;
    }

    const int n_decode = (int)plan.decode.size();
    const int decode_bucket = (n_decode > 0 && total_prefill == 0)
        ? chain_decode_bucket_width(n_decode)
        : n_decode;
    const int n_tokens = total_prefill + decode_bucket;

    step_embeds_.assign((size_t)n_tokens * (size_t)hidden, 0.0f);
    step_positions_.assign((size_t)n_tokens, 0);
    step_full_write_rows_.assign((size_t)n_tokens, pc.full_scratch_row);
    step_swa_write_rows_.assign((size_t)n_tokens, pc.swa_scratch_row);
    step_feat_write_rows_.assign((size_t)n_tokens, (int64_t)pc.feat_scratch_row * std::max(1, n_cap));
    step_active_slots_.assign((size_t)n_tokens, -1);
    step_query_positions_.assign((size_t)n_tokens, -1);
    step_gather_rows_.clear();

    int row = 0;
    int max_kv_len = 1;
    bool any_needs_sampling = false;

    for (PrefillEntry & pe : prefills) {
        int first_new_blk = -1;
        if (!slots_.append_prefill_into(pe.slot, pe.chunk,
                                        prefill_rows_scratch_,
                                        prefill_blocks_scratch_,
                                        first_new_blk)) {
            restore_kv_lens();
            result.error = "paged KV prefill append failed";
            result.state_clean = true;
            return false;
        }
        staged.prefill(pe.slot, pe.chunk);
        if (!prefill_blocks_scratch_.empty()) {
            if (!upload_block_table_delta(pe.slot, first_new_blk,
                                          prefill_blocks_scratch_.data(),
                                          (int)prefill_blocks_scratch_.size())) {
                restore_kv_lens();
                result.error = "full block-table delta upload failed";
                result.state_clean = true;
                return false;
            }
        }
        const BatchSlot & s = slots_.slot(pe.slot);
        if (!embed_tokens_for_slot(pe.slot,
                                   s.sample_history.data() + pe.pos0,
                                   pe.pos0, pe.chunk,
                                   step_embeds_.data() + (size_t)row * (size_t)hidden)) {
            restore_kv_lens();
            result.error = "prefill token embedding failed";
            result.state_clean = true;
            return false;
        }
        for (int i = 0; i < pe.chunk; ++i) {
            const int pos = pe.pos0 + i;
            step_positions_[(size_t)(row + i)] = pos;
            step_full_write_rows_[(size_t)(row + i)] = prefill_rows_scratch_[(size_t)i];
            step_swa_write_rows_[(size_t)(row + i)] =
                (int64_t)pe.slot * pc.swa_ring_tokens + (pos % pc.swa_ring_tokens);
            if (want_capture) {
                step_feat_write_rows_[(size_t)(row + i)] =
                    ((int64_t)pe.slot * pc.feat_cap + (pos % pc.feat_cap)) * n_cap;
            }
            step_active_slots_[(size_t)(row + i)] = pe.slot;
            step_query_positions_[(size_t)(row + i)] = pos;
        }
        host_kv_lens_[(size_t)pe.slot] = pe.pos0 + pe.chunk;
        max_kv_len = std::max(max_kv_len, pe.pos0 + pe.chunk);
        if (pe.commit) {
            pe.gather_idx = (int)step_gather_rows_.size();
            step_gather_rows_.push_back(row + pe.chunk - 1);
            if (s.sampler.needs_logit_processing()) any_needs_sampling = true;
        }
        row += pe.chunk;
    }

    for (const StepInput & in : plan.decode) {
        BatchSlotManager::StepAppend app = slots_.append_token(in.slot, in.token);
        if (!app.ok) {
            restore_kv_lens();
            result.error = app.busy ? "paged KV pool exhausted during decode"
                                    : "decode token append failed";
            result.state_clean = true;
            return false;
        }
        staged.decode(in.slot);
        if (app.new_block >= 0) {
            if (!upload_block_table_delta(in.slot, app.new_block_index, &app.new_block, 1)) {
                restore_kv_lens();
                result.error = "decode block-table delta upload failed";
                result.state_clean = true;
                return false;
            }
        }
        if (!embed_tokens_for_slot(in.slot, &in.token, app.position, 1,
                                   step_embeds_.data() + (size_t)row * (size_t)hidden)) {
            restore_kv_lens();
            result.error = "decode token embedding failed";
            result.state_clean = true;
            return false;
        }
        step_positions_[(size_t)row] = app.position;
        step_full_write_rows_[(size_t)row] = app.physical_row;
        step_swa_write_rows_[(size_t)row] =
            (int64_t)in.slot * pc.swa_ring_tokens + (app.position % pc.swa_ring_tokens);
        if (want_capture) {
            step_feat_write_rows_[(size_t)row] =
                ((int64_t)in.slot * pc.feat_cap + (app.position % pc.feat_cap)) * n_cap;
        }
        step_active_slots_[(size_t)row] = in.slot;
        step_query_positions_[(size_t)row] = app.position;
        host_kv_lens_[(size_t)in.slot] = app.position + 1;
        max_kv_len = std::max(max_kv_len, app.position + 1);

        DecodeEntry de{in.slot, in.token, app.position, (int)step_gather_rows_.size()};
        step_gather_rows_.push_back(row);
        if (slots_.slot(in.slot).sampler.needs_logit_processing()) any_needs_sampling = true;
        decodes.push_back(de);
        ++row;
    }

    const int n_out_rows = (int)step_gather_rows_.size();
    PagedOutMode out_mode = PagedOutMode::None;
    int gather_rows = 0;
    if (n_out_rows > 0) {
        const bool direct_all = (total_prefill == 0 && n_decode > 0);
        if (direct_all) {
            out_mode = any_needs_sampling ? PagedOutMode::AllLogits : PagedOutMode::AllArgmax;
            gather_rows = 0;
        } else {
            out_mode = any_needs_sampling ? PagedOutMode::GatherLogits : PagedOutMode::GatherArgmax;
            gather_rows = n_out_rows;
        }
    }

    PagedStepGraph * sg = acquire_paged_graph(
        n_tokens, max_kv_len, gather_rows, out_mode, want_capture,
        /*tree_mode=*/false, /*tree_width=*/0, /*n_tree_seqs=*/0);
    if (!sg) {
        restore_kv_lens();
        result.error = "paged graph build/alloc failed";
        result.state_clean = true;
        return false;
    }

    upload_kv_seq_lens();

    const size_t stage_need =
        sizeof(float) * step_embeds_.size() +
        sizeof(int32_t) * (step_positions_.size() + step_active_slots_.size() +
                           step_query_positions_.size() + step_gather_rows_.size()) +
        sizeof(int64_t) * (step_full_write_rows_.size() + step_swa_write_rows_.size() +
                           step_feat_write_rows_.size()) +
        4096;
    step_io_stage_.reserve(b_.backend_, stage_need);
    step_io_stage_.reset();

    step_io_stage_.set(b_.backend_, sg->inp, step_embeds_.data(), 0,
                       sizeof(float) * step_embeds_.size());
    step_io_stage_.set(b_.backend_, sg->positions, step_positions_.data(), 0,
                       sizeof(int32_t) * step_positions_.size());
    step_io_stage_.set(b_.backend_, sg->full_write_rows, step_full_write_rows_.data(), 0,
                       sizeof(int64_t) * step_full_write_rows_.size());
    step_io_stage_.set(b_.backend_, sg->swa_write_rows, step_swa_write_rows_.data(), 0,
                       sizeof(int64_t) * step_swa_write_rows_.size());
    step_io_stage_.set(b_.backend_, sg->active_slots, step_active_slots_.data(), 0,
                       sizeof(int32_t) * step_active_slots_.size());
    if (sg->query_positions) {
        step_io_stage_.set(b_.backend_, sg->query_positions, step_query_positions_.data(), 0,
                           sizeof(int32_t) * step_query_positions_.size());
    }
    if (sg->feat_idxs) {
        step_io_stage_.set(b_.backend_, sg->feat_idxs, step_feat_write_rows_.data(), 0,
                           sizeof(int64_t) * step_feat_write_rows_.size());
    }
    if (sg->gather_idxs && !step_gather_rows_.empty()) {
        step_io_stage_.set(b_.backend_, sg->gather_idxs, step_gather_rows_.data(), 0,
                           sizeof(int32_t) * step_gather_rows_.size());
    }

    static const bool no_graphs = std::getenv("LUCE_MUSE_NO_GRAPHS") != nullptr;
    static const bool muse_smq_on = []() {
        const char * e = std::getenv("LUCE_MUSE_SMQ_Q4K");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    ggml_status st;
    {
        ScopedCudaGraphOverrides graph_scope(
            /*disable_graphs=*/no_graphs,
            /*mmvq_max_ncols=*/0,
            /*skip_property_check=*/(!no_graphs && sg->gf && sg->gf->uid != 0));
        const bool smq_on = muse_smq_on && n_tokens >= 9 && n_tokens <= 32;
        if (smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
        st = ggml_backend_graph_compute(b_.backend_, sg->gf);
        if (smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
    }
    if (st != GGML_STATUS_SUCCESS) {
        result.error = "paged graph compute failed";
        result.state_clean = false;
        return false;
    }

    // Commit staged appends now that GPU forward succeeded.
    staged.commit();
    for (const PrefillEntry & pe : prefills) {
        if (pe.commit) slots_.commit_prefill(pe.slot);
    }
    for (const DecodeEntry & de : decodes) {
        slots_.commit_step(de.slot);
    }

    // Readback argmax if on greedy fast path.
    if (sg->argmax_t) {
        const int n_arg = (int)sg->argmax_t->ne[0];
        step_argmax_.resize((size_t)n_arg);
        ggml_backend_tensor_get(sg->argmax_t, step_argmax_.data(), 0,
                                sizeof(int32_t) * (size_t)n_arg);
    }

    // Populate prefill outputs.
    result.prefills.reserve(prefills.size());
    for (const PrefillEntry & pe : prefills) {
        PrefillOutput po;
        po.slot = pe.slot;
        if (!pe.commit) {
            po.status = PrefillOutput::Status::advanced;
        } else {
            po.status = PrefillOutput::Status::completed;
            BatchSlot & s = slots_.slot(pe.slot);
            if (sg->argmax_t) {
                po.token = step_argmax_[(size_t)pe.gather_idx];
            } else {
                const auto hist = s.penalty_history();
                po.token = sample_device_or_host_row(
                    b_.backend_, sg->logits, pe.gather_idx, vocab,
                    s.sampler, hist, s.rng, step_logits_);
            }
            if (po.token < 0 || po.token >= vocab) {
                po.status = PrefillOutput::Status::failed;
                po.token = -1;
                po.error = "invalid sampled token on prefill commit";
            }
        }
        result.prefills.push_back(std::move(po));
    }

    // Populate decode outputs.
    result.decode.reserve(decodes.size());
    for (size_t i = 0; i < decodes.size(); ++i) {
        const DecodeEntry & de = decodes[i];
        BatchSlot & s = slots_.slot(de.slot);
        DecodeOutput dout;
        dout.slot = de.slot;
        const int out_row = (out_mode == PagedOutMode::AllArgmax || out_mode == PagedOutMode::AllLogits)
            ? (int)i : de.gather_idx;
        if (sg->argmax_t) {
            dout.token = step_argmax_[(size_t)out_row];
        } else {
            const auto hist = s.penalty_history();
            dout.token = sample_device_or_host_row(
                b_.backend_, sg->logits, out_row, vocab,
                s.sampler, hist, s.rng, step_logits_);
        }
        if (dout.token < 0 || dout.token >= vocab) {
            dout.failed = true;
            dout.token = -1;
            dout.error = "invalid sampled token on decode";
        }
        result.decode.push_back(std::move(dout));
    }

    return true;
}

// ── Speculative decode dispatcher (Solo DDTree vs Concurrent Chains) ───

bool MuseGlimmerBatchEngine::run_spec_decode_step(
        const StepPlan & plan,
        StepResult & result) {
    static const bool tree_enabled = []() {
        const char * e = std::getenv("LUCE_MUSE_TREE");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (plan.decode.size() == 1 && tree_enabled) {
        const StepInput & in = plan.decode[0];
        const BatchSlot & s = slots_.slot(in.slot);
        if (in.allow_speculation &&
            chain_sampler_spec_capable(s.sampler, sampled_verify_on_) &&
            s.cur_pos > 0 && s.cur_pos + 2 < b_.cfg_.device.max_ctx) {
            return run_solo_tree_step(in, result);
        }
        return false;
    }
    return run_batched_chain_step(plan, result);
}

// ── Solo 16-node DDTree verify step ─────────────────────────────────────

bool MuseGlimmerBatchEngine::run_solo_tree_step(
        const StepInput & in,
        StepResult & result) {
    const int slot = in.slot;
    BatchSlot & s = slots_.slot(slot);
    const auto & w = b_.w_;
    const auto & dw = b_.dw_;
    const auto & pc = b_.paged_cache_;
    const int hidden = w.n_embd;
    const int vocab = w.n_vocab;
    const int q_len = dw.block_size;
    const int n_cap = pc.n_capture_layers;

    const int max_budget = std::min({
        solo_tree_budget(),
        b_.cfg_.device.max_ctx - s.cur_pos - 1,
        pc.tree_scratch_stride - 1
    });
    if (max_budget < 1 || q_len < 2 || !mask_embed_ready_) return false;

    DraftKvState * dstate = ensure_slot_draft_kv(slot);
    if (!dstate) return false;

    // 1. Draft hidden states on GPU via 1-lane DraftKvBatchGraphCache.
    const int a_step = dw.block_size;
    draft_io_stage_.reserve(b_.draft_backend_, sizeof(float) * (size_t)hidden * (size_t)q_len + 65536);
    draft_io_stage_.reset();
    if (!draft_kv_begin_step(*dstate, dw, b_.draft_backend_,
                             pc.slot_mirrors[(size_t)slot], s.cur_pos,
                             /*width=*/q_len, /*append_cap=*/a_step,
                             /*defer_sync=*/false, &draft_io_stage_)) {
        reset_slot_draft_kv(slot);
        return false;
    }

    std::vector<float> noise((size_t)hidden * (size_t)q_len);
    if (!w.embedder.embed(&in.token, 1, noise.data())) return false;
    for (int i = 1; i < q_len; ++i) {
        std::memcpy(noise.data() + (size_t)i * (size_t)hidden,
                    mask_embed_.data(), sizeof(float) * (size_t)hidden);
    }
    draft_io_stage_.set(b_.draft_backend_, dstate->inp_embed, noise.data(), 0,
                        sizeof(float) * noise.size());

    static const bool muse_smq_on = []() {
        const char * e = std::getenv("LUCE_MUSE_SMQ_Q4K");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    static const bool no_graphs = std::getenv("LUCE_MUSE_NO_GRAPHS") != nullptr;

    std::vector<DraftKvState *> lanes = {dstate};
    DraftKvBatchGraph * dgraph = nullptr;
    {
        if (muse_smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
        dgraph = batch_draft_graph_cache_.acquire_and_compute(
            dw, b_.draft_backend_, lanes, q_len, a_step);
        if (muse_smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
    }
    if (!dgraph || dgraph->hidden_by_lane.empty()) {
        reset_slot_draft_kv(slot);
        return false;
    }

    // 2. Build DDTree on GPU using raw lm_head logits (scale=1, cap=0) + suffix seeding.
    static const bool tree_chain_seed = []() {
        const char * e = std::getenv("LUCE_MUSE_TREE_CHAIN_SEED");
        return e && e[0] == '1';
    }();
    static const float tree_score_temp = []() {
        const char * e = std::getenv("LUCE_MUSE_TREE_SCORE_TEMP");
        return e ? (float)std::atof(e) : 1.0f;
    }();
    static const bool suffix_tree_enabled = []() {
        const char * e = std::getenv("LUCE_MUSE_SUFFIX_TREE");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();

    std::vector<int32_t> suffix_chain;
    int suffix_ml = 0;
    if (suffix_tree_enabled && !slot_has_images_[(size_t)slot] && s.sample_history.size() >= 4) {
        slot_suffix_[(size_t)slot].sync(s.sample_history);
        suffix_ml = slot_suffix_[(size_t)slot].lookup(
            s.sample_history, in.token, q_len - 1, suffix_chain);
    }

    DDTree tree;
    bool built_tree = false;
    if (dw.selector.enabled && w.output && w.output->buffer) {
        if (muse_smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
        built_tree = dflash2_build_tree_device(
            dflash2_selector_cache_, dw, b_.draft_backend_, w.output,
            dgraph->hidden_by_lane[0], q_len, in.token,
            max_budget, tree_chain_seed, tree_score_temp, tree,
            nullptr, /*logit_scale=*/1.0f, /*softcap=*/0.0f,
            suffix_ml > 0 ? &suffix_chain : nullptr, suffix_ml);
        if (muse_smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
    }
    if (!built_tree || tree.n_nodes <= 0) {
        return false;
    }

    // 3. Packed tree verify forward through GGML_OP_PAGED_ATTN (tree mode).
    const int tree_width = 1 + tree.n_nodes;
    const int base_pos = s.cur_pos;
    std::vector<int32_t> draft_tok((size_t)tree_width);
    draft_tok[0] = in.token;
    for (int i = 0; i < tree.n_nodes; ++i) {
        draft_tok[(size_t)(i + 1)] = tree.token_ids[(size_t)i];
    }

    step_embeds_.resize((size_t)tree_width * (size_t)hidden);
    if (!w.embedder.embed(draft_tok.data(), tree_width, step_embeds_.data())) return false;

    step_positions_.resize((size_t)tree_width);
    step_full_write_rows_.resize((size_t)tree_width);
    step_swa_write_rows_.resize((size_t)tree_width);
    step_feat_write_rows_.resize((size_t)tree_width);
    step_active_slots_.assign((size_t)tree_width, slot);
    std::vector<int32_t> parent_ids((size_t)tree_width, -1);
    for (int c = 0; c < tree_width; ++c) {
        const int depth = (c == 0) ? 0 : tree.depths[(size_t)(c - 1)];
        step_positions_[(size_t)c] = base_pos + depth;
        step_full_write_rows_[(size_t)c] =
            (int64_t)pc.full_tree_scratch_base + (int64_t)slot * pc.tree_scratch_stride + c;
        step_swa_write_rows_[(size_t)c] =
            (int64_t)pc.swa_tree_scratch_base + (int64_t)slot * pc.tree_scratch_stride + c;
        step_feat_write_rows_[(size_t)c] =
            ((int64_t)pc.feat_tree_base + (int64_t)slot * pc.tree_scratch_stride + c) * n_cap;
        parent_ids[(size_t)c] = tree.parents[(size_t)c];
    }
    const int32_t tree_sz = tree_width;

    const bool sampled_mode = s.sampler.needs_logit_processing();
    const PagedOutMode out_mode = sampled_mode ? PagedOutMode::AllLogits : PagedOutMode::AllArgmax;
    PagedStepGraph * sg = acquire_paged_graph(
        tree_width, base_pos + tree_width, 0, out_mode, /*capture=*/true,
        /*tree_mode=*/true, tree_width, /*n_tree_seqs=*/1);
    if (!sg) return false;

    host_kv_lens_[(size_t)slot] = base_pos;
    upload_kv_seq_lens();

    const size_t stage_need =
        sizeof(float) * step_embeds_.size() +
        sizeof(int32_t) * (size_t)(tree_width * 3 + 4) +
        sizeof(int64_t) * (size_t)(tree_width * 3) + 4096;
    step_io_stage_.reserve(b_.backend_, stage_need);
    step_io_stage_.reset();
    step_io_stage_.set(b_.backend_, sg->inp, step_embeds_.data(), 0,
                       sizeof(float) * step_embeds_.size());
    step_io_stage_.set(b_.backend_, sg->positions, step_positions_.data(), 0,
                       sizeof(int32_t) * step_positions_.size());
    step_io_stage_.set(b_.backend_, sg->full_write_rows, step_full_write_rows_.data(), 0,
                       sizeof(int64_t) * step_full_write_rows_.size());
    step_io_stage_.set(b_.backend_, sg->swa_write_rows, step_swa_write_rows_.data(), 0,
                       sizeof(int64_t) * step_swa_write_rows_.size());
    step_io_stage_.set(b_.backend_, sg->active_slots, step_active_slots_.data(), 0,
                       sizeof(int32_t) * step_active_slots_.size());
    step_io_stage_.set(b_.backend_, sg->parent_ids, parent_ids.data(), 0,
                       sizeof(int32_t) * parent_ids.size());
    step_io_stage_.set(b_.backend_, sg->tree_sizes, &tree_sz, 0, sizeof(int32_t));
    if (sg->feat_idxs) {
        step_io_stage_.set(b_.backend_, sg->feat_idxs, step_feat_write_rows_.data(), 0,
                           sizeof(int64_t) * step_feat_write_rows_.size());
    }

    ggml_status st;
    {
        ScopedCudaGraphOverrides graph_scope(
            /*disable_graphs=*/no_graphs, 0,
            /*skip_property_check=*/(!no_graphs && sg->gf && sg->gf->uid != 0));
        const bool smq_on = muse_smq_on && tree_width >= 9 && tree_width <= 32;
        if (smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
        st = ggml_backend_graph_compute(b_.backend_, sg->gf);
        if (smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
    }
    if (st != GGML_STATUS_SUCCESS) {
        result.error = "solo tree verify compute failed";
        result.state_clean = false;
        return false;
    }

    // 4. Walk verified path (greedy argmax or sampled rejection walk).
    std::vector<int> accepted_nodes;
    int32_t bonus_tok = -1;
    if (sampled_mode) {
        std::vector<int32_t> hist = s.penalty_history();
        hist.push_back(in.token);
        int cur_node = 0;
        accepted_nodes.push_back(0);
        int32_t stok = sample_device_or_host_row(
            b_.backend_, sg->logits, cur_node, vocab,
            s.sampler, hist, s.rng, step_logits_);
        if (stok < 0) {
            result.error = "solo sampled tree readback failed";
            result.state_clean = false;
            return false;
        }
        static const int min_tokens_floor = []() {
            const char * e = std::getenv("LUCE_MIN_TOKENS");
            return e ? std::max(0, std::atoi(e)) : 0;
        }();
        while (true) {
            if (token_is_eos(stok) &&
                s.generated_tokens() + (int)accepted_nodes.size() < min_tokens_floor) {
                break;
            }
            auto it = tree.child_maps[(size_t)cur_node].find(stok);
            if (it == tree.child_maps[(size_t)cur_node].end()) break;
            if (base_pos + (int)accepted_nodes.size() + 1 >= b_.cfg_.device.max_ctx) break;
            cur_node = it->second;
            accepted_nodes.push_back(cur_node);
            hist.push_back(stok);
            if (token_is_eos(stok)) {
                // Stop past EOS; sample a placeholder bonus (scheduler stops on EOS).
                stok = sample_device_or_host_row(
                    b_.backend_, sg->logits, cur_node, vocab,
                    s.sampler, hist, s.rng, step_logits_);
                if (stok < 0) stok = b_.w_.eos_id;
                break;
            }
            int32_t next_s = sample_device_or_host_row(
                b_.backend_, sg->logits, cur_node, vocab,
                s.sampler, hist, s.rng, step_logits_);
            if (next_s < 0) break;
            stok = next_s;
        }
        bonus_tok = stok;
    } else {
        step_argmax_.resize((size_t)tree_width);
        ggml_backend_tensor_get(sg->argmax_t, step_argmax_.data(), 0,
                                sizeof(int32_t) * (size_t)tree_width);
        accepted_nodes = follow_verified_tree(tree, step_argmax_.data(), bonus_tok);
        // Clamp against min_tokens EOS floor and max_ctx.
        std::vector<int32_t> path_toks(accepted_nodes.size());
        for (size_t k = 0; k < accepted_nodes.size(); ++k) {
            path_toks[k] = draft_tok[(size_t)accepted_nodes[k]];
        }
        static const int min_tokens_floor = []() {
            const char * e = std::getenv("LUCE_MIN_TOKENS");
            return e ? std::max(0, std::atoi(e)) : 0;
        }();
        size_t safe_n = chain_min_tokens_safe_prefix(
            path_toks.data(), path_toks.size(), s.generated_tokens(),
            min_tokens_floor, [&](int32_t t) { return token_is_eos(t); });
        safe_n = std::min<size_t>(safe_n, (size_t)std::max(1, b_.cfg_.device.max_ctx - base_pos));
        if (safe_n < accepted_nodes.size()) {
            accepted_nodes.resize(safe_n);
            bonus_tok = step_argmax_[(size_t)accepted_nodes.back()];
        }
    }

    int accepted = std::max(1, (int)accepted_nodes.size());
    std::vector<int32_t> accepted_toks((size_t)accepted);
    for (int k = 0; k < accepted; ++k) {
        accepted_toks[(size_t)k] = draft_tok[(size_t)accepted_nodes[(size_t)k]];
    }

    // 5. Allocate permanent paged blocks (shrink accepted if pool is full).
    BatchSlotManager::StepAppend app;
    while (accepted >= 1) {
        app = slots_.append_tokens(slot, accepted_toks.data(), accepted);
        if (app.ok) break;
        --accepted;
        if (accepted >= 1 && !sampled_mode) {
            bonus_tok = step_argmax_[(size_t)accepted_nodes[(size_t)(accepted - 1)]];
        } else if (accepted >= 1 && sampled_mode) {
            // Accepted shrink on sampled path: bonus is the previously accepted token at `accepted`.
            bonus_tok = accepted_toks[(size_t)accepted];
        }
    }
    if (!app.ok) {
        result.error = "paged pool exhausted promoting solo tree";
        result.state_clean = true;
        return false;
    }

    if (!app.new_blocks.empty()) {
        if (!upload_block_table_delta(slot, app.first_new_block,
                                      app.new_blocks.data(), (int)app.new_blocks.size())) {
            slots_.rollback_step(slot);
            result.error = "solo tree block-table upload failed";
            result.state_clean = true;
            return false;
        }
    }

    // 6. Promote accepted KV + feature rows from scratch slabs into committed rows in 1 launch.
    std::vector<int64_t> f_src(accepted), f_dst(accepted);
    std::vector<int64_t> s_src(accepted), s_dst(accepted);
    std::vector<int64_t> feat_src(accepted), feat_dst(accepted);
    for (int k = 0; k < accepted; ++k) {
        const int node = accepted_nodes[(size_t)k];
        f_src[(size_t)k] = (int64_t)pc.full_tree_scratch_base + (int64_t)slot * pc.tree_scratch_stride + node;
        f_dst[(size_t)k] = app.physical_rows[(size_t)k];
        s_src[(size_t)k] = (int64_t)pc.swa_tree_scratch_base + (int64_t)slot * pc.tree_scratch_stride + node;
        s_dst[(size_t)k] = (int64_t)slot * pc.swa_ring_tokens + ((base_pos + k) % pc.swa_ring_tokens);
        feat_src[(size_t)k] = (int64_t)pc.feat_tree_base + (int64_t)slot * pc.tree_scratch_stride + node;
        feat_dst[(size_t)k] = (int64_t)slot * pc.feat_cap + ((base_pos + k) % pc.feat_cap);
    }

    void * stream = ggml_backend_cuda_enter_stream(b_.backend_);
    if (!muse_promote_paged_kv_and_feat_cuda(
            full_planes_, full_plane_rb_, f_src.data(), f_dst.data(),
            swa_planes_, swa_plane_rb_, s_src.data(), s_dst.data(),
            pc.target_feat_all->data, pc.target_feat_all->nb[1],
            feat_src.data(), feat_dst.data(), accepted, stream)) {
        slots_.rollback_step(slot);
        result.error = "solo tree GPU KV promotion failed";
        result.state_clean = false;
        return false;
    }

    slots_.commit_step(slot);
    host_kv_lens_[(size_t)slot] = s.cur_pos;

    DecodeOutput dout;
    dout.slot = slot;
    dout.token = bonus_tok;
    if (accepted > 1) {
        dout.committed_tokens.assign(accepted_toks.begin() + 1, accepted_toks.begin() + accepted);
    }
    dout.spec_offered = tree_width;
    dout.spec_accepted = accepted;
    result.decode.push_back(std::move(dout));
    return true;
}

// ── Concurrent batched DFlash2 chain verify step ────────────────────────

bool MuseGlimmerBatchEngine::run_batched_chain_step(
        const StepPlan & plan,
        StepResult & result) {
    const auto & w = b_.w_;
    const auto & dw = b_.dw_;
    const auto & pc = b_.paged_cache_;
    const int hidden = w.n_embd;
    const int vocab = w.n_vocab;
    const int n_cap = pc.n_capture_layers;
    const int B = (int)plan.decode.size();
    if (B <= 0 || !mask_embed_ready_) return false;

    // 1. Identify spec-eligible lanes.
    std::vector<uint8_t> eligible((size_t)B, 0);
    int n_elig = 0;
    for (int i = 0; i < B; ++i) {
        const StepInput & in = plan.decode[(size_t)i];
        const BatchSlot & s = slots_.slot(in.slot);
        if (in.allow_speculation &&
            chain_sampler_spec_capable(s.sampler, sampled_verify_on_) &&
            s.cur_pos > 0 && s.cur_pos + 2 < b_.cfg_.device.max_ctx) {
            eligible[(size_t)i] = 1;
            ++n_elig;
        }
    }
    if (n_elig == 0) return false;

    int W = batched_chain_width(n_elig);
    for (int i = 0; i < B; ++i) {
        if (!eligible[(size_t)i]) continue;
        const int room = b_.cfg_.device.max_ctx - slots_.slot(plan.decode[(size_t)i].slot).cur_pos;
        if (room < 2) {
            eligible[(size_t)i] = 0;
            --n_elig;
        } else {
            W = std::min(W, room);
        }
    }
    if (n_elig == 0 || W < 2) return false;

    // 2. Run ONE batched draft pass over eligible lanes (padded with cap=1 dummies).
    const int draft_bucket = chain_draft_bucket_width(n_elig);
    const int dummy_count = draft_bucket - n_elig;
    const int a_step = dw.block_size;

    struct EligLane {
        int input_idx = -1;
        int slot = -1;
        int32_t root = -1;
        DraftKvState * state = nullptr;
    };
    std::vector<EligLane> elig_lanes;
    elig_lanes.reserve((size_t)n_elig);
    std::vector<DraftKvState *> batch_states;
    batch_states.reserve((size_t)draft_bucket);
    std::vector<int32_t> real_roots;
    real_roots.reserve((size_t)n_elig);

    for (int i = 0; i < B; ++i) {
        if (!eligible[(size_t)i]) continue;
        const StepInput & in = plan.decode[(size_t)i];
        DraftKvState * st = ensure_slot_draft_kv(in.slot);
        if (!st) return false;
        elig_lanes.push_back({i, in.slot, in.token, st});
        batch_states.push_back(st);
        real_roots.push_back(in.token);
    }

    while ((int)dummy_draft_kv_.size() < dummy_count) {
        auto dummy = std::make_unique<DraftKvState>();
        if (!draft_kv_init_batched(*dummy, dw, b_.draft_backend_, /*cap=*/1)) {
            draft_kv_free(*dummy);
            return false;
        }
        dummy_draft_kv_.push_back(std::move(dummy));
    }

    const size_t per_lane_emb_bytes = sizeof(float) * (size_t)hidden * (size_t)W;
    draft_io_stage_.reserve(b_.draft_backend_,
                            (per_lane_emb_bytes + 65536) * (size_t)draft_bucket);
    draft_io_stage_.reset();

    std::vector<float> lane_noise((size_t)hidden * (size_t)W);
    for (int k = 1; k < W; ++k) {
        std::memcpy(lane_noise.data() + (size_t)k * (size_t)hidden,
                    mask_embed_.data(), sizeof(float) * (size_t)hidden);
    }

    auto reset_all_draft = [&]() {
        for (const EligLane & el : elig_lanes) reset_slot_draft_kv(el.slot);
    };

    for (const EligLane & el : elig_lanes) {
        const int cur_pos = slots_.slot(el.slot).cur_pos;
        if (!draft_kv_begin_step(*el.state, dw, b_.draft_backend_,
                                 pc.slot_mirrors[(size_t)el.slot], cur_pos,
                                 /*width=*/W, /*append_cap=*/a_step,
                                 /*defer_sync=*/true, &draft_io_stage_)) {
            reset_all_draft();
            return false;
        }
        if (!w.embedder.embed(&el.root, 1, lane_noise.data())) {
            reset_all_draft();
            return false;
        }
        draft_io_stage_.set(b_.draft_backend_, el.state->inp_embed, lane_noise.data(), 0,
                            per_lane_emb_bytes);
    }

    const DraftFeatureMirror & dummy_mirror = pc.slot_mirrors[(size_t)elig_lanes[0].slot];
    for (int d = 0; d < dummy_count; ++d) {
        DraftKvState * dummy = dummy_draft_kv_[(size_t)d].get();
        if (!draft_kv_begin_step(*dummy, dw, b_.draft_backend_, dummy_mirror, 1,
                                 /*width=*/W, /*append_cap=*/a_step,
                                 /*defer_sync=*/true, &draft_io_stage_)) {
            reset_all_draft();
            return false;
        }
        draft_io_stage_.set(b_.draft_backend_, dummy->inp_embed, lane_noise.data(), 0,
                            per_lane_emb_bytes);
        batch_states.push_back(dummy);
    }

    if (!sync_feature_ring_copy_stream(dummy_mirror.device)) {
        reset_all_draft();
        return false;
    }

    static const bool muse_smq_on = []() {
        const char * e = std::getenv("LUCE_MUSE_SMQ_Q4K");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    static const bool no_graphs = std::getenv("LUCE_MUSE_NO_GRAPHS") != nullptr;

    DraftKvBatchGraph * dgraph = nullptr;
    {
        if (muse_smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
        dgraph = batch_draft_graph_cache_.acquire_and_compute(
            dw, b_.draft_backend_, batch_states, W, a_step);
        if (muse_smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
    }
    if (!dgraph || (int)dgraph->hidden_by_lane.size() < n_elig) {
        reset_all_draft();
        return false;
    }

    std::vector<ggml_tensor *> real_hidden(
        dgraph->hidden_by_lane.begin(),
        dgraph->hidden_by_lane.begin() + (ptrdiff_t)n_elig);
    std::vector<std::vector<int32_t>> proposals;
    bool sel_ok = false;
    if (dw.selector.enabled && w.output && w.output->buffer) {
        if (muse_smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
        sel_ok = dflash2_select_chains_batched_device(
            dflash2_selector_cache_, dw, b_.draft_backend_, w.output,
            real_hidden, W, real_roots, proposals,
            nullptr, /*logit_scale=*/1.0f, /*softcap=*/0.0f);
        if (muse_smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
    }
    if (!sel_ok || (int)proposals.size() != n_elig) {
        reset_all_draft();
        return false;
    }

    // 3. Pack ALL B decoding slots (eligible=W chain, ineligible=1-node tree) into ONE tree verify.
    const int n_tokens = B * W;
    step_embeds_.assign((size_t)n_tokens * (size_t)hidden, 0.0f);
    step_positions_.assign((size_t)n_tokens, 0);
    step_full_write_rows_.assign((size_t)n_tokens, pc.full_scratch_row);
    step_swa_write_rows_.assign((size_t)n_tokens, pc.swa_scratch_row);
    step_feat_write_rows_.assign((size_t)n_tokens, (int64_t)pc.feat_scratch_row * n_cap);
    step_active_slots_.assign((size_t)n_tokens, -1);

    std::vector<int32_t> parent_ids((size_t)n_tokens, -1);
    std::vector<int32_t> tree_sizes((size_t)B, 1);
    std::vector<int> elig_map((size_t)B, -1);
    for (int k = 0; k < n_elig; ++k) {
        elig_map[(size_t)elig_lanes[(size_t)k].input_idx] = k;
    }

    int max_kv_len = 1;
    bool any_sampled = false;
    for (int ts = 0; ts < B; ++ts) {
        const StepInput & in = plan.decode[(size_t)ts];
        const int slot = in.slot;
        const BatchSlot & s = slots_.slot(slot);
        const int base_pos = s.cur_pos;
        host_kv_lens_[(size_t)slot] = base_pos;
        max_kv_len = std::max(max_kv_len, base_pos + W);
        if (s.sampler.needs_logit_processing()) any_sampled = true;

        const int ei = elig_map[(size_t)ts];
        const int row0 = ts * W;
        if (ei >= 0) {
            const auto & chain = proposals[(size_t)ei];
            if ((int)chain.size() != W || chain[0] != in.token) return false;
            tree_sizes[(size_t)ts] = W;
            if (!w.embedder.embed(chain.data(), W, step_embeds_.data() + (size_t)row0 * (size_t)hidden)) {
                return false;
            }
            for (int c = 0; c < W; ++c) {
                step_positions_[(size_t)(row0 + c)] = base_pos + c;
                step_full_write_rows_[(size_t)(row0 + c)] =
                    (int64_t)pc.full_tree_scratch_base + (int64_t)slot * pc.tree_scratch_stride + c;
                step_swa_write_rows_[(size_t)(row0 + c)] =
                    (int64_t)pc.swa_tree_scratch_base + (int64_t)slot * pc.tree_scratch_stride + c;
                step_feat_write_rows_[(size_t)(row0 + c)] =
                    ((int64_t)pc.feat_tree_base + (int64_t)slot * pc.tree_scratch_stride + c) * n_cap;
                step_active_slots_[(size_t)(row0 + c)] = slot;
                parent_ids[(size_t)(row0 + c)] = c - 1;
            }
        } else {
            tree_sizes[(size_t)ts] = 1;
            if (!w.embedder.embed(&in.token, 1, step_embeds_.data() + (size_t)row0 * (size_t)hidden)) {
                return false;
            }
            step_positions_[(size_t)row0] = base_pos;
            step_full_write_rows_[(size_t)row0] =
                (int64_t)pc.full_tree_scratch_base + (int64_t)slot * pc.tree_scratch_stride;
            step_swa_write_rows_[(size_t)row0] =
                (int64_t)pc.swa_tree_scratch_base + (int64_t)slot * pc.tree_scratch_stride;
            step_feat_write_rows_[(size_t)row0] =
                ((int64_t)pc.feat_tree_base + (int64_t)slot * pc.tree_scratch_stride) * n_cap;
            step_active_slots_[(size_t)row0] = slot;
            parent_ids[(size_t)row0] = -1;
        }
    }

    const PagedOutMode out_mode = any_sampled ? PagedOutMode::AllLogits : PagedOutMode::AllArgmax;
    PagedStepGraph * sg = acquire_paged_graph(
        n_tokens, max_kv_len, 0, out_mode, /*capture=*/true,
        /*tree_mode=*/true, W, B);
    if (!sg) return false;

    upload_kv_seq_lens();

    const size_t stage_need =
        sizeof(float) * step_embeds_.size() +
        sizeof(int32_t) * (size_t)(n_tokens * 3 + B + 4) +
        sizeof(int64_t) * (size_t)(n_tokens * 3) + 4096;
    step_io_stage_.reserve(b_.backend_, stage_need);
    step_io_stage_.reset();
    step_io_stage_.set(b_.backend_, sg->inp, step_embeds_.data(), 0,
                       sizeof(float) * step_embeds_.size());
    step_io_stage_.set(b_.backend_, sg->positions, step_positions_.data(), 0,
                       sizeof(int32_t) * step_positions_.size());
    step_io_stage_.set(b_.backend_, sg->full_write_rows, step_full_write_rows_.data(), 0,
                       sizeof(int64_t) * step_full_write_rows_.size());
    step_io_stage_.set(b_.backend_, sg->swa_write_rows, step_swa_write_rows_.data(), 0,
                       sizeof(int64_t) * step_swa_write_rows_.size());
    step_io_stage_.set(b_.backend_, sg->active_slots, step_active_slots_.data(), 0,
                       sizeof(int32_t) * step_active_slots_.size());
    step_io_stage_.set(b_.backend_, sg->parent_ids, parent_ids.data(), 0,
                       sizeof(int32_t) * parent_ids.size());
    step_io_stage_.set(b_.backend_, sg->tree_sizes, tree_sizes.data(), 0,
                       sizeof(int32_t) * tree_sizes.size());
    if (sg->feat_idxs) {
        step_io_stage_.set(b_.backend_, sg->feat_idxs, step_feat_write_rows_.data(), 0,
                           sizeof(int64_t) * step_feat_write_rows_.size());
    }

    ggml_status st;
    {
        ScopedCudaGraphOverrides graph_scope(
            /*disable_graphs=*/no_graphs, 0,
            /*skip_property_check=*/(!no_graphs && sg->gf && sg->gf->uid != 0));
        // On RDNA4, small_m_qgemm wins at T <= 16 while MMQ beats small_m_qgemm at T > 16.
        const bool smq_on = muse_smq_on && n_tokens >= 9 && n_tokens <= 16;
        if (smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
        st = ggml_backend_graph_compute(b_.backend_, sg->gf);
        if (smq_on) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
    }
    if (st != GGML_STATUS_SUCCESS) {
        result.error = "batched chain verify compute failed";
        result.state_clean = false;
        return false;
    }

    if (sg->argmax_t) {
        step_argmax_.resize((size_t)n_tokens);
        ggml_backend_tensor_get(sg->argmax_t, step_argmax_.data(), 0,
                                sizeof(int32_t) * (size_t)n_tokens);
    }

    // 4. Verify each lane & collect GPU promotion moves across ALL B slots.
    struct LaneOutcome {
        int slot = -1;
        int base_pos = 0;
        int accepted = 1;
        int offered = 0;
        int32_t bonus = -1;
        std::vector<int32_t> tokens;
    };
    std::vector<LaneOutcome> outcomes((size_t)B);
    std::vector<int64_t> f_src, f_dst, s_src, s_dst, feat_src, feat_dst;
    f_src.reserve((size_t)n_tokens); f_dst.reserve((size_t)n_tokens);
    s_src.reserve((size_t)n_tokens); s_dst.reserve((size_t)n_tokens);
    feat_src.reserve((size_t)n_tokens); feat_dst.reserve((size_t)n_tokens);

    BatchSlotManager::StagedAppends staged(
        slots_, staged_decode_scratch_, staged_prefill_scratch_, (size_t)B, 0);

    for (int ts = 0; ts < B; ++ts) {
        const StepInput & in = plan.decode[(size_t)ts];
        const int slot = in.slot;
        BatchSlot & s = slots_.slot(slot);
        const int base_pos = s.cur_pos;
        const int row0 = ts * W;
        const int ei = elig_map[(size_t)ts];

        LaneOutcome & lo = outcomes[(size_t)ts];
        lo.slot = slot;
        lo.base_pos = base_pos;

        if (ei >= 0) {
            const auto & chain = proposals[(size_t)ei];
            lo.offered = W;
            if (s.sampler.needs_logit_processing()) {
                std::vector<int32_t> hist = s.penalty_history();
                static const int min_tokens_floor = []() {
                    const char * e = std::getenv("LUCE_MIN_TOKENS");
                    return e ? std::max(0, std::atoi(e)) : 0;
                }();
                auto walk = sampled_verify_walk_draws(
                    [&](int r_off, const SamplerCfg & cfg,
                        const std::vector<int32_t> & h, std::mt19937_64 & rng) -> int32_t {
                        return sample_device_or_host_row(
                            b_.backend_, sg->logits, row0 + r_off, vocab,
                            cfg, h, rng, step_logits_);
                    },
                    W, chain.data(), s.sampler, hist, s.rng,
                    [&](int32_t tok, int pos_off) {
                        return token_is_eos(tok) &&
                               (s.generated_tokens() + pos_off < min_tokens_floor);
                    });
                if (walk.accepted <= 0) {
                    result.error = "batched sampled verify draw failed";
                    result.state_clean = false;
                    return false;
                }
                lo.accepted = walk.accepted;
                lo.bonus = walk.bonus;
                if (lo.bonus < 0) {
                    lo.bonus = sample_device_or_host_row(
                        b_.backend_, sg->logits, row0 + W - 1, vocab,
                        s.sampler, hist, s.rng, step_logits_);
                    if (lo.bonus < 0) {
                        result.error = "batched sampled bonus draw failed";
                        result.state_clean = false;
                        return false;
                    }
                }
            } else {
                std::vector<int32_t> post((size_t)W);
                if (sg->argmax_t) {
                    for (int c = 0; c < W; ++c) post[(size_t)c] = step_argmax_[(size_t)(row0 + c)];
                } else {
                    const std::vector<int32_t> empty_h;
                    for (int c = 0; c < W; ++c) {
                        post[(size_t)c] = sample_device_or_host_row(
                            b_.backend_, sg->logits, row0 + c, vocab,
                            s.sampler, empty_h, s.rng, step_logits_);
                    }
                }
                static const int min_tokens_floor = []() {
                    const char * e = std::getenv("LUCE_MIN_TOKENS");
                    return e ? std::max(0, std::atoi(e)) : 0;
                }();
                size_t acc = chain_verified_prefix(chain, post.data(), (size_t)W);
                acc = chain_min_tokens_safe_prefix(
                    chain.data(), acc, s.generated_tokens(), min_tokens_floor,
                    [&](int32_t t) { return token_is_eos(t); });
                acc = std::min<size_t>(acc, (size_t)std::max(1, b_.cfg_.device.max_ctx - base_pos));
                lo.accepted = (int)acc;
                lo.bonus = post[acc - 1];
            }
            lo.tokens.assign(chain.begin(), chain.begin() + lo.accepted);
        } else {
            lo.offered = 0;
            lo.accepted = 1;
            lo.tokens = {in.token};
            if (sg->argmax_t) {
                lo.bonus = step_argmax_[(size_t)row0];
            } else {
                auto hist = s.penalty_history();
                hist.push_back(in.token);
                lo.bonus = sample_device_or_host_row(
                    b_.backend_, sg->logits, row0, vocab,
                    s.sampler, hist, s.rng, step_logits_);
            }
            if (lo.bonus < 0 || lo.bonus >= vocab) {
                result.error = "batched AR lane sample failed";
                result.state_clean = false;
                return false;
            }
        }

        // Stage permanent full-layer blocks (shrink burst on tight pool).
        BatchSlotManager::StepAppend app;
        while (lo.accepted >= 1) {
            app = slots_.append_tokens(slot, lo.tokens.data(), lo.accepted);
            if (app.ok) break;
            if (lo.accepted == 1) break;
            --lo.accepted;
            lo.bonus = lo.tokens[(size_t)lo.accepted];
            lo.tokens.resize((size_t)lo.accepted);
        }
        if (!app.ok) {
            result.error = "paged pool exhausted promoting batched chain";
            result.state_clean = true;
            return false;
        }
        staged.decode(slot);
        if (!app.new_blocks.empty()) {
            if (!upload_block_table_delta(slot, app.first_new_block,
                                          app.new_blocks.data(), (int)app.new_blocks.size())) {
                result.error = "batched chain block-table upload failed";
                result.state_clean = true;
                return false;
            }
        }

        for (int k = 0; k < lo.accepted; ++k) {
            f_src.push_back((int64_t)pc.full_tree_scratch_base + (int64_t)slot * pc.tree_scratch_stride + k);
            f_dst.push_back(app.physical_rows[(size_t)k]);
            s_src.push_back((int64_t)pc.swa_tree_scratch_base + (int64_t)slot * pc.tree_scratch_stride + k);
            s_dst.push_back((int64_t)slot * pc.swa_ring_tokens + ((base_pos + k) % pc.swa_ring_tokens));
            feat_src.push_back((int64_t)pc.feat_tree_base + (int64_t)slot * pc.tree_scratch_stride + k);
            feat_dst.push_back((int64_t)slot * pc.feat_cap + ((base_pos + k) % pc.feat_cap));
        }
    }

    // 5. Promote ALL accepted rows across ALL B slots in ONE async GPU call!
    void * stream = ggml_backend_cuda_enter_stream(b_.backend_);
    if (!muse_promote_paged_kv_and_feat_cuda(
            full_planes_, full_plane_rb_, f_src.data(), f_dst.data(),
            swa_planes_, swa_plane_rb_, s_src.data(), s_dst.data(),
            pc.target_feat_all->data, pc.target_feat_all->nb[1],
            feat_src.data(), feat_dst.data(), (int)f_src.size(), stream)) {
        result.error = "batched chain GPU KV promotion failed";
        result.state_clean = false;
        return false;
    }

    staged.commit();
    result.decode.reserve((size_t)B);
    for (int ts = 0; ts < B; ++ts) {
        const LaneOutcome & lo = outcomes[(size_t)ts];
        slots_.commit_step(lo.slot);
        host_kv_lens_[(size_t)lo.slot] = slots_.slot(lo.slot).cur_pos;

        DecodeOutput dout;
        dout.slot = lo.slot;
        dout.token = lo.bonus;
        if (lo.accepted > 1) {
            dout.committed_tokens.assign(lo.tokens.begin() + 1, lo.tokens.begin() + lo.accepted);
        }
        dout.spec_offered = lo.offered;
        dout.spec_accepted = (lo.offered > 0) ? lo.accepted : 0;
        result.decode.push_back(std::move(dout));
    }

    return true;
}

}  // namespace luce::common
