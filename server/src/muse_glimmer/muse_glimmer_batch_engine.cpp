// MuseGlimmerBatchEngine — concurrent paged-attention serving and batched
// DFlash2 speculative decoding for Muse Glimmer 1.5 30B.

#include "muse_glimmer_batch_engine.h"
#include "muse_glimmer_backend.h"
#include "common/cuda_graph_overrides.h"
#include "common/ddtree.h"
#include "common/muse_kv_compact_cuda.h"
#include "common/paged_attention_config.h"
#include "common/sampled_verify.h"
#include "common/sampler.h"
#include "common/step_graph.h"
#include "common/zero_entropy_spec.h"

#include "ggml-cuda.h"
#include "ggml-impl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace luce::common {
namespace {

constexpr float kPreNormEps = 1e-5f;

int muse_paged_kv_bucket(int kv_len, int max_ctx) {
    int b = kv_len <= 256 ? 256
          : (kv_len <= 2048  ? ((kv_len + 255) / 256) * 256
          : (kv_len <= 16384 ? ((kv_len + 1023) / 1024) * 1024
                             : ((kv_len + 2047) / 2048) * 2048));
    return std::max(1, std::min(b, max_ctx));
}

bool muse_paged_weight_stacks(ggml_backend_t backend) {
    static const int force = [] {
        const char * e = std::getenv("LUCE_MUSE_WEIGHT_STACKS");
        return e ? std::atoi(e) : -1;
    }();
    return force >= 0 ? force != 0 : ggml_backend_is_cuda(backend);
}

int muse_min_tokens_floor() {
    static const int floor_val = [] {
        const char * e = std::getenv("LUCE_MIN_TOKENS");
        return e ? std::max(0, std::atoi(e)) : 0;
    }();
    return floor_val;
}

bool muse_smq_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LUCE_MUSE_SMQ_Q4K");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

bool muse_no_graphs() {
    static const bool off = std::getenv("LUCE_MUSE_NO_GRAPHS") != nullptr;
    return off;
}

}  // namespace

struct MuseGlimmerBatchEngine::PagedStepGraph {
    ggml_backend_t backend = nullptr;
    int n_tokens = 0, max_kv_len = 0, gather_rows = 0, tree_width = 0, n_tree_seqs = 0;
    PagedOutMode out_mode = PagedOutMode::None;
    bool capture = false, tree_mode = false, use_stacks = false, use_4way_qkv = false;

    std::vector<uint8_t> arena;
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * inp = nullptr, * positions = nullptr;
    ggml_tensor * full_write_rows = nullptr, * swa_write_rows = nullptr;
    ggml_tensor * active_slots = nullptr, * query_positions = nullptr;
    ggml_tensor * parent_ids = nullptr, * tree_sizes = nullptr;
    ggml_tensor * feat_idxs = nullptr, * gather_idxs = nullptr;
    ggml_tensor * logits = nullptr, * argmax_t = nullptr;

    std::vector<void *> saved_ptrs;
    std::vector<ggml_tensor *> owned_tensors;

    ~PagedStepGraph() {
        retire_cuda_graph_arena(backend, ctx, arena);
        if (ctx) { ggml_free(ctx); ctx = nullptr; }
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
        for (int i = 0; i < n; ++i) saved_ptrs[(size_t)i] = ggml_graph_node(gf, i)->data;
    }

    bool node_ptrs_changed() const {
        if (!gf) return false;
        const int n = ggml_graph_n_nodes(gf);
        if ((int)saved_ptrs.size() != n) return true;
        for (int i = 0; i < n; ++i)
            if (saved_ptrs[(size_t)i] != ggml_graph_node(gf, i)->data) return true;
        return false;
    }
};

MuseGlimmerBatchEngine::MuseGlimmerBatchEngine(
        MuseGlimmerBackend & backend, PagedKvPool & pool, int max_ctx,
        std::vector<PagedKvTensor> offload_tensors, bool target_is_uma)
    : b_(backend), pool_(pool), slots_(pool, max_ctx),
      offload_(slots_, pool, backend.backend_, std::move(offload_tensors)) {
    const int n_slots = slots_.slot_count();
    const auto & pc = b_.paged_cache_;
    max_blocks_per_seq_ = pc.max_blocks_per_seq;
    host_full_bt_.assign((size_t)max_blocks_per_seq_ * (size_t)n_slots, -1);
    host_kv_lens_.assign((size_t)n_slots, 0);
    slot_images_.resize((size_t)n_slots);
    slot_has_images_.assign((size_t)n_slots, 0);
    slot_suffix_.resize((size_t)n_slots);
    slot_draft_kv_.resize((size_t)n_slots);
    gpu_prefix_pins_.resize(ModelBackend::kMaxSlots);
    restored_kv_checkpoint_.assign((size_t)n_slots, -1);
    restored_kv_tokens_.assign((size_t)n_slots, 0);
    restored_kv_generation_.assign((size_t)n_slots, 0);
    slot_feature_valid_from_.assign((size_t)n_slots, 0);
    slot_ze_seed_.assign((size_t)n_slots, 0ULL);

    const int safe_chunk = std::min(std::max(b_.cfg_.chunk, 2048),
                                    std::max(512, pc.swa_ring_tokens - b_.w_.swa_window));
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

    rebuild_kv_planes();

    if (spec_enabled()) {
        (void)init_spec_device_state();
    }
}

MuseGlimmerBatchEngine::~MuseGlimmerBatchEngine() {
    unpin_all_gpu_prefixes();
    release_draft_graphs();
    release_target_graphs();
}

bool MuseGlimmerBatchEngine::init_spec_device_state() {
    const int n_slots = slots_.slot_count();
    for (int s = 0; s < n_slots; ++s) (void)ensure_slot_draft_kv(s);
    int max_dummies = 0;
    for (int k = 1; k <= n_slots; ++k) {
        max_dummies = std::max(max_dummies, chain_draft_bucket_width(k) - k);
    }
    while ((int)dummy_draft_kv_.size() < max_dummies) {
        auto dummy = std::make_unique<DraftKvState>();
        if (!draft_kv_init_batched(*dummy, b_.dw_, b_.draft_backend_, 1)) {
            draft_kv_free(*dummy);
            break;
        }
        dummy_draft_kv_.push_back(std::move(dummy));
    }
    mask_embed_.resize((size_t)b_.w_.n_embd);
    const int32_t mid = b_.dw_.mask_token_id;
    mask_embed_ready_ = b_.w_.embedder.embed(&mid, 1, mask_embed_.data());
    return mask_embed_ready_;
}

void MuseGlimmerBatchEngine::rebuild_kv_planes() {
    full_planes_.clear();
    swa_planes_.clear();
    full_plane_rb_ = 0;
    swa_plane_rb_ = 0;
    const auto & pc = b_.paged_cache_;
    const int n_layer = pc.n_layer;
    const int Hk = b_.w_.n_head_kv > 0 ? b_.w_.n_head_kv : b_.frozen_.n_head_kv;
    for (int il = 0; il < n_layer; ++il) {
        if (il >= (int)pc.k.size() || il >= (int)pc.v.size() || !pc.k[il] || !pc.v[il]) continue;
        const bool is_swa = (il < (int)b_.w_.layers.size())
            ? b_.w_.layers[il].is_swa
            : ((il < (int)b_.frozen_.layer_is_swa.size())
                ? (b_.frozen_.layer_is_swa[(size_t)il] != 0)
                : (il % 4 != 3));
        auto & dst = is_swa ? swa_planes_ : full_planes_;
        (is_swa ? swa_plane_rb_ : full_plane_rb_) = pc.k[il]->nb[1];
        for (int h = 0; h < Hk; ++h) {
            dst.push_back(static_cast<char *>(pc.k[il]->data) + (size_t)h * pc.k[il]->nb[2]);
            dst.push_back(static_cast<char *>(pc.v[il]->data) + (size_t)h * pc.v[il]->nb[2]);
        }
    }
}

bool MuseGlimmerBatchEngine::release_device_state(std::string & error) {
    for (int s = 0; s < slots_.slot_count(); ++s) {
        if (slots_.is_active(s)) {
            error = "muse-glimmer: cannot release device state while concurrent slots are active";
            return false;
        }
    }
    if (b_.backend_) ggml_backend_synchronize(b_.backend_);
    if (b_.draft_backend_ && b_.draft_backend_ != b_.backend_) {
        ggml_backend_synchronize(b_.draft_backend_);
    }
    unpin_all_gpu_prefixes();
    release_target_graphs();
    release_draft_graphs();
    offload_.detach_tensors();
    full_planes_.clear();
    swa_planes_.clear();
    full_plane_rb_ = 0;
    swa_plane_rb_ = 0;
    std::fill(host_kv_lens_.begin(), host_kv_lens_.end(), 0);
    std::fill(host_full_bt_.begin(), host_full_bt_.end(), -1);
    for (int s = 0; s < slots_.slot_count(); ++s) {
        slot_images_[(size_t)s] = SlotImages{};
        slot_has_images_[(size_t)s] = 0;
        slot_suffix_[(size_t)s].reset();
    }
    mask_embed_ready_ = false;
    return true;
}

bool MuseGlimmerBatchEngine::reinstate_device_state(std::string & error) {
    const auto & pc = b_.paged_cache_;
    if (!pc.active) {
        error = "muse-glimmer: paged cache is not active on reinstate";
        return false;
    }
    const int expected_tokens = (int)(pool_.physical_block_count() * pool_.block_size());
    if (pc.pool_tokens != expected_tokens) {
        error = "muse-glimmer: paged pool token count changed on reinstate";
        return false;
    }
    rebuild_kv_planes();
    offload_.rebind_tensors(b_.backend_, b_.build_paged_offload_tensors());
    std::fill(host_kv_lens_.begin(), host_kv_lens_.end(), 0);
    std::fill(host_full_bt_.begin(), host_full_bt_.end(), -1);
    if (spec_enabled()) {
        if (!init_spec_device_state()) {
            error = "muse-glimmer: failed to embed draft mask token on reinstate";
            return false;
        }
    } else if (b_.frozen_.paged_has_spec) {
        error = "muse-glimmer: paged spec decode unavailable on reinstate";
        return false;
    }
    return true;
}

uint64_t MuseGlimmerBatchEngine::draft_kv_device_bytes() const {
    uint64_t total = 0;
    for (const auto & st : slot_draft_kv_) {
        if (st) total += st->device_bytes();
    }
    for (const auto & st : dummy_draft_kv_) {
        if (st) total += st->device_bytes();
    }
    return total;
}

void MuseGlimmerBatchEngine::append_prefix_snapshot_reports(
        std::vector<PrefixSnapshotReport> & out) const {
    // Prefix snapshots now live in MuseGlimmerBackend::snapshots_ and are
    // reported directly by MuseGlimmerBackend::memory_report().
    (void)out;
}

void MuseGlimmerBatchEngine::release_target_graphs() {
    active_graph_ = nullptr;
    paged_graphs_.clear();
    if (shared_alloc_) { ggml_gallocr_free(shared_alloc_); shared_alloc_ = nullptr; }
    step_io_stage_.release();
    dflash2_selector_cache_.release();
}

void MuseGlimmerBatchEngine::release_draft_scratch() {
    batch_draft_graph_cache_.release_all();
    dflash2_selector_cache_.release();
    draft_io_stage_.release();
}

void MuseGlimmerBatchEngine::release_draft_graphs() {
    release_draft_scratch();
    for (auto & st : slot_draft_kv_) { if (st) draft_kv_free(*st); st.reset(); }
    for (auto & st : dummy_draft_kv_) { if (st) draft_kv_free(*st); }
    dummy_draft_kv_.clear();
}

bool MuseGlimmerBatchEngine::spec_enabled() const {
    return !b_.draft_parked_ && b_.dw_.fc && b_.draft_backend_ && b_.draft_backend_ == b_.backend_ &&
           b_.paged_cache_.target_feat_all && b_.paged_cache_.tree_scratch_stride > 0;
}

int MuseGlimmerBatchEngine::solo_tree_budget() const {
    static const int env_b = [] {
        const char * e = std::getenv("LUCE_MUSE_TREE_BUDGET");
        return e ? std::max(1, std::min(31, std::atoi(e))) : 15;
    }();
    return std::min(env_b, std::max(1, b_.paged_cache_.tree_scratch_stride - 1));
}

int MuseGlimmerBatchEngine::batched_chain_width(int n_lanes) const {
    int w = n_lanes <= 1 ? std::min(b_.dw_.block_size, 16) : (n_lanes <= 4 ? 8 : (n_lanes == 5 ? 6 : 4));
    w = std::min({w, b_.dw_.block_size, b_.paged_cache_.tree_scratch_stride});
    if (const char * e = std::getenv("LUCE_MUSE_VERIFY_WIDTH"))
        if (int v = std::atoi(e); v > 0) w = std::min(w, v);
    return std::max(2, w);
}

int MuseGlimmerBatchEngine::max_decode_tokens() const {
    return spec_enabled() ? std::max(1 + solo_tree_budget(), batched_chain_width(2)) : 1;
}

DraftKvState * MuseGlimmerBatchEngine::ensure_slot_draft_kv(int slot) {
    if (!spec_enabled() || slot < 0 || slot >= (int)slot_draft_kv_.size()) return nullptr;
    const auto & pc = b_.paged_cache_;
    if ((size_t)slot >= pc.slot_mirrors.size() || !pc.slot_mirrors[(size_t)slot].target_feat) return nullptr;
    auto & st = slot_draft_kv_[(size_t)slot];
    if (st && st->mem_buf && st->built_for == (const void *)&b_.dw_) return st.get();
    if (st) draft_kv_free(*st);
    st = std::make_unique<DraftKvState>();
    const int cap = dflash_draft_context_cap(pc.slot_mirrors[(size_t)slot].cap, b_.cfg_.draft_ctx_max);
    if (!draft_kv_init_batched(*st, b_.dw_, b_.draft_backend_, cap)) { draft_kv_free(*st); st.reset(); return nullptr; }
    st->built_for = (const void *)&b_.dw_;
    return st.get();
}

void MuseGlimmerBatchEngine::reset_slot_state(int slot) {
    if (slot < 0 || slot >= slots_.slot_count()) return;
    if (slot_draft_kv_[(size_t)slot]) draft_kv_reset(*slot_draft_kv_[(size_t)slot]);
    slot_suffix_[(size_t)slot].reset();
    host_kv_lens_[(size_t)slot] = 0;
    std::fill_n(host_full_bt_.data() + (size_t)slot * (size_t)max_blocks_per_seq_, max_blocks_per_seq_, -1);
    restored_kv_checkpoint_[(size_t)slot] = -1;
    restored_kv_tokens_[(size_t)slot] = 0;
    restored_kv_generation_[(size_t)slot] = 0;
    slot_feature_valid_from_[(size_t)slot] = 0;
    slot_ze_seed_[(size_t)slot] = 0ULL;
    slots_.slot(slot).pending_capture = {};
}

bool MuseGlimmerBatchEngine::upload_block_table(int slot, int first_block, const int32_t * blocks, int count) {
    if (count <= 0) return true;
    if (slot < 0 || slot >= slots_.slot_count() || first_block < 0 || first_block + count > max_blocks_per_seq_)
        return false;
    int32_t * col = host_full_bt_.data() + (size_t)slot * (size_t)max_blocks_per_seq_;
    if (blocks != col + first_block) std::memcpy(col + first_block, blocks, sizeof(int32_t) * (size_t)count);
    const size_t off = ((size_t)slot * (size_t)max_blocks_per_seq_ + (size_t)first_block) * sizeof(int32_t);
    ggml_backend_tensor_set(b_.paged_cache_.full_block_table, col + first_block, off, sizeof(int32_t) * (size_t)count);
    return true;
}

bool MuseGlimmerBatchEngine::embed_tokens_for_slot(int slot, const int32_t * tokens, int first_pos, int count, float * dst) {
    if (!b_.w_.embedder.embed(tokens, count, dst)) return false;
    if (slot >= 0 && slot < (int)slot_has_images_.size() && slot_has_images_[(size_t)slot])
        slot_images_[(size_t)slot].rows.overwrite(dst, first_pos, count, b_.w_.n_embd);
    return true;
}

void MuseGlimmerBatchEngine::set_tree_scratch_row(int row, int slot, int node, int pos) {
    const auto & pc = b_.paged_cache_;
    step_positions_[(size_t)row]       = pos;
    step_full_write_rows_[(size_t)row] = (int64_t)pc.full_tree_scratch_base + (int64_t)slot * pc.tree_scratch_stride + node;
    step_swa_write_rows_[(size_t)row]  = (int64_t)pc.swa_tree_scratch_base  + (int64_t)slot * pc.tree_scratch_stride + node;
    step_feat_write_rows_[(size_t)row] = ((int64_t)pc.feat_tree_base        + (int64_t)slot * pc.tree_scratch_stride + node) * pc.n_capture_layers;
    step_active_slots_[(size_t)row]    = slot;
}

BatchEngine::AdmitResult MuseGlimmerBatchEngine::admit(
        uint64_t request_id, const std::vector<int32_t> & prompt, const SamplerCfg & sampler) {
    return admit_impl(request_id, prompt, sampler, nullptr, nullptr, nullptr);
}

BatchEngine::AdmitResult MuseGlimmerBatchEngine::admit_with_prefix(
        uint64_t request_id, const std::vector<int32_t> & prompt, const SamplerCfg & sampler,
        const PrefixStorePlan & plan) {
    return admit_impl(request_id, prompt, sampler, &plan, nullptr, nullptr);
}

bool MuseGlimmerBatchEngine::supports_images() const { return b_.supports_images(); }

BatchEngine::AdmitResult MuseGlimmerBatchEngine::admit_images(
        uint64_t request_id, const std::vector<int32_t> & prompt, const SamplerCfg & sampler,
        const ImagePromptHandle & images, const PrefixStorePlan * prefix) {
    AdmitResult refused; refused.status = AdmitResult::Status::failed;
    const auto * payload = dynamic_cast<const MuseGlimmerImagePrompt *>(images.get());
    if (!payload || payload->owner != &b_ || !payload->matches(prompt)) {
        refused.error = "image binding does not match this prompt";
        return refused;
    }
    return admit_impl(request_id, prompt, sampler, prefix, payload, &images);
}

// ── L1/L2/L3 Prefix Caching (PagedKvPool pins + host snapshots + disk) ───

bool MuseGlimmerBatchEngine::supports_prefix_store() const {
    return ((b_.paged_cache_.active && b_.paged_cache_.buf != nullptr) ||
            (b_.frozen_.valid && b_.frozen_.paged)) &&
           b_.snap_backend_ != nullptr;
}

int MuseGlimmerBatchEngine::checkpoint_index(PrefixStoreRef ref) const {
    if (!ref.valid() || ref.id > (uint64_t)ModelBackend::kMaxSlots) return -1;
    return static_cast<int>(ref.id - 1);
}

size_t MuseGlimmerBatchEngine::estimate_prefix_store_bytes(int tokens) const {
    if (!supports_prefix_store() || tokens <= 0) return 0;
    const size_t base = b_.snapshot_bytes_estimate(tokens);
    const size_t clamped = static_cast<size_t>(std::min(tokens, max_context()));
    return base ? (base + clamped * sizeof(int32_t)) : 0;
}

size_t MuseGlimmerBatchEngine::estimate_prefix_state_bytes(int tokens) const {
    if (!supports_prefix_store() || tokens <= 0) return 0;
    const size_t base = b_.snapshot_state_bytes_estimate(tokens);
    const size_t clamped = static_cast<size_t>(std::min(tokens, max_context()));
    return base ? (base + clamped * sizeof(int32_t)) : 0;
}

bool MuseGlimmerBatchEngine::prefix_checkpoint_restorable(PrefixStoreRef ref) const {
    const int index = checkpoint_index(ref);
    if (index < 0) return false;
    const MuseGlimmerSnapshot & snap = b_.snapshots_[index];
    return snap.ctx && snap.buf && snap.paged_layout && snap.cur_pos == ref.tokens;
}

void MuseGlimmerBatchEngine::unpin_gpu_prefix(int index) {
    if (index < 0 || static_cast<size_t>(index) >= gpu_prefix_pins_.size()) return;
    GpuPinnedPrefix & pin = gpu_prefix_pins_[static_cast<size_t>(index)];
    if (!pin.blocks.empty()) {
        pool_.unpin_prefix_blocks(pin.blocks);
        pin.blocks.clear();
    }
    pin.tokens = 0;
    pin.last_use = 0;
    pin.snapshot_generation = 0;
}

const MuseGlimmerBatchEngine::GpuPinnedPrefix * MuseGlimmerBatchEngine::live_gpu_prefix(int index) {
    if (index < 0 || static_cast<size_t>(index) >= gpu_prefix_pins_.size()) return nullptr;
    const GpuPinnedPrefix & pin = gpu_prefix_pins_[static_cast<size_t>(index)];
    if (pin.blocks.empty() || pin.tokens <= 0) return nullptr;
    const MuseGlimmerSnapshot & snap = b_.snapshots_[index];
    if (!snap.ctx || !snap.buf || !snap.paged_layout || snap.state_only ||
        pin.snapshot_generation != snap.generation) {
        unpin_gpu_prefix(index);
        return nullptr;
    }
    return &pin;
}

bool MuseGlimmerBatchEngine::pin_gpu_prefix(int index, int slot, int tokens) {
    if (index < 0 || index == ModelBackend::kMaxSlots - 1 ||
        static_cast<size_t>(index) >= gpu_prefix_pins_.size()) {
        return false;  // Never pin disk staging slot 63.
    }
    const MuseGlimmerSnapshot & snap = b_.snapshots_[index];
    if (!snap.ctx || !snap.buf || !snap.paged_layout || snap.state_only) return false;
    unpin_gpu_prefix(index);
    const uint32_t full_blocks = static_cast<uint32_t>(std::max(0, tokens)) / pool_.block_size();
    if (full_blocks == 0) return false;
    GpuPinnedPrefix & pin = gpu_prefix_pins_[static_cast<size_t>(index)];
    if (pool_.pin_prefix_blocks(slots_.slot(slot).handle, full_blocks,
                                pin.blocks) != PagedKvStatus::Ok) {
        return false;
    }
    pin.tokens = tokens;
    pin.last_use = ++gpu_prefix_clock_;
    pin.snapshot_generation = snap.generation;
    return true;
}

void MuseGlimmerBatchEngine::unpin_all_gpu_prefixes() {
    for (size_t i = 0; i < gpu_prefix_pins_.size(); ++i) {
        unpin_gpu_prefix(static_cast<int>(i));
    }
}

bool MuseGlimmerBatchEngine::evict_one_gpu_prefix(int exclude_index) {
    if (pool_.pinned_only_block_count() == 0) return false;
    int victim = -1;
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    int shared_victim = -1;
    uint64_t oldest_shared = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < gpu_prefix_pins_.size(); ++i) {
        if (static_cast<int>(i) == exclude_index) continue;
        const GpuPinnedPrefix & pin = gpu_prefix_pins_[i];
        if (pin.blocks.empty()) continue;
        if (pool_.reclaimable_on_unpin(pin.blocks) > 0) {
            if (victim < 0 || pin.last_use < oldest) {
                oldest = pin.last_use;
                victim = static_cast<int>(i);
            }
        } else if (victim < 0 && pool_.pinned_only_in(pin.blocks) > 0) {
            if (shared_victim < 0 || pin.last_use < oldest_shared) {
                oldest_shared = pin.last_use;
                shared_victim = static_cast<int>(i);
            }
        }
    }
    const int chosen = victim >= 0 ? victim : shared_victim;
    if (chosen < 0) return false;
    unpin_gpu_prefix(chosen);
    return true;
}

bool MuseGlimmerBatchEngine::short_of_blocks(const AdmitResult & result) const {
    if (result.status != AdmitResult::Status::busy) return false;
    bool free_slot = false;
    for (int i = 0; i < slots_.slot_count(); ++i) {
        if (!slots_.is_active(i)) free_slot = true;
        else if (slots_.slot(i).parked()) return false;
    }
    return free_slot;
}

void MuseGlimmerBatchEngine::invalidate_restored_kv_checkpoint(int checkpoint, int also_slot) {
    for (size_t s = 0; s < restored_kv_checkpoint_.size(); ++s) {
        if (restored_kv_checkpoint_[s] == checkpoint || static_cast<int>(s) == also_slot) {
            restored_kv_checkpoint_[s] = -1;
            restored_kv_tokens_[s] = 0;
            restored_kv_generation_[s] = 0;
        }
    }
}

void MuseGlimmerBatchEngine::on_snapshot_changed(int index) {
    unpin_gpu_prefix(index);
    invalidate_restored_kv_checkpoint(index);
}

bool MuseGlimmerBatchEngine::clear_idle_slot(int slot) {
    (void)slot;
    // Idle paged slots hold no per-slot GPU state to clear; warm GPU prefix
    // blocks are pinned per RAM checkpoint and released via RAM clear /
    // discard_prefix_store().
    return false;
}

void MuseGlimmerBatchEngine::append_live_slots(
        std::vector<ModelBackend::MemoryReport::LiveSlot> & out) const {
    const int cap = max_context();
    for (int i = 0; i < slots_.slot_count(); ++i) {
        const bool busy = slots_.is_active(i);
        out.push_back({i, busy, busy ? slots_.slot(i).cur_pos : 0, cap});
    }
}

const MuseGlimmerSnapshot * MuseGlimmerBatchEngine::active_restored_base_snap(
        int slot, int target_tokens) const {
    if (slot < 0 || static_cast<size_t>(slot) >= restored_kv_checkpoint_.size()) return nullptr;
    const int anc = restored_kv_checkpoint_[static_cast<size_t>(slot)];
    const int anc_tok = restored_kv_tokens_[static_cast<size_t>(slot)];
    const uint64_t anc_gen = restored_kv_generation_[static_cast<size_t>(slot)];
    if (anc < 0 || anc >= ModelBackend::kMaxSlots ||
        anc == ModelBackend::kMaxSlots - 1 || anc_tok <= 0 || anc_gen == 0 ||
        anc_tok > target_tokens) {
        return nullptr;
    }
    const MuseGlimmerSnapshot & snap = b_.snapshots_[anc];
    if (!snap.ctx || !snap.buf || !snap.paged_layout || snap.state_only ||
        snap.generation != anc_gen || snap.cur_pos <= 0 || snap.cur_pos > anc_tok) {
        return nullptr;
    }
    return &snap;
}

bool MuseGlimmerBatchEngine::save_paged_snapshot(
        int slot, int cur_pos, const MuseGlimmerSnapshot * base_snap,
        MuseGlimmerSnapshot & out) const {
    free_muse_glimmer_snapshot(out);
    const auto & pc = b_.paged_cache_;
    if (!pc.active || !pc.buf || !b_.snap_backend_ || slot < 0 || slot >= slots_.slot_count() ||
        cur_pos <= 0 || cur_pos > pc.max_ctx) {
        return false;
    }
    const int bs = static_cast<int>(pool_.block_size());
    const int pool_blocks = static_cast<int>(pool_.physical_block_count());
    PagedKvSequenceSnapshot seq;
    if (pool_.sequence(slots_.slot(slot).handle, seq) != PagedKvStatus::Ok) return false;
    const int n_blocks = (cur_pos + bs - 1) / bs;
    if (n_blocks > max_blocks_per_seq_ || static_cast<int>(seq.block_table.size()) < n_blocks) {
        return false;
    }
    for (int lb = 0; lb < n_blocks; ++lb) {
        if (seq.block_table[static_cast<size_t>(lb)] >= static_cast<uint32_t>(pool_blocks)) {
            return false;
        }
    }

    const int n_layer = pc.n_layer;
    const int D = b_.w_.head_dim;
    const int Hk = b_.w_.n_head_kv;
    const int swa_rows = b_.w_.swa_window > 0
        ? std::min({cur_pos, b_.w_.swa_window, pc.swa_ring_tokens})
        : std::min(cur_pos, pc.swa_ring_tokens);

    MuseGlimmerSnapshot tmp;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * static_cast<size_t>(n_layer * 2 + 10) + 4096;
    ip.no_alloc = true;
    tmp.ctx = ggml_init(ip);
    if (!tmp.ctx) return false;
    tmp.k_snap.assign(static_cast<size_t>(n_layer), nullptr);
    tmp.v_snap.assign(static_cast<size_t>(n_layer), nullptr);
    for (int il = 0; il < n_layer; ++il) {
        const bool is_swa = (il < static_cast<int>(b_.w_.layers.size())) ? b_.w_.layers[il].is_swa : (il % 4 != 3);
        const int rows = std::max(1, is_swa ? swa_rows : cur_pos);
        tmp.k_snap[il] = ggml_new_tensor_3d(tmp.ctx, pc.k[il]->type, D, rows, Hk);
        tmp.v_snap[il] = ggml_new_tensor_3d(tmp.ctx, pc.v[il]->type, D, rows, Hk);
        char name[64];
        std::snprintf(name, sizeof(name), "snap_muse_k_%d", il);
        ggml_set_name(tmp.k_snap[il], name);
        std::snprintf(name, sizeof(name), "snap_muse_v_%d", il);
        ggml_set_name(tmp.v_snap[il], name);
    }
    tmp.meta_snap = ggml_new_tensor_1d(tmp.ctx, GGML_TYPE_I32, kMuseSnapMetaElems);
    ggml_set_name(tmp.meta_snap, "snap_muse_meta");
    tmp.buf = ggml_backend_alloc_ctx_tensors(tmp.ctx, b_.snap_backend_);
    if (!tmp.buf) {
        free_muse_glimmer_snapshot(tmp);
        return false;
    }
    ggml_backend_buffer_clear(tmp.buf, 0);

    const bool host_dst = ggml_backend_buffer_is_host(tmp.buf);
    const bool valid_base = host_dst && base_snap && base_snap->ctx && base_snap->buf &&
        base_snap->paged_layout && !base_snap->state_only &&
        ggml_backend_buffer_is_host(base_snap->buf) &&
        base_snap->cur_pos > 0 && base_snap->cur_pos <= cur_pos &&
        static_cast<int>(base_snap->k_snap.size()) == n_layer &&
        static_cast<int>(base_snap->v_snap.size()) == n_layer;

    {
        auto xfer = b_.pinned_xfer_.scope(b_.backend_);
        const int64_t swa_slot_base = static_cast<int64_t>(slot) * pc.swa_ring_tokens;
        const int win_start = cur_pos - swa_rows;
        for (int il = 0; il < n_layer; ++il) {
            const bool is_swa = (il < static_cast<int>(b_.w_.layers.size())) ? b_.w_.layers[il].is_swa : (il % 4 != 3);
            const size_t rb_k = pc.k[il]->nb[1];
            const size_t rb_v = pc.v[il]->nb[1];
            if (is_swa) {
                for (int h = 0; h < Hk; ++h) {
                    const size_t dev_h_k = static_cast<size_t>(h) * pc.k[il]->nb[2];
                    const size_t dev_h_v = static_cast<size_t>(h) * pc.v[il]->nb[2];
                    const size_t dst_h_k = static_cast<size_t>(h) * tmp.k_snap[il]->nb[2];
                    const size_t dst_h_v = static_cast<size_t>(h) * tmp.v_snap[il]->nb[2];
                    int done = 0;
                    while (done < swa_rows) {
                        const int ring_pos = (win_start + done) % pc.swa_ring_tokens;
                        const int seg = std::min(swa_rows - done, pc.swa_ring_tokens - ring_pos);
                        const size_t dev_row = static_cast<size_t>(swa_slot_base + ring_pos);
                        xfer.d2h(pc.k[il], dev_h_k + dev_row * rb_k,
                                 static_cast<uint8_t *>(tmp.k_snap[il]->data) + dst_h_k + static_cast<size_t>(done) * rb_k,
                                 static_cast<size_t>(seg) * rb_k);
                        xfer.d2h(pc.v[il], dev_h_v + dev_row * rb_v,
                                 static_cast<uint8_t *>(tmp.v_snap[il]->data) + dst_h_v + static_cast<size_t>(done) * rb_v,
                                 static_cast<size_t>(seg) * rb_v);
                        done += seg;
                    }
                }
            } else {
                int anc_rows = 0;
                if (valid_base && base_snap->k_snap[il] && base_snap->v_snap[il] &&
                    base_snap->k_snap[il]->type == pc.k[il]->type &&
                    base_snap->v_snap[il]->type == pc.v[il]->type &&
                    base_snap->k_snap[il]->ne[0] == D &&
                    base_snap->k_snap[il]->ne[2] == Hk &&
                    base_snap->k_snap[il]->ne[1] >= base_snap->cur_pos &&
                    base_snap->v_snap[il]->ne[1] >= base_snap->cur_pos) {
                    anc_rows = base_snap->cur_pos;
                    for (int h = 0; h < Hk; ++h) {
                        std::memcpy(
                            static_cast<uint8_t *>(tmp.k_snap[il]->data) + static_cast<size_t>(h) * tmp.k_snap[il]->nb[2],
                            static_cast<const uint8_t *>(base_snap->k_snap[il]->data) + static_cast<size_t>(h) * base_snap->k_snap[il]->nb[2],
                            static_cast<size_t>(anc_rows) * rb_k);
                        std::memcpy(
                            static_cast<uint8_t *>(tmp.v_snap[il]->data) + static_cast<size_t>(h) * tmp.v_snap[il]->nb[2],
                            static_cast<const uint8_t *>(base_snap->v_snap[il]->data) + static_cast<size_t>(h) * base_snap->v_snap[il]->nb[2],
                            static_cast<size_t>(anc_rows) * rb_v);
                    }
                }
                if (anc_rows < cur_pos) {
                    for (int h = 0; h < Hk; ++h) {
                        const size_t dev_h_k = static_cast<size_t>(h) * pc.k[il]->nb[2];
                        const size_t dev_h_v = static_cast<size_t>(h) * pc.v[il]->nb[2];
                        const size_t dst_h_k = static_cast<size_t>(h) * tmp.k_snap[il]->nb[2];
                        const size_t dst_h_v = static_cast<size_t>(h) * tmp.v_snap[il]->nb[2];
                        int pos = anc_rows;
                        while (pos < cur_pos) {
                            const int lb = pos / bs;
                            const int off_in_blk = pos % bs;
                            int prev_phys = static_cast<int>(seq.block_table[static_cast<size_t>(lb)]);
                            const int64_t run_start_row = static_cast<int64_t>(prev_phys) * bs + off_in_blk;
                            int run_rows = std::min(bs - off_in_blk, cur_pos - pos);
                            while (pos + run_rows < cur_pos) {
                                const int next_lb = (pos + run_rows) / bs;
                                if (static_cast<int>(seq.block_table[static_cast<size_t>(next_lb)]) != prev_phys + 1) break;
                                prev_phys = static_cast<int>(seq.block_table[static_cast<size_t>(next_lb)]);
                                run_rows += std::min(bs, cur_pos - (pos + run_rows));
                            }
                            xfer.d2h(pc.k[il], dev_h_k + static_cast<size_t>(run_start_row) * rb_k,
                                     static_cast<uint8_t *>(tmp.k_snap[il]->data) + dst_h_k + static_cast<size_t>(pos) * rb_k,
                                     static_cast<size_t>(run_rows) * rb_k);
                            xfer.d2h(pc.v[il], dev_h_v + static_cast<size_t>(run_start_row) * rb_v,
                                     static_cast<uint8_t *>(tmp.v_snap[il]->data) + dst_h_v + static_cast<size_t>(pos) * rb_v,
                                     static_cast<size_t>(run_rows) * rb_v);
                            pos += run_rows;
                        }
                    }
                }
            }
        }
        xfer.finish();
    }

    write_muse_snap_meta(tmp.meta_snap, cur_pos, swa_rows, /*feat_rows=*/0,
                         /*paged_layout=*/true, /*state_only=*/false);
    tmp.cur_pos = cur_pos;
    tmp.swa_rows = swa_rows;
    tmp.feat_rows = 0;
    tmp.paged_layout = true;
    tmp.state_only = false;
    out = std::move(tmp);
    return true;
}

bool MuseGlimmerBatchEngine::restore_paged_snapshot(
        int slot, const MuseGlimmerSnapshot & snap,
        const MuseGlimmerSnapshot * kv_from,
        uint32_t shared_prefix_blocks) const {
    const auto & pc = b_.paged_cache_;
    if (!pc.active || !pc.buf || !snap.ctx || !snap.buf || !snap.paged_layout ||
        slot < 0 || slot >= slots_.slot_count() || snap.cur_pos <= 0 || snap.cur_pos > pc.max_ctx) {
        return false;
    }
    if (snap.state_only && !kv_from) return false;
    const MuseGlimmerSnapshot & full_src = snap.state_only ? *kv_from : snap;
    if (!full_src.ctx || !full_src.buf || !full_src.paged_layout || full_src.state_only ||
        full_src.cur_pos < snap.cur_pos) {
        return false;
    }

    const int n_layer = pc.n_layer;
    const int D = b_.w_.head_dim;
    const int Hk = b_.w_.n_head_kv;
    const int bs = static_cast<int>(pool_.block_size());
    const int pool_blocks = static_cast<int>(pool_.physical_block_count());
    const int cur_pos = snap.cur_pos;
    const int swa_rows = snap.swa_rows;
    if (static_cast<int>(snap.k_snap.size()) != n_layer ||
        static_cast<int>(snap.v_snap.size()) != n_layer ||
        static_cast<int>(full_src.k_snap.size()) != n_layer ||
        static_cast<int>(full_src.v_snap.size()) != n_layer ||
        swa_rows < 0 || swa_rows > cur_pos || swa_rows > pc.swa_ring_tokens) {
        return false;
    }

    const int32_t * bt = host_full_bt_.data() + static_cast<size_t>(slot) * static_cast<size_t>(max_blocks_per_seq_);
    const int skip_tokens = std::min(cur_pos, static_cast<int>(shared_prefix_blocks * static_cast<uint32_t>(bs)));
    if (skip_tokens < cur_pos) {
        const int first_lb = skip_tokens / bs;
        const int last_lb = (cur_pos - 1) / bs;
        if (last_lb >= max_blocks_per_seq_) return false;
        for (int lb = first_lb; lb <= last_lb; ++lb) {
            if (bt[lb] < 0 || bt[lb] >= pool_blocks) return false;
        }
    }

    for (int il = 0; il < n_layer; ++il) {
        const bool is_swa = (il < static_cast<int>(b_.w_.layers.size())) ? b_.w_.layers[il].is_swa : (il % 4 != 3);
        const MuseGlimmerSnapshot & src = is_swa ? snap : full_src;
        const int need_rows = is_swa ? swa_rows : cur_pos;
        if (!src.k_snap[il] || !src.v_snap[il] ||
            src.k_snap[il]->type != pc.k[il]->type ||
            src.v_snap[il]->type != pc.v[il]->type ||
            src.k_snap[il]->ne[0] != D || src.v_snap[il]->ne[0] != D ||
            src.k_snap[il]->ne[2] != Hk || src.v_snap[il]->ne[2] != Hk ||
            src.k_snap[il]->ne[1] < need_rows || src.v_snap[il]->ne[1] < need_rows) {
            return false;
        }
    }

    {
        auto xfer = b_.pinned_xfer_.scope(b_.backend_);
        const int64_t swa_slot_base = static_cast<int64_t>(slot) * pc.swa_ring_tokens;
        const int win_start = cur_pos - swa_rows;
        for (int il = 0; il < n_layer; ++il) {
            const bool is_swa = (il < static_cast<int>(b_.w_.layers.size())) ? b_.w_.layers[il].is_swa : (il % 4 != 3);
            const size_t rb_k = pc.k[il]->nb[1];
            const size_t rb_v = pc.v[il]->nb[1];
            if (is_swa) {
                for (int h = 0; h < Hk; ++h) {
                    const size_t dev_h_k = static_cast<size_t>(h) * pc.k[il]->nb[2];
                    const size_t dev_h_v = static_cast<size_t>(h) * pc.v[il]->nb[2];
                    const size_t src_h_k = static_cast<size_t>(h) * snap.k_snap[il]->nb[2];
                    const size_t src_h_v = static_cast<size_t>(h) * snap.v_snap[il]->nb[2];
                    int done = 0;
                    while (done < swa_rows) {
                        const int ring_pos = (win_start + done) % pc.swa_ring_tokens;
                        const int seg = std::min(swa_rows - done, pc.swa_ring_tokens - ring_pos);
                        const size_t dev_row = static_cast<size_t>(swa_slot_base + ring_pos);
                        xfer.h2d(pc.k[il], dev_h_k + dev_row * rb_k,
                                 static_cast<const uint8_t *>(snap.k_snap[il]->data) + src_h_k + static_cast<size_t>(done) * rb_k,
                                 static_cast<size_t>(seg) * rb_k);
                        xfer.h2d(pc.v[il], dev_h_v + dev_row * rb_v,
                                 static_cast<const uint8_t *>(snap.v_snap[il]->data) + src_h_v + static_cast<size_t>(done) * rb_v,
                                 static_cast<size_t>(seg) * rb_v);
                        done += seg;
                    }
                }
            } else if (skip_tokens < cur_pos) {
                for (int h = 0; h < Hk; ++h) {
                    const size_t dev_h_k = static_cast<size_t>(h) * pc.k[il]->nb[2];
                    const size_t dev_h_v = static_cast<size_t>(h) * pc.v[il]->nb[2];
                    const size_t src_h_k = static_cast<size_t>(h) * full_src.k_snap[il]->nb[2];
                    const size_t src_h_v = static_cast<size_t>(h) * full_src.v_snap[il]->nb[2];
                    int pos = skip_tokens;
                    while (pos < cur_pos) {
                        const int lb = pos / bs;
                        const int off_in_blk = pos % bs;
                        int prev_phys = bt[lb];
                        const int64_t run_start_row = static_cast<int64_t>(prev_phys) * bs + off_in_blk;
                        int run_rows = std::min(bs - off_in_blk, cur_pos - pos);
                        while (pos + run_rows < cur_pos) {
                            const int next_lb = (pos + run_rows) / bs;
                            if (bt[next_lb] != prev_phys + 1) break;
                            prev_phys = bt[next_lb];
                            run_rows += std::min(bs, cur_pos - (pos + run_rows));
                        }
                        xfer.h2d(pc.k[il], dev_h_k + static_cast<size_t>(run_start_row) * rb_k,
                                 static_cast<const uint8_t *>(full_src.k_snap[il]->data) + src_h_k + static_cast<size_t>(pos) * rb_k,
                                 static_cast<size_t>(run_rows) * rb_k);
                        xfer.h2d(pc.v[il], dev_h_v + static_cast<size_t>(run_start_row) * rb_v,
                                 static_cast<const uint8_t *>(full_src.v_snap[il]->data) + src_h_v + static_cast<size_t>(pos) * rb_v,
                                 static_cast<size_t>(run_rows) * rb_v);
                        pos += run_rows;
                    }
                }
            }
        }
        xfer.finish();
    }
    return true;
}

BatchEngine::AdmitResult MuseGlimmerBatchEngine::admit_impl(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, const PrefixStorePlan * plan,
        const MuseGlimmerImagePrompt * img_payload,
        const ImagePromptHandle * img_handle) {
    if (b_.released_ || !b_.paged_cache_.active) {
        AdmitResult res;
        res.status = AdmitResult::Status::failed;
        res.error = "muse-glimmer: backend is released";
        return res;
    }
    std::vector<int32_t> img_key;
    if (img_payload && img_handle) {
        img_key = img_payload->cache_key(prompt);
    }
    const std::vector<int32_t> & match_tokens = img_payload ? img_key : prompt;
    const bool has_valid_restore = plan && plan->restore.valid();

    auto reset_admitted = [&](int s) {
        slot_images_[(size_t)s] = SlotImages{};
        slot_has_images_[(size_t)s] = 0;
        reset_slot_state(s);
    };

    auto attach_images = [&](int s, int restored_tokens, std::string & err) -> bool {
        if (!img_payload || !img_handle) return true;
        MuseGlimmerImageRows rows;
        if (img_payload->has_image_from(restored_tokens)) {
            if (!b_.encode_images(*img_payload, rows, err, restored_tokens)) {
                return false;
            }
        } else {
            rows.prompt = img_payload;
        }
        SlotImages & si = slot_images_[(size_t)s];
        si.payload = *img_handle;
        si.rows = std::move(rows);
        si.rows.prompt = img_payload;
        si.cache_key = std::move(img_key);
        slot_has_images_[(size_t)s] = 1;
        return true;
    };

    auto admit_cold = [&]() -> AdmitResult {
        AdmitResult res = slots_.admit(request_id, prompt, sampler);
        while (short_of_blocks(res) && evict_one_gpu_prefix()) {
            res = slots_.admit(request_id, prompt, sampler);
        }
        if (res.status == AdmitResult::Status::admitted) {
            reset_admitted(res.slot);
        }
        return res;
    };

    if (!has_valid_restore) {
        AdmitResult res = admit_cold();
        if (res.status != AdmitResult::Status::admitted) return res;
        if (img_payload && img_handle) {
            std::string err = "image encoding failed";
            if (!attach_images(res.slot, 0, err)) {
                retire(res.slot);
                AdmitResult refused;
                refused.status = AdmitResult::Status::failed;
                refused.error = std::move(err);
                return refused;
            }
        }
        if (plan && arm_followup_capture(res.slot, plan->capture, 0)) {
            res.prefix_store.capture = plan->capture;
        }
        return res;
    }

    const int restore_index = checkpoint_index(plan->restore);
    const MuseGlimmerSnapshot * snap =
        restore_index >= 0 ? &b_.snapshots_[restore_index] : nullptr;
    const bool img_restore_ok = !img_payload ||
        (!img_key.empty() && !img_payload->splits_image(plan->restore.tokens));
    const int first_img = img_payload ? img_payload->first_image_begin() : -1;
    // Disk-adopted snapshots carry has_tokens == false; accept them for text
    // requests or image requests whose restore ends before the first image.
    const bool tokens_ok = snap &&
        (snap->has_tokens
            ? (snap->tokens.size() == static_cast<size_t>(plan->restore.tokens) &&
               match_tokens.size() >= static_cast<size_t>(plan->restore.tokens) &&
               std::equal(snap->tokens.begin(), snap->tokens.end(), match_tokens.begin()))
            : (!img_payload || (first_img > 0 && plan->restore.tokens <= first_img)));
    const bool matches = snap && snap->ctx && snap->buf && snap->paged_layout &&
        img_restore_ok &&
        plan->restore.tokens > 0 && plan->restore.tokens < static_cast<int>(prompt.size()) &&
        snap->cur_pos == plan->restore.tokens &&
        tokens_ok;

    int kv_index = -1;
    const MuseGlimmerSnapshot * kv_from = nullptr;
    if (matches && snap->state_only && plan->restore_kv.valid()) {
        kv_index = checkpoint_index(plan->restore_kv);
        if (kv_index >= 0 && kv_index != restore_index) {
            const MuseGlimmerSnapshot & ksnap = b_.snapshots_[kv_index];
            const bool ktokens_ok = ksnap.has_tokens
                ? (ksnap.tokens.size() == static_cast<size_t>(plan->restore_kv.tokens) &&
                   static_cast<size_t>(plan->restore.tokens) <= ksnap.tokens.size() &&
                   match_tokens.size() >= static_cast<size_t>(plan->restore.tokens) &&
                   std::equal(match_tokens.begin(), match_tokens.begin() + plan->restore.tokens,
                              ksnap.tokens.begin()))
                : (!img_payload || (first_img > 0 && plan->restore.tokens <= first_img));
            if (ksnap.ctx && ksnap.buf && ksnap.paged_layout && !ksnap.state_only &&
                ksnap.cur_pos >= plan->restore.tokens &&
                ksnap.cur_pos == plan->restore_kv.tokens &&
                ktokens_ok) {
                kv_from = &ksnap;
            }
        }
    }
    const bool can_restore = matches && (!snap->state_only || kv_from != nullptr);

    int pin_src_idx = -1;
    uint32_t pre_shared_blocks = 0;
    const uint32_t block_sz = pool_.block_size();
    if (can_restore) {
        const uint32_t full_blocks = static_cast<uint32_t>(plan->restore.tokens) / block_sz;
        if (full_blocks > 0) {
            const GpuPinnedPrefix * p = live_gpu_prefix(restore_index);
            if (p && p->tokens == plan->restore.tokens && p->blocks.size() >= full_blocks) {
                pin_src_idx = restore_index;
                pre_shared_blocks = full_blocks;
            }
            if (pin_src_idx < 0 && kv_from && kv_index >= 0) {
                p = live_gpu_prefix(kv_index);
                if (p && p->tokens >= plan->restore.tokens && p->blocks.size() >= full_blocks) {
                    pin_src_idx = kv_index;
                    pre_shared_blocks = full_blocks;
                }
            }
        }
    }

    AdmitResult res = slots_.admit(request_id, prompt, sampler, pre_shared_blocks);
    while (short_of_blocks(res) && evict_one_gpu_prefix(pin_src_idx)) {
        res = slots_.admit(request_id, prompt, sampler, pre_shared_blocks);
    }
    if (short_of_blocks(res) && pin_src_idx >= 0) {
        const uint32_t reclaimable = pool_.reclaimable_on_unpin(
            gpu_prefix_pins_[static_cast<size_t>(pin_src_idx)].blocks);
        if (reclaimable > pre_shared_blocks) {
            unpin_gpu_prefix(pin_src_idx);
            pin_src_idx = -1;
            pre_shared_blocks = 0;
            res = slots_.admit(request_id, prompt, sampler, 0);
        }
    }
    if (res.status != AdmitResult::Status::admitted) return res;

    const int slot = res.slot;
    reset_admitted(slot);

    const auto t0 = std::chrono::steady_clock::now();
    bool restored = false;
    uint32_t shared_blocks_used = 0;
    if (can_restore) {
        BatchSlotManager::PrefillChunk seeded;
        if (pin_src_idx >= 0 && pre_shared_blocks > 0) {
            GpuPinnedPrefix & pin = gpu_prefix_pins_[static_cast<size_t>(pin_src_idx)];
            seeded = slots_.seed_shared_prefix(
                slot, pin.blocks.data(), pre_shared_blocks, plan->restore.tokens);
            if (seeded.ok) {
                shared_blocks_used = pre_shared_blocks;
                pin.last_use = ++gpu_prefix_clock_;
            }
        } else {
            seeded = slots_.seed_restored_prefix(slot, plan->restore.tokens);
        }
        PagedKvSequenceSnapshot seq;
        const bool pool_ok = seeded.ok &&
            pool_.sequence(slots_.slot(slot).handle, seq) == PagedKvStatus::Ok &&
            seq.block_table.size() <= static_cast<size_t>(max_blocks_per_seq_);
        if (pool_ok) {
            int32_t * col = host_full_bt_.data() + static_cast<size_t>(slot) * static_cast<size_t>(max_blocks_per_seq_);
            std::fill_n(col, max_blocks_per_seq_, -1);
            for (size_t i = 0; i < seq.block_table.size(); ++i) {
                col[i] = static_cast<int32_t>(seq.block_table[i]);
            }
            if (upload_block_table(slot, 0, col, max_blocks_per_seq_) &&
                restore_paged_snapshot(slot, *snap, kv_from, shared_blocks_used)) {
                restored = true;
            }
        }
    }
    const uint64_t elapsed_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count());

    if (restored) {
        host_kv_lens_[(size_t)slot] = plan->restore.tokens;
        slot_feature_valid_from_[(size_t)slot] = plan->restore.tokens;
        if (shared_blocks_used == 0 &&
            restore_index != ModelBackend::kMaxSlots - 1 &&
            !snap->state_only) {
            (void)pin_gpu_prefix(restore_index, slot, plan->restore.tokens);
        }
        const int kv_src_idx = (snap->state_only && kv_index >= 0) ? kv_index : restore_index;
        if (kv_src_idx >= 0 && kv_src_idx != ModelBackend::kMaxSlots - 1 &&
            !b_.snapshots_[kv_src_idx].state_only &&
            b_.snapshots_[kv_src_idx].ctx) {
            restored_kv_checkpoint_[(size_t)slot] = kv_src_idx;
            restored_kv_tokens_[(size_t)slot] = plan->restore.tokens;
            restored_kv_generation_[(size_t)slot] = b_.snapshots_[kv_src_idx].generation;
        }
        res.prefix_store.restored = plan->restore;
        const size_t total_blocks =
            (static_cast<size_t>(plan->restore.tokens) + block_sz - 1) / block_sz;
        std::fprintf(stderr,
            "[parallel-pc] muse restored checkpoint=%llu seq_slot=%d tokens=%d "
            "shared_blocks=%u/%zu state_only=%d time_ms=%.1f\n",
            (unsigned long long)plan->restore.id, slot, plan->restore.tokens,
            shared_blocks_used, total_blocks, snap->state_only ? 1 : 0,
            elapsed_us / 1000.0);
    } else {
        if (matches) discard_prefix_store(plan->restore);
        retire(slot);
        res = admit_cold();
        res.prefix_store.invalidated = plan->restore;
    }
    res.prefix_store.restore_attempted = true;
    res.prefix_store.restore_elapsed_us = elapsed_us;
    if (res.status != AdmitResult::Status::admitted) return res;

    const int restored_tokens = res.prefix_store.restored.valid() ? res.prefix_store.restored.tokens : 0;
    if (img_payload && img_handle) {
        std::string err = "image encoding failed";
        if (!attach_images(res.slot, restored_tokens, err)) {
            retire(res.slot);
            AdmitResult refused;
            refused.status = AdmitResult::Status::failed;
            refused.error = std::move(err);
            return refused;
        }
    }
    if (restored && arm_followup_capture(res.slot, plan->capture, plan->restore.tokens)) {
        res.prefix_store.capture = plan->capture;
    }
    return res;
}

bool MuseGlimmerBatchEngine::arm_followup_capture(
        int slot, PrefixCaptureTicket ticket, int restored_tokens) {
    if (slot < 0 || slot >= slots_.slot_count() || !slots_.is_prefilling(slot)) {
        return false;
    }
    const BatchSlot & seq = slots_.slot(slot);
    if (seq.parked()) return false;
    if (slot_has_images_[(size_t)slot]) {
        const auto & si = slot_images_[(size_t)slot];
        if (si.cache_key.empty() ||
            (si.rows.prompt && si.rows.prompt->splits_image(ticket.checkpoint.tokens))) {
            return false;
        }
    }
    if (!ticket.valid() || checkpoint_index(ticket.checkpoint) < 0 ||
        ticket.checkpoint.tokens <= restored_tokens ||
        ticket.checkpoint.tokens <= seq.cur_pos ||
        ticket.checkpoint.tokens > seq.prompt_len) {
        return false;
    }
    slots_.slot(slot).pending_capture = ticket;
    return true;
}

bool MuseGlimmerBatchEngine::slot_committed_history(
        int slot, std::vector<int32_t> & out) const {
    out.clear();
    if (slot < 0 || slot >= slots_.slot_count() || !slots_.is_active(slot)) {
        return false;
    }
    const BatchSlot & seq = slots_.slot(slot);
    if (seq.parked() || !seq.staged_tokens.empty() ||
        seq.cur_pos <= 0 || seq.cur_pos > static_cast<int>(seq.sample_history.size())) {
        return false;
    }
    if (slot_has_images_[(size_t)slot]) {
        const auto & key = slot_images_[(size_t)slot].cache_key;
        if (key.empty() || static_cast<int>(key.size()) > seq.cur_pos) return false;
        out.reserve(static_cast<size_t>(seq.cur_pos));
        out.insert(out.end(), key.begin(), key.end());
        out.insert(out.end(), seq.sample_history.begin() + static_cast<ptrdiff_t>(key.size()),
                   seq.sample_history.begin() + seq.cur_pos);
        return static_cast<int>(out.size()) == seq.cur_pos;
    }
    out.assign(seq.sample_history.begin(),
               seq.sample_history.begin() + seq.cur_pos);
    return true;
}

int MuseGlimmerBatchEngine::slot_prefilled_tokens(int slot) const {
    if (!slots_.is_active(slot)) return 0;
    const BatchSlot & s = slots_.slot(slot);
    if (s.parked() || !s.staged_tokens.empty() ||
        s.cur_pos <= 0 || s.cur_pos >= s.prompt_len ||
        s.cur_pos > static_cast<int>(s.sample_history.size())) return 0;
    if (slot_has_images_[(size_t)slot]) {
        const auto * p = dynamic_cast<const MuseGlimmerImagePrompt *>(
            slot_images_[(size_t)slot].payload.get());
        if (!p || p->splits_image(s.cur_pos)) return 0;
    }
    return s.cur_pos;
}

PrefixStoreEvent MuseGlimmerBatchEngine::capture_slot_prefix(
        int slot, PrefixCaptureTicket ticket) {
    PrefixStoreEvent event;
    event.ticket = ticket;
    event.status = PrefixStoreEvent::Status::failed;
    const int cp_idx = checkpoint_index(ticket.checkpoint);
    const int tokens = ticket.checkpoint.tokens;
    if (!ticket.valid() || cp_idx < 0 || !supports_prefix_store() ||
        slot < 0 || slot >= slots_.slot_count() || !slots_.is_active(slot)) {
        event.error = "invalid prefix capture boundary";
        return event;
    }
    if (slot_has_images_[(size_t)slot] != 0) {
        const auto & si = slot_images_[(size_t)slot];
        if (si.cache_key.empty()) {
            event.error = "image slot missing cache key";
            return event;
        }
        if (si.rows.prompt && si.rows.prompt->splits_image(tokens)) {
            event.error = "cannot capture prefix splitting an image span";
            return event;
        }
    }
    const BatchSlot & seq = slots_.slot(slot);
    if (seq.parked() || !seq.staged_tokens.empty() ||
        seq.cur_pos != tokens || tokens <= 0 ||
        tokens > static_cast<int>(seq.sample_history.size())) {
        event.error = "invalid prefix capture position";
        return event;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const MuseGlimmerSnapshot * base_snap = active_restored_base_snap(slot, tokens);
    if (base_snap == &b_.snapshots_[cp_idx]) base_snap = nullptr;

    MuseGlimmerSnapshot candidate;
    if (!save_paged_snapshot(slot, tokens, base_snap, candidate)) {
        free_muse_glimmer_snapshot(candidate);
        event.elapsed_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count());
        event.error = "prefix checkpoint could not be saved";
        return event;
    }
    std::vector<int32_t> history;
    try {
        if (slot_has_images_[(size_t)slot] != 0) {
            const auto & key = slot_images_[(size_t)slot].cache_key;
            const size_t prefix_len = std::min<size_t>(static_cast<size_t>(tokens), key.size());
            history.reserve(static_cast<size_t>(tokens));
            history.insert(history.end(), key.begin(), key.begin() + static_cast<ptrdiff_t>(prefix_len));
            if (static_cast<size_t>(tokens) > prefix_len) {
                history.insert(history.end(),
                               seq.sample_history.begin() + static_cast<ptrdiff_t>(prefix_len),
                               seq.sample_history.begin() + tokens);
            }
        } else {
            history.assign(seq.sample_history.begin(), seq.sample_history.begin() + tokens);
        }
        history.shrink_to_fit();
    } catch (const std::bad_alloc &) {
        free_muse_glimmer_snapshot(candidate);
        event.error = "prefix checkpoint out of memory";
        return event;
    }

    candidate.tokens = std::move(history);
    candidate.has_tokens = !candidate.tokens.empty();
    candidate.generation = ++b_.next_snap_gen_;

    // Transactional swap: preserve displaced payload for disk eviction.
    free_muse_glimmer_snapshot(b_.displaced_snapshots_[cp_idx]);
    std::swap(candidate, b_.snapshots_[cp_idx]);
    if (candidate.ctx) {
        std::swap(candidate, b_.displaced_snapshots_[cp_idx]);
    }
    free_muse_glimmer_snapshot(candidate);

    on_snapshot_changed(cp_idx);
    (void)pin_gpu_prefix(cp_idx, slot, tokens);
    if (cp_idx != ModelBackend::kMaxSlots - 1) {
        restored_kv_checkpoint_[(size_t)slot] = cp_idx;
        restored_kv_tokens_[(size_t)slot] = tokens;
        restored_kv_generation_[(size_t)slot] = b_.snapshots_[cp_idx].generation;
    }

    event.status = PrefixStoreEvent::Status::saved;
    event.elapsed_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count());
    event.bytes = (b_.snapshots_[cp_idx].buf
        ? ggml_backend_buffer_get_size(b_.snapshots_[cp_idx].buf) : 0) +
        b_.snapshots_[cp_idx].tokens.capacity() * sizeof(int32_t);
    std::fprintf(stderr,
        "[parallel-pc] muse saved checkpoint=%llu seq_slot=%d tokens=%d bytes=%zu time_ms=%.1f\n",
        (unsigned long long)ticket.checkpoint.id, slot, tokens, event.bytes,
        event.elapsed_us / 1000.0);
    return event;
}

bool MuseGlimmerBatchEngine::drop_prefix_kv(PrefixStoreRef ref) {
    const int index = checkpoint_index(ref);
    if (index < 0) return false;
    const MuseGlimmerSnapshot & snap = b_.snapshots_[index];
    if (!snap.ctx || !snap.buf || !snap.paged_layout || snap.state_only ||
        snap.cur_pos != ref.tokens) {
        return false;
    }
    return b_.snapshot_drop_kv(index);
}

void MuseGlimmerBatchEngine::discard_prefix_store(PrefixStoreRef ref) {
    const int index = checkpoint_index(ref);
    if (index < 0) return;
    const MuseGlimmerSnapshot & snap = b_.snapshots_[index];
    if (snap.ctx && snap.cur_pos != ref.tokens) return;
    on_snapshot_changed(index);
    if (snap.ctx && snap.cur_pos == ref.tokens) {
        free_muse_glimmer_snapshot(b_.snapshots_[index]);
    }
}

StepPlanLimits MuseGlimmerBatchEngine::step_plan_limits(int decode_rows) const {
    int active_prefills = 0;
    for (int s = 0; s < slots_.slot_count(); ++s) if (slots_.is_prefilling(s)) ++active_prefills;
    return plan_dense_step_limits(limits_cfg_, decode_rows,
                                  slots_.has_prefill_prompt_at_least(limits_cfg_.long_prefill_threshold),
                                  active_prefills);
}

bool MuseGlimmerBatchEngine::reserve_decode(const StepPlan & plan) {
    const StepPlanLimits limits = step_plan_limits((int)plan.decode.size());
    const bool pure_decode = plan.prefills.empty() && spec_enabled();
    int n_elig = 0;
    if (pure_decode) {
        for (const StepInput & in : plan.decode)
            if (in.slot >= 0 && in.slot < slots_.slot_count() && in.allow_speculation &&
                chain_sampler_spec_capable(slots_.slot(in.slot).sampler, sampled_verify_on_)) ++n_elig;
    }
    const int spec_w = (n_elig == 1 && plan.decode.size() == 1)
        ? (1 + solo_tree_budget()) : (n_elig >= 1 ? batched_chain_width(n_elig) : 1);
    if (!build_decode_reserve_growth(plan, slots_, limits, b_.w_.n_vocab, step_scratch_,
            [&](size_t, const StepInput & in) {
                return (pure_decode && in.allow_speculation &&
                        chain_sampler_spec_capable(slots_.slot(in.slot).sampler, sampled_verify_on_))
                    ? spec_w : 1;
            })) return false;
    bool ok = slots_.reserve_decode(step_scratch_.reserve_growth);
    while (!ok && evict_one_gpu_prefix()) {
        ok = slots_.reserve_decode(step_scratch_.reserve_growth);
    }
    return ok;
}

bool MuseGlimmerBatchEngine::offload_kv(int slot, size_t bytes, std::string & error) {
    return offload_.suspend(slot, bytes, error);
}

bool MuseGlimmerBatchEngine::restore_kv(int slot, std::string & error) {
    error.clear();
    if (slot < 0 || slot >= slots_.slot_count()) { error = "invalid slot for restore_kv"; return false; }
    if (slots_.slot(slot).recomputing()) {
        bool ok = slots_.resume_recompute(slot);
        while (!ok && evict_one_gpu_prefix()) {
            ok = slots_.resume_recompute(slot);
        }
        if (!ok) return false;
        reset_slot_state(slot);
        return true;
    }
    std::vector<int32_t> blocks;
    bool ok = offload_.restore(slot, blocks, error);
    while (!ok && error.empty() && evict_one_gpu_prefix()) {
        ok = offload_.restore(slot, blocks, error);
    }
    if (!ok) return false;
    int32_t * col = host_full_bt_.data() + (size_t)slot * (size_t)max_blocks_per_seq_;
    std::fill_n(col, max_blocks_per_seq_, -1);
    const int n = std::min((int)blocks.size(), max_blocks_per_seq_);
    for (int i = 0; i < n; ++i) col[i] = blocks[(size_t)i];
    if (!upload_block_table(slot, 0, col, max_blocks_per_seq_)) {
        error = "failed to upload restored block table";
        return false;
    }
    host_kv_lens_[(size_t)slot] = slots_.slot(slot).cur_pos;
    return true;
}

bool MuseGlimmerBatchEngine::evict_kv(int slot, int32_t pending_token, std::string & error) {
    error.clear();
    if (slot < 0 || slot >= slots_.slot_count()) { error = "invalid slot for evict_kv"; return false; }
    if (!kv_recomputable(slot)) { error = "slot with images cannot be evicted for recompute"; return false; }
    offload_.discard(slot);
    if (!slots_.evict_for_recompute(slot, pending_token)) { error = "evict_for_recompute failed"; return false; }
    reset_slot_state(slot);
    return true;
}

bool MuseGlimmerBatchEngine::kv_recomputable(int slot) const {
    return slot >= 0 && slot < (int)slot_has_images_.size() && slot_has_images_[(size_t)slot] == 0;
}

void MuseGlimmerBatchEngine::retire(int slot) {
    if (slot < 0 || slot >= slots_.slot_count()) return;
    offload_.discard(slot);
    slots_.retire(slot);
    slot_images_[(size_t)slot] = SlotImages{};
    slot_has_images_[(size_t)slot] = 0;
    reset_slot_state(slot);
}

bool MuseGlimmerBatchEngine::token_is_eos(int32_t token) const {
    return token == b_.w_.eos_id || token == b_.w_.eot_id;
}

// ── Paged target graph builder & LRU cache ──────────────────────────────

MuseGlimmerBatchEngine::PagedStepGraph * MuseGlimmerBatchEngine::acquire_paged_graph(
        int n_tokens, int max_kv_len, int gather_rows, PagedOutMode out_mode,
        bool capture, bool tree_mode, int tree_width, int n_tree_seqs) {
    const auto & w = b_.w_;
    const auto & pc = b_.paged_cache_;
    const bool norm_unfused = !b_.norm_fuse_;
    const bool use_stacks = muse_paged_weight_stacks(b_.backend_);
    static const bool env_qkv_4way = [] { const char * e = std::getenv("LUCE_MUSE_QKV_4WAY"); return e ? std::atoi(e) != 0 : true; }();
    static const int capture_shift = [] { const char * s = std::getenv("LUCE_MUSE_CAPTURE_SHIFT"); return s ? std::atoi(s) : -1; }();
    static const bool reverse_capture = std::getenv("LUCE_MUSE_CAPTURE_REVERSE") != nullptr;

    const int launch_kv = muse_paged_kv_bucket(max_kv_len, pc.max_ctx);
    const bool want_capture = capture && pc.target_feat_all && pc.n_capture_layers > 0;

    PagedStepGraph * sg = nullptr;
    for (size_t i = 0; i < paged_graphs_.size(); ++i) {
        if (paged_graphs_[i]->matches(n_tokens, launch_kv, gather_rows, out_mode, want_capture,
                                      tree_mode, tree_width, n_tree_seqs, use_stacks, env_qkv_4way)) {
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
        built->backend = b_.backend_; built->n_tokens = n_tokens; built->max_kv_len = launch_kv;
        built->gather_rows = gather_rows; built->out_mode = out_mode; built->capture = want_capture;
        built->tree_mode = tree_mode; built->tree_width = tree_width; built->n_tree_seqs = n_tree_seqs;
        built->use_stacks = use_stacks; built->use_4way_qkv = env_qkv_4way;

        const int hidden = w.n_embd, H = w.n_head, D = w.head_dim;
        const int n_cap = pc.n_capture_layers;
        const size_t cap_nodes = want_capture ? (size_t)n_cap * 16 : 0;
        const size_t graph_nodes = 9216 + cap_nodes;
        built->arena.resize(ggml_tensor_overhead() * (16384 + cap_nodes) +
                            ggml_graph_overhead_custom(graph_nodes, false) + 65536);
        ggml_context * ctx = ggml_init({built->arena.size(), built->arena.data(), true});
        if (!ctx) return nullptr;
        built->ctx = ctx;
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, graph_nodes, false);
        built->gf = gf;

        auto make_in = [&](ggml_tensor * t, const char * nm) { ggml_set_name(t, nm); ggml_set_input(t); return t; };
        built->inp             = make_in(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_tokens), "paged_inp");
        built->positions       = make_in(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens), "paged_pos");
        built->full_write_rows = make_in(ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens), "paged_full_wrows");
        built->swa_write_rows  = make_in(ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens), "paged_swa_wrows");
        built->active_slots    = make_in(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens), "paged_active_slots");
        if (tree_mode) {
            built->parent_ids = make_in(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, tree_width, n_tree_seqs), "paged_parent_ids");
            built->tree_sizes = make_in(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tree_seqs), "paged_tree_sizes");
        } else {
            built->query_positions = make_in(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens), "paged_qpos");
        }
        if (want_capture) built->feat_idxs = make_in(ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens), "paged_feat_idxs");
        if (out_mode == PagedOutMode::GatherArgmax || out_mode == PagedOutMode::GatherLogits)
            built->gather_idxs = make_in(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, gather_rows), "paged_gather_idxs");

        const float kq_scale = 1.0f / std::sqrt((float)D);
        // Muse Glimmer normalizes token embeddings before layer 0.
        ggml_tensor * cur = ggml_rms_norm(ctx, built->inp, kPreNormEps);

        for (int il = 0; il < w.n_layer; ++il) {
            const auto & L = w.layers[il];
            if (want_capture && built->feat_idxs) {
                for (int k = 0; k < n_cap; ++k) {
                    if (pc.capture_layer_ids[(size_t)k] + capture_shift != il) continue;
                    const int fslot = reverse_capture ? (n_cap - 1 - k) : k;
                    mg_append_feature_capture(ctx, gf, pc.target_feat_all, pc.target_feat_all->ne[1],
                                              n_cap, fslot, ggml_reshape_2d(ctx, cur, hidden, n_tokens),
                                              built->feat_idxs, hidden);
                    break;
                }
            }

            MuseQkvProj p = mg_project_qkv_gate(ctx, b_.backend_, w, L, cur, built->positions,
                                                n_tokens, use_stacks, env_qkv_4way, norm_unfused);
            ggml_tensor * K_T = ggml_cont(ctx, ggml_permute(ctx, p.K, 0, 2, 1, 3));
            ggml_tensor * V_T = ggml_cont(ctx, ggml_permute(ctx, p.V, 0, 2, 1, 3));
            ggml_tensor * wrows = L.is_swa ? built->swa_write_rows : built->full_write_rows;
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, pc.k[il], K_T, wrows));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, pc.v[il], V_T, wrows));

            ggml_tensor * Qfa = ggml_permute(ctx, p.Q, 0, 2, 1, 3);
            ggml_tensor * bt = L.is_swa ? pc.swa_block_table : pc.full_block_table;
            ggml_tensor * attn = tree_mode
                ? ggml_paged_attn_ext_tree(ctx, Qfa, pc.k[il], pc.v[il], bt, pc.kv_seq_lens,
                                           built->active_slots, nullptr, kq_scale, PAGED_BLOCK_SIZE, launch_kv,
                                           built->parent_ids, built->tree_sizes,
                                           L.is_swa ? pc.swa_tree_scratch_base : pc.full_tree_scratch_base,
                                           pc.tree_scratch_stride)
                : ggml_paged_attn_ext(ctx, Qfa, pc.k[il], pc.v[il], bt, pc.kv_seq_lens,
                                      built->active_slots, built->query_positions,
                                      kq_scale, PAGED_BLOCK_SIZE, launch_kv);
            if (L.is_swa) ggml_paged_attn_set_swa_window(attn, w.swa_window);
            if (n_tokens > 1) attn = ggml_cont(ctx, ggml_permute(ctx, attn, 0, 2, 1, 3));
            cur = mg_finish_attn_and_ffn(ctx, b_.backend_, w, L, cur,
                                         ggml_reshape_2d(ctx, attn, (int64_t)H * D, n_tokens),
                                         p.gate, n_tokens, use_stacks, norm_unfused);
        }

        if (out_mode != PagedOutMode::None) {
            ggml_tensor * out_h = built->gather_idxs ? ggml_get_rows(ctx, cur, built->gather_idxs) : cur;
            const bool is_argmax = (out_mode == PagedOutMode::AllArgmax || out_mode == PagedOutMode::GatherArgmax);
            mg_build_lm_head(ctx, gf, w, out_h, norm_unfused, is_argmax, built->logits, built->argmax_t);
        }

        if (!shared_alloc_) shared_alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(b_.backend_));
        if (!shared_alloc_) return nullptr;
        collect_graph_owned_tensors(gf, built->owned_tensors);
        if (!rebind_shared_graph(shared_alloc_, gf, built->owned_tensors)) { active_graph_ = nullptr; return nullptr; }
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
        bool changed = false;
        if (!rebind_shared_graph(shared_alloc_, sg->gf, sg->owned_tensors, &changed)) { active_graph_ = nullptr; return nullptr; }
        if (changed || sg->node_ptrs_changed()) { sg->gf->uid = ggml_graph_next_uid(); sg->snapshot_node_ptrs(); }
        active_graph_ = sg;
    }
    return sg;
}

bool MuseGlimmerBatchEngine::compute_paged_graph(
        PagedStepGraph * sg, int n_tokens, int smq_max_tokens,
        const int32_t * parent_ids, size_t n_parent_ids,
        const int32_t * tree_sizes, size_t n_tree_sizes) {
    ggml_backend_tensor_set(b_.paged_cache_.kv_seq_lens, host_kv_lens_.data(), 0,
                            sizeof(int32_t) * host_kv_lens_.size());
    const size_t need = sizeof(float) * step_embeds_.size()
                      + sizeof(int32_t) * (step_positions_.size() + step_active_slots_.size() +
                                           step_query_positions_.size() + step_gather_rows_.size() +
                                           n_parent_ids + n_tree_sizes)
                      + sizeof(int64_t) * (step_full_write_rows_.size() + step_swa_write_rows_.size() +
                                           step_feat_write_rows_.size()) + 4096;
    step_io_stage_.reserve(b_.backend_, need);
    step_io_stage_.reset();
    step_io_stage_.set(b_.backend_, sg->inp, step_embeds_.data(), 0, sizeof(float) * step_embeds_.size());
    step_io_stage_.set(b_.backend_, sg->positions, step_positions_.data(), 0, sizeof(int32_t) * step_positions_.size());
    step_io_stage_.set(b_.backend_, sg->full_write_rows, step_full_write_rows_.data(), 0, sizeof(int64_t) * step_full_write_rows_.size());
    step_io_stage_.set(b_.backend_, sg->swa_write_rows, step_swa_write_rows_.data(), 0, sizeof(int64_t) * step_swa_write_rows_.size());
    step_io_stage_.set(b_.backend_, sg->active_slots, step_active_slots_.data(), 0, sizeof(int32_t) * step_active_slots_.size());
    if (sg->query_positions) step_io_stage_.set(b_.backend_, sg->query_positions, step_query_positions_.data(), 0, sizeof(int32_t) * step_query_positions_.size());
    if (sg->parent_ids && parent_ids) step_io_stage_.set(b_.backend_, sg->parent_ids, parent_ids, 0, sizeof(int32_t) * n_parent_ids);
    if (sg->tree_sizes && tree_sizes) step_io_stage_.set(b_.backend_, sg->tree_sizes, tree_sizes, 0, sizeof(int32_t) * n_tree_sizes);
    if (sg->feat_idxs) step_io_stage_.set(b_.backend_, sg->feat_idxs, step_feat_write_rows_.data(), 0, sizeof(int64_t) * step_feat_write_rows_.size());
    if (sg->gather_idxs && !step_gather_rows_.empty())
        step_io_stage_.set(b_.backend_, sg->gather_idxs, step_gather_rows_.data(), 0, sizeof(int32_t) * step_gather_rows_.size());

    const bool ng = muse_no_graphs();
    const bool smq = muse_smq_enabled() && n_tokens >= 9 && n_tokens <= smq_max_tokens;
    ggml_status st;
    {
        ScopedCudaGraphOverrides scope(ng, 0, !ng && sg->gf && sg->gf->uid != 0);
        if (smq) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
        st = ggml_backend_graph_compute(b_.backend_, sg->gf);
        if (smq) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
    }
    if (st != GGML_STATUS_SUCCESS) return false;
    if (sg->argmax_t) {
        step_argmax_.resize((size_t)sg->argmax_t->ne[0]);
        ggml_backend_tensor_get(sg->argmax_t, step_argmax_.data(), 0, sizeof(int32_t) * step_argmax_.size());
    }
    return true;
}

bool MuseGlimmerBatchEngine::promote_accepted_kv(
        const std::vector<int64_t> & f_src, const std::vector<int64_t> & f_dst,
        const std::vector<int64_t> & s_src, const std::vector<int64_t> & s_dst,
        const std::vector<int64_t> & feat_src, const std::vector<int64_t> & feat_dst) {
    if (f_src.empty()) return true;
    void * stream = ggml_backend_cuda_enter_stream(b_.backend_);
    return muse_promote_paged_kv_and_feat_cuda(
        full_planes_, full_plane_rb_, f_src.data(), f_dst.data(),
        swa_planes_, swa_plane_rb_, s_src.data(), s_dst.data(),
        b_.paged_cache_.target_feat_all->data, b_.paged_cache_.target_feat_all->nb[1],
        feat_src.data(), feat_dst.data(), (int)f_src.size(), stream);
}

// ── Step entry point ────────────────────────────────────────────────────

BatchEngine::StepResult MuseGlimmerBatchEngine::step(const StepPlan & plan) {
    StepResult result;
    if (b_.released_ || !b_.paged_cache_.active) {
        result.error = "muse-glimmer: backend is released";
        result.state_clean = true;
        return result;
    }
    int planned_prefill = 0;
    if (const char * err = validate_step_plan(plan, slots_, step_plan_limits((int)plan.decode.size()),
                                              b_.w_.n_vocab, step_scratch_, &planned_prefill)) {
        result.error = err; result.state_clean = true; return result;
    }
    if (plan.decode.empty() && plan.prefills.empty()) return result;

    if (plan.prefills.empty() && !plan.decode.empty() && spec_enabled()) {
        static const bool tree_on = [] { const char * e = std::getenv("LUCE_MUSE_TREE"); return !(e && e[0] == '0' && e[1] == '\0'); }();
        const bool ok = (plan.decode.size() == 1 && tree_on)
            ? run_solo_tree_step(plan.decode[0], result)
            : run_batched_chain_step(plan, result);
        if (ok) return result;
        if (!result.error.empty() && !result.state_clean) return result;
        result = StepResult{};
    }
    run_ragged_step(plan, result);
    return result;
}

// ── Ragged prefill + AR decode ──────────────────────────────────────────

bool MuseGlimmerBatchEngine::run_ragged_step(const StepPlan & plan, StepResult & result) {
    const auto & pc = b_.paged_cache_;
    const int hidden = b_.w_.n_embd, vocab = b_.w_.n_vocab, n_cap = pc.n_capture_layers;
    const bool want_capture = spec_enabled();
    auto restore_lens = [&]() { for (int s = 0; s < slots_.slot_count(); ++s) host_kv_lens_[(size_t)s] = slots_.slot(s).cur_pos; };

    struct PrefillEntry { int slot, pos0, chunk, gather_idx; bool commit; PrefixCaptureTicket capture; };
    struct DecodeEntry  { int slot, gather_idx; };
    std::vector<PrefillEntry> prefills;
    std::vector<DecodeEntry> decodes;
    BatchSlotManager::StagedAppends staged(slots_, staged_decode_scratch_, staged_prefill_scratch_,
                                           plan.decode.size(), plan.prefills.size());

    int total_prefill = 0;
    for (const PrefillSlice & ps : plan.prefills) {
        const BatchSlot & s = slots_.slot(ps.slot);
        int remaining = s.prompt_len - s.cur_pos;
        if (s.pending_capture.valid() &&
            s.pending_capture.checkpoint.tokens > s.cur_pos &&
            s.pending_capture.checkpoint.tokens - s.cur_pos < remaining) {
            remaining = s.pending_capture.checkpoint.tokens - s.cur_pos;
        }
        const int chunk = std::min(ps.max_tokens, remaining);
        if (chunk <= 0) { result.error = "prefill slice has zero remaining tokens"; result.state_clean = true; return false; }
        const PrefixCaptureTicket cap =
            (s.pending_capture.valid() && s.cur_pos + chunk == s.pending_capture.checkpoint.tokens)
                ? s.pending_capture : PrefixCaptureTicket{};
        prefills.push_back({ps.slot, s.cur_pos, chunk, -1, s.cur_pos + chunk == s.prompt_len, cap});
        total_prefill += chunk;
    }

    const int n_decode = (int)plan.decode.size();
    const int n_tokens = total_prefill + ((n_decode > 0 && total_prefill == 0) ? chain_decode_bucket_width(n_decode) : n_decode);

    step_embeds_.assign((size_t)n_tokens * (size_t)hidden, 0.0f);
    step_positions_.assign((size_t)n_tokens, 0);
    step_full_write_rows_.assign((size_t)n_tokens, pc.full_scratch_row);
    step_swa_write_rows_.assign((size_t)n_tokens, pc.swa_scratch_row);
    step_feat_write_rows_.assign((size_t)n_tokens, (int64_t)pc.feat_scratch_row * std::max(1, n_cap));
    step_active_slots_.assign((size_t)n_tokens, -1);
    step_query_positions_.assign((size_t)n_tokens, -1);
    step_gather_rows_.clear();

    const std::vector<int32_t> orig_kv_lens = host_kv_lens_;
    int row = 0, max_kv_len = 1;
    bool any_sampled = false;
    auto fail_clean = [&](const char * msg) {
        host_kv_lens_ = orig_kv_lens;
        result.error = msg;
        result.state_clean = true;
        return false;
    };

    for (PrefillEntry & pe : prefills) {
        int first_blk = -1;
        bool app_ok = slots_.append_prefill_into(pe.slot, pe.chunk, prefill_rows_scratch_, prefill_blocks_scratch_, first_blk);
        while (!app_ok && evict_one_gpu_prefix())
            app_ok = slots_.append_prefill_into(pe.slot, pe.chunk, prefill_rows_scratch_, prefill_blocks_scratch_, first_blk);
        if (!app_ok)
            return fail_clean("paged KV prefill append failed");
        staged.prefill(pe.slot, pe.chunk);
        if (!prefill_blocks_scratch_.empty() &&
            !upload_block_table(pe.slot, first_blk, prefill_blocks_scratch_.data(), (int)prefill_blocks_scratch_.size()))
            return fail_clean("full block-table delta upload failed");
        const BatchSlot & s = slots_.slot(pe.slot);
        if (!embed_tokens_for_slot(pe.slot, s.sample_history.data() + pe.pos0, pe.pos0, pe.chunk,
                                   step_embeds_.data() + (size_t)row * (size_t)hidden))
            return fail_clean("prefill token embedding failed");
        for (int i = 0; i < pe.chunk; ++i) {
            const int pos = pe.pos0 + i;
            step_positions_[(size_t)(row + i)] = pos;
            step_full_write_rows_[(size_t)(row + i)] = prefill_rows_scratch_[(size_t)i];
            step_swa_write_rows_[(size_t)(row + i)]  = (int64_t)pe.slot * pc.swa_ring_tokens + (pos % pc.swa_ring_tokens);
            if (want_capture) step_feat_write_rows_[(size_t)(row + i)] = ((int64_t)pe.slot * pc.feat_cap + (pos % pc.feat_cap)) * n_cap;
            step_active_slots_[(size_t)(row + i)] = pe.slot;
            step_query_positions_[(size_t)(row + i)] = pos;
        }
        host_kv_lens_[(size_t)pe.slot] = pe.pos0 + pe.chunk;
        max_kv_len = std::max(max_kv_len, pe.pos0 + pe.chunk);
        if (pe.commit) {
            pe.gather_idx = (int)step_gather_rows_.size();
            step_gather_rows_.push_back(row + pe.chunk - 1);
            if (s.sampler.needs_logit_processing()) any_sampled = true;
        }
        row += pe.chunk;
    }

    for (const StepInput & in : plan.decode) {
        auto app = slots_.append_token(in.slot, in.token);
        while (!app.ok && app.busy && evict_one_gpu_prefix()) {
            app = slots_.append_token(in.slot, in.token);
        }
        if (!app.ok) return fail_clean(app.busy ? "paged KV pool exhausted during decode" : "decode token append failed");
        staged.decode(in.slot);
        if (app.new_block >= 0 && !upload_block_table(in.slot, app.new_block_index, &app.new_block, 1))
            return fail_clean("decode block-table delta upload failed");
        if (!embed_tokens_for_slot(in.slot, &in.token, app.position, 1, step_embeds_.data() + (size_t)row * (size_t)hidden))
            return fail_clean("decode token embedding failed");
        step_positions_[(size_t)row] = app.position;
        step_full_write_rows_[(size_t)row] = app.physical_row;
        step_swa_write_rows_[(size_t)row]  = (int64_t)in.slot * pc.swa_ring_tokens + (app.position % pc.swa_ring_tokens);
        if (want_capture) step_feat_write_rows_[(size_t)row] = ((int64_t)in.slot * pc.feat_cap + (app.position % pc.feat_cap)) * n_cap;
        step_active_slots_[(size_t)row] = in.slot;
        step_query_positions_[(size_t)row] = app.position;
        host_kv_lens_[(size_t)in.slot] = app.position + 1;
        max_kv_len = std::max(max_kv_len, app.position + 1);
        decodes.push_back({in.slot, (int)step_gather_rows_.size()});
        step_gather_rows_.push_back(row);
        if (slots_.slot(in.slot).sampler.needs_logit_processing()) any_sampled = true;
        ++row;
    }

    const int n_out = (int)step_gather_rows_.size();
    const bool direct_all = (total_prefill == 0 && n_decode > 0);
    PagedOutMode out_mode = n_out == 0 ? PagedOutMode::None
        : (direct_all ? (any_sampled ? PagedOutMode::AllLogits : PagedOutMode::AllArgmax)
                      : (any_sampled ? PagedOutMode::GatherLogits : PagedOutMode::GatherArgmax));
    PagedStepGraph * sg = acquire_paged_graph(n_tokens, max_kv_len, direct_all ? 0 : n_out,
                                              out_mode, want_capture, false, 0, 0);
    if (!sg) return fail_clean("paged graph build/alloc failed");
    if (!compute_paged_graph(sg, n_tokens, 32)) {
        result.error = "paged graph compute failed"; result.state_clean = false; return false;
    }

    staged.commit();
    for (const DecodeEntry & de : decodes) slots_.commit_step(de.slot);

    auto pick_tok = [&](BatchSlot & s, int out_row) {
        return sg->argmax_t ? step_argmax_[(size_t)out_row]
                            : mg_sample_or_argmax_row(b_.backend_, sg->logits, out_row, vocab, s.sampler, s.penalty_history(), s.rng, step_logits_);
    };
    for (const PrefillEntry & pe : prefills) {
        PrefillOutput po; po.slot = pe.slot;
        if (!pe.commit) {
            po.status = PrefillOutput::Status::advanced;
        } else {
            po.status = PrefillOutput::Status::completed;
            po.token = pick_tok(slots_.slot(pe.slot), pe.gather_idx);
            if (po.token < 0 || po.token >= vocab) {
                po.status = PrefillOutput::Status::failed;
                po.token = -1;
                po.error = "invalid sampled token";
            }
        }
        if (pe.capture.valid() && po.status != PrefillOutput::Status::failed) {
            slots_.slot(pe.slot).pending_capture = {};
            po.prefix_store = capture_slot_prefix(pe.slot, pe.capture);
        }
        if (pe.commit && po.status == PrefillOutput::Status::completed) {
            slots_.commit_prefill(pe.slot);
        }
        result.prefills.push_back(std::move(po));
    }
    for (size_t i = 0; i < decodes.size(); ++i) {
        DecodeOutput dout; dout.slot = decodes[i].slot;
        dout.token = pick_tok(slots_.slot(decodes[i].slot), direct_all ? (int)i : decodes[i].gather_idx);
        if (dout.token < 0 || dout.token >= vocab) { dout.failed = true; dout.token = -1; dout.error = "invalid sampled token"; }
        result.decode.push_back(std::move(dout));
    }
    return true;
}

// ── Solo 16-node DDTree speculative decode ──────────────────────────────

bool MuseGlimmerBatchEngine::run_solo_tree_step(const StepInput & in, StepResult & result) {
    const int slot = in.slot;
    BatchSlot & s = slots_.slot(slot);
    if (!in.allow_speculation || !chain_sampler_spec_capable(s.sampler, sampled_verify_on_) || !mask_embed_ready_) return false;
    const auto & w = b_.w_;
    const auto & dw = b_.dw_;
    const auto & pc = b_.paged_cache_;
    const int hidden = w.n_embd, vocab = w.n_vocab, q_len = dw.block_size;
    const int max_budget = std::min({solo_tree_budget(), b_.cfg_.device.max_ctx - s.cur_pos - 1, pc.tree_scratch_stride - 1});
    if (s.cur_pos <= slot_feature_valid_from_[(size_t)slot] ||
        s.cur_pos <= 0 || max_budget < 1 || q_len < 2) return false;
    DraftKvState * dk = ensure_slot_draft_kv(slot);
    if (!dk) return false;

    // 1. Draft hidden states on GPU via 1-lane DraftKvBatchGraphCache
    std::vector<float> noise((size_t)hidden * (size_t)q_len);
    if (!w.embedder.embed(&in.token, 1, noise.data())) return false;
    for (int i = 1; i < q_len; ++i)
        std::memcpy(noise.data() + (size_t)i * (size_t)hidden, mask_embed_.data(), sizeof(float) * (size_t)hidden);
    draft_io_stage_.reserve(b_.draft_backend_, sizeof(float) * noise.size() + 65536);
    draft_io_stage_.reset();
    if (!draft_kv_begin_step(*dk, dw, b_.draft_backend_, pc.slot_mirrors[(size_t)slot], s.cur_pos,
                             q_len, q_len, false, &draft_io_stage_,
                             slot_feature_valid_from_[(size_t)slot])) {
        draft_kv_reset(*dk); return false;
    }
    draft_io_stage_.set(b_.draft_backend_, dk->inp_embed, noise.data(), 0, sizeof(float) * noise.size());

    const bool smq = muse_smq_enabled();
    std::vector<DraftKvState *> lanes = {dk};
    if (smq) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
    DraftKvBatchGraph * dgraph = batch_draft_graph_cache_.acquire_and_compute(dw, b_.draft_backend_, lanes, q_len, q_len);
    if (smq) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
    if (!dgraph || dgraph->hidden_by_lane.empty()) { draft_kv_reset(*dk); return false; }

    // 2. Build DDTree with optional suffix-tree grafting (raw lm_head logits: scale=1, cap=0)
    static const bool chain_seed = [] { const char * e = std::getenv("LUCE_MUSE_TREE_CHAIN_SEED"); return e && e[0] == '1'; }();
    static const float score_temp = [] { const char * e = std::getenv("LUCE_MUSE_TREE_SCORE_TEMP"); return e ? (float)std::atof(e) : 1.0f; }();
    static const bool suffix_on = [] { const char * e = std::getenv("LUCE_MUSE_SUFFIX_TREE"); return !(e && e[0] == '0' && e[1] == '\0'); }();

    std::vector<int32_t> suffix_chain;
    int suffix_ml = 0;
    if (suffix_on && !slot_has_images_[(size_t)slot] && s.sample_history.size() >= 4) {
        slot_suffix_[(size_t)slot].sync(s.sample_history);
        suffix_ml = slot_suffix_[(size_t)slot].lookup(s.sample_history, in.token, q_len - 1, suffix_chain);
    }
    const ZeSpecMode ze_mode = b_.cfg_.spec_verify_mode;
    const bool ze_active = (ze_mode != ZeSpecMode::Off) && ze_spec_eligible(s.sampler);
    if (ze_active && slot_ze_seed_[(size_t)slot] == 0ULL) {
        slot_ze_seed_[(size_t)slot] = s.rng() | 1ULL;
    }
    const uint64_t ze_seed = slot_ze_seed_[(size_t)slot];

    DDTree tree;
    bool built_tree = false;
    if (dw.selector.enabled && w.output && w.output->buffer) {
        ZeDraftCtx ze_ctx;
        if (ze_active && ze_mode == ZeSpecMode::Exact) {
            ze_ctx.seed = ze_seed;
            ze_ctx.base_pos = static_cast<uint64_t>(s.cur_pos);
            ze_ctx.beta = kZeDefaultBeta;
        }
        const float eff_score_temp =
            (ze_active && score_temp == 1.0f) ? s.sampler.temp : score_temp;
        const bool eff_chain_seed =
            (ze_active && ze_mode == ZeSpecMode::Exact) ? false : chain_seed;
        if (smq) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
        built_tree = dflash2_build_tree_device(
            dflash2_selector_cache_, dw, b_.draft_backend_, w.output, dgraph->hidden_by_lane[0], q_len, in.token,
            max_budget, eff_chain_seed, eff_score_temp, tree, nullptr, 1.0f, 0.0f,
            suffix_ml > 0 ? &suffix_chain : nullptr, suffix_ml,
            ze_ctx.active() ? &ze_ctx : nullptr);
        if (smq) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
    }
    if (!built_tree || tree.n_nodes < 1) return false;

    // 3. Target paged tree verify
    const int tree_width = 1 + tree.n_nodes, base_pos = s.cur_pos;
    std::vector<int32_t> draft_tok((size_t)tree_width);
    draft_tok[0] = in.token;
    for (int i = 0; i < tree.n_nodes; ++i) draft_tok[(size_t)(i + 1)] = tree.token_ids[(size_t)i];

    step_embeds_.resize((size_t)tree_width * (size_t)hidden);
    if (!w.embedder.embed(draft_tok.data(), tree_width, step_embeds_.data())) return false;
    step_positions_.resize((size_t)tree_width);
    step_full_write_rows_.resize((size_t)tree_width);
    step_swa_write_rows_.resize((size_t)tree_width);
    step_feat_write_rows_.resize((size_t)tree_width);
    step_active_slots_.resize((size_t)tree_width);
    std::vector<int32_t> parent_ids((size_t)tree_width);
    for (int c = 0; c < tree_width; ++c) {
        set_tree_scratch_row(c, slot, c, base_pos + (c == 0 ? 0 : tree.depths[(size_t)(c - 1)]));
        parent_ids[(size_t)c] = tree.parents[(size_t)c];
    }
    const int32_t tree_sz = tree_width;
    const bool sampled = s.sampler.needs_logit_processing();
    PagedStepGraph * sg = acquire_paged_graph(tree_width, base_pos + tree_width, 0,
                                              sampled ? PagedOutMode::AllLogits : PagedOutMode::AllArgmax,
                                              true, true, tree_width, 1);
    if (!sg) return false;
    host_kv_lens_[(size_t)slot] = base_pos;
    if (!compute_paged_graph(sg, tree_width, 32, parent_ids.data(), parent_ids.size(), &tree_sz, 1)) {
        result.error = "solo tree verify compute failed"; result.state_clean = false; return false;
    }

    // 4. Walk verified path (greedy or sampled)
    std::vector<int> acc_nodes;
    int32_t bonus_tok = -1;
    const int floor_tok = muse_min_tokens_floor();
    if (sampled) {
        if (ze_active) {
            const bool has_pen = ze_sampler_has_penalties(s.sampler);
            const std::vector<int32_t> base_hist = has_pen ? s.penalty_history() : std::vector<int32_t>{};
            const size_t row_bytes = sizeof(float) * (size_t)vocab;
            const int max_rows = sg->logits ? (int)sg->logits->ne[1] : 0;
            const float * d_base = nullptr;
            void * stream = nullptr;
#ifdef LUCE_HAVE_GPU_SAMPLER
            if (gpu_sampler_enabled() && !s.sampler.constraint &&
                sg->logits && sg->logits->data && ggml_backend_is_cuda(b_.backend_)) {
                d_base = static_cast<const float *>(sg->logits->data);
                stream = ggml_backend_cuda_enter_stream(b_.backend_);
            }
#endif
            auto eval_row = [&](int node, const std::vector<int32_t> & hist,
                                std::vector<std::pair<float, int>> & dist) -> bool {
                return ze_eval_logits_row_dist(
                    d_base, max_rows, stream, node, vocab, s.sampler, hist, has_pen,
                    [&](int n) -> const float * {
                        step_logits_.resize((size_t)vocab);
                        ggml_backend_tensor_get(sg->logits, step_logits_.data(), (size_t)n * row_bytes, row_bytes);
                        return step_logits_.data();
                    },
                    dist);
            };
            ZeTreeVerifyResult ze_res;
            const bool ze_ok = ze_verify_tree(
                ze_mode, tree, in.token, ze_seed, static_cast<uint64_t>(base_pos),
                base_hist, has_pen, eval_row,
                [&](int32_t tok) { return token_is_eos(tok); },
                [&](int32_t tok, int next_depth) {
                    if (token_is_eos(tok) && s.generated_tokens() + next_depth < floor_tok) return false;
                    return base_pos + next_depth + 1 < b_.cfg_.device.max_ctx;
                },
                ze_res);
            if (!ze_ok || ze_res.bonus_token < 0) {
                result.error = "solo ZE sampled tree verify failed"; result.state_clean = false; return false;
            }
            acc_nodes = std::move(ze_res.accepted_nodes);
            bonus_tok = ze_res.bonus_token;
        } else {
            auto hist = s.penalty_history();
            hist.push_back(in.token);
            int cur = 0; acc_nodes.push_back(0);
            int32_t stok = mg_sample_or_argmax_row(b_.backend_, sg->logits, 0, vocab, s.sampler, hist, s.rng, step_logits_);
            if (stok < 0) { result.error = "solo sampled tree readback failed"; result.state_clean = false; return false; }
            while (true) {
                if (token_is_eos(stok) && s.generated_tokens() + (int)acc_nodes.size() < floor_tok) break;
                auto it = tree.child_maps[(size_t)cur].find(stok);
                if (it == tree.child_maps[(size_t)cur].end() || base_pos + (int)acc_nodes.size() + 1 >= b_.cfg_.device.max_ctx) break;
                cur = it->second; acc_nodes.push_back(cur); hist.push_back(stok);
                int32_t nxt = mg_sample_or_argmax_row(b_.backend_, sg->logits, cur, vocab, s.sampler, hist, s.rng, step_logits_);
                if (token_is_eos(stok)) { stok = nxt >= 0 ? nxt : w.eos_id; break; }
                if (nxt < 0) break;
                stok = nxt;
            }
            bonus_tok = stok;
        }
    } else {
        acc_nodes = follow_verified_tree(tree, step_argmax_.data(), bonus_tok);
        std::vector<int32_t> path_toks(acc_nodes.size());
        for (size_t k = 0; k < acc_nodes.size(); ++k) path_toks[k] = draft_tok[(size_t)acc_nodes[k]];
        size_t safe = chain_min_tokens_safe_prefix(path_toks.data(), path_toks.size(), s.generated_tokens(),
                                                   floor_tok, [&](int32_t t) { return token_is_eos(t); });
        safe = std::min<size_t>(safe, (size_t)std::max(1, b_.cfg_.device.max_ctx - base_pos));
        if (safe < acc_nodes.size()) { acc_nodes.resize(safe); bonus_tok = step_argmax_[(size_t)acc_nodes.back()]; }
    }

    int accepted = std::max(1, (int)acc_nodes.size());
    std::vector<int32_t> acc_toks((size_t)accepted);
    for (int k = 0; k < accepted; ++k) acc_toks[(size_t)k] = draft_tok[(size_t)acc_nodes[(size_t)k]];

    BatchSlotManager::StepAppend app;
    while (accepted >= 1) {
        app = slots_.append_tokens(slot, acc_toks.data(), accepted);
        while (!app.ok && app.busy && evict_one_gpu_prefix()) {
            app = slots_.append_tokens(slot, acc_toks.data(), accepted);
        }
        if (app.ok) break;
        --accepted;
        if (accepted >= 1) bonus_tok = sampled ? acc_toks[(size_t)accepted] : step_argmax_[(size_t)acc_nodes[(size_t)(accepted - 1)]];
    }
    if (!app.ok) { result.error = "paged pool exhausted promoting solo tree"; result.state_clean = true; return false; }
    if (!app.new_blocks.empty() && !upload_block_table(slot, app.first_new_block, app.new_blocks.data(), (int)app.new_blocks.size())) {
        slots_.rollback_step(slot); result.error = "solo tree block-table upload failed"; result.state_clean = true; return false;
    }

    std::vector<int64_t> f_src(accepted), f_dst(accepted), s_src(accepted), s_dst(accepted), ft_src(accepted), ft_dst(accepted);
    for (int k = 0; k < accepted; ++k) {
        const int nd = acc_nodes[(size_t)k];
        f_src[(size_t)k]  = (int64_t)pc.full_tree_scratch_base + (int64_t)slot * pc.tree_scratch_stride + nd;
        f_dst[(size_t)k]  = app.physical_rows[(size_t)k];
        s_src[(size_t)k]  = (int64_t)pc.swa_tree_scratch_base  + (int64_t)slot * pc.tree_scratch_stride + nd;
        s_dst[(size_t)k]  = (int64_t)slot * pc.swa_ring_tokens + ((base_pos + k) % pc.swa_ring_tokens);
        ft_src[(size_t)k] = (int64_t)pc.feat_tree_base         + (int64_t)slot * pc.tree_scratch_stride + nd;
        ft_dst[(size_t)k] = (int64_t)slot * pc.feat_cap        + ((base_pos + k) % pc.feat_cap);
    }
    if (!promote_accepted_kv(f_src, f_dst, s_src, s_dst, ft_src, ft_dst)) {
        slots_.rollback_step(slot); result.error = "solo tree GPU KV promotion failed"; result.state_clean = false; return false;
    }
    slots_.commit_step(slot);
    host_kv_lens_[(size_t)slot] = s.cur_pos;

    DecodeOutput dout; dout.slot = slot; dout.token = bonus_tok;
    dout.spec_offered = tree_width; dout.spec_accepted = accepted;
    if (accepted > 1) dout.committed_tokens.assign(acc_toks.begin() + 1, acc_toks.begin() + accepted);
    result.decode.push_back(std::move(dout));
    return true;
}

// ── Concurrent batched DFlash2 chain verify ─────────────────────────────

bool MuseGlimmerBatchEngine::run_batched_chain_step(const StepPlan & plan, StepResult & result) {
    const auto & w = b_.w_;
    const auto & dw = b_.dw_;
    const auto & pc = b_.paged_cache_;
    const int hidden = w.n_embd, vocab = w.n_vocab, B = (int)plan.decode.size();
    if (B <= 0 || !mask_embed_ready_) return false;

    std::vector<int> elig_map((size_t)B, -1);
    struct EligLane { int idx, slot; int32_t root; DraftKvState * state; };
    std::vector<EligLane> elig;
    for (int i = 0; i < B; ++i) {
        const auto & in = plan.decode[(size_t)i];
        const BatchSlot & s = slots_.slot(in.slot);
        if (in.allow_speculation && chain_sampler_spec_capable(s.sampler, sampled_verify_on_) &&
            s.cur_pos > slot_feature_valid_from_[(size_t)in.slot] &&
            s.cur_pos > 0 && s.cur_pos + 2 < b_.cfg_.device.max_ctx) {
            DraftKvState * st = ensure_slot_draft_kv(in.slot);
            if (!st) return false;
            elig_map[(size_t)i] = (int)elig.size();
            elig.push_back({i, in.slot, in.token, st});
        }
    }
    const int n_elig = (int)elig.size();
    if (n_elig == 0) return false;

    int W = batched_chain_width(n_elig);
    for (const auto & el : elig) W = std::min(W, b_.cfg_.device.max_ctx - slots_.slot(el.slot).cur_pos);
    if (W < 2) return false;

    // 1. Batched draft pass (padded to bucket width with cap=1 dummy states)
    const int draft_bucket = chain_draft_bucket_width(n_elig), dummy_count = draft_bucket - n_elig, a_step = dw.block_size;
    while ((int)dummy_draft_kv_.size() < dummy_count) {
        auto d = std::make_unique<DraftKvState>();
        if (!draft_kv_init_batched(*d, dw, b_.draft_backend_, 1)) { draft_kv_free(*d); return false; }
        dummy_draft_kv_.push_back(std::move(d));
    }

    const size_t lane_bytes = sizeof(float) * (size_t)hidden * (size_t)W;
    draft_io_stage_.reserve(b_.draft_backend_, (lane_bytes + 65536) * (size_t)draft_bucket);
    draft_io_stage_.reset();
    std::vector<float> lane_noise((size_t)hidden * (size_t)W);
    for (int k = 1; k < W; ++k) std::memcpy(lane_noise.data() + (size_t)k * (size_t)hidden, mask_embed_.data(), sizeof(float) * (size_t)hidden);

    auto reset_drafts = [&]() { for (const auto & el : elig) draft_kv_reset(*el.state); };
    std::vector<DraftKvState *> batch_states; batch_states.reserve((size_t)draft_bucket);
    std::vector<int32_t> real_roots; real_roots.reserve((size_t)n_elig);
    for (const auto & el : elig) {
        if (!draft_kv_begin_step(*el.state, dw, b_.draft_backend_, pc.slot_mirrors[(size_t)el.slot],
                                 slots_.slot(el.slot).cur_pos, W, a_step, true, &draft_io_stage_,
                                 slot_feature_valid_from_[(size_t)el.slot]) ||
            !w.embedder.embed(&el.root, 1, lane_noise.data())) { reset_drafts(); return false; }
        draft_io_stage_.set(b_.draft_backend_, el.state->inp_embed, lane_noise.data(), 0, lane_bytes);
        batch_states.push_back(el.state);
        real_roots.push_back(el.root);
    }
    const auto & dummy_mirror = pc.slot_mirrors[(size_t)elig[0].slot];
    for (int d = 0; d < dummy_count; ++d) {
        DraftKvState * dm = dummy_draft_kv_[(size_t)d].get();
        if (!draft_kv_begin_step(*dm, dw, b_.draft_backend_, dummy_mirror, 1, W, a_step, true, &draft_io_stage_)) { reset_drafts(); return false; }
        draft_io_stage_.set(b_.draft_backend_, dm->inp_embed, lane_noise.data(), 0, lane_bytes);
        batch_states.push_back(dm);
    }
    if (!sync_feature_ring_copy_stream(dummy_mirror.device)) { reset_drafts(); return false; }

    const bool smq = muse_smq_enabled();
    if (smq) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(true);
    DraftKvBatchGraph * dgraph = batch_draft_graph_cache_.acquire_and_compute(dw, b_.draft_backend_, batch_states, W, a_step);
    std::vector<std::vector<int32_t>> proposals;
    bool sel_ok = false;
    if (dgraph && (int)dgraph->hidden_by_lane.size() >= n_elig && dw.selector.enabled && w.output && w.output->buffer) {
        std::vector<ggml_tensor *> real_h(dgraph->hidden_by_lane.begin(), dgraph->hidden_by_lane.begin() + n_elig);
        sel_ok = dflash2_select_chains_batched_device(dflash2_selector_cache_, dw, b_.draft_backend_, w.output,
                                                      real_h, W, real_roots, proposals, nullptr, 1.0f, 0.0f);
    }
    if (smq) ggml_backend_cuda_set_small_m_qgemm_q4k_scope(false);
    if (!sel_ok || (int)proposals.size() != n_elig) { reset_drafts(); return false; }

    // 2. Pack all B slots (eligible=W chain, ineligible=1-node AR) into ONE paged tree verify
    const int n_tokens = B * W;
    step_embeds_.assign((size_t)n_tokens * (size_t)hidden, 0.0f);
    step_positions_.assign((size_t)n_tokens, 0);
    step_full_write_rows_.assign((size_t)n_tokens, pc.full_scratch_row);
    step_swa_write_rows_.assign((size_t)n_tokens, pc.swa_scratch_row);
    step_feat_write_rows_.assign((size_t)n_tokens, (int64_t)pc.feat_scratch_row * pc.n_capture_layers);
    step_active_slots_.assign((size_t)n_tokens, -1);
    std::vector<int32_t> parent_ids((size_t)n_tokens, -1), tree_sizes((size_t)B, 1);

    int max_kv_len = 1;
    bool any_sampled = false;
    for (int ts = 0; ts < B; ++ts) {
        const auto & in = plan.decode[(size_t)ts];
        const BatchSlot & s = slots_.slot(in.slot);
        const int base_pos = s.cur_pos, row0 = ts * W, ei = elig_map[(size_t)ts];
        host_kv_lens_[(size_t)in.slot] = base_pos;
        max_kv_len = std::max(max_kv_len, base_pos + W);
        if (s.sampler.needs_logit_processing()) any_sampled = true;
        if (ei >= 0) {
            const auto & ch = proposals[(size_t)ei];
            if ((int)ch.size() != W || ch[0] != in.token ||
                !w.embedder.embed(ch.data(), W, step_embeds_.data() + (size_t)row0 * (size_t)hidden)) return false;
            tree_sizes[(size_t)ts] = W;
            for (int c = 0; c < W; ++c) { set_tree_scratch_row(row0 + c, in.slot, c, base_pos + c); parent_ids[(size_t)(row0 + c)] = c - 1; }
        } else {
            if (!w.embedder.embed(&in.token, 1, step_embeds_.data() + (size_t)row0 * (size_t)hidden)) return false;
            set_tree_scratch_row(row0, in.slot, 0, base_pos);
        }
    }

    PagedStepGraph * sg = acquire_paged_graph(n_tokens, max_kv_len, 0,
                                              any_sampled ? PagedOutMode::AllLogits : PagedOutMode::AllArgmax,
                                              true, true, W, B);
    if (!sg) return false;
    // On RDNA4, small_m_qgemm wins at T <= 16 while MMQ wins at T > 16.
    if (!compute_paged_graph(sg, n_tokens, 16, parent_ids.data(), parent_ids.size(), tree_sizes.data(), tree_sizes.size())) {
        result.error = "batched chain verify compute failed"; result.state_clean = false; return false;
    }

    // 3. Verify each lane and batch-promote accepted KV/feature rows across all B slots
    struct LaneOut { int slot, base_pos, accepted, offered; int32_t bonus; std::vector<int32_t> toks; };
    std::vector<LaneOut> outs((size_t)B);
    std::vector<int64_t> f_src, f_dst, s_src, s_dst, ft_src, ft_dst;
    BatchSlotManager::StagedAppends staged(slots_, staged_decode_scratch_, staged_prefill_scratch_, (size_t)B, 0);
    const int floor_tok = muse_min_tokens_floor();

    for (int ts = 0; ts < B; ++ts) {
        const auto & in = plan.decode[(size_t)ts];
        BatchSlot & s = slots_.slot(in.slot);
        const int row0 = ts * W, ei = elig_map[(size_t)ts];
        LaneOut & lo = outs[(size_t)ts];
        lo = {in.slot, s.cur_pos, 1, 0, -1, {}};

        if (ei >= 0) {
            const auto & ch = proposals[(size_t)ei];
            lo.offered = W;
            if (s.sampler.needs_logit_processing()) {
                auto hist = s.penalty_history();
                auto walk = sampled_verify_walk_draws(
                    [&](int r_off, const SamplerCfg & cfg, const std::vector<int32_t> & h, std::mt19937_64 & rng) {
                        return mg_sample_or_argmax_row(b_.backend_, sg->logits, row0 + r_off, vocab, cfg, h, rng, step_logits_);
                    },
                    W, ch.data(), s.sampler, hist, s.rng,
                    [&](int32_t tok, int off) { return token_is_eos(tok) && (s.generated_tokens() + off < floor_tok); });
                if (walk.accepted <= 0) { result.error = "batched sampled verify failed"; result.state_clean = false; return false; }
                lo.accepted = walk.accepted;
                lo.bonus = walk.bonus >= 0 ? walk.bonus
                    : mg_sample_or_argmax_row(b_.backend_, sg->logits, row0 + W - 1, vocab, s.sampler, hist, s.rng, step_logits_);
                if (lo.bonus < 0) { result.error = "batched sampled bonus failed"; result.state_clean = false; return false; }
            } else {
                std::vector<int32_t> post((size_t)W);
                const std::vector<int32_t> empty_h;
                for (int c = 0; c < W; ++c)
                    post[(size_t)c] = sg->argmax_t ? step_argmax_[(size_t)(row0 + c)]
                                                   : mg_sample_or_argmax_row(b_.backend_, sg->logits, row0 + c, vocab, s.sampler, empty_h, s.rng, step_logits_);
                size_t acc = chain_verified_prefix(ch, post.data(), (size_t)W);
                acc = chain_min_tokens_safe_prefix(ch.data(), acc, s.generated_tokens(), floor_tok, [&](int32_t t) { return token_is_eos(t); });
                acc = std::min<size_t>(acc, (size_t)std::max(1, b_.cfg_.device.max_ctx - lo.base_pos));
                lo.accepted = (int)acc;
                lo.bonus = post[acc - 1];
            }
            lo.toks.assign(ch.begin(), ch.begin() + lo.accepted);
        } else {
            lo.toks = {in.token};
            auto hist = s.penalty_history(); hist.push_back(in.token);
            lo.bonus = sg->argmax_t ? step_argmax_[(size_t)row0]
                                    : mg_sample_or_argmax_row(b_.backend_, sg->logits, row0, vocab, s.sampler, hist, s.rng, step_logits_);
            if (lo.bonus < 0 || lo.bonus >= vocab) { result.error = "batched AR lane sample failed"; result.state_clean = false; return false; }
        }

        BatchSlotManager::StepAppend app;
        while (lo.accepted >= 1) {
            app = slots_.append_tokens(in.slot, lo.toks.data(), lo.accepted);
            while (!app.ok && app.busy && evict_one_gpu_prefix()) {
                app = slots_.append_tokens(in.slot, lo.toks.data(), lo.accepted);
            }
            if (app.ok) break;
            --lo.accepted;
            if (lo.accepted >= 1) lo.bonus = lo.toks[(size_t)lo.accepted];
        }
        if (!app.ok) { result.error = "paged pool exhausted promoting batched chain"; result.state_clean = true; return false; }
        staged.decode(in.slot);
        if (!app.new_blocks.empty() && !upload_block_table(in.slot, app.first_new_block, app.new_blocks.data(), (int)app.new_blocks.size())) {
            result.error = "batched chain block-table upload failed"; result.state_clean = true; return false;
        }
        for (int k = 0; k < lo.accepted; ++k) {
            f_src.push_back((int64_t)pc.full_tree_scratch_base + (int64_t)in.slot * pc.tree_scratch_stride + k);
            f_dst.push_back(app.physical_rows[(size_t)k]);
            s_src.push_back((int64_t)pc.swa_tree_scratch_base  + (int64_t)in.slot * pc.tree_scratch_stride + k);
            s_dst.push_back((int64_t)in.slot * pc.swa_ring_tokens + ((lo.base_pos + k) % pc.swa_ring_tokens));
            ft_src.push_back((int64_t)pc.feat_tree_base         + (int64_t)in.slot * pc.tree_scratch_stride + k);
            ft_dst.push_back((int64_t)in.slot * pc.feat_cap       + ((lo.base_pos + k) % pc.feat_cap));
        }
    }

    if (!promote_accepted_kv(f_src, f_dst, s_src, s_dst, ft_src, ft_dst)) {
        result.error = "batched chain GPU KV promotion failed"; result.state_clean = false; return false;
    }
    staged.commit();
    for (int ts = 0; ts < B; ++ts) {
        const auto & lo = outs[(size_t)ts];
        slots_.commit_step(lo.slot);
        host_kv_lens_[(size_t)lo.slot] = slots_.slot(lo.slot).cur_pos;
        DecodeOutput dout; dout.slot = lo.slot; dout.token = lo.bonus;
        dout.spec_offered = lo.offered; dout.spec_accepted = lo.offered > 0 ? lo.accepted : 0;
        if (lo.accepted > 1) dout.committed_tokens.assign(lo.toks.begin() + 1, lo.toks.begin() + lo.accepted);
        result.decode.push_back(std::move(dout));
    }
    return true;
}

}  // namespace luce::common
