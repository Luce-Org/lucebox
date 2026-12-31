#include "nemochonk_batch_engine.h"

#include "nemochonk_backend.h"

#include "common/sampled_verify.h"
#include "common/sampler.h"
#include "nemochonk_graph.h"

#include "ggml-cuda.h"
#include "ggml-cuda-gdn-chain.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace luce::common {

namespace {

bool is_gpu_greedy_sampler(const SamplerCfg & cfg) {
    return gpu_argmax_enabled() &&
           (!cfg.needs_logit_processing() ||
            (cfg.top_k == 1 && cfg.rep_pen <= 1.0f &&
             cfg.freq_pen == 0.0f && cfg.pres_pen == 0.0f &&
             cfg.constraint == nullptr));
}

}  // namespace

int NemochonkBatchEngine::active_slots() const {
    return std::min({n_slots_, (int) slots_.size(), 1 + (int) extra_caches_.size()});
}

int NemochonkBatchEngine::cache_count() const {
    return owner_.cache_.buf ? 1 + (int) extra_caches_.size() : 0;
}

const NemochonkCache & NemochonkBatchEngine::cache_at(int i) const {
    return i == 0 ? owner_.cache_ : extra_caches_.at((size_t) (i - 1));
}

int NemochonkBatchEngine::pick_slot(const std::vector<int32_t> & prompt,
                                    int restore_tokens) const {
    const int n = std::min(active_slots(), LUCE_MAX_CONCURRENCY);
    IdleSlotCandidate candidates[LUCE_MAX_CONCURRENCY];
    for (int i = 0; i < n; ++i) {
        const Slot & s = slots_[(size_t) i];
        candidates[i].occupied = s.occupied;
        candidates[i].committed_tokens =
            s.last_had_images ? nullptr : &s.last_committed_tokens;
        candidates[i].last_used_seq = s.last_used_seq;
    }
    const int picked = select_idle_slot(candidates, n, prompt, restore_tokens);
    if (picked < 0) return -1;
    // When only a subset of slots carry MTP caches, preserve any L1 prefix hit
    // across all slots, but prefer an idle MTP-capable slot (empty or warm)
    // over a non-MTP slot when no slot holds a reusable prefix.
    const int mtp_n = std::min(n_mtp_slots_, n);
    if (mtp_n > 0 && mtp_n < n && picked >= mtp_n) {
        bool picked_has_prefix_hit = false;
        if (restore_tokens > 0 && static_cast<size_t>(restore_tokens) < prompt.size() &&
            candidates[picked].committed_tokens &&
            candidates[picked].committed_tokens->size() >= static_cast<size_t>(restore_tokens)) {
            picked_has_prefix_hit = std::equal(
                prompt.begin(), prompt.begin() + restore_tokens,
                candidates[picked].committed_tokens->begin());
        }
        if (!picked_has_prefix_hit) {
            const int mtp_pick = select_idle_slot(candidates, mtp_n, prompt, /*restore_tokens=*/0);
            if (mtp_pick >= 0) return mtp_pick;
        }
    }
    return picked;
}

bool NemochonkBatchEngine::checkpoint_active(const NemochonkSnapshot & s) const {
    return (s.ctx != nullptr && s.buf != nullptr) || s.deferred;
}

NemochonkBatchEngine::NemochonkBatchEngine(NemochonkBackend & backend)
    : owner_(backend), slots_(1), spec_arbiter_(1) {}
NemochonkBatchEngine::~NemochonkBatchEngine() {
    transfer_.release();
    clear_stable_graphs();
    clear_nemochonk_stable_graphs(owner_.cache_, owner_.backend_, owner_.expert_backend_);
    for (int i = 0; i < kPrefixCheckpoints; ++i) {
        NemochonkSnapshot & snap = owner_.snapshots_[i];
        if (snap.deferred && !snap.ctx) {
            free_nemochonk_snapshot(snap);
        }
    }
    for (NemochonkCache & c : extra_caches_) {
        if (c.buf) free_nemochonk_cache(c, owner_.expert_backend_);
    }
    extra_caches_.clear();
    if (prefix_layout_cache_.ctx) {
        ggml_free(prefix_layout_cache_.ctx);
        prefix_layout_cache_.ctx = nullptr;
    }
}

void NemochonkBatchEngine::clear_stable_graphs() {
    for (NemochonkCache & c : extra_caches_) {
        if (c.buf) {
            clear_nemochonk_stable_graphs(c, owner_.backend_, owner_.expert_backend_);
        }
    }
    for (NemochonkBatchedWorkspace & ws : batched_ws_) {
        free_nemochonk_batched_workspace(ws, owner_.backend_, owner_.expert_backend_);
    }
    batched_ws_.clear();
    ws_use_seq_ = 0;
}

void NemochonkBatchEngine::invalidate_live_slots() {
    const int n = active_slots();
    for (int i = 0; i < n; ++i) {
        flush_or_drop_deferred_slot(i);
        Slot & s = slots_[(size_t) i];
        s.last_committed_tokens.clear();
        s.last_mtp_ok = false;
        s.last_pending_h.clear();
        s.last_had_images = false;
        s.live_dirty = false;
        cache_of(i).cur_pos = 0;
        cache_of(i).mtp_cur_pos = 0;
    }
}

bool NemochonkBatchEngine::clear_idle_slot(int slot) {
    const int n = active_slots();
    if (slot < 0 || slot >= n || slots_[(size_t) slot].occupied) return false;
    if (!flush_deferred_slot(slot)) return false;
    reset_recurrent_only(slot);
    return true;
}

uint64_t NemochonkBatchEngine::host_state_bytes() const {
    uint64_t total = transfer_.allocated_bytes();
    for (const Slot & s : slots_) {
        total += static_cast<uint64_t>(s.pending_h.capacity() * sizeof(float)) +
                 static_cast<uint64_t>(s.last_pending_h.capacity() * sizeof(float)) +
                 static_cast<uint64_t>(s.last_committed_tokens.capacity() * sizeof(int32_t));
    }
    return total;
}

void NemochonkBatchEngine::append_live_slots(
        std::vector<ModelBackend::MemoryReport::LiveSlot> & out) const {
    const int n = active_slots();
    for (int i = 0; i < n; ++i) {
        const NemochonkCache & c = cache_of(i);
        if (!c.buf) continue;
        ModelBackend::MemoryReport::LiveSlot ls;
        ls.slot = i;
        ls.busy = slots_[(size_t) i].occupied;
        ls.tokens = c.cur_pos;
        ls.capacity_tokens = c.max_ctx;
        out.push_back(ls);
    }
}

bool NemochonkBatchEngine::has_active_slots() const {
    for (const Slot & s : slots_) {
        if (s.occupied) return true;
    }
    return false;
}

size_t NemochonkBatchEngine::extra_caches_bytes() const {
    size_t total = 0;
    for (const NemochonkCache & c : extra_caches_) {
        if (c.buf) total += ggml_backend_buffer_get_size(c.buf);
        if (c.draft_short_buf) total += ggml_backend_buffer_get_size(c.draft_short_buf);
    }
    return total;
}

void NemochonkBatchEngine::graph_workspace_bytes(size_t & target_bytes,
                                                 size_t & expert_bytes) const {
    for (const NemochonkCache & c : extra_caches_) {
        nemochonk_add_cache_graph_bytes(c, owner_.backend_, owner_.expert_backend_,
                                        target_bytes, expert_bytes);
    }
    for (const NemochonkBatchedWorkspace & ws : batched_ws_) {
        nemochonk_add_batched_workspace_bytes(ws, owner_.backend_, owner_.expert_backend_,
                                              target_bytes, expert_bytes);
    }
}

bool NemochonkBatchEngine::allocate_extra_caches(int max_ctx) {
    if (n_slots_ <= 1) return true;
    extra_caches_.resize((size_t) (n_slots_ - 1));
    for (int s = 1; s < n_slots_; ++s) {
        const bool with_mtp = (s < n_mtp_slots_);
        if (!create_nemochonk_cache(owner_.backend_, owner_.w_, max_ctx,
                                    extra_caches_[(size_t) (s - 1)],
                                    with_mtp,
                                    &owner_.slot_states_, s)) {
            std::fprintf(stderr,
                         "[nemochonk] slot %d cache allocation failed (max_ctx=%d with_mtp=%d)\n",
                         s, max_ctx, with_mtp ? 1 : 0);
            for (int j = s - 1; j >= 1; --j) {
                free_nemochonk_cache(extra_caches_[(size_t) (j - 1)], owner_.expert_backend_);
            }
            extra_caches_.clear();
            return false;
        }
    }
    return true;
}

bool NemochonkBatchEngine::release_device_state(std::string & error) {
    if (has_active_slots()) {
        error = "nemochonk: cannot release while concurrent slots are active";
        return false;
    }
    if (!flush_all_deferred_slots()) {
        error = "nemochonk: failed to flush deferred prefix checkpoints before release";
        return false;
    }
    transfer_.release();
    clear_stable_graphs();
    for (NemochonkCache & c : extra_caches_) {
        if (c.buf) free_nemochonk_cache(c, owner_.expert_backend_);
    }
    extra_caches_.clear();
    for (Slot & s : slots_) {
        s.request_id = 0;
        s.prompt.clear();
        s.prefill_pos = 0;
        s.history.clear();
        s.pending = -1;
        s.pending_h.clear();
        s.mtp_ok = false;
        s.image_handle.reset();
        s.image_rows = NemochonkImageRows{};
        s.has_images = false;
        s.first_image_begin = -1;
        s.prefill_cuts.clear();
        s.pending_capture = {};
        s.last_committed_tokens.clear();
        s.last_used_seq = 0;
        s.last_mtp_ok = false;
        s.last_pending_h.clear();
        s.last_had_images = false;
        s.live_dirty = false;
        s.deferred_checkpoint = -1;
    }
    return true;
}

bool NemochonkBatchEngine::reinstate_device_state() {
    if (n_slots_ <= 1) return true;
    if ((int) extra_caches_.size() == n_slots_ - 1) {
        bool all_ready = true;
        for (const NemochonkCache & c : extra_caches_) {
            if (!c.buf) { all_ready = false; break; }
        }
        if (all_ready) return true;
        for (NemochonkCache & c : extra_caches_) {
            if (c.buf) free_nemochonk_cache(c, owner_.expert_backend_);
        }
        extra_caches_.clear();
    }
    return allocate_extra_caches(owner_.context_limit());
}

bool NemochonkBatchEngine::init(int n_slots, int n_mtp_slots) {
    clear_stable_graphs();
    for (NemochonkCache & c : extra_caches_) {
        if (c.buf) free_nemochonk_cache(c, owner_.expert_backend_);
    }
    extra_caches_.clear();

    n_slots_ = std::clamp(n_slots, 1, LUCE_MAX_CONCURRENCY);
    n_mtp_slots_ = std::clamp(n_mtp_slots, 0, n_slots_);
    slots_.clear();
    slots_.resize((size_t) n_slots_);
    spec_arbiter_.resize(n_slots_);

    const int max_ctx = owner_.context_limit();
    if (n_slots_ > 1 && !allocate_extra_caches(max_ctx)) {
        n_slots_ = 1;
        n_mtp_slots_ = std::min(n_mtp_slots_, 1);
        slots_.resize(1);
        spec_arbiter_.resize(1);
        return false;
    }

    const NemochonkCache & ref_cache = owner_.cache_;
    if (prefix_layout_cache_.ctx) {
        ggml_free(prefix_layout_cache_.ctx);
        prefix_layout_cache_ = NemochonkCache{};
    }
    if (ref_cache.ctx && ref_cache.n_layer > 0) {
        const size_t n_tensors = (size_t) ref_cache.n_layer * 3 + 8;
        ggml_init_params ip{};
        ip.mem_size = ggml_tensor_overhead() * n_tensors + 4096;
        ip.no_alloc = true;
        prefix_layout_cache_.ctx = ggml_init(ip);
        if (prefix_layout_cache_.ctx) {
            prefix_layout_cache_.max_ctx = ref_cache.max_ctx;
            prefix_layout_cache_.mtp_max_ctx = ref_cache.mtp_max_ctx;
            prefix_layout_cache_.n_layer = ref_cache.n_layer;
            prefix_layout_cache_.n_vocab = ref_cache.n_vocab;
            prefix_layout_cache_.n_embd = ref_cache.n_embd;
            prefix_layout_cache_.model_has_mtp = ref_cache.model_has_mtp;
            prefix_layout_cache_.k.assign(ref_cache.n_layer, nullptr);
            prefix_layout_cache_.v.assign(ref_cache.n_layer, nullptr);
            prefix_layout_cache_.indexer_k.assign(ref_cache.n_layer, nullptr);
            prefix_layout_cache_.state.assign(ref_cache.n_layer, nullptr);
            prefix_layout_cache_.conv.assign(ref_cache.n_layer, nullptr);
            for (int il = 0; il < ref_cache.n_layer; ++il) {
                if (ref_cache.k[il]) {
                    prefix_layout_cache_.k[il] = ggml_new_tensor_3d(
                        prefix_layout_cache_.ctx, ref_cache.k[il]->type,
                        ref_cache.k[il]->ne[0], 1, ref_cache.k[il]->ne[2]);
                    prefix_layout_cache_.v[il] = ggml_new_tensor_3d(
                        prefix_layout_cache_.ctx, ref_cache.v[il]->type,
                        ref_cache.v[il]->ne[0], 1, ref_cache.v[il]->ne[2]);
                    prefix_layout_cache_.indexer_k[il] = ggml_new_tensor_2d(
                        prefix_layout_cache_.ctx, ref_cache.indexer_k[il]->type,
                        ref_cache.indexer_k[il]->ne[0], 1);
                } else if (ref_cache.state[il]) {
                    prefix_layout_cache_.state[il] = ggml_new_tensor_3d(
                        prefix_layout_cache_.ctx, ref_cache.state[il]->type,
                        ref_cache.state[il]->ne[0], ref_cache.state[il]->ne[1],
                        ref_cache.state[il]->ne[2]);
                    prefix_layout_cache_.conv[il] = ggml_new_tensor_2d(
                        prefix_layout_cache_.ctx, ref_cache.conv[il]->type,
                        ref_cache.conv[il]->ne[0], ref_cache.conv[il]->ne[1]);
                }
            }
            if (ref_cache.mtp_k && ref_cache.mtp_v && ref_cache.mtp_indexer_k) {
                prefix_layout_cache_.mtp_k = ggml_new_tensor_3d(
                    prefix_layout_cache_.ctx, ref_cache.mtp_k->type,
                    ref_cache.mtp_k->ne[0], 1, ref_cache.mtp_k->ne[2]);
                prefix_layout_cache_.mtp_v = ggml_new_tensor_3d(
                    prefix_layout_cache_.ctx, ref_cache.mtp_v->type,
                    ref_cache.mtp_v->ne[0], 1, ref_cache.mtp_v->ne[2]);
                prefix_layout_cache_.mtp_indexer_k = ggml_new_tensor_2d(
                    prefix_layout_cache_.ctx, ref_cache.mtp_indexer_k->type,
                    ref_cache.mtp_indexer_k->ne[0], 1);
            }
        }
    }
    return true;
}

NemochonkCache & NemochonkBatchEngine::cache_of(int slot) {
    return slot == 0 ? owner_.cache_ : extra_caches_.at((size_t) (slot - 1));
}

const NemochonkCache & NemochonkBatchEngine::cache_of(int slot) const {
    return slot == 0 ? owner_.cache_ : extra_caches_.at((size_t) (slot - 1));
}

int NemochonkBatchEngine::checkpoint_index(PrefixStoreRef checkpoint) const {
    if (!checkpoint.valid() || checkpoint.id > (uint64_t) kPrefixCheckpoints) return -1;
    return (int) checkpoint.id - 1;
}

void NemochonkBatchEngine::clear_deferred_checkpoint_ref(int cp_idx) {
    if (cp_idx < 0 || cp_idx >= kPrefixCheckpoints) return;
    const int n = (int) slots_.size();
    for (int i = 0; i < n; ++i) {
        if (slots_[(size_t) i].deferred_checkpoint == cp_idx) {
            slots_[(size_t) i].deferred_checkpoint = -1;
        }
    }
}

void NemochonkBatchEngine::invalidate_slot_live_state(int slot) {
    if (slot < 0 || slot >= active_slots()) return;
    Slot & s = slots_[(size_t) slot];
    if (s.deferred_checkpoint >= 0 && s.deferred_checkpoint < kPrefixCheckpoints) {
        const int cp_idx = s.deferred_checkpoint;
        s.deferred_checkpoint = -1;
        free_nemochonk_snapshot(owner_.snapshots_[cp_idx]);
    }
    s.last_committed_tokens.clear();
    s.last_mtp_ok = false;
    s.last_pending_h.clear();
    s.last_had_images = false;
    s.live_dirty = true;
}

bool NemochonkBatchEngine::flush_deferred_slot(int slot) {
    if (slot < 0 || slot >= active_slots()) return true;
    Slot & s = slots_[(size_t) slot];
    const int index = s.deferred_checkpoint;
    if (index < 0) return true;
    if (index >= kPrefixCheckpoints) {
        s.deferred_checkpoint = -1;
        return false;
    }
    NemochonkSnapshot & snap = owner_.snapshots_[index];
    if (!snap.deferred || snap.live_slot != slot) {
        s.deferred_checkpoint = -1;
        return true;
    }
    const int tokens = snap.cur_pos;
    NemochonkSnapshot tmp;
    if (!save_checkpoint(slot, index, tmp, tokens, snap.tokens,
                         /*logits=*/nullptr, /*n_vocab=*/0, /*state_only=*/false)) {
        free_nemochonk_snapshot(tmp);
        return false;
    }
    std::vector<int32_t> saved_tokens = std::move(snap.tokens);
    s.deferred_checkpoint = -1;
    free_nemochonk_snapshot(snap);
    std::swap(snap, tmp);
    snap.tokens = std::move(saved_tokens);
    snap.has_tokens = true;
    snap.deferred = false;
    snap.state_only = false;
    snap.live_slot = -1;
    snap.stored_bytes = nemochonk_snapshot_actual_bytes(snap);
    std::fprintf(stderr,
        "[nemochonk-pc] flushed deferred checkpoint=%d slot=%d tokens=%d bytes=%zu\n",
        index + 1, slot, tokens, snap.stored_bytes);
    return true;
}

void NemochonkBatchEngine::flush_or_drop_deferred_slot(int slot) {
    if (flush_deferred_slot(slot)) return;
    if (slot < 0 || slot >= active_slots()) return;
    Slot & s = slots_[(size_t) slot];
    const int index = s.deferred_checkpoint;
    s.deferred_checkpoint = -1;
    if (index >= 0 && index < kPrefixCheckpoints) {
        free_nemochonk_snapshot(owner_.snapshots_[index]);
    }
}

bool NemochonkBatchEngine::flush_all_deferred_slots() {
    const int n = active_slots();
    for (int i = 0; i < n; ++i) {
        if (!flush_deferred_slot(i)) return false;
    }
    return true;
}

bool NemochonkBatchEngine::supports_prefix_store() const {
    return owner_.snap_backend_ != nullptr;
}

size_t NemochonkBatchEngine::estimate_prefix_store_bytes(int tokens) const {
    if (!supports_prefix_store() || tokens <= 0) return 0;
    const NemochonkCache & ref = owner_.cache_.ctx ? owner_.cache_ : prefix_layout_cache_;
    return nemochonk_snapshot_bytes_estimate(ref, tokens, /*state_only=*/false);
}

size_t NemochonkBatchEngine::estimate_prefix_state_bytes(int tokens) const {
    if (!supports_prefix_store() || tokens <= 0) return 0;
    const NemochonkCache & ref = owner_.cache_.ctx ? owner_.cache_ : prefix_layout_cache_;
    return nemochonk_snapshot_bytes_estimate(ref, tokens, /*state_only=*/true);
}

bool NemochonkBatchEngine::drop_prefix_kv(PrefixStoreRef checkpoint) {
    const int index = checkpoint_index(checkpoint);
    if (index < 0 || !estimate_prefix_state_bytes(checkpoint.tokens)) return false;
    NemochonkSnapshot & snap = owner_.snapshots_[index];
    if (snap.cur_pos != checkpoint.tokens || snap.cur_pos <= 0) return false;
    if (snap.deferred && snap.live_slot >= 0) {
        if (!flush_deferred_slot(snap.live_slot)) return false;
    }
    return drop_nemochonk_snapshot_rows(snap);
}

bool NemochonkBatchEngine::prefix_checkpoint_restorable(PrefixStoreRef checkpoint) const {
    const int index = checkpoint_index(checkpoint);
    if (index < 0) return false;
    const NemochonkSnapshot & snap = owner_.snapshots_[index];
    if (snap.cur_pos != checkpoint.tokens || snap.cur_pos <= 0) {
        return false;
    }
    if (snap.has_tokens && snap.tokens.size() != (size_t) checkpoint.tokens) {
        return false;
    }
    if (snap.deferred) {
        if (snap.live_slot < 0 || snap.live_slot >= active_slots()) return false;
        if (!cache_of(snap.live_slot).buf) return false;
        return slots_[(size_t) snap.live_slot].deferred_checkpoint == index &&
               cache_of(snap.live_slot).cur_pos == snap.cur_pos;
    }
    return snap.ctx != nullptr && snap.buf != nullptr;
}

void NemochonkBatchEngine::discard_prefix_store(PrefixStoreRef checkpoint) {
    const int index = checkpoint_index(checkpoint);
    if (index < 0) return;
    NemochonkSnapshot & snap = owner_.snapshots_[index];
    if (!checkpoint_active(snap)) {
        clear_deferred_checkpoint_ref(index);
        free_nemochonk_snapshot(snap);
        return;
    }
    if (snap.cur_pos == checkpoint.tokens) {
        clear_deferred_checkpoint_ref(index);
        free_nemochonk_snapshot(snap);
    }
}

bool NemochonkBatchEngine::save_checkpoint(int slot, int cp_idx,
                                           NemochonkSnapshot & destination,
                                           int tokens,
                                           const std::vector<int32_t> & token_ids,
                                           const float * logits, int n_vocab,
                                           bool state_only) {
    NemochonkCache & cache = cache_of(slot);
    const Slot & s = slots_[slot];
    if (!owner_.snap_backend_ || !cache.buf || tokens <= 0 || tokens != cache.cur_pos ||
        tokens > cache.max_ctx || (int) token_ids.size() != tokens) return false;

    // Find longest materialized dense ancestor snapshot whose tokens match
    // token_ids[0..anc.cur_pos) so attention/MTP KV rows already in RAM are
    // memcpy'd locally instead of re-DMA'd across PCIe. Exclude the disk
    // staging slot (kMaxSlots - 1).
    const NemochonkSnapshot * anc = nullptr;
    if (!state_only) {
        for (int i = 0; i < kPrefixCheckpoints; ++i) {
            if (i == cp_idx || i == ModelBackend::kMaxSlots - 1) continue;
            const NemochonkSnapshot & cand = owner_.snapshots_[i];
            if (&cand == &destination || cand.deferred || cand.state_only ||
                !cand.ctx || !cand.buf || !ggml_backend_buffer_is_host(cand.buf) ||
                !cand.has_tokens) {
                continue;
            }
            if (cand.cur_pos <= 0 || cand.cur_pos > tokens ||
                cand.tokens.size() != (size_t) cand.cur_pos) {
                continue;
            }
            if (anc && cand.cur_pos <= anc->cur_pos) continue;
            if (std::equal(cand.tokens.begin(), cand.tokens.end(), token_ids.begin())) {
                anc = &cand;
            }
        }
    }

    const bool mtp_live = s.occupied ? s.mtp_ok : s.last_mtp_ok;
    const std::vector<float> & live_pending_h = s.occupied ? s.pending_h : s.last_pending_h;
    const bool want_mtp = mtp_live && tokens <= cache.mtp_max_ctx &&
                          cache.mtp_cur_pos == cache.cur_pos &&
                          live_pending_h.size() == (size_t) owner_.w_.n_embd &&
                          cache.mtp_k && cache.mtp_v && cache.mtp_indexer_k;
    const int32_t last_tok = token_ids.empty() ? -1 : token_ids.back();

    return save_nemochonk_snapshot(cache, owner_.snap_backend_, destination,
                                   logits, n_vocab, last_tok,
                                   anc, &transfer_,
                                   want_mtp ? &live_pending_h : nullptr,
                                   /*capture_mtp=*/want_mtp,
                                   /*state_only=*/state_only);
}

bool NemochonkBatchEngine::restore_checkpoint(int slot, const NemochonkSnapshot & checkpoint,
                                              const NemochonkSnapshot * kv_source,
                                              bool skip_kv, bool skip_mtp_kv) {
    NemochonkCache & cache = cache_of(slot);
    Slot & s = slots_[slot];
    if (!cache.buf || !checkpoint.ctx || !checkpoint.buf ||
        checkpoint.cur_pos <= 0 || checkpoint.cur_pos > cache.max_ctx ||
        (checkpoint.has_tokens && checkpoint.tokens.size() != (size_t) checkpoint.cur_pos)) {
        return false;
    }
    const NemochonkSnapshot * kv_src = nullptr;
    if (!skip_kv && checkpoint.state_only) {
        if (kv_source && !kv_source->deferred && !kv_source->state_only &&
            kv_source->ctx && kv_source->buf &&
            kv_source->cur_pos >= checkpoint.cur_pos &&
            (!checkpoint.has_tokens || !kv_source->has_tokens ||
             (kv_source->tokens.size() >= (size_t) checkpoint.cur_pos &&
              std::equal(checkpoint.tokens.begin(), checkpoint.tokens.end(),
                         kv_source->tokens.begin())))) {
            kv_src = kv_source;
        } else {
            return false;
        }
    }

    std::vector<float> restored_pending_h;
    bool restored_has_mtp = false;
    if (!restore_nemochonk_snapshot(checkpoint, cache, kv_src,
                                    skip_kv, skip_mtp_kv,
                                    &transfer_, &restored_pending_h,
                                    &restored_has_mtp)) {
        return false;
    }

    const bool mtp_ok = restored_has_mtp &&
        owner_.w_.mtp.present && owner_.mtp_depth_ > 0 &&
        checkpoint.cur_pos <= cache.mtp_max_ctx &&
        restored_pending_h.size() == (size_t) owner_.w_.n_embd &&
        cache.mtp_k && cache.mtp_v && cache.mtp_indexer_k &&
        cache.verify_rollback_ok;
    s.mtp_ok = mtp_ok;
    if (mtp_ok) {
        s.pending_h = std::move(restored_pending_h);
    } else {
        s.pending_h.clear();
        cache.mtp_cur_pos = 0;
    }
    return true;
}

PrefixStoreEvent NemochonkBatchEngine::capture_inline_prefix(
        int slot, PrefixCaptureTicket ticket, const std::vector<float> & logits) {
    PrefixStoreEvent event;
    event.ticket = ticket;
    event.status = PrefixStoreEvent::Status::failed;
    const auto started = std::chrono::steady_clock::now();
    auto elapsed_us = [&started] {
        return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count();
    };
    const int index = checkpoint_index(ticket.checkpoint);
    if (!ticket.valid() || index < 0 || slot < 0 || slot >= active_slots() ||
        !slots_[(size_t) slot].occupied) {
        event.error = "invalid prefix capture boundary";
        event.elapsed_us = elapsed_us();
        return event;
    }
    Slot & s = slots_[slot];
    if (s.has_images && (s.first_image_begin <= 0 ||
                         ticket.checkpoint.tokens > s.first_image_begin)) {
        event.error = "prefix capture crosses an image token";
        event.elapsed_us = elapsed_us();
        return event;
    }
    NemochonkCache & cache = cache_of(slot);
    if (cache.cur_pos != ticket.checkpoint.tokens ||
        s.prefill_pos != ticket.checkpoint.tokens ||
        ticket.checkpoint.tokens <= 0 ||
        ticket.checkpoint.tokens > (int) s.prompt.size()) {
        event.error = "prefix capture is not at a prefill boundary";
        event.elapsed_us = elapsed_us();
        return event;
    }
    // Materialize any deferred incumbent owned by a different live slot before
    // capturing so displacement preserves it for the L3 Disk Session Cache.
    NemochonkSnapshot & destination = owner_.snapshots_[index];
    if (destination.deferred && destination.live_slot >= 0 &&
        destination.live_slot != slot) {
        flush_deferred_slot(destination.live_slot);
    }
    std::vector<int32_t> tokens(s.prompt.begin(), s.prompt.begin() + ticket.checkpoint.tokens);
    const float * lp = logits.empty() ? nullptr : logits.data();
    const int n_vocab = logits.empty() ? 0 : (int) logits.size();
    NemochonkSnapshot tmp;
    if (!save_checkpoint(slot, index, tmp, ticket.checkpoint.tokens, tokens,
                         lp, n_vocab, /*state_only=*/false)) {
        event.error = "nemochonk prefix capture failed";
        event.elapsed_us = elapsed_us();
        return event;
    }
    free_nemochonk_snapshot(owner_.displaced_snapshots_[index]);
    if (destination.ctx != nullptr) {
        std::swap(owner_.displaced_snapshots_[index], destination);
    }
    clear_deferred_checkpoint_ref(index);
    free_nemochonk_snapshot(destination);
    std::swap(destination, tmp);
    destination.tokens = std::move(tokens);
    destination.has_tokens = true;
    destination.deferred = false;
    destination.state_only = false;
    destination.live_slot = -1;
    destination.stored_bytes = nemochonk_snapshot_actual_bytes(destination);
    event.status = PrefixStoreEvent::Status::saved;
    event.bytes = destination.stored_bytes;
    event.elapsed_us = elapsed_us();
    std::fprintf(stderr,
        "[nemochonk-pc] saved checkpoint=%llu slot=%d tokens=%d bytes=%zu time_ms=%.1f\n",
        (unsigned long long) ticket.checkpoint.id, slot, ticket.checkpoint.tokens,
        event.bytes, (double) event.elapsed_us / 1000.0);
    return event;
}

bool NemochonkBatchEngine::arm_followup_capture(
        int slot, PrefixCaptureTicket ticket, int restored_tokens) {
    if (slot < 0 || slot >= active_slots() || !slots_[(size_t) slot].occupied) return false;
    if (!ticket.valid() || checkpoint_index(ticket.checkpoint) < 0) return false;
    Slot & s = slots_[slot];
    if (s.has_images && (s.first_image_begin <= 0 ||
                         ticket.checkpoint.tokens > s.first_image_begin)) {
        return false;
    }
    if (ticket.checkpoint.tokens <= restored_tokens ||
        ticket.checkpoint.tokens <= s.prefill_pos ||
        ticket.checkpoint.tokens > (int) s.prompt.size()) return false;
    s.pending_capture = ticket;
    return true;
}

BatchEngine::AdmitResult NemochonkBatchEngine::admit_with_prefix(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, const PrefixStorePlan & plan) {
    AdmitResult result;
    if (owner_.held_ != NemochonkBackend::Held::all ||
        !owner_.cache_.buf || active_slots() < n_slots_ ||
        (n_slots_ > 1 && !owner_.slot_states_.buf)) {
        result.status = AdmitResult::Status::failed;
        result.error = "nemochonk model is released";
        return result;
    }
    const int index = plan.restore.valid() ? checkpoint_index(plan.restore) : -1;
    const bool prefix_ok = index >= 0 && plan.restore.tokens > 0 &&
        plan.restore.tokens < (int) prompt.size() &&
        prefix_checkpoint_restorable(plan.restore) &&
        (!owner_.snapshots_[index].has_tokens ||
         (owner_.snapshots_[index].tokens.size() == (size_t) plan.restore.tokens &&
          std::equal(owner_.snapshots_[index].tokens.begin(),
                     owner_.snapshots_[index].tokens.end(), prompt.begin())));
    const int restore_tokens = prefix_ok ? plan.restore.tokens : 0;
    const int slot = pick_slot(prompt, restore_tokens);
    if (slot < 0) {
        result.status = AdmitResult::Status::busy;
        result.error = "all NemoChonk slots are busy";
        return result;
    }
    if (prompt.empty()) {
        result.status = AdmitResult::Status::failed;
        result.error = "empty prompt";
        return result;
    }
    if ((int) prompt.size() > max_context()) {
        result.status = AdmitResult::Status::capacity_exceeded;
        result.error = "prompt exceeds the NemoChonk context";
        return result;
    }

    auto init_slot = [&](int sl) {
        Slot & s = slots_[sl];
        s.occupied = true;
        s.request_id = request_id;
        s.sampler = sampler;
        s.rng.seed(request_rng_seed(sampler));
        s.prompt = prompt;
        s.prefill_pos = 0;
        s.history.clear();
        s.pending = -1;
        s.pending_h.clear();
        s.mtp_ok = false;
        s.image_handle.reset();
        s.image_rows = NemochonkImageRows{};
        s.has_images = false;
        s.first_image_begin = -1;
        s.live_dirty = false;
        s.last_used_seq = ++use_seq_;
        s.prefill_cuts = plan.restore_points;
        std::sort(s.prefill_cuts.begin(), s.prefill_cuts.end());
        s.prefill_cuts.erase(std::unique(s.prefill_cuts.begin(), s.prefill_cuts.end()),
                             s.prefill_cuts.end());
        s.pending_capture = {};
    };

    Slot & s = slots_[slot];
    NemochonkCache & cache = cache_of(slot);

    if (!plan.restore.valid()) {
        flush_or_drop_deferred_slot(slot);
        reset_recurrent_only(slot);
        init_slot(slot);
        s.mtp_ok = owner_.w_.mtp.present && cache.mtp_k &&
                   cache.verify_rollback_ok && owner_.mtp_depth_ > 0;
        result.status = AdmitResult::Status::admitted;
        result.slot = slot;
        if (arm_followup_capture(slot, plan.capture, 0)) {
            result.prefix_store.capture = plan.capture;
        }
        return result;
    }

    const auto started = std::chrono::steady_clock::now();
    auto elapsed_us = [&started] {
        return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count();
    };
    const bool fast_a = prefix_ok &&
        !s.live_dirty && !s.last_had_images &&
        cache.cur_pos == plan.restore.tokens &&
        (int) s.last_committed_tokens.size() == plan.restore.tokens &&
        std::equal(s.last_committed_tokens.begin(),
                   s.last_committed_tokens.end(), prompt.begin());
    const bool fast_b = prefix_ok && !fast_a &&
        !s.live_dirty && !s.last_had_images &&
        cache.cur_pos >= plan.restore.tokens &&
        (int) s.last_committed_tokens.size() >= plan.restore.tokens &&
        std::equal(prompt.begin(), prompt.begin() + plan.restore.tokens,
                   s.last_committed_tokens.begin());

    bool restored = false;
    if (fast_a) {
        if (s.deferred_checkpoint == index) {
            // Consume live-deferred checkpoint directly: zero DMA and avoids
            // leaving a stale checkpoint entry once this slot advances.
            s.deferred_checkpoint = -1;
            free_nemochonk_snapshot(owner_.snapshots_[index]);
        } else if (s.deferred_checkpoint >= 0) {
            flush_or_drop_deferred_slot(slot);
        }
        init_slot(slot);
        s.prefill_pos = plan.restore.tokens;
        s.mtp_ok = s.last_mtp_ok &&
                   owner_.w_.mtp.present &&
                   cache.mtp_k && cache.mtp_v && cache.mtp_indexer_k &&
                   cache.verify_rollback_ok &&
                   owner_.mtp_depth_ > 0 &&
                   plan.restore.tokens <= cache.mtp_max_ctx &&
                   s.last_pending_h.size() == (size_t) owner_.w_.n_embd;
        if (s.mtp_ok) s.pending_h = s.last_pending_h;
        restored = true;
        result.status = AdmitResult::Status::admitted;
        result.slot = slot;
        result.prefix_store.restored = plan.restore;
        std::fprintf(stderr,
            "[nemochonk-pc] l1-hit (0ms) checkpoint=%llu slot=%d tokens=%d\n",
            (unsigned long long) plan.restore.id, slot, plan.restore.tokens);
    } else if (fast_b) {
        if (s.deferred_checkpoint >= 0 && s.deferred_checkpoint != index) {
            flush_or_drop_deferred_slot(slot);
        }
        NemochonkSnapshot & cp = owner_.snapshots_[index];
        bool donor_ok = true;
        if (cp.deferred) {
            donor_ok = cp.live_slot >= 0 && cp.live_slot < active_slots() &&
                       flush_deferred_slot(cp.live_slot);
        }
        if (donor_ok && !cp.deferred) {
            const bool skip_mtp_kv = s.last_mtp_ok &&
                                     plan.restore.tokens <= cache.mtp_max_ctx;
            init_slot(slot);
            if (restore_checkpoint(slot, cp, nullptr, /*skip_kv=*/true,
                                   /*skip_mtp_kv=*/skip_mtp_kv)) {
                s.prefill_pos = plan.restore.tokens;
                if ((int) s.last_committed_tokens.size() > plan.restore.tokens) {
                    s.last_committed_tokens.resize((size_t) plan.restore.tokens);
                }
                restored = true;
                result.status = AdmitResult::Status::admitted;
                result.slot = slot;
                result.prefix_store.restored = plan.restore;
                const uint64_t us = elapsed_us();
                std::fprintf(stderr,
                    "[nemochonk-pc] l1-kv-skip checkpoint=%llu slot=%d tokens=%d time_ms=%.1f\n",
                    (unsigned long long) plan.restore.id, slot, plan.restore.tokens,
                    (double) us / 1000.0);
            }
        }
    } else if (prefix_ok) {
        flush_or_drop_deferred_slot(slot);
        NemochonkSnapshot & cp = owner_.snapshots_[index];
        bool donor_ok = true;
        if (cp.deferred) {
            donor_ok = cp.live_slot >= 0 && cp.live_slot < active_slots() &&
                       flush_deferred_slot(cp.live_slot);
        }
        const NemochonkSnapshot * kv_source = nullptr;
        if (donor_ok && !cp.deferred && cp.state_only) {
            const int kv_index = checkpoint_index(plan.restore_kv);
            if (kv_index >= 0 && kv_index != index) {
                NemochonkSnapshot & kv_cp = owner_.snapshots_[kv_index];
                if (kv_cp.deferred && kv_cp.live_slot >= 0 && kv_cp.live_slot < active_slots()) {
                    flush_deferred_slot(kv_cp.live_slot);
                }
                const bool kv_tokens_ok = !cp.has_tokens || !kv_cp.has_tokens ||
                    (kv_cp.tokens.size() >= (size_t) plan.restore.tokens &&
                     std::equal(cp.tokens.begin(), cp.tokens.end(), kv_cp.tokens.begin()));
                if (!kv_cp.deferred && !kv_cp.state_only &&
                    kv_cp.ctx && kv_cp.buf &&
                    kv_cp.cur_pos >= plan.restore.tokens && kv_tokens_ok) {
                    kv_source = &kv_cp;
                }
            }
        }
        if (donor_ok && !cp.deferred && (!cp.state_only || kv_source != nullptr)) {
            reset_recurrent_only(slot);
            init_slot(slot);
            if (restore_checkpoint(slot, cp, kv_source, /*skip_kv=*/false,
                                   /*skip_mtp_kv=*/false)) {
                s.prefill_pos = plan.restore.tokens;
                if (cp.has_tokens) {
                    s.last_committed_tokens = cp.tokens;
                } else {
                    s.last_committed_tokens.assign(
                        prompt.begin(), prompt.begin() + plan.restore.tokens);
                }
                restored = true;
                result.status = AdmitResult::Status::admitted;
                result.slot = slot;
                result.prefix_store.restored = plan.restore;
                const uint64_t us = elapsed_us();
                std::fprintf(stderr,
                    "[nemochonk-pc] restored checkpoint=%llu slot=%d tokens=%d time_ms=%.1f\n",
                    (unsigned long long) plan.restore.id, slot, plan.restore.tokens,
                    (double) us / 1000.0);
            }
        }
    }

    if (!restored) {
        if (plan.restore.valid()) discard_prefix_store(plan.restore);
        flush_or_drop_deferred_slot(slot);
        reset_recurrent_only(slot);
        init_slot(slot);
        s.mtp_ok = owner_.w_.mtp.present && cache.mtp_k &&
                   cache.verify_rollback_ok && owner_.mtp_depth_ > 0;
        result.status = AdmitResult::Status::admitted;
        result.slot = slot;
        result.prefix_store.invalidated = plan.restore;
    }
    result.prefix_store.restore_attempted = true;
    result.prefix_store.restore_elapsed_us = elapsed_us();
    if (!result.prefix_store.invalidated.valid() &&
        arm_followup_capture(slot, plan.capture, result.prefix_store.restored.tokens)) {
        result.prefix_store.capture = plan.capture;
    }
    return result;
}

bool NemochonkBatchEngine::slot_committed_history(
        int slot, std::vector<int32_t> & out) const {
    if (slot < 0 || slot >= active_slots() || !slots_[(size_t) slot].occupied) return false;
    const Slot & s = slots_[slot];
    if (s.has_images) return false;
    const size_t committed_gen = s.history.empty() ? 0 : s.history.size() - 1;
    const int pos = cache_of(slot).cur_pos;
    if (pos != (int) s.prompt.size() + (int) committed_gen) return false;
    out.clear();
    out.reserve((size_t) pos);
    out.insert(out.end(), s.prompt.begin(), s.prompt.end());
    out.insert(out.end(), s.history.begin(), s.history.begin() + (ptrdiff_t) committed_gen);
    return (int) out.size() == pos;
}

PrefixStoreEvent NemochonkBatchEngine::capture_slot_prefix(
        int slot, PrefixCaptureTicket ticket) {
    PrefixStoreEvent event;
    event.ticket = ticket;
    event.status = PrefixStoreEvent::Status::failed;
    const auto started = std::chrono::steady_clock::now();
    auto elapsed_us = [&started] {
        return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count();
    };
    const int index = checkpoint_index(ticket.checkpoint);
    if (!ticket.valid() || index < 0 || slot < 0 || slot >= active_slots() ||
        !slots_[(size_t) slot].occupied) {
        event.error = "invalid prefix capture";
        event.elapsed_us = elapsed_us();
        return event;
    }
    if (slots_[slot].live_dirty) {
        event.error = "slot state is invalid";
        event.elapsed_us = elapsed_us();
        return event;
    }
    std::vector<int32_t> tokens;
    if (!slot_committed_history(slot, tokens) ||
        cache_of(slot).cur_pos != ticket.checkpoint.tokens ||
        tokens.size() != (size_t) ticket.checkpoint.tokens || tokens.empty()) {
        event.error = "prefix capture does not match the committed history";
        event.elapsed_us = elapsed_us();
        return event;
    }
    if (slots_[slot].deferred_checkpoint >= 0 &&
        slots_[slot].deferred_checkpoint != index) {
        flush_or_drop_deferred_slot(slot);
    }
    NemochonkSnapshot & destination = owner_.snapshots_[index];
    if (destination.deferred && destination.live_slot >= 0 &&
        destination.live_slot != slot) {
        flush_deferred_slot(destination.live_slot);
    }
    free_nemochonk_snapshot(owner_.displaced_snapshots_[index]);
    if (destination.ctx != nullptr) {
        std::swap(owner_.displaced_snapshots_[index], destination);
    }
    clear_deferred_checkpoint_ref(index);
    free_nemochonk_snapshot(destination);
    destination.cur_pos = (int) tokens.size();
    destination.last_tok = tokens.back();
    destination.tokens = std::move(tokens);
    destination.has_tokens = true;
    destination.deferred = true;
    destination.state_only = false;
    destination.live_slot = slot;
    destination.stored_bytes = estimate_prefix_store_bytes(destination.cur_pos);
    slots_[slot].deferred_checkpoint = index;

    event.status = PrefixStoreEvent::Status::saved;
    event.bytes = destination.stored_bytes;
    event.elapsed_us = elapsed_us();
    std::fprintf(stderr,
        "[nemochonk-pc] deferred checkpoint=%llu slot=%d tokens=%d bytes=%zu time_ms=%.1f\n",
        (unsigned long long) ticket.checkpoint.id, slot, ticket.checkpoint.tokens,
        event.bytes, (double) event.elapsed_us / 1000.0);
    return event;
}

int NemochonkBatchEngine::max_context() const {
    return owner_.context_limit();
}

bool NemochonkBatchEngine::supports_images() const {
    return owner_.image_input_;
}

bool NemochonkBatchEngine::token_is_eos(int32_t token) const {
    return (owner_.w_.eos_id >= 0 && token == owner_.w_.eos_id) ||
           (owner_.w_.eos_chat_id >= 0 && token == owner_.w_.eos_chat_id);
}

int NemochonkBatchEngine::max_decode_tokens() const {
    return owner_.mtp_depth_ > 0 ? owner_.mtp_depth_ + 1 : 1;
}

void NemochonkBatchEngine::reset_recurrent_only(int slot) {
    Slot & s = slots_[slot];
    NemochonkCache & cache = cache_of(slot);
    if (cache.backend) {
        ggml_backend_synchronize(cache.backend);
    }
    for (int il = 0; il < cache.n_layer; ++il) {
        if (cache.state[il]) {
            ggml_backend_tensor_memset(cache.state[il], 0, 0, ggml_nbytes(cache.state[il]));
        }
        if (cache.conv[il]) {
            ggml_backend_tensor_memset(cache.conv[il], 0, 0, ggml_nbytes(cache.conv[il]));
        }
    }
    if (cache.spec_slot0) {
        const int32_t slab = 0;
        ggml_backend_tensor_set(cache.spec_slot0, &slab, 0, sizeof slab);
    }
    cache.cur_pos = 0;
    cache.mtp_cur_pos = 0;
    s.last_committed_tokens.clear();
    s.last_mtp_ok = false;
    s.last_pending_h.clear();
    s.last_had_images = false;
    s.live_dirty = false;
}

void NemochonkBatchEngine::reset_slot_state(int slot) {
    flush_or_drop_deferred_slot(slot);
    Slot & s = slots_[slot];
    s.request_id = 0;
    s.prompt.clear();
    s.prefill_pos = 0;
    s.history.clear();
    s.pending = -1;
    s.pending_h.clear();
    s.mtp_ok = false;
    s.image_handle.reset();
    s.image_rows = NemochonkImageRows{};
    s.has_images = false;
    s.first_image_begin = -1;
    s.prefill_cuts.clear();
    s.pending_capture = {};
    if (cache_of(slot).buf) reset_recurrent_only(slot);
    else cache_of(slot).cur_pos = 0;
}

BatchEngine::AdmitResult NemochonkBatchEngine::admit(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler) {
    return admit_impl(request_id, prompt, sampler);
}

BatchEngine::AdmitResult NemochonkBatchEngine::admit_bounded(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, int max_new_tokens, const AdmitMeta & meta) {
    (void) max_new_tokens;
    (void) meta;
    return admit_impl(request_id, prompt, sampler);
}

BatchEngine::AdmitResult NemochonkBatchEngine::admit_images(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, const ImagePromptHandle & images,
        const PrefixStorePlan * prefix) {
    AdmitResult refused;
    refused.status = AdmitResult::Status::failed;
    if (!supports_images()) {
        refused.error = "this model was started without --mmproj";
        return refused;
    }
    const auto * payload = dynamic_cast<const NemochonkImagePrompt *>(images.get());
    if (!payload || payload->owner != &owner_ || !payload->matches(prompt)) {
        refused.error = "image binding does not match this prompt";
        return refused;
    }
    std::string error;
    NemochonkImageRows rows;
    if (!owner_.encode_images(*payload, rows, error)) {
        refused.error = error.empty() ? "image encoding failed" : error;
        return refused;
    }
    const int first_img = payload->first_image_begin();
    const bool use_prefix = prefix && first_img > 0 &&
        (prefix->restore.valid() || prefix->capture.valid()) &&
        (!prefix->restore.valid() || prefix->restore.tokens <= first_img) &&
        (!prefix->capture.valid() || prefix->capture.checkpoint.tokens <= first_img);
    AdmitResult result = use_prefix
        ? admit_with_prefix(request_id, prompt, sampler, *prefix)
        : admit_impl(request_id, prompt, sampler);
    if (result.status != AdmitResult::Status::admitted) return result;

    Slot & s = slots_[result.slot];
    s.image_handle = images;
    s.image_rows = std::move(rows);
    s.image_rows.prompt = payload;
    s.has_images = true;
    s.first_image_begin = first_img;
    return result;
}

BatchEngine::AdmitResult NemochonkBatchEngine::admit_impl(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler) {
    AdmitResult result;
    if (owner_.held_ != NemochonkBackend::Held::all ||
        !owner_.cache_.buf || active_slots() < n_slots_ ||
        (n_slots_ > 1 && !owner_.slot_states_.buf)) {
        result.status = AdmitResult::Status::failed;
        result.error = "nemochonk model is released";
        return result;
    }
    const int slot = pick_slot(prompt, /*restore_tokens=*/0);
    if (slot < 0) {
        result.status = AdmitResult::Status::busy;
        result.error = "all NemoChonk slots are busy";
        return result;
    }
    if (prompt.empty()) {
        result.status = AdmitResult::Status::failed;
        result.error = "empty prompt";
        return result;
    }
    if ((int) prompt.size() > max_context()) {
        result.status = AdmitResult::Status::capacity_exceeded;
        result.error = "prompt exceeds the NemoChonk context";
        return result;
    }

    reset_slot_state(slot);
    Slot & s = slots_[slot];
    s.occupied = true;
    s.request_id = request_id;
    s.sampler = sampler;
    s.rng.seed(request_rng_seed(sampler));
    s.prompt = prompt;
    s.prefill_pos = 0;
    s.last_used_seq = ++use_seq_;
    s.mtp_ok = owner_.w_.mtp.present && cache_of(slot).mtp_k &&
               cache_of(slot).verify_rollback_ok && owner_.mtp_depth_ > 0;

    result.status = AdmitResult::Status::admitted;
    result.slot = slot;
    return result;
}

void NemochonkBatchEngine::retire(int slot) {
    if (slot < 0 || slot >= active_slots()) return;
    Slot & s = slots_[slot];
    NemochonkCache & cache = cache_of(slot);
    if (s.occupied) {
        std::vector<int32_t> committed;
        if (!s.live_dirty && !s.has_images && cache.cur_pos > 0 &&
            slot_committed_history(slot, committed)) {
            s.last_committed_tokens = std::move(committed);
            s.last_mtp_ok = s.mtp_ok;
            if (s.mtp_ok) s.last_pending_h = s.pending_h;
            else s.last_pending_h.clear();
            s.last_had_images = false;
        } else {
            if (s.deferred_checkpoint >= 0 && s.deferred_checkpoint < kPrefixCheckpoints) {
                const int cp_idx = s.deferred_checkpoint;
                s.deferred_checkpoint = -1;
                free_nemochonk_snapshot(owner_.snapshots_[cp_idx]);
                owner_.snapshot_drop_displaced(cp_idx);
            }
            s.last_committed_tokens.clear();
            s.last_mtp_ok = false;
            s.last_pending_h.clear();
            s.last_had_images = s.has_images;
            cache.cur_pos = 0;
            cache.mtp_cur_pos = 0;
        }
        s.last_used_seq = ++use_seq_;
    }
    s.occupied = false;
    s.image_handle.reset();
    s.image_rows = NemochonkImageRows{};
    s.has_images = false;
    s.first_image_begin = -1;
    s.prefill_cuts.clear();
    s.pending_capture = {};
    // Do NOT clear GPU KV (cache.buf) or reset cache.cur_pos on retire().
}

StepPlanLimits NemochonkBatchEngine::step_plan_limits(int decode_rows) const {
    const int n = active_slots();
    const int granule = std::max(1, owner_.chunk_);
    const int prefill_slots = n - std::clamp(decode_rows, 0, n);
    if (decode_rows > 0) {
        const int sequences = std::min(prefill_slots, 1);
        return {sequences, granule, sequences * granule, granule, 0.5, 2048};
    }
    return {prefill_slots, granule, prefill_slots * granule, granule};
}

bool NemochonkBatchEngine::embed_tokens(const int32_t * tokens, int n,
                                        std::vector<float> & out) {
    if (n <= 0) return false;
    out.resize((size_t) owner_.w_.n_embd * (size_t) n);
    return owner_.w_.embedder.embed(tokens, n, out.data());
}

bool NemochonkBatchEngine::rollback_slot(int slot, int total_rows, int retained_rows) {
    NemochonkCache & cache = cache_of(slot);
    if (!cache.verify_rollback_ok || retained_rows < 1 || retained_rows > total_rows) {
        return false;
    }
    const int r = owner_.w_.ssm_householder;
    std::vector<ggml_cuda_gdn_chain_commit_layer> layers;
    layers.reserve((size_t) owner_.w_.n_layer);
    for (int il = 0; il < owner_.w_.n_layer; ++il) {
        if (il < (int) cache.spec_log.size() && cache.spec_log[il] && cache.state[il]) {
            layers.push_back({(const float *) cache.spec_log[il]->data,
                              (const float *) cache.state[il]->data,
                              (float *) cache.state[il]->data});
        }
    }
    if (layers.empty()) return false;
    if (!ggml_backend_cuda_gdn_chain_commit(owner_.backend_, layers.data(),
                                            (int) layers.size(),
                                            owner_.w_.ssm_d_state, owner_.w_.ssm_n_group,
                                            (int64_t) total_rows * r, retained_rows * r)) {
        return false;
    }
    if (ggml_backend_is_cuda(owner_.backend_)) {
        std::vector<ggml_cuda_copy_desc> copies;
        copies.reserve((size_t) owner_.w_.n_layer);
        for (int il = 0; il < owner_.w_.n_layer; ++il) {
            if (il < (int) cache.spec_conv_rows.size() &&
                retained_rows - 1 < (int) cache.spec_conv_rows[il].size() &&
                cache.spec_conv_rows[il][retained_rows - 1] && cache.conv[il]) {
                ggml_tensor * src = cache.spec_conv_rows[il][retained_rows - 1];
                copies.push_back({src->data, cache.conv[il]->data, ggml_nbytes(src)});
            }
        }
        if (!copies.empty()) {
            ggml_backend_cuda_copy_batch_async(owner_.backend_, copies.data(), (int) copies.size());
        }
    } else {
        for (int il = 0; il < owner_.w_.n_layer; ++il) {
            if (il < (int) cache.spec_conv_rows.size() &&
                retained_rows - 1 < (int) cache.spec_conv_rows[il].size() &&
                cache.spec_conv_rows[il][retained_rows - 1] && cache.conv[il]) {
                ggml_backend_tensor_copy_async(owner_.backend_, owner_.backend_,
                    cache.spec_conv_rows[il][retained_rows - 1], cache.conv[il]);
            }
        }
    }
    return true;
}

BatchEngine::PrefillOutput NemochonkBatchEngine::prefill_slot(int slot, int max_tokens) {
    PrefillOutput out;
    out.slot = slot;
    if (slot < 0 || slot >= active_slots() || !slots_[(size_t) slot].occupied) {
        out.status = PrefillOutput::Status::failed;
        out.error = "invalid prefill slot";
        return out;
    }
    Slot & s = slots_[slot];
    NemochonkCache & cache = cache_of(slot);
    const int total = (int) s.prompt.size();
    const int pos = s.prefill_pos;
    const int adaptive = nemochonk_prefill_chunk_for_pos(
        pos, owner_.chunk_, cache.max_ctx, cache.max_ctx_pad);
    int n = std::min({max_tokens, adaptive, total - pos});
    for (int cut : s.prefill_cuts) {
        if (cut > pos) {
            n = std::min(n, cut - pos);
            break;
        }
    }
    if (s.pending_capture.valid() && pos < s.pending_capture.checkpoint.tokens) {
        n = std::min(n, s.pending_capture.checkpoint.tokens - pos);
    }
    if (n <= 0) {
        out.status = PrefillOutput::Status::failed;
        out.error = "empty prefill slice";
        return out;
    }
    if (pos + n > cache.max_ctx) {
        out.status = PrefillOutput::Status::failed;
        out.error = "prompt exceeds context";
        return out;
    }

    std::vector<float> embed;
    if (!embed_tokens(s.prompt.data() + pos, n, embed)) {
        invalidate_slot_live_state(slot);
        out.status = PrefillOutput::Status::failed;
        out.error = "embedding failed";
        return out;
    }
    if (s.has_images && s.image_rows.prompt) {
        s.image_rows.overwrite(embed.data(), pos, n, owner_.w_.n_embd);
    }

    const bool want_hidden = s.mtp_ok;
    std::vector<float> logits;
    std::vector<float> hidden;
    if (!nemochonk_graph_forward_ex(owner_.backend_, owner_.expert_backend_,
                                    owner_.sched_, owner_.w_, cache,
                                    pos, n, embed.data(), false, want_hidden, false,
                                    logits, hidden)) {
        invalidate_slot_live_state(slot);
        out.status = PrefillOutput::Status::failed;
        out.error = luce_last_error();
        return out;
    }

    if (s.mtp_ok) {
        if (pos + n > cache.mtp_max_ctx) {
            s.mtp_ok = false;
            s.pending_h.clear();
            cache.mtp_cur_pos = 0;
        } else {
            const int n_embd = owner_.w_.n_embd;
            std::vector<float> hidden_in((size_t) n_embd * (size_t) n, 0.0f);
            if ((int) s.pending_h.size() == n_embd) {
                std::memcpy(hidden_in.data(), s.pending_h.data(), sizeof(float) * (size_t) n_embd);
            }
            for (int j = 1; j < n; ++j) {
                std::memcpy(hidden_in.data() + (size_t) j * n_embd,
                            hidden.data() + (size_t) (j - 1) * n_embd,
                            sizeof(float) * (size_t) n_embd);
            }
            if (!nemochonk_mtp_kv_update(owner_.backend_, owner_.expert_backend_,
                                         owner_.kv_sched_, owner_.w_, cache,
                                         pos, n, embed.data(), hidden_in.data())) {
                s.mtp_ok = false;
                s.pending_h.clear();
                cache.mtp_cur_pos = 0;
            } else {
                cache.mtp_cur_pos = pos + n;
                s.pending_h.assign(hidden.end() - n_embd, hidden.end());
            }
        }
    }

    cache.cur_pos = pos + n;
    s.prefill_pos = pos + n;

    if (s.pending_capture.valid() &&
        s.prefill_pos == s.pending_capture.checkpoint.tokens) {
        const PrefixCaptureTicket ticket = s.pending_capture;
        s.pending_capture = {};
        out.prefix_store = capture_inline_prefix(slot, ticket, logits);
    }

    if (s.prefill_pos >= total) {
        if (logits.size() != (size_t) owner_.w_.n_vocab) {
            if (out.prefix_store.status == PrefixStoreEvent::Status::saved) {
                const int cp_idx = checkpoint_index(out.prefix_store.ticket.checkpoint);
                if (cp_idx >= 0) {
                    clear_deferred_checkpoint_ref(cp_idx);
                    free_nemochonk_snapshot(owner_.snapshots_[cp_idx]);
                    if (owner_.displaced_snapshots_[cp_idx].ctx != nullptr) {
                        std::swap(owner_.snapshots_[cp_idx], owner_.displaced_snapshots_[cp_idx]);
                    }
                    free_nemochonk_snapshot(owner_.displaced_snapshots_[cp_idx]);
                }
                out.prefix_store = {};
            }
            invalidate_slot_live_state(slot);
            out.status = PrefillOutput::Status::failed;
            out.error = "missing prefill logits";
            return out;
        }
        const int32_t tok = sample_logits(logits.data(), owner_.w_.n_vocab,
                                          s.sampler, s.history, s.rng);
        s.history.push_back(tok);
        s.pending = tok;
        // Initialize per-request dynamic 32K Q4_0 Anti-Cone draft shortlist.
        nemochonk_draft_shortlist_reset(cache, owner_.w_, s.prompt.data(), (int) s.prompt.size());
        nemochonk_draft_shortlist_observe(cache, owner_.w_, &tok, 1);
        out.status = PrefillOutput::Status::completed;
        out.token = tok;
    } else {
        out.status = PrefillOutput::Status::advanced;
    }
    return out;
}

BatchEngine::DecodeOutput NemochonkBatchEngine::decode_ar(int slot, int32_t input_token) {
    DecodeOutput out;
    out.slot = slot;
    Slot & s = slots_[slot];
    NemochonkCache & cache = cache_of(slot);
    const int pos = cache.cur_pos;
    if (pos + 1 > cache.max_ctx) {
        invalidate_slot_live_state(slot);
        out.failed = true;
        out.error = "context overflow";
        return out;
    }
    std::vector<float> embed;
    if (!embed_tokens(&input_token, 1, embed)) {
        invalidate_slot_live_state(slot);
        out.failed = true;
        out.error = "embedding failed";
        return out;
    }
    std::vector<float> logits, hidden;
    const bool want_hidden = s.mtp_ok;
    const bool use_gpu_greedy = is_gpu_greedy_sampler(s.sampler);
    int32_t greedy_tok = -1;
    if (!nemochonk_graph_forward_ex(owner_.backend_, owner_.expert_backend_,
                                    owner_.sched_, owner_.w_, cache,
                                    pos, 1, embed.data(), false, want_hidden, false,
                                    logits, hidden, false, nullptr,
                                    use_gpu_greedy ? &greedy_tok : nullptr)) {
        invalidate_slot_live_state(slot);
        out.failed = true;
        out.error = luce_last_error();
        return out;
    }
    if (s.mtp_ok) {
        const int n_embd = owner_.w_.n_embd;
        std::vector<float> old_hidden((size_t) n_embd, 0.0f);
        if ((int) s.pending_h.size() == n_embd) {
            std::memcpy(old_hidden.data(), s.pending_h.data(), sizeof(float) * (size_t) n_embd);
        }
        if (pos + 1 > cache.mtp_max_ctx ||
            !nemochonk_mtp_kv_update(owner_.backend_, owner_.expert_backend_,
                                     owner_.kv_sched_, owner_.w_, cache,
                                     pos, 1, embed.data(), old_hidden.data())) {
            s.mtp_ok = false;
            s.pending_h.clear();
            cache.mtp_cur_pos = 0;
        } else {
            cache.mtp_cur_pos = pos + 1;
            s.pending_h.assign(hidden.begin(), hidden.end());
        }
    }
    cache.cur_pos = pos + 1;
    int32_t tok = greedy_tok;
    if (!use_gpu_greedy) {
        if (logits.size() != (size_t) owner_.w_.n_vocab) {
            invalidate_slot_live_state(slot);
            out.failed = true;
            out.error = "missing decode logits";
            return out;
        }
        tok = sample_logits(logits.data(), owner_.w_.n_vocab,
                            s.sampler, s.history, s.rng);
    }
    s.history.push_back(tok);
    s.pending = tok;
    nemochonk_draft_shortlist_observe(cache, owner_.w_, &tok, 1);
    out.token = tok;
    return out;
}

BatchEngine::DecodeOutput NemochonkBatchEngine::decode_mtp(
        int slot, int32_t input_token, int k) {
    DecodeOutput out;
    out.slot = slot;
    Slot & s = slots_[slot];
    NemochonkCache & cache = cache_of(slot);
    const int pos = cache.cur_pos;
    const int n_embd = owner_.w_.n_embd;
    const int vocab = owner_.w_.n_vocab;

    if (pos + k + 1 > cache.max_ctx || pos + k + 1 > cache.mtp_max_ctx) {
        return decode_ar(slot, input_token);
    }

    const bool use_gpu_greedy = is_gpu_greedy_sampler(s.sampler);
    const bool use_stochastic_spec =
        !use_gpu_greedy && stochastic_spec_eligible(s.sampler);
    const bool use_mze =
        use_stochastic_spec && owner_.cfg_.spec_verify_mode == ZeSpecMode::Monotone &&
        ze_spec_eligible(s.sampler);
    const bool draft_stochastic = use_stochastic_spec && !use_mze;

    constexpr int kSpecTopK = 64;
    const bool no_penalties = (s.sampler.rep_pen <= 1.0f && s.sampler.freq_pen == 0.0f && s.sampler.pres_pen == 0.0f);
    const bool gpu_cand_ok = gpu_argmax_enabled();
    const bool draft_use_topk =
        draft_stochastic && no_penalties && gpu_cand_ok && vocab > kSpecTopK &&
        owner_.w_.mtp.layer.expert_on_target;
    const bool target_topk_eligible =
        (s.sampler.min_p > 0.0f) ||
        (s.sampler.top_k > 0 && s.sampler.top_k < kSpecTopK);
    const bool target_use_topk =
        use_stochastic_spec && no_penalties && gpu_cand_ok &&
        target_topk_eligible &&
        vocab > kSpecTopK &&
        (!owner_.w_.output_expert ||
         (owner_.w_.vocab_target > kSpecTopK && owner_.w_.vocab_expert > kSpecTopK));

    const std::mt19937_64 rng_before_draft = s.rng;
    std::vector<int32_t> dr((size_t) k);
    std::vector<std::vector<std::pair<float, int>>> draft_dists;
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    if ((use_gpu_greedy || use_mze) && owner_.w_.tok_embd_gpu && owner_.w_.mtp.layer.expert_on_target) {
        std::vector<float> embed_buf;
        if (!embed_tokens(&input_token, 1, embed_buf)) {
            invalidate_slot_live_state(slot);
            out.failed = true;
            out.error = "embedding failed";
            return out;
        }
        if (!nemochonk_mtp_draft_chain(owner_.backend_, owner_.expert_backend_,
                                       owner_.w_, cache, pos, k,
                                       embed_buf.data(), s.pending_h.data(),
                                       dr.data())) {
            std::fprintf(stderr, "[nemochonk-mtp] chained draft failed on slot %d; falling back to AR: %s\n",
                         slot, luce_last_error());
            s.rng = rng_before_draft;
            s.mtp_ok = false;
            s.pending_h.clear();
            cache.mtp_cur_pos = 0;
            return decode_ar(slot, input_token);
        }
    } else {
        std::vector<float> cur_hidden = s.pending_h;
        std::vector<float> d_hidden;
        std::vector<float> embed_buf;
        std::vector<float> draft_logits;
        std::vector<int32_t> draft_top_ids;
        std::vector<float> draft_top_vals;
        std::vector<int32_t> draft_hist;
        if (draft_stochastic) {
            draft_dists.resize((size_t) k);
            if (!no_penalties) {
                const size_t keep = (size_t) std::max(0, s.sampler.rep_window);
                const size_t from = s.history.size() > keep ? s.history.size() - keep : 0;
                draft_hist.assign(s.history.begin() + (std::ptrdiff_t) from, s.history.end());
            }
        }
        int32_t feed = input_token;
        for (int i = 0; i < k; ++i) {
            if (!embed_tokens(&feed, 1, embed_buf)) {
                invalidate_slot_live_state(slot);
                out.failed = true;
                out.error = "embedding failed";
                return out;
            }
            int32_t best = 0;
            d_hidden.clear();
            if (!nemochonk_mtp_draft(owner_.backend_, owner_.expert_backend_,
                                     owner_.draft_sched_, owner_.w_, cache,
                                     pos + i, embed_buf.data(), cur_hidden.data(),
                                     best, d_hidden,
                                     (draft_stochastic && !draft_use_topk) ? &draft_logits : nullptr,
                                     draft_use_topk ? kSpecTopK : 0,
                                     draft_use_topk ? &draft_top_ids : nullptr,
                                     draft_use_topk ? &draft_top_vals : nullptr)) {
                std::fprintf(stderr, "[nemochonk-mtp] draft failed on slot %d; falling back to AR: %s\n",
                             slot, luce_last_error());
                s.rng = rng_before_draft;
                s.mtp_ok = false;
                s.pending_h.clear();
                return decode_ar(slot, input_token);
            }
            if (draft_stochastic) {
                auto & q_dist = draft_dists[(size_t) i];
                bool ok_q = false;
                if (draft_use_topk && !draft_top_ids.empty()) {
                    ok_q = topk_sampler_distribution(draft_top_vals.data(), draft_top_ids.data(),
                                                     (int) draft_top_ids.size(), kSpecTopK, false,
                                                     vocab, s.sampler, /*require_exact=*/false, q_dist);
                } else if ((int) draft_logits.size() == vocab) {
                    sampler_distribution(draft_logits.data(), vocab, s.sampler, draft_hist, q_dist);
                    ok_q = !q_dist.empty();
                }
                int32_t chosen = ok_q ? sampler_draw(q_dist, unif(s.rng)) : best;
                if (!ok_q) { q_dist.clear(); q_dist.push_back({1.0f, chosen}); }
                dr[(size_t) i] = chosen;
                feed = chosen;
                if (!no_penalties) draft_hist.push_back(chosen);
            } else {
                dr[(size_t) i] = best;
                feed = best;
            }
            cur_hidden.swap(d_hidden);
        }
    }

    const int T = k + 1;
    std::vector<int32_t> vt((size_t) T);
    vt[0] = input_token;
    for (int i = 0; i < k; ++i) vt[(size_t) (i + 1)] = dr[(size_t) i];
    std::vector<float> v_embed;
    if (!embed_tokens(vt.data(), T, v_embed)) {
        invalidate_slot_live_state(slot);
        out.failed = true;
        out.error = "embedding failed";
        return out;
    }
    std::vector<float> v_logits, v_hidden;
    std::vector<int32_t> greedy_toks((size_t) T, -1);
    std::vector<int32_t> target_top_ids;
    std::vector<float> target_top_vals;
    ggml_tensor * logits_t = nullptr;
    ggml_tensor * logits_e_t = nullptr;
    if (!nemochonk_graph_forward_ex(owner_.backend_, owner_.expert_backend_,
                                    owner_.sched_, owner_.w_, cache,
                                    pos, T, v_embed.data(), true, true, true,
                                    v_logits, v_hidden,
                                    !use_gpu_greedy && !target_use_topk,
                                    use_gpu_greedy ? nullptr : &logits_t,
                                    use_gpu_greedy ? greedy_toks.data() : nullptr,
                                    use_gpu_greedy ? nullptr : &logits_e_t,
                                    target_use_topk ? kSpecTopK : 0,
                                    target_use_topk ? &target_top_ids : nullptr,
                                    target_use_topk ? &target_top_vals : nullptr)) {
        invalidate_slot_live_state(slot);
        out.failed = true;
        out.error = luce_last_error();
        return out;
    }

    std::vector<float> lazy_row;
    auto fetch_row = [&](int r) -> const float * {
        if (logits_t) {
            lazy_row.resize((size_t) vocab);
            if (logits_e_t) {
                const size_t vt_n = (size_t) owner_.w_.vocab_target;
                const size_t ve_n = (size_t) owner_.w_.vocab_expert;
                ggml_backend_tensor_get(logits_t, lazy_row.data(),
                    (size_t) r * vt_n * sizeof(float), vt_n * sizeof(float));
                ggml_backend_tensor_get(logits_e_t, lazy_row.data() + vt_n,
                    (size_t) r * ve_n * sizeof(float), ve_n * sizeof(float));
            } else {
                ggml_backend_tensor_get(logits_t, lazy_row.data(),
                    (size_t) r * (size_t) vocab * sizeof(float),
                    (size_t) vocab * sizeof(float));
            }
            return lazy_row.data();
        }
        return v_logits.data() + (size_t) r * (size_t) vocab;
    };

    const bool has_target_top = target_use_topk && !target_top_ids.empty();
    const bool has_exp_top = has_target_top && (logits_e_t != nullptr);
    const int target_top_stride = has_exp_top ? 2 * kSpecTopK : kSpecTopK;
    auto build_target_dist = [&](int r, std::vector<std::pair<float, int>> & dist) {
        if (has_target_top &&
            topk_sampler_distribution(target_top_vals.data() + (size_t) r * (size_t) target_top_stride,
                                      target_top_ids.data() + (size_t) r * (size_t) target_top_stride,
                                      target_top_stride, kSpecTopK, has_exp_top,
                                      vocab, s.sampler, /*require_exact=*/true, dist)) {
            return;
        }
        sampler_distribution(fetch_row(r), vocab, s.sampler, s.history, dist);
    };

    std::vector<int32_t> new_tokens;
    new_tokens.reserve((size_t) T);
    int accepted = 0;
    int j = 0;
    bool broke = false;
    int32_t final_tok = -1;
    if (use_stochastic_spec) {
        std::vector<std::pair<float, int>> p_dist;
        const uint64_t mze_seed = use_mze ? (s.rng() | 1ULL) : 0ULL;
        for (int i = 0; i < k; ++i) {
            build_target_dist(i, p_dist);
            if (p_dist.empty()) {
                invalidate_slot_live_state(slot);
                out.failed = true;
                out.error = "empty target sampling distribution";
                return out;
            }
            int32_t emitted_tok = -1;
            const bool keep = use_mze
                ? ze_mze_accept_candidate(dr[(size_t) i], p_dist, mze_seed, static_cast<uint64_t>(i), emitted_tok)
                : stochastic_spec_accept_or_residual(
                    dr[(size_t) i], p_dist, draft_dists[(size_t) i], vocab, s.rng, emitted_tok);
            if (emitted_tok < 0) {
                out.failed = true;
                out.error = "empty target sampling distribution";
                return out;
            }
            s.history.push_back(emitted_tok);
            new_tokens.push_back(emitted_tok);
            final_tok = emitted_tok;
            j = i;
            if (keep) {
                ++accepted;
                if (token_is_eos(emitted_tok)) {
                    broke = true;
                    break;
                }
                continue;
            }
            broke = true;
            break;
        }
        if (!broke) {
            build_target_dist(k, p_dist);
            const int32_t sampled = !p_dist.empty()
                ? (use_mze
                    ? ze_sample_distribution(p_dist, mze_seed, static_cast<uint64_t>(k))
                    : sampler_draw(p_dist, unif(s.rng)))
                : sample_logits(fetch_row(k), vocab, s.sampler, s.history, s.rng);
            s.history.push_back(sampled);
            new_tokens.push_back(sampled);
            final_tok = sampled;
            j = k;
        }
    } else {
        for (int i = 0; i < k; ++i) {
            int32_t sampled = use_gpu_greedy
                ? greedy_toks[(size_t) i]
                : sample_logits(fetch_row(i), vocab, s.sampler, s.history, s.rng);
            s.history.push_back(sampled);
            new_tokens.push_back(sampled);
            final_tok = sampled;
            j = i;
            if (sampled == dr[(size_t) i]) {
                ++accepted;
                if (token_is_eos(sampled)) {
                    broke = true;
                    break;
                }
                continue;
            }
            broke = true;
            break;
        }
        if (!broke) {
            int32_t sampled = use_gpu_greedy
                ? greedy_toks[(size_t) k]
                : sample_logits(fetch_row(k), vocab, s.sampler, s.history, s.rng);
            s.history.push_back(sampled);
            new_tokens.push_back(sampled);
            final_tok = sampled;
            j = k;
        }
    }

    const int retained = j + 1;
    if (!rollback_slot(slot, T, retained)) {
        invalidate_slot_live_state(slot);
        out.failed = true;
        out.error = "MTP verify rollback failed";
        return out;
    }

    // MTP cache catch-up: position `pos` (r=0) was already written by
    // nemochonk_mtp_draft(i=0) using the exact same (input_token, s.pending_h),
    // so only refresh positions [pos + 1, pos + retained) with trunk hidden.
    bool catch_ok = true;
    if (retained > 1) {
        const int n_up = retained - 1;
        catch_ok = nemochonk_mtp_kv_update(owner_.backend_, owner_.expert_backend_,
                                           owner_.kv_sched_, owner_.w_, cache,
                                           pos + 1, n_up,
                                           v_embed.data() + (size_t) n_embd,
                                           v_hidden.data());
    }
    if (!catch_ok) {
        s.mtp_ok = false;
        s.pending_h.clear();
        cache.mtp_cur_pos = 0;
    } else {
        cache.mtp_cur_pos = pos + retained;
        s.pending_h.assign(v_hidden.begin() + (size_t) j * n_embd,
                           v_hidden.begin() + (size_t) (j + 1) * n_embd);
    }
    cache.cur_pos = pos + retained;
    s.pending = final_tok;
    nemochonk_draft_shortlist_observe(cache, owner_.w_, new_tokens.data(), (int) new_tokens.size());

    out.token = new_tokens.back();
    if (new_tokens.size() > 1) {
        out.committed_tokens.assign(new_tokens.begin(), new_tokens.end() - 1);
    }
    out.spec_offered = k;
    out.spec_accepted = accepted;
    return out;
}

BatchEngine::DecodeOutput NemochonkBatchEngine::decode_slot(
        int slot, int32_t input_token, bool allow_spec) {
    DecodeOutput out;
    out.slot = slot;
    if (slot < 0 || slot >= active_slots() || !slots_[(size_t) slot].occupied) {
        out.failed = true;
        out.error = "invalid decode slot";
        return out;
    }
    Slot & s = slots_[slot];
    if (s.history.empty()) {
        out.failed = true;
        out.error = "decode before prefill";
        return out;
    }
    // Scheduler-side hooks (thinking budget / grammar) may override the token
    // before feeding it back; keep sampler history aligned with the token that
    // is actually processed.
    if (s.history.back() != input_token) {
        s.history.back() = input_token;
    }
    const int k = allow_spec ? std::min(owner_.mtp_depth_, NEMOCHONK_MTP_MAX_DEPTH) : 0;
    if (k > 0 && s.mtp_ok && cache_of(slot).mtp_k &&
        s.pending_h.size() == (size_t) owner_.w_.n_embd) {
        return decode_mtp(slot, input_token, k);
    }
    return decode_ar(slot, input_token);
}

bool NemochonkBatchEngine::can_verify_mtp_batch(
        const std::vector<StepInput> & inputs) const {
    const int B = (int) inputs.size();
    if (B < 2 || B > kMaxBatchedVerifySlots) return false;
    if (!owner_.slot_states_.buf) return false;
    if (owner_.w_.expert_mode == NemoChonkExpertMode::DynamicHotEP) return false;
    if (!owner_.w_.mtp.present || owner_.mtp_depth_ <= 0 || owner_.w_.layers.empty()) return false;
    const int k = std::min(owner_.mtp_depth_, 3);
    const int R = k + 1;
    for (const NemoChonkLayer & L : owner_.w_.layers) {
        if (L.attn_kind == NemoChonkAttnKind::Recr && !L.fused_gdn) return false;
    }
    const int n = active_slots();
    const int n_embd = owner_.w_.n_embd;
    std::vector<uint8_t> seen((size_t) n, 0);
    for (const StepInput & in : inputs) {
        if (!in.allow_speculation || in.slot < 0 || in.slot >= n) return false;
        if (seen[(size_t) in.slot]) return false;
        seen[(size_t) in.slot] = 1;
        const Slot & s = slots_[(size_t) in.slot];
        if (!s.occupied || s.history.empty() || !s.mtp_ok) return false;
        if (!is_gpu_greedy_sampler(s.sampler)) return false;
        if ((int) s.pending_h.size() != n_embd) return false;
        const NemochonkCache & c = cache_of(in.slot);
        if (!c.mtp_k || !c.verify_rollback_ok) return false;
        if (c.cur_pos + R > c.max_ctx ||
            c.mtp_cur_pos + R > c.mtp_max_ctx ||
            c.mtp_cur_pos != c.cur_pos) {
            return false;
        }
    }
    return true;
}

NemochonkBatchedWorkspace & NemochonkBatchEngine::select_batched_workspace(
        const NemochonkCache * const * caches, int n_slots,
        int rows_per_slot, bool verify, bool want_hidden,
        bool full_logits, bool need_greedy) {
    NemochonkBatchedWorkspace * vacant = nullptr;
    for (NemochonkBatchedWorkspace & ws : batched_ws_) {
        if (!ws.ctx && ws.batch_slots == 0) {
            if (!vacant) vacant = &ws;
            continue;
        }
        if (ws.batch_slots != n_slots ||
            ws.rows_per_slot != rows_per_slot ||
            ws.verify != verify ||
            ws.want_hidden != want_hidden ||
            ws.full_logits != full_logits ||
            ws.need_greedy != need_greedy ||
            (int) ws.caches.size() != n_slots) {
            continue;
        }
        bool same = true;
        for (int i = 0; i < n_slots; ++i) {
            if (ws.caches[(size_t) i] != caches[i]) {
                same = false;
                break;
            }
        }
        if (same) {
            ws.last_use = ++ws_use_seq_;
            return ws;
        }
    }
    if (vacant) {
        vacant->last_use = ++ws_use_seq_;
        return *vacant;
    }
    const int ws_cap = std::max(1, nemochonk_batched_workspace_cap(n_slots_));
    if ((int) batched_ws_.size() < ws_cap) {
        batched_ws_.emplace_back();
        NemochonkBatchedWorkspace & ws = batched_ws_.back();
        ws.last_use = ++ws_use_seq_;
        return ws;
    }
    size_t victim = 0;
    for (size_t i = 1; i < batched_ws_.size(); ++i) {
        if (batched_ws_[i].last_use < batched_ws_[victim].last_use) {
            victim = i;
        }
    }
    NemochonkBatchedWorkspace & ws = batched_ws_[victim];
    free_nemochonk_batched_workspace(ws, owner_.backend_, owner_.expert_backend_);
    ws.last_use = ++ws_use_seq_;
    return ws;
}

bool NemochonkBatchEngine::reclaim_graph_workspaces_for_oom() {
    bool any = !owner_.cache_.stable_ctxs.empty();
    if (!any) {
        for (const NemochonkCache & c : extra_caches_) {
            if (!c.stable_ctxs.empty()) {
                any = true;
                break;
            }
        }
    }
    if (!any) {
        for (const NemochonkBatchedWorkspace & ws : batched_ws_) {
            if (ws.ctx || ws.gallocr || ws.sched) {
                any = true;
                break;
            }
        }
    }
    if (!any) return false;
    if (owner_.cache_.buf) {
        clear_nemochonk_stable_graphs(owner_.cache_, owner_.backend_, owner_.expert_backend_);
    }
    clear_stable_graphs();
    if (owner_.backend_ && ggml_backend_is_cuda(owner_.backend_)) {
        ggml_backend_cuda_trim_pool(owner_.backend_);
    }
    if (owner_.expert_backend_ && ggml_backend_is_cuda(owner_.expert_backend_)) {
        ggml_backend_cuda_trim_pool(owner_.expert_backend_);
    }
    return true;
}

NemochonkBatchEngine::BatchStatus NemochonkBatchEngine::decode_ar_batch(
        const std::vector<StepInput> & inputs,
        bool record_arbiter_plain,
        std::vector<DecodeOutput> & outputs,
        std::string & fatal_error) {
    const int B = (int) inputs.size();
    const int n = active_slots();
    if (B < 2 || B > n || !owner_.slot_states_.buf) return BatchStatus::Ineligible;
    if (owner_.w_.expert_mode == NemoChonkExpertMode::DynamicHotEP) return BatchStatus::Ineligible;
    for (const NemoChonkLayer & L : owner_.w_.layers) {
        if (L.attn_kind == NemoChonkAttnKind::Recr && !L.fused_gdn) return BatchStatus::Ineligible;
    }

    std::vector<uint8_t> seen((size_t) n, 0);
    for (const StepInput & in : inputs) {
        if (in.slot < 0 || in.slot >= n || seen[(size_t) in.slot]) return BatchStatus::Ineligible;
        seen[(size_t) in.slot] = 1;
        const Slot & s = slots_[(size_t) in.slot];
        if (!s.occupied || s.history.empty()) return BatchStatus::Ineligible;
        const NemochonkCache & c = cache_of(in.slot);
        if (c.cur_pos + 1 > c.max_ctx) return BatchStatus::Ineligible;
    }

    const auto t0 = std::chrono::steady_clock::now();

    // Canonicalize order by slot ID ascending for higher LRU workspace hit rate.
    std::vector<int> order((size_t) B);
    for (int i = 0; i < B; ++i) order[(size_t) i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return inputs[(size_t) a].slot < inputs[(size_t) b].slot;
    });

    std::vector<int> slot_ids((size_t) B);
    std::vector<int> positions((size_t) B);
    std::vector<int32_t> tokens((size_t) B);
    std::vector<NemochonkCache *> caches((size_t) B, nullptr);
    bool any_greedy = false;
    bool want_hidden = false;
    uint32_t logits_row_mask = 0;
    int n_sampled_rows = 0;
    for (int i = 0; i < B; ++i) {
        const StepInput & in = inputs[(size_t) order[(size_t) i]];
        Slot & s = slots_[(size_t) in.slot];
        NemochonkCache & c = cache_of(in.slot);
        if (s.history.back() != in.token) s.history.back() = in.token;
        slot_ids[(size_t) i] = in.slot;
        positions[(size_t) i] = c.cur_pos;
        tokens[(size_t) i] = in.token;
        caches[(size_t) i] = &c;
        const bool g = is_gpu_greedy_sampler(s.sampler);
        any_greedy = any_greedy || g;
        if (!g) {
            logits_row_mask |= (1u << i);
            ++n_sampled_rows;
        }
        if (c.mtp_k != nullptr && s.mtp_ok &&
            c.mtp_cur_pos < c.mtp_max_ctx && c.mtp_cur_pos == c.cur_pos) {
            want_hidden = true;
        }
    }

    std::vector<float> embed;
    if (!embed_tokens(tokens.data(), B, embed)) {
        for (int sl : slot_ids) invalidate_slot_live_state(sl);
        fatal_error = "embedding failed";
        return BatchStatus::Fatal;
    }

    const bool need_full_logits = (logits_row_mask != 0);
    std::vector<float> logits, hidden;
    std::vector<int32_t> greedy_toks(any_greedy ? (size_t) B : 0, -1);
    bool ok = false;
    for (int attempt = 0; attempt < 2; ++attempt) {
        NemochonkBatchedWorkspace & ws = select_batched_workspace(
            caches.data(), B, /*rows_per_slot=*/1, /*verify=*/false,
            want_hidden, need_full_logits, any_greedy);
        bool alloc_failed = false;
        ok = nemochonk_graph_decode_batch(
            owner_.backend_, owner_.expert_backend_, owner_.sched_,
            owner_.w_, owner_.slot_states_,
            caches.data(), slot_ids.data(), positions.data(),
            B, embed.data(), want_hidden, logits_row_mask,
            ws, logits, hidden,
            any_greedy ? greedy_toks.data() : nullptr,
            &alloc_failed);
        if (ok) break;
        if (attempt == 0 && alloc_failed && reclaim_graph_workspaces_for_oom()) {
            continue;
        }
        break;
    }
    if (!ok) {
        for (int sl : slot_ids) invalidate_slot_live_state(sl);
        fatal_error = luce_last_error();
        if (fatal_error.empty()) fatal_error = "nemochonk: batched AR decode failed";
        return BatchStatus::Fatal;
    }

    const int vocab = owner_.w_.n_vocab;
    const int n_embd = owner_.w_.n_embd;
    if (need_full_logits && logits.size() != (size_t) n_sampled_rows * (size_t) vocab) {
        for (int sl : slot_ids) invalidate_slot_live_state(sl);
        fatal_error = "missing batched decode logits";
        return BatchStatus::Fatal;
    }

    outputs.resize((size_t) B);
    std::vector<float> old_hidden;
    size_t sampled_idx = 0;
    for (int i = 0; i < B; ++i) {
        const int sl = slot_ids[(size_t) i];
        const int pos = positions[(size_t) i];
        Slot & s = slots_[(size_t) sl];
        NemochonkCache & c = *caches[(size_t) i];

        if (c.mtp_k != nullptr && s.mtp_ok) {
            if (want_hidden &&
                c.mtp_cur_pos == pos &&
                pos + 1 <= c.mtp_max_ctx &&
                hidden.size() >= (size_t) (i + 1) * (size_t) n_embd) {
                old_hidden.assign((size_t) n_embd, 0.0f);
                if ((int) s.pending_h.size() == n_embd) {
                    std::memcpy(old_hidden.data(), s.pending_h.data(),
                                sizeof(float) * (size_t) n_embd);
                }
                if (!nemochonk_mtp_kv_update(owner_.backend_, owner_.expert_backend_,
                                             owner_.kv_sched_, owner_.w_, c,
                                             pos, 1,
                                             embed.data() + (size_t) i * (size_t) n_embd,
                                             old_hidden.data())) {
                    s.mtp_ok = false;
                    s.pending_h.clear();
                    c.mtp_cur_pos = 0;
                } else {
                    c.mtp_cur_pos = pos + 1;
                    s.pending_h.assign(
                        hidden.begin() + (size_t) i * (size_t) n_embd,
                        hidden.begin() + (size_t) (i + 1) * (size_t) n_embd);
                }
            } else {
                s.mtp_ok = false;
                s.pending_h.clear();
                c.mtp_cur_pos = 0;
            }
        }

        c.cur_pos = pos + 1;
        int32_t tok = -1;
        if (is_gpu_greedy_sampler(s.sampler)) {
            if (!any_greedy || greedy_toks[(size_t) i] < 0) {
                for (int bad : slot_ids) invalidate_slot_live_state(bad);
                fatal_error = "missing greedy decode token";
                return BatchStatus::Fatal;
            }
            tok = greedy_toks[(size_t) i];
        } else if (need_full_logits) {
            tok = sample_logits(logits.data() + sampled_idx * (size_t) vocab, vocab,
                                s.sampler, s.history, s.rng);
            ++sampled_idx;
        } else {
            for (int bad : slot_ids) invalidate_slot_live_state(bad);
            fatal_error = "missing decode logits";
            return BatchStatus::Fatal;
        }
        s.history.push_back(tok);
        s.pending = tok;
        nemochonk_draft_shortlist_observe(c, owner_.w_, &tok, 1);
        DecodeOutput dout;
        dout.slot = sl;
        dout.token = tok;
        outputs[(size_t) order[(size_t) i]] = std::move(dout);
    }

    if (record_arbiter_plain) {
        const double elapsed_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        spec_arbiter_.record(B, false, (double) B, elapsed_s);
    }
    return BatchStatus::Ok;
}

NemochonkBatchEngine::BatchStatus NemochonkBatchEngine::decode_mtp_batch(
        const std::vector<StepInput> & inputs,
        std::vector<DecodeOutput> & outputs,
        std::string & fatal_error) {
    if (!can_verify_mtp_batch(inputs)) return BatchStatus::Ineligible;

    const auto t0 = std::chrono::steady_clock::now();
    const int B = (int) inputs.size();
    const int k = std::min(owner_.mtp_depth_, 3);
    const int R = k + 1;
    const int n_embd = owner_.w_.n_embd;

    // Canonicalize order by slot ID ascending for higher LRU workspace hit rate.
    std::vector<int> order((size_t) B);
    for (int i = 0; i < B; ++i) order[(size_t) i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return inputs[(size_t) a].slot < inputs[(size_t) b].slot;
    });

    std::vector<int> slot_ids((size_t) B);
    std::vector<int> positions((size_t) B);
    std::vector<NemochonkCache *> caches((size_t) B, nullptr);
    std::vector<std::vector<int32_t>> drafts((size_t) B, std::vector<int32_t>((size_t) k));

    auto run_draft = [&](NemochonkCache & ca, Slot & s, int pos, int32_t tok,
                         std::vector<int32_t> & dr) -> bool {
        if (owner_.w_.tok_embd_gpu && owner_.w_.mtp.layer.expert_on_target) {
            std::vector<float> eb;
            if (!embed_tokens(&tok, 1, eb)) return false;
            return nemochonk_mtp_draft_chain(owner_.backend_, owner_.expert_backend_,
                                             owner_.w_, ca, pos, k,
                                             eb.data(), s.pending_h.data(), dr.data());
        }
        std::vector<float> cur_h = s.pending_h, d_h, eb;
        int32_t feed = tok;
        for (int i = 0; i < k; ++i) {
            if (!embed_tokens(&feed, 1, eb)) return false;
            int32_t best = 0;
            d_h.clear();
            if (!nemochonk_mtp_draft(owner_.backend_, owner_.expert_backend_,
                                     owner_.draft_sched_, owner_.w_, ca,
                                     pos + i, eb.data(), cur_h.data(), best, d_h)) {
                return false;
            }
            dr[(size_t) i] = best;
            feed = best;
            cur_h.swap(d_h);
        }
        return true;
    };

    for (int b = 0; b < B; ++b) {
        const StepInput & in = inputs[(size_t) order[(size_t) b]];
        Slot & s = slots_[(size_t) in.slot];
        NemochonkCache & c = cache_of(in.slot);
        if (s.history.back() != in.token) s.history.back() = in.token;
        slot_ids[(size_t) b] = in.slot;
        positions[(size_t) b] = c.cur_pos;
        caches[(size_t) b] = &c;
        if (!run_draft(c, s, c.cur_pos, in.token, drafts[(size_t) b])) {
            // Disable MTP on the failing slot so subsequent batched decode steps
            // do not repeatedly re-enter decode_mtp_batch and fail on the same slot.
            s.mtp_ok = false;
            s.pending_h.clear();
            c.mtp_cur_pos = 0;
            return BatchStatus::Ineligible;
        }
    }

    std::vector<int32_t> vt((size_t) (B * R));
    for (int b = 0; b < B; ++b) {
        const StepInput & in = inputs[(size_t) order[(size_t) b]];
        vt[(size_t) (b * R)] = in.token;
        for (int i = 0; i < k; ++i) {
            vt[(size_t) (b * R + 1 + i)] = drafts[(size_t) b][(size_t) i];
        }
    }

    std::vector<float> v_embed;
    if (!embed_tokens(vt.data(), B * R, v_embed)) {
        for (int sl : slot_ids) invalidate_slot_live_state(sl);
        fatal_error = "embedding failed";
        return BatchStatus::Fatal;
    }

    std::vector<float> v_hidden;
    std::vector<int32_t> greedy_toks((size_t) (B * R), -1);
    bool ok = false;
    for (int attempt = 0; attempt < 2; ++attempt) {
        NemochonkBatchedWorkspace & ws = select_batched_workspace(
            caches.data(), B, R, /*verify=*/true, /*want_hidden=*/true,
            /*full_logits=*/false, /*need_greedy=*/true);
        bool alloc_failed = false;
        ok = nemochonk_graph_verify_batch(
            owner_.backend_, owner_.expert_backend_, owner_.sched_,
            owner_.w_, owner_.slot_states_,
            caches.data(), slot_ids.data(), positions.data(),
            B, R, v_embed.data(),
            ws, v_hidden, greedy_toks.data(),
            &alloc_failed);
        if (ok) break;
        if (attempt == 0 && alloc_failed && reclaim_graph_workspaces_for_oom()) {
            continue;
        }
        break;
    }
    if (!ok) {
        for (int sl : slot_ids) invalidate_slot_live_state(sl);
        fatal_error = luce_last_error();
        if (fatal_error.empty()) fatal_error = "nemochonk: batched verify failed";
        return BatchStatus::Fatal;
    }

    if (v_hidden.size() < (size_t) (B * R) * (size_t) n_embd) {
        for (int sl : slot_ids) invalidate_slot_live_state(sl);
        fatal_error = "missing batched verify hidden states";
        return BatchStatus::Fatal;
    }

    outputs.resize((size_t) B);
    long long emitted_total = 0;
    for (int b = 0; b < B; ++b) {
        const int sl = slot_ids[(size_t) b];
        const int pos = positions[(size_t) b];
        const int row_off = b * R;
        NemochonkCache & ca = *caches[(size_t) b];
        Slot & s = slots_[(size_t) sl];
        const std::vector<int32_t> & dr = drafts[(size_t) b];

        std::vector<int32_t> new_tokens;
        new_tokens.reserve((size_t) R);
        int accepted = 0, j = 0;
        bool broke = false;
        int32_t final_tok = -1;
        for (int i = 0; i < k; ++i) {
            const int32_t sampled = greedy_toks[(size_t) (row_off + i)];
            new_tokens.push_back(sampled);
            final_tok = sampled;
            j = i;
            if (sampled == dr[(size_t) i]) {
                ++accepted;
                if (token_is_eos(sampled)) { broke = true; break; }
                continue;
            }
            broke = true;
            break;
        }
        if (!broke) {
            const int32_t sampled = greedy_toks[(size_t) (row_off + k)];
            new_tokens.push_back(sampled);
            final_tok = sampled;
            j = k;
        }
        const int retained = j + 1;
        if (!rollback_slot(sl, R, retained)) {
            for (int bad : slot_ids) invalidate_slot_live_state(bad);
            fatal_error = "MTP batched verify rollback failed";
            return BatchStatus::Fatal;
        }
        for (int32_t tok : new_tokens) s.history.push_back(tok);
        bool catch_ok = true;
        if (retained > 1) {
            catch_ok = nemochonk_mtp_kv_update(
                owner_.backend_, owner_.expert_backend_,
                owner_.kv_sched_, owner_.w_, ca,
                pos + 1, retained - 1,
                v_embed.data() + (size_t) (row_off + 1) * (size_t) n_embd,
                v_hidden.data() + (size_t) row_off * (size_t) n_embd);
        }
        if (!catch_ok) {
            s.mtp_ok = false;
            s.pending_h.clear();
            ca.mtp_cur_pos = 0;
        } else {
            ca.mtp_cur_pos = pos + retained;
            s.pending_h.assign(
                v_hidden.begin() + (size_t) (row_off + j) * (size_t) n_embd,
                v_hidden.begin() + (size_t) (row_off + j + 1) * (size_t) n_embd);
        }
        ca.cur_pos = pos + retained;
        s.pending = final_tok;
        nemochonk_draft_shortlist_observe(ca, owner_.w_, new_tokens.data(), (int) new_tokens.size());
        emitted_total += (long long) new_tokens.size();

        DecodeOutput dout;
        dout.slot = sl;
        dout.token = new_tokens.back();
        if (new_tokens.size() > 1) {
            dout.committed_tokens.assign(new_tokens.begin(), new_tokens.end() - 1);
        }
        dout.spec_offered = k;
        dout.spec_accepted = accepted;
        outputs[(size_t) order[(size_t) b]] = std::move(dout);
    }

    const double elapsed_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    spec_arbiter_.record(B, true, (double) emitted_total, elapsed_s);
    return BatchStatus::Ok;
}

BatchEngine::StepResult NemochonkBatchEngine::step(const StepPlan & plan) {
    StepResult result;
    auto rollback_step_captures = [&]() {
        for (auto it = result.prefills.rbegin(); it != result.prefills.rend(); ++it) {
            if (it->prefix_store.status != PrefixStoreEvent::Status::saved) continue;
            const int cp_idx = checkpoint_index(it->prefix_store.ticket.checkpoint);
            if (cp_idx < 0) continue;
            clear_deferred_checkpoint_ref(cp_idx);
            free_nemochonk_snapshot(owner_.snapshots_[cp_idx]);
            if (owner_.displaced_snapshots_[cp_idx].ctx != nullptr) {
                std::swap(owner_.snapshots_[cp_idx], owner_.displaced_snapshots_[cp_idx]);
            }
            free_nemochonk_snapshot(owner_.displaced_snapshots_[cp_idx]);
            it->prefix_store = {};
        }
    };
    for (const PrefillSlice & slice : plan.prefills) {
        result.prefills.push_back(prefill_slot(slice.slot, slice.max_tokens));
        if (result.prefills.back().status == PrefillOutput::Status::failed) {
            result.error = result.prefills.back().error;
            rollback_step_captures();
            result.state_clean = false;
            return result;
        }
    }
    if (plan.decode.size() >= 2) {
        const int B = (int) plan.decode.size();
        const bool mtp_eligible = can_verify_mtp_batch(plan.decode);
        const bool try_mtp = mtp_eligible && spec_arbiter_.verify_pays(B);
        if (try_mtp) {
            std::vector<DecodeOutput> batch_out;
            std::string fatal_err;
            const BatchStatus st = decode_mtp_batch(plan.decode, batch_out, fatal_err);
            if (st == BatchStatus::Ok) {
                result.decode = std::move(batch_out);
                return result;
            }
            if (st == BatchStatus::Fatal) {
                rollback_step_captures();
                result.prefills.clear();
                result.decode.clear();
                result.error = std::move(fatal_err);
                result.state_clean = false;
                return result;
            }
        }
        {
            const bool record_plain_rate = mtp_eligible && !try_mtp;
            std::vector<DecodeOutput> batch_out;
            std::string fatal_err;
            const BatchStatus st = decode_ar_batch(
                plan.decode, record_plain_rate, batch_out, fatal_err);
            if (st == BatchStatus::Ok) {
                result.decode = std::move(batch_out);
                return result;
            }
            if (st == BatchStatus::Fatal) {
                rollback_step_captures();
                result.prefills.clear();
                result.decode.clear();
                result.error = std::move(fatal_err);
                result.state_clean = false;
                return result;
            }
        }
    }
    for (const StepInput & input : plan.decode) {
        result.decode.push_back(decode_slot(input.slot, input.token, input.allow_speculation));
        if (result.decode.back().failed) {
            result.error = result.decode.back().error;
            rollback_step_captures();
            result.state_clean = false;
            return result;
        }
    }
    return result;
}

}  // namespace luce::common
