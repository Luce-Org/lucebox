#include "nemochonk_batch_engine.h"

#include "nemochonk_backend.h"

#include "common/sampled_verify.h"
#include "common/sampler.h"
#include "nemochonk_graph.h"
#include "qwen4exp/qwen4exp_recall.h"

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

void reset_cache_kvflash(NemochonkCache & c) {
    if (c.kvflash) c.kvflash->reset();
    std::vector<float>().swap(c.recall_live_scores);
    c.recall_prompt_chunks = 0;
    c.decode_recall_accum = 0;
    c.cur_pos = 0;
    c.mtp_cur_pos = 0;
}

}  // namespace

NemochonkBatchEngine::NemochonkBatchEngine(NemochonkBackend & backend, int max_slots)
    : owner_(backend), slot_count_(std::clamp(max_slots, 1, kSlots)) {}

int NemochonkBatchEngine::pick_slot(const std::vector<int32_t> & prompt,
                                    int restore_tokens) const {
    const int active_slots = cache1_ready_ ? slot_count_ : 1;
    IdleSlotCandidate candidates[kSlots];
    for (int i = 0; i < active_slots; ++i) {
        candidates[i].occupied = slots_[i].occupied;
        candidates[i].committed_tokens =
            slots_[i].last_had_images ? nullptr : &slots_[i].last_committed_tokens;
        candidates[i].last_used_seq = slots_[i].last_used_seq;
    }
    return select_idle_slot(candidates, active_slots, prompt, restore_tokens);
}

bool NemochonkBatchEngine::checkpoint_active(const NemochonkSnapshot & s) const {
    return (s.ctx != nullptr && s.buf != nullptr) || s.deferred;
}

NemochonkBatchEngine::~NemochonkBatchEngine() {
    transfer_.release();
    clear_nemochonk_stable_graphs(owner_.cache_, owner_.backend_, owner_.expert_backend_);
    for (int i = 0; i < kPrefixCheckpoints; ++i) {
        NemochonkSnapshot & snap = owner_.snapshots_[i];
        if (snap.deferred && !snap.ctx) {
            free_nemochonk_snapshot(snap);
        }
    }
    if (cache1_ready_) {
        free_nemochonk_cache(cache1_, owner_.expert_backend_);
        cache1_ready_ = false;
    }
    if (prefix_layout_cache_.ctx) {
        ggml_free(prefix_layout_cache_.ctx);
        prefix_layout_cache_.ctx = nullptr;
    }
}

void NemochonkBatchEngine::clear_stable_graphs() {
    if (cache1_ready_) {
        clear_nemochonk_stable_graphs(cache1_, owner_.backend_, owner_.expert_backend_);
    }
}

void NemochonkBatchEngine::invalidate_live_slots() {
    const int active_slots = cache1_ready_ ? slot_count_ : 1;
    for (int i = 0; i < active_slots; ++i) {
        flush_deferred_slot(i);
        Slot & s = slots_[i];
        s.last_committed_tokens.clear();
        s.last_mtp_ok = false;
        s.last_pending_h.clear();
        s.last_had_images = false;
        s.last_checkpoint_idx = -1;
        s.last_checkpoint_gen = 0;
        s.live_dirty = false;
        s.tail_saved = false;
        s.tail_pass_done = false;
        s.tail_pos = -1;
        s.tail_gdn_save = NemochonkGdnStateSave{};
        std::vector<float>().swap(s.tail_pending_h);
        s.tail_mtp_ok = false;
        s.tail_mtp_cur_pos = 0;
        reset_cache_kvflash(cache_of(i));
    }
}

bool NemochonkBatchEngine::clear_idle_slot(int slot) {
    const int active_slots = cache1_ready_ ? slot_count_ : 1;
    if (slot < 0 || slot >= active_slots || slots_[slot].occupied) return false;
    const int cp_idx = slots_[slot].deferred_checkpoint;
    if (cp_idx >= 0) {
        if (cp_idx >= kPrefixCheckpoints) return false;
        NemochonkSnapshot & snap = owner_.snapshots_[cp_idx];
        if (snap.deferred && snap.live_slot == slot) {
            const int tokens = snap.cur_pos;
            NemochonkSnapshot tmp;
            if (!save_checkpoint(slot, cp_idx, tmp, tokens, snap.tokens,
                                 /*logits=*/nullptr, /*n_vocab=*/0, /*state_only=*/false)) {
                free_nemochonk_snapshot(tmp);
                return false;
            }
            std::vector<int32_t> saved_tokens = std::move(snap.tokens);
            slots_[slot].deferred_checkpoint = -1;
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
                cp_idx + 1, slot, tokens, snap.stored_bytes);
        } else if (!flush_deferred_slot(slot)) {
            return false;
        }
    }
    reset_recurrent_only(slot);
    Slot & s = slots_[slot];
    s.last_checkpoint_idx = -1;
    s.last_checkpoint_gen = 0;
    s.tail_saved = false;
    s.tail_pass_done = false;
    s.tail_pos = -1;
    s.tail_gdn_save = NemochonkGdnStateSave{};
    std::vector<float>().swap(s.tail_pending_h);
    s.tail_mtp_ok = false;
    s.tail_mtp_cur_pos = 0;
    reset_cache_kvflash(cache_of(slot));
    return true;
}

uint64_t NemochonkBatchEngine::host_state_bytes() const {
    uint64_t total = transfer_.allocated_bytes();
    const int active_slots = cache1_ready_ ? slot_count_ : 1;
    for (int i = 0; i < slot_count_; ++i) {
        const Slot & s = slots_[i];
        total += static_cast<uint64_t>(s.pending_h.capacity() * sizeof(float)) +
                 static_cast<uint64_t>(s.last_pending_h.capacity() * sizeof(float)) +
                 static_cast<uint64_t>(s.last_committed_tokens.capacity() * sizeof(int32_t)) +
                 static_cast<uint64_t>(s.tail_pending_h.capacity() * sizeof(float));
        for (const auto & v : s.tail_gdn_save.state) {
            total += static_cast<uint64_t>(v.capacity());
        }
        for (const auto & v : s.tail_gdn_save.conv) {
            total += static_cast<uint64_t>(v.capacity());
        }
        if (i < active_slots) {
            total += static_cast<uint64_t>(cache_of(i).recall_live_scores.capacity() * sizeof(float));
        }
    }
    return total;
}

void NemochonkBatchEngine::append_live_slots(
        std::vector<ModelBackend::MemoryReport::LiveSlot> & out) const {
    const int active_slots = cache1_ready_ ? slot_count_ : 1;
    for (int i = 0; i < active_slots; ++i) {
        const NemochonkCache & c = cache_of(i);
        if (!c.buf) continue;
        ModelBackend::MemoryReport::LiveSlot ls;
        ls.slot = i;
        ls.busy = slots_[i].occupied;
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

size_t NemochonkBatchEngine::cache1_bytes() const {
    return cache1_ready_ && cache1_.buf ? ggml_backend_buffer_get_size(cache1_.buf) : 0;
}

bool NemochonkBatchEngine::release_device_state(std::string & error) {
    if (has_active_slots()) {
        error = "nemochonk: cannot release while concurrent slots are active";
        return false;
    }
    for (int i = 0; i < slot_count_; ++i) {
        if (!flush_deferred_slot(i, /*drop_on_fail=*/false)) {
            error = "nemochonk: failed to flush deferred checkpoint before release";
            return false;
        }
    }
    transfer_.release();
    if (cache1_ready_) {
        clear_nemochonk_stable_graphs(cache1_, owner_.backend_, owner_.expert_backend_);
        free_nemochonk_cache(cache1_, owner_.expert_backend_);
        cache1_ready_ = false;
    }
    for (int i = 0; i < slot_count_; ++i) {
        Slot & s = slots_[i];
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
        s.last_checkpoint_idx = -1;
        s.last_checkpoint_gen = 0;
        s.tail_saved = false;
        s.tail_pass_done = false;
        s.tail_pos = -1;
        s.tail_gdn_save = NemochonkGdnStateSave{};
        std::vector<float>().swap(s.tail_pending_h);
        s.tail_mtp_ok = false;
        s.tail_mtp_cur_pos = 0;
        if (i == 0 || cache1_ready_) reset_cache_kvflash(cache_of(i));
    }
    return true;
}

bool NemochonkBatchEngine::reinstate_device_state() {
    if (slot_count_ < 2) return true;
    if (cache1_ready_) return true;
    const int max_ctx = owner_.context_limit();
    if (!create_nemochonk_cache(owner_.backend_, owner_.w_, max_ctx, cache1_,
                                owner_.kvflash_pool_tokens_, owner_.kvflash_host_budget_)) {
        std::fprintf(stderr, "[nemochonk] second slot cache reinstate failed (max_ctx=%d)\n", max_ctx);
        return false;
    }
    cache1_ready_ = true;
    return true;
}

bool NemochonkBatchEngine::init() {
    const int max_ctx = owner_.context_limit();
    if (slot_count_ >= 2) {
        if (!create_nemochonk_cache(owner_.backend_, owner_.w_, max_ctx, cache1_,
                                    owner_.kvflash_pool_tokens_, owner_.kvflash_host_budget_)) {
            std::fprintf(stderr, "[nemochonk] second slot cache allocation failed (max_ctx=%d)\n", max_ctx);
            return false;
        }
        cache1_ready_ = true;
    }
    const NemochonkCache & ref_cache = cache1_ready_ ? cache1_ : owner_.cache_;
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
    return slot == 0 ? owner_.cache_ : cache1_;
}

const NemochonkCache & NemochonkBatchEngine::cache_of(int slot) const {
    return slot == 0 ? owner_.cache_ : cache1_;
}

int NemochonkBatchEngine::checkpoint_index(PrefixStoreRef checkpoint) const {
    if (!checkpoint.valid() || checkpoint.id > (uint64_t) kPrefixCheckpoints) return -1;
    return (int) checkpoint.id - 1;
}

void NemochonkBatchEngine::clear_deferred_checkpoint_ref(int cp_idx) {
    if (cp_idx < 0 || cp_idx >= kPrefixCheckpoints) return;
    for (int i = 0; i < slot_count_; ++i) {
        if (slots_[i].deferred_checkpoint == cp_idx) {
            slots_[i].deferred_checkpoint = -1;
        }
    }
}

void NemochonkBatchEngine::record_invalidated_prefix_slot(int cp_idx) {
    if (cp_idx < 0 || cp_idx >= kPrefixCheckpoints) return;
    if (std::find(invalidated_prefix_slots_.begin(), invalidated_prefix_slots_.end(), cp_idx) ==
        invalidated_prefix_slots_.end()) {
        invalidated_prefix_slots_.push_back(cp_idx);
    }
}

void NemochonkBatchEngine::clear_invalidated_prefix_slot(int cp_idx) {
    if (cp_idx < 0 || cp_idx >= kPrefixCheckpoints) return;
    invalidated_prefix_slots_.erase(
        std::remove(invalidated_prefix_slots_.begin(), invalidated_prefix_slots_.end(), cp_idx),
        invalidated_prefix_slots_.end());
}

void NemochonkBatchEngine::drain_invalidated_prefix_slots(std::vector<int> & out_slots) {
    out_slots.clear();
    if (invalidated_prefix_slots_.empty()) return;
    out_slots.swap(invalidated_prefix_slots_);
}

void NemochonkBatchEngine::rollback_captured_checkpoint(int cp_idx) {
    if (cp_idx < 0 || cp_idx >= kPrefixCheckpoints) return;
    clear_deferred_checkpoint_ref(cp_idx);
    free_nemochonk_snapshot(owner_.snapshots_[cp_idx]);
    if (owner_.displaced_snapshots_[cp_idx].ctx != nullptr) {
        std::swap(owner_.snapshots_[cp_idx], owner_.displaced_snapshots_[cp_idx]);
    } else {
        record_invalidated_prefix_slot(cp_idx);
    }
    free_nemochonk_snapshot(owner_.displaced_snapshots_[cp_idx]);
}

void NemochonkBatchEngine::invalidate_slot_live_state(int slot) {
    if (slot < 0 || slot >= slot_count_) return;
    Slot & s = slots_[slot];
    if (s.deferred_checkpoint >= 0 && s.deferred_checkpoint < kPrefixCheckpoints) {
        const int cp_idx = s.deferred_checkpoint;
        s.deferred_checkpoint = -1;
        free_nemochonk_snapshot(owner_.snapshots_[cp_idx]);
        record_invalidated_prefix_slot(cp_idx);
    }
    s.last_committed_tokens.clear();
    s.last_mtp_ok = false;
    s.last_pending_h.clear();
    s.last_had_images = false;
    s.last_checkpoint_idx = -1;
    s.last_checkpoint_gen = 0;
    s.live_dirty = true;
}

bool NemochonkBatchEngine::flush_deferred_slot(int slot, bool drop_on_fail) {
    if (slot < 0 || slot >= slot_count_) return true;
    Slot & s = slots_[slot];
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
    // Stage materialized checkpoint BEFORE mutating live ownership links so
    // KVFlash host-cap exhaustion or OOM never leaves dangling half-cleared state.
    NemochonkSnapshot tmp;
    if (!save_checkpoint(slot, index, tmp, tokens, snap.tokens,
                         /*logits=*/nullptr, /*n_vocab=*/0, /*state_only=*/false)) {
        if (drop_on_fail) {
            s.deferred_checkpoint = -1;
            free_nemochonk_snapshot(snap);
            record_invalidated_prefix_slot(index);
        }
        return false;
    }
    tmp.tokens = std::move(snap.tokens);
    tmp.generation = snap.generation;
    s.deferred_checkpoint = -1;
    free_nemochonk_snapshot(snap);
    std::swap(snap, tmp);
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

void NemochonkBatchEngine::flush_all_deferred_slots() {
    const int active_slots = cache1_ready_ ? slot_count_ : 1;
    for (int i = 0; i < active_slots; ++i) {
        flush_deferred_slot(i);
    }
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
    if (index < 0 || cache_of(0).kvflash != nullptr || !estimate_prefix_state_bytes(checkpoint.tokens)) {
        return false;
    }
    NemochonkSnapshot & snap = owner_.snapshots_[index];
    if (snap.kvflash_snap.valid() || snap.cur_pos != checkpoint.tokens || snap.cur_pos <= 0) {
        return false;
    }
    if (snap.deferred && snap.live_slot >= 0) {
        if (!flush_deferred_slot(snap.live_slot, /*drop_on_fail=*/false)) return false;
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
    const bool pooled_mode = cache_of(0).kvflash != nullptr;
    if (snap.deferred) {
        if (snap.live_slot < 0 || snap.live_slot >= slot_count_) return false;
        if (snap.live_slot == 1 && !cache1_ready_) return false;
        const NemochonkCache & live = cache_of(snap.live_slot);
        if (slots_[snap.live_slot].deferred_checkpoint != index || live.cur_pos != snap.cur_pos) {
            return false;
        }
        if (live.kvflash) {
            const int ct = live.kvflash->chunk_tokens();
            if (ct <= 0 || live.kvflash->n_chunks() < (snap.cur_pos + ct - 1) / ct) return false;
        }
        return true;
    }
    return snap.ctx != nullptr && snap.buf != nullptr &&
           (pooled_mode ? snap.kvflash_snap.valid() : !snap.kvflash_snap.valid());
}

void NemochonkBatchEngine::discard_prefix_store(PrefixStoreRef checkpoint) {
    const int index = checkpoint_index(checkpoint);
    if (index < 0) return;
    NemochonkSnapshot & snap = owner_.snapshots_[index];
    if (!checkpoint_active(snap)) {
        clear_deferred_checkpoint_ref(index);
        clear_invalidated_prefix_slot(index);
        free_nemochonk_snapshot(snap);
        return;
    }
    if (snap.cur_pos == checkpoint.tokens) {
        clear_deferred_checkpoint_ref(index);
        clear_invalidated_prefix_slot(index);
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
    // memcpy'd locally instead of re-DMA'd across PCIe. Skip for pooled
    // KVFlash histories and exclude the disk staging slot (kMaxSlots - 1).
    const NemochonkSnapshot * anc = nullptr;
    if (!state_only && !cache.kvflash) {
        for (int i = 0; i < kPrefixCheckpoints; ++i) {
            if (i == cp_idx || i == ModelBackend::kMaxSlots - 1) continue;
            const NemochonkSnapshot & cand = owner_.snapshots_[i];
            if (&cand == &destination || cand.deferred || cand.state_only ||
                cand.kvflash_snap.valid() ||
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
        if (!cache.kvflash && kv_source && !kv_source->deferred && !kv_source->state_only &&
            !kv_source->kvflash_snap.valid() &&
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
    if (!ticket.valid() || index < 0 || slot < 0 || slot >= slot_count_ ||
        !slots_[slot].occupied) {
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
        flush_deferred_slot(destination.live_slot, /*drop_on_fail=*/false);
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
    destination.generation = ++snapshot_gen_;
    destination.stored_bytes = nemochonk_snapshot_actual_bytes(destination);
    clear_invalidated_prefix_slot(index);
    s.last_checkpoint_idx = index;
    s.last_checkpoint_gen = destination.generation;
    event.status = PrefixStoreEvent::Status::saved;
    event.sparse = cache.kvflash != nullptr;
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
    if (slot < 0 || slot >= slot_count_ || !slots_[slot].occupied) return false;
    if (!ticket.valid() || checkpoint_index(ticket.checkpoint) < 0) return false;
    Slot & s = slots_[slot];
    if (s.has_images && (s.first_image_begin <= 0 ||
                         ticket.checkpoint.tokens > s.first_image_begin)) {
        return false;
    }
    if (ticket.checkpoint.tokens <= restored_tokens ||
        ticket.checkpoint.tokens <= s.prefill_pos ||
        ticket.checkpoint.tokens > (int) s.prompt.size()) return false;
    const int total = (int) s.prompt.size();
    const int tail_pos = s.tail_pos >= 0
        ? s.tail_pos
        : nemochonk_recall_tail_pos(cache_of(slot), std::max(restored_tokens, s.prefill_pos), total);
    if (tail_pos > 0 && ticket.checkpoint.tokens > tail_pos &&
        ticket.checkpoint.tokens < total) {
        return false;
    }
    s.pending_capture = ticket;
    return true;
}

BatchEngine::AdmitResult NemochonkBatchEngine::admit_with_prefix(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, const PrefixStorePlan & plan) {
    AdmitResult result;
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
        result.error = slot_count_ == 1 ? "the NemoChonk slot is busy" : "both NemoChonk slots are busy";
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
        s.tail_saved = false;
        s.tail_pass_done = false;
        s.tail_pos = -1;
        s.tail_gdn_save = NemochonkGdnStateSave{};
        s.tail_pending_h.clear();
        s.tail_mtp_ok = false;
        s.tail_mtp_cur_pos = 0;
    };

    Slot & s = slots_[slot];
    NemochonkCache & cache = cache_of(slot);

    if (!plan.restore.valid()) {
        flush_deferred_slot(slot);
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
    const bool pager_intact = !cache.kvflash ||
        (cache.kvflash->chunk_tokens() > 0 &&
         cache.kvflash->n_chunks() >=
             (plan.restore.tokens + cache.kvflash->chunk_tokens() - 1) /
                 cache.kvflash->chunk_tokens());
    const bool pooled_provenance_ok = !cache.kvflash || (index >= 0 && (
        (s.deferred_checkpoint == index &&
         owner_.snapshots_[index].deferred &&
         owner_.snapshots_[index].live_slot == slot) ||
        (s.last_checkpoint_idx == index &&
         owner_.snapshots_[index].generation != 0 &&
         s.last_checkpoint_gen == owner_.snapshots_[index].generation)));
    const bool fast_a = prefix_ok && pager_intact && pooled_provenance_ok &&
        !s.live_dirty && !s.last_had_images &&
        cache.cur_pos == plan.restore.tokens &&
        (int) s.last_committed_tokens.size() == plan.restore.tokens &&
        std::equal(s.last_committed_tokens.begin(),
                   s.last_committed_tokens.end(), prompt.begin());
    const bool fast_b = !cache.kvflash && prefix_ok && !fast_a &&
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
            s.last_checkpoint_idx = -1;
            s.last_checkpoint_gen = 0;
            free_nemochonk_snapshot(owner_.snapshots_[index]);
            record_invalidated_prefix_slot(index);
        } else if (s.deferred_checkpoint >= 0) {
            flush_deferred_slot(slot);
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
        if (cache.kvflash) {
            cache.recall_live_scores.clear();
            cache.recall_prompt_chunks = 0;
            cache.decode_recall_accum = 0;
            cache.kvflash->set_decode_start(-1);
            cache.kvflash->score_hook = nullptr;
        }
        restored = true;
        result.status = AdmitResult::Status::admitted;
        result.slot = slot;
        result.prefix_store.restored = plan.restore;
        std::fprintf(stderr,
            "[nemochonk-pc] l1-hit (0ms) checkpoint=%llu slot=%d tokens=%d\n",
            (unsigned long long) plan.restore.id, slot, plan.restore.tokens);
    } else if (fast_b) {
        if (s.deferred_checkpoint >= 0 && s.deferred_checkpoint != index) {
            flush_deferred_slot(slot);
        }
        NemochonkSnapshot & cp = owner_.snapshots_[index];
        bool donor_ok = true;
        if (cp.deferred) {
            donor_ok = cp.live_slot >= 0 && cp.live_slot < slot_count_ &&
                       flush_deferred_slot(cp.live_slot, /*drop_on_fail=*/false);
        }
        if (donor_ok && !cp.deferred) {
            const bool skip_mtp_kv = s.last_mtp_ok &&
                                     plan.restore.tokens <= cache.mtp_max_ctx;
            init_slot(slot);
            if (restore_checkpoint(slot, cp, nullptr, /*skip_kv=*/true,
                                   /*skip_mtp_kv=*/skip_mtp_kv)) {
                s.prefill_pos = plan.restore.tokens;
                s.last_checkpoint_idx = index;
                s.last_checkpoint_gen = cp.generation;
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
        flush_deferred_slot(slot);
        NemochonkSnapshot & cp = owner_.snapshots_[index];
        bool donor_ok = true;
        if (cp.deferred) {
            donor_ok = cp.live_slot >= 0 && cp.live_slot < slot_count_ &&
                       flush_deferred_slot(cp.live_slot, /*drop_on_fail=*/false);
        }
        const NemochonkSnapshot * kv_source = nullptr;
        if (donor_ok && !cp.deferred && cp.state_only) {
            const int kv_index = checkpoint_index(plan.restore_kv);
            if (kv_index >= 0 && kv_index != index) {
                NemochonkSnapshot & kv_cp = owner_.snapshots_[kv_index];
                if (kv_cp.deferred && kv_cp.live_slot >= 0 && kv_cp.live_slot < slot_count_) {
                    flush_deferred_slot(kv_cp.live_slot, /*drop_on_fail=*/false);
                }
                const bool kv_tokens_ok = !cp.has_tokens || !kv_cp.has_tokens ||
                    (kv_cp.tokens.size() >= (size_t) plan.restore.tokens &&
                     std::equal(cp.tokens.begin(), cp.tokens.end(), kv_cp.tokens.begin()));
                if (!kv_cp.deferred && !kv_cp.state_only &&
                    !cache.kvflash && !kv_cp.kvflash_snap.valid() &&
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
                s.last_checkpoint_idx = index;
                s.last_checkpoint_gen = cp.generation;
                if (cp.has_tokens) {
                    s.last_committed_tokens = cp.tokens;
                } else {
                    s.last_committed_tokens.assign(
                        prompt.begin(), prompt.begin() + plan.restore.tokens);
                }
                if (cache.kvflash) {
                    if (plan.restore.tokens < (int) prompt.size()) {
                        cache.recall_live_scores.clear();
                        cache.recall_prompt_chunks = 0;
                        cache.kvflash->score_hook = nullptr;
                    } else {
                        nemochonk_init_recall_state(cache, (int) prompt.size());
                    }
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
        flush_deferred_slot(slot);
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
    if (slot < 0 || slot >= slot_count_ || !slots_[slot].occupied) return false;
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
    if (!ticket.valid() || index < 0 || slot < 0 || slot >= slot_count_ ||
        !slots_[slot].occupied) {
        event.error = "invalid prefix capture";
        event.elapsed_us = elapsed_us();
        return event;
    }
    if (slots_[slot].live_dirty) {
        event.error = "slot state is invalid";
        event.elapsed_us = elapsed_us();
        return event;
    }
    const Slot & sl = slots_[slot];
    if (sl.tail_pos > 0 && !sl.tail_pass_done &&
        ticket.checkpoint.tokens > sl.tail_pos &&
        ticket.checkpoint.tokens < (int) sl.prompt.size()) {
        event.error = "prefix capture falls inside pending DSA recall tail";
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
        if (!flush_deferred_slot(slot, /*drop_on_fail=*/false)) {
            event.error = "failed to materialize existing deferred checkpoint";
            event.elapsed_us = elapsed_us();
            return event;
        }
    }
    NemochonkSnapshot & destination = owner_.snapshots_[index];
    if (destination.deferred && destination.live_slot >= 0 &&
        destination.live_slot != slot) {
        flush_deferred_slot(destination.live_slot, /*drop_on_fail=*/false);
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
    destination.generation = ++snapshot_gen_;
    destination.stored_bytes = estimate_prefix_store_bytes(destination.cur_pos);
    clear_invalidated_prefix_slot(index);
    slots_[slot].deferred_checkpoint = index;
    slots_[slot].last_checkpoint_idx = index;
    slots_[slot].last_checkpoint_gen = destination.generation;

    event.status = PrefixStoreEvent::Status::saved;
    event.sparse = cache_of(slot).kvflash != nullptr;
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
    reset_cache_kvflash(cache);
    s.last_committed_tokens.clear();
    s.last_mtp_ok = false;
    s.last_pending_h.clear();
    s.last_had_images = false;
    s.last_checkpoint_idx = -1;
    s.last_checkpoint_gen = 0;
    s.live_dirty = false;
}

void NemochonkBatchEngine::reset_slot_state(int slot) {
    flush_deferred_slot(slot);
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
    s.tail_saved = false;
    s.tail_pass_done = false;
    s.tail_pos = -1;
    s.tail_gdn_save = NemochonkGdnStateSave{};
    s.tail_pending_h.clear();
    s.tail_mtp_ok = false;
    s.tail_mtp_cur_pos = 0;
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
        (slot_count_ >= 2 && !cache1_ready_) || !owner_.cache_.buf) {
        result.status = AdmitResult::Status::failed;
        result.error = "nemochonk model is released";
        return result;
    }
    const int slot = pick_slot(prompt, /*restore_tokens=*/0);
    if (slot < 0) {
        result.status = AdmitResult::Status::busy;
        result.error = slot_count_ == 1 ? "the NemoChonk slot is busy" : "both NemoChonk slots are busy";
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
    if (slot < 0 || slot >= slot_count_) return;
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
                record_invalidated_prefix_slot(cp_idx);
            }
            s.last_committed_tokens.clear();
            s.last_mtp_ok = false;
            s.last_pending_h.clear();
            s.last_had_images = s.has_images;
            s.last_checkpoint_idx = -1;
            s.last_checkpoint_gen = 0;
            reset_cache_kvflash(cache);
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
    s.tail_saved = false;
    s.tail_pass_done = false;
    s.tail_pos = -1;
    s.tail_gdn_save = NemochonkGdnStateSave{};
    std::vector<float>().swap(s.tail_pending_h);
    s.tail_mtp_ok = false;
    s.tail_mtp_cur_pos = 0;
    // Do NOT clear GPU KV (cache.buf) or reset cache.cur_pos / intact KVFlash pager on clean retire().
}

StepPlanLimits NemochonkBatchEngine::step_plan_limits(int decode_rows) const {
    const int granule = std::max(1, owner_.chunk_);
    const int prefill_slots = slot_count_ - std::clamp(decode_rows, 0, slot_count_);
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
    if (cache.kvflash && retained_rows < total_rows) {
        cache.kvflash->truncate((int64_t) cache.cur_pos + retained_rows, /*refill=*/false);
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
    if (slot < 0 || slot >= slot_count_ || !slots_[slot].occupied) {
        out.status = PrefillOutput::Status::failed;
        out.error = "invalid prefill slot";
        return out;
    }
    Slot & s = slots_[slot];
    NemochonkCache & cache = cache_of(slot);
    const int total = (int) s.prompt.size();
    const int pos = s.prefill_pos;
    const int adaptive = nemochonk_prefill_chunk_for_pos(
        pos, owner_.chunk_, cache.max_ctx, cache.max_ctx_pad,
        cache.kvflash ? cache.kvflash->resident_row_extent() : 0);
    const bool pooled_recall = nemochonk_kvflash_recall_enabled(cache) && total > cache.pool_tokens;
    if (pooled_recall && s.tail_pos < 0 && !s.tail_pass_done) {
        s.tail_pos = nemochonk_recall_tail_pos(cache, pos, total);
    }
    if (pooled_recall && s.tail_pos > 0 && !s.tail_pass_done && !s.tail_saved && pos == s.tail_pos) {
        s.tail_saved = save_nemochonk_gdn_state(cache, s.tail_gdn_save);
        s.tail_pending_h = s.pending_h;
        s.tail_mtp_ok = s.mtp_ok;
        s.tail_mtp_cur_pos = cache.mtp_cur_pos;
    }
    int n = std::min({max_tokens, adaptive, total - pos});
    if (pooled_recall && !s.tail_pass_done && pos + n >= total) {
        const int topk_bytes = cache.n_attn * owner_.w_.indexer_top_k * (int) sizeof(int32_t);
        const int recall_adaptive = nemochonk_prefill_chunk_for_pos(
            pos, owner_.chunk_, cache.max_ctx, cache.max_ctx_pad,
            cache.kvflash ? cache.kvflash->resident_row_extent() : 0, topk_bytes);
        n = std::min(n, recall_adaptive);
    }
    for (int cut : s.prefill_cuts) {
        if (cut > pos) {
            n = std::min(n, cut - pos);
            break;
        }
    }
    if (pooled_recall && s.tail_pos > 0 && !s.tail_pass_done && pos < s.tail_pos) {
        n = std::min(n, s.tail_pos - pos);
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

    const bool is_recall_capture = pooled_recall && !s.tail_pass_done && (pos + n >= total);
    const bool want_hidden = s.mtp_ok;
    std::vector<float> logits;
    std::vector<float> hidden;
    std::vector<int32_t> recall_topk;
    if (!nemochonk_graph_forward_ex(owner_.backend_, owner_.expert_backend_,
                                    owner_.sched_, owner_.w_, cache,
                                    pos, n, embed.data(), false, want_hidden, false,
                                    logits, hidden, false, nullptr, nullptr, nullptr,
                                    0, nullptr, nullptr,
                                    is_recall_capture ? &recall_topk : nullptr,
                                    is_recall_capture)) {
        invalidate_slot_live_state(slot);
        out.status = PrefillOutput::Status::failed;
        out.error = luce_last_error();
        return out;
    }
    if (is_recall_capture) {
        const int moved = recall_topk.empty() ? 0
            : nemochonk_dsa_recall_prompt(cache, recall_topk, n, owner_.w_.indexer_top_k, total);
        s.tail_pass_done = true;
        if (s.tail_pos > 0 && s.tail_saved && moved > 0 &&
            restore_nemochonk_gdn_state(cache, s.tail_gdn_save)) {
            cache.kvflash->truncate(s.tail_pos, /*refill=*/false);
            cache.cur_pos = s.tail_pos;
            cache.mtp_cur_pos = s.tail_mtp_cur_pos;
            s.prefill_pos = s.tail_pos;
            s.pending_h = s.tail_pending_h;
            s.mtp_ok = s.tail_mtp_ok;
            s.tail_gdn_save = NemochonkGdnStateSave{};
            out.status = PrefillOutput::Status::advanced;
            return out;
        }
        s.tail_gdn_save = NemochonkGdnStateSave{};
    }

    if (want_hidden && s.mtp_ok) {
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
    s.last_checkpoint_idx = -1;
    s.last_checkpoint_gen = 0;

    if (s.pending_capture.valid() &&
        s.prefill_pos == s.pending_capture.checkpoint.tokens) {
        const PrefixCaptureTicket ticket = s.pending_capture;
        s.pending_capture = {};
        out.prefix_store = capture_inline_prefix(slot, ticket, logits);
    }

    if (s.prefill_pos >= total) {
        nemochonk_init_recall_state(cache, total);
        if (logits.size() != (size_t) owner_.w_.n_vocab) {
            if (out.prefix_store.status == PrefixStoreEvent::Status::saved) {
                rollback_captured_checkpoint(checkpoint_index(out.prefix_store.ticket.checkpoint));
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
    if (!nemochonk_decode_forward_one(owner_.backend_, owner_.expert_backend_,
                                      owner_.sched_, owner_.w_, cache,
                                      pos, embed.data(), want_hidden,
                                      logits, hidden,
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
    s.last_checkpoint_idx = -1;
    s.last_checkpoint_gen = 0;
    int32_t tok = greedy_tok;
    if (tok < 0) {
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

    constexpr int kSpecTopK = 64;
    const bool no_penalties = (s.sampler.rep_pen <= 1.0f && s.sampler.freq_pen == 0.0f && s.sampler.pres_pen == 0.0f);
    const bool gpu_cand_ok = gpu_argmax_enabled();
    const bool draft_use_topk =
        use_stochastic_spec && no_penalties && gpu_cand_ok && vocab > kSpecTopK &&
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
    if (use_gpu_greedy && owner_.w_.tok_embd_gpu && owner_.w_.mtp.layer.expert_on_target) {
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
        if (use_stochastic_spec) {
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
                                     (use_stochastic_spec && !draft_use_topk) ? &draft_logits : nullptr,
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
            if (use_stochastic_spec) {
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
        for (int i = 0; i < k; ++i) {
            build_target_dist(i, p_dist);
            if (p_dist.empty()) {
                invalidate_slot_live_state(slot);
                out.failed = true;
                out.error = "empty target sampling distribution";
                return out;
            }
            int32_t emitted_tok = -1;
            const bool keep = stochastic_spec_accept_or_residual(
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
                ? sampler_draw(p_dist, unif(s.rng))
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
    s.last_checkpoint_idx = -1;
    s.last_checkpoint_gen = 0;
    cache.decode_recall_accum += retained;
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
    if (slot < 0 || slot >= slot_count_ || !slots_[slot].occupied) {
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
    NemochonkCache & dc = cache_of(slot);
    const bool need_probe = nemochonk_should_decode_recall_probe(dc);
    int k = (allow_spec && !need_probe) ? std::min(owner_.mtp_depth_, NEMOCHONK_MTP_MAX_DEPTH) : 0;
    k = nemochonk_clamp_mtp_k(dc, dc.cur_pos, k);
    if (k > 0 && s.mtp_ok && dc.mtp_k &&
        s.pending_h.size() == (size_t) owner_.w_.n_embd) {
        return decode_mtp(slot, input_token, k);
    }
    return decode_ar(slot, input_token);
}

NemochonkBatchEngine::PairStatus NemochonkBatchEngine::decode_mtp_pair(
        const StepInput & in0, const StepInput & in1,
        DecodeOutput & out0, DecodeOutput & out1,
        std::string & fatal_error) {
    if (!cache1_ready_) return PairStatus::Ineligible;
    if (owner_.cache_.kvflash || cache1_.kvflash) return PairStatus::Ineligible;
    if (owner_.w_.expert_mode == NemoChonkExpertMode::DynamicHotEP) return PairStatus::Ineligible;
    const int k = std::min(owner_.mtp_depth_, NEMOCHONK_MTP_MAX_DEPTH);
    const int R = k + 1;
    // Keep batched 2-slot verify within the 8-column batch-invariant ceiling (T = 2*R <= 8).
    if (k <= 0 || R > 4 || !in0.allow_speculation || !in1.allow_speculation) return PairStatus::Ineligible;
    if (in0.slot == in1.slot || in0.slot < 0 || in0.slot >= slot_count_ ||
        in1.slot < 0 || in1.slot >= slot_count_) return PairStatus::Ineligible;
    for (const NemoChonkLayer & L : owner_.w_.layers) {
        if (L.attn_kind == NemoChonkAttnKind::Recr && !L.fused_gdn) return PairStatus::Ineligible;
    }

    // Canonicalize order so slot 0 always maps to cache0 (owner_.cache_) and
    // slot 1 always maps to cache1 (cache1_), preserving stable GPU graph addresses.
    const bool swapped = (in0.slot == 1);
    const StepInput & a_in = swapped ? in1 : in0;
    const StepInput & b_in = swapped ? in0 : in1;
    Slot & s0 = slots_[0];
    Slot & s1 = slots_[1];
    if (!s0.occupied || !s1.occupied || s0.history.empty() || s1.history.empty()) return PairStatus::Ineligible;
    if (!s0.mtp_ok || !s1.mtp_ok) return PairStatus::Ineligible;
    const int n_embd = owner_.w_.n_embd;
    if ((int) s0.pending_h.size() != n_embd || (int) s1.pending_h.size() != n_embd) return PairStatus::Ineligible;
    NemochonkCache & c0 = owner_.cache_;
    NemochonkCache & c1 = cache1_;
    if (!c0.mtp_k || !c1.mtp_k || !c0.verify_rollback_ok || !c1.verify_rollback_ok) return PairStatus::Ineligible;
    const int pos0 = c0.cur_pos;
    const int pos1 = c1.cur_pos;
    if (pos0 + R > c0.max_ctx || pos0 + R > c0.mtp_max_ctx ||
        pos1 + R > c1.max_ctx || pos1 + R > c1.mtp_max_ctx) return PairStatus::Ineligible;
    if (!is_gpu_greedy_sampler(s0.sampler) || !is_gpu_greedy_sampler(s1.sampler)) return PairStatus::Ineligible;

    if (s0.history.back() != a_in.token) s0.history.back() = a_in.token;
    if (s1.history.back() != b_in.token) s1.history.back() = b_in.token;

    // Draft both slots (chained on GPU when tok_embd_gpu is resident).
    std::vector<int32_t> dr0((size_t) k), dr1((size_t) k);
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
                                     pos + i, eb.data(), cur_h.data(), best, d_h)) return false;
            dr[(size_t) i] = best;
            feed = best;
            cur_h.swap(d_h);
        }
        return true;
    };
    if (!run_draft(c0, s0, pos0, a_in.token, dr0) || !run_draft(c1, s1, pos1, b_in.token, dr1)) {
        // Pre-commit draft failure: committed cache/positions are untouched;
        // let solo decode_slot handle per-slot fallback to AR cleanly.
        return PairStatus::Ineligible;
    }

    std::vector<int32_t> vt((size_t) (2 * R));
    vt[0] = a_in.token;
    for (int i = 0; i < k; ++i) vt[(size_t) (1 + i)] = dr0[(size_t) i];
    vt[(size_t) R] = b_in.token;
    for (int i = 0; i < k; ++i) vt[(size_t) (R + 1 + i)] = dr1[(size_t) i];
    std::vector<float> v_embed;
    if (!embed_tokens(vt.data(), 2 * R, v_embed)) {
        invalidate_slot_live_state(0);
        invalidate_slot_live_state(1);
        fatal_error = "embedding failed";
        return PairStatus::Fatal;
    }

    std::vector<float> v_logits, v_hidden;
    std::vector<int32_t> greedy_toks((size_t) (2 * R), -1);
    if (!nemochonk_graph_verify_batch2(owner_.backend_, owner_.expert_backend_,
                                       owner_.sched_, owner_.w_, c0, c1,
                                       pos0, pos1, R, v_embed.data(),
                                       v_logits, v_hidden, greedy_toks.data())) {
        invalidate_slot_live_state(0);
        invalidate_slot_live_state(1);
        fatal_error = luce_last_error();
        if (fatal_error.empty()) fatal_error = "nemochonk: batch2 verify failed";
        return PairStatus::Fatal;
    }

    auto finish_slot = [&](int sl, NemochonkCache & ca, Slot & s, int pos,
                           const std::vector<int32_t> & dr, int row_off,
                           DecodeOutput & dout) -> bool {
        dout = DecodeOutput{};
        dout.slot = sl;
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
            fatal_error = "MTP batch2 verify rollback failed";
            return false;
        }
        for (int32_t tok : new_tokens) s.history.push_back(tok);
        bool catch_ok = true;
        if (retained > 1) {
            catch_ok = nemochonk_mtp_kv_update(owner_.backend_, owner_.expert_backend_,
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
            s.pending_h.assign(v_hidden.begin() + (size_t) (row_off + j) * (size_t) n_embd,
                               v_hidden.begin() + (size_t) (row_off + j + 1) * (size_t) n_embd);
        }
        ca.cur_pos = pos + retained;
        s.last_checkpoint_idx = -1;
        s.last_checkpoint_gen = 0;
        s.pending = final_tok;
        nemochonk_draft_shortlist_observe(ca, owner_.w_, new_tokens.data(), (int) new_tokens.size());
        dout.token = new_tokens.back();
        if (new_tokens.size() > 1) {
            dout.committed_tokens.assign(new_tokens.begin(), new_tokens.end() - 1);
        }
        dout.spec_offered = k;
        dout.spec_accepted = accepted;
        return true;
    };

    DecodeOutput r0, r1;
    if (!finish_slot(0, c0, s0, pos0, dr0, 0, r0) ||
        !finish_slot(1, c1, s1, pos1, dr1, R, r1)) {
        invalidate_slot_live_state(0);
        invalidate_slot_live_state(1);
        return PairStatus::Fatal;
    }
    out0 = swapped ? std::move(r1) : std::move(r0);
    out1 = swapped ? std::move(r0) : std::move(r1);
    return PairStatus::Ok;
}

BatchEngine::StepResult NemochonkBatchEngine::step(const StepPlan & plan) {
    StepResult result;
    const auto is_slot_local_capacity_err = [](const std::string & e) {
        return e == kNemochonkKvFlashAllocErr;
    };
    auto rollback_step_captures = [&]() {
        for (auto it = result.prefills.rbegin(); it != result.prefills.rend(); ++it) {
            if (it->prefix_store.status != PrefixStoreEvent::Status::saved) continue;
            rollback_captured_checkpoint(checkpoint_index(it->prefix_store.ticket.checkpoint));
            it->prefix_store = {};
        }
    };
    for (const PrefillSlice & slice : plan.prefills) {
        result.prefills.push_back(prefill_slot(slice.slot, slice.max_tokens));
        if (result.prefills.back().status == PrefillOutput::Status::failed) {
            if (is_slot_local_capacity_err(result.prefills.back().error)) {
                invalidate_slot_live_state(slice.slot);
                reset_cache_kvflash(cache_of(slice.slot));
                continue;
            }
            result.error = result.prefills.back().error;
            rollback_step_captures();
            result.state_clean = false;
            return result;
        }
    }
    if (plan.decode.size() == 2) {
        DecodeOutput d0, d1;
        std::string fatal_err;
        const PairStatus pst = decode_mtp_pair(plan.decode[0], plan.decode[1], d0, d1, fatal_err);
        if (pst == PairStatus::Ok) {
            result.decode.push_back(std::move(d0));
            result.decode.push_back(std::move(d1));
            return result;
        }
        if (pst == PairStatus::Fatal) {
            rollback_step_captures();
            result.prefills.clear();
            result.decode.clear();
            result.error = std::move(fatal_err);
            result.state_clean = false;
            return result;
        }
    }
    for (const StepInput & input : plan.decode) {
        result.decode.push_back(decode_slot(input.slot, input.token, input.allow_speculation));
        if (result.decode.back().failed) {
            if (is_slot_local_capacity_err(result.decode.back().error)) {
                invalidate_slot_live_state(input.slot);
                reset_cache_kvflash(cache_of(input.slot));
                continue;
            }
            result.error = result.decode.back().error;
            rollback_step_captures();
            result.state_clean = false;
            return result;
        }
    }
    return result;
}

}  // namespace luce::common
