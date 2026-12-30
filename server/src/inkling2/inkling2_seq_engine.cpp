// Inkling2SeqEngine — Concurrent N-slot batched 2DSD SeqEngine for Inkling 2 Mini.

#include "inkling2_seq_engine.h"
#include "inkling2_backend.h"
#include "inkling2_2dsd_draft.h"
#include "inkling2_2dsd_graph.h"

#include "common/sampler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

namespace luce::common {
namespace {

static uint32_t compute_pool_blocks(int max_ctx, int n_slots) {
    if (max_ctx <= 0 || n_slots <= 0) return 0;
    const uint64_t per_slot = (uint64_t(max_ctx) + 255u) / 256u;
    const uint64_t total = per_slot * (uint64_t) n_slots;
    return total <= std::numeric_limits<uint32_t>::max() ? (uint32_t) total : 0;
}

static bool sampler_uses_fast_gpu(const SamplerCfg & s) {
    return s.needs_logit_processing() && s.temp > 0.0f &&
           s.rep_pen <= 1.0f && s.freq_pen == 0.0f &&
           s.pres_pen == 0.0f && s.constraint == nullptr;
}

static bool try_build_exact_cands_row(const int32_t * rc,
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

static int resolve_draft_window() {
    return 2048;
}

class SlotCommitRunner final : public Inkling2TwoDSDRunner {
public:
    SlotCommitRunner(ggml_backend_t b, const Inkling2Weights & w, Inkling2Cache & c)
        : b_(b), w_(w), c_(c) {}

    int prefix_length() const override { return c_.tree.prefix_len; }
    int max_nodes() const override { return c_.tree.max_nodes; }
    int max_ctx() const override { return c_.max_ctx; }

    bool advance_nodes(const std::vector<Inkling2TwoDSDNodeDesc> &, uint32_t,
                       std::vector<int> &, std::vector<int32_t> &) override {
        return false; // batched advance runs at engine level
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
};

} // namespace

struct Inkling2SeqEngine::SlotState {
    std::vector<int32_t> prompt;
    int prefill_pos = 0;
    std::unique_ptr<SlotCommitRunner> runner;
    std::unique_ptr<Inkling2TwoDSDSession> session;
    Inkling2TwoDSDStats stats;
    long long last_reported_draft_slots = 0;

    // L1 residency state retained across retire() for in-VRAM reuse.
    std::vector<int32_t> last_committed_tokens;
    uint64_t last_used_seq = 0;
    bool live_dirty = false;
    bool draft_window_rebased = false;
    int deferred_checkpoint = -1;
    int swa_valid_start = 0;

    // Transient per-micro-step sampling bridge (valid only during apply_step_and_verify)
    const Inkling2TwoDSDAdvanceSampleOut * cur_batch_sample = nullptr;
    const std::vector<int> * cur_global_readout_idx = nullptr;
    bool cur_fast_gpu_active = false;
    std::vector<int32_t> cur_penalty_hist;
    std::vector<float> scratch_logits;
    Inkling2TwoDSDSamplerHooks hooks;
};

int Inkling2SeqEngine::pick_slot(const std::vector<int32_t> & prompt,
                                 int restore_tokens) const {
    std::vector<IdleSlotCandidate> candidates((size_t) n_slots_);
    for (int i = 0; i < n_slots_; ++i) {
        candidates[(size_t) i].occupied = slots_.slot(i).active();
        candidates[(size_t) i].committed_tokens =
            slot_state_[(size_t) i]->live_dirty ? nullptr : &slot_state_[(size_t) i]->last_committed_tokens;
        candidates[(size_t) i].last_used_seq = slot_state_[(size_t) i]->last_used_seq;
    }
    return select_idle_slot(candidates.data(), n_slots_, prompt, restore_tokens);
}

Inkling2SeqEngine::Inkling2SeqEngine(
        Inkling2Backend & owner,
        int max_concurrency,
        int prefill_chunk)
    : owner_(owner),
      backend_(owner.backend_),
      weights_(owner.weights_),
      multi_cache_(owner.cache_),
      n_slots_(std::max(1, std::min(max_concurrency, owner.cache_.tree.n_seq_slots))),
      prefill_chunk_(std::max(64, prefill_chunk)),
      pool_(compute_pool_blocks(owner.cache_.max_ctx, n_slots_), (uint32_t) n_slots_, 256),
      slots_(pool_, owner.cache_.max_ctx),
      slot_caches_((size_t) n_slots_),
      slot_state_((size_t) n_slots_) {
    for (int s = 0; s < n_slots_; ++s) {
        slot_state_[(size_t) s] = std::make_unique<SlotState>();
    }
    init_slot_views();
}

Inkling2SeqEngine::~Inkling2SeqEngine() {
    transfer_.release();
    for (int i = 0; i < kPrefixCheckpoints; ++i) {
        Inkling2Snapshot & snap = owner_.snapshots_[i];
        if (snap.deferred && !snap.ctx) {
            free_inkling2_snapshot(snap);
        }
    }
    release_device_state();
}

bool Inkling2SeqEngine::init_slot_views() {
    for (int s = 0; s < n_slots_; ++s) {
        if (!make_inkling2_slot_view(multi_cache_, weights_, s, slot_caches_[(size_t) s])) {
            return false;
        }
        slot_state_[(size_t) s]->runner =
            std::make_unique<SlotCommitRunner>(backend_, weights_, slot_caches_[(size_t) s]);
    }
    return true;
}

void Inkling2SeqEngine::release_device_state() {
    if (backend_) ggml_backend_synchronize(backend_);
    for (int s = 0; s < n_slots_; ++s) {
        slot_state_[(size_t) s]->session.reset();
        slot_state_[(size_t) s]->runner.reset();
        free_inkling2_cache(slot_caches_[(size_t) s]);
    }
}

bool Inkling2SeqEngine::reinstate_device_state(int prefill_chunk) {
    prefill_chunk_ = std::max(64, prefill_chunk);
    return init_slot_views();
}

bool Inkling2SeqEngine::token_is_eos(int32_t token) const {
    return token == weights_.eos_id || token == weights_.eos_chat_id;
}

void Inkling2SeqEngine::reset_slot_session(int slot) {
    auto & st = *slot_state_[(size_t) slot];
    st.session.reset();
    st.cur_batch_sample = nullptr;
    st.cur_global_readout_idx = nullptr;
    st.cur_fast_gpu_active = false;
    st.cur_penalty_hist.clear();
}

bool Inkling2SeqEngine::checkpoint_active(const Inkling2Snapshot & s) const {
    return (s.ctx != nullptr && s.buf != nullptr) || s.deferred;
}

int Inkling2SeqEngine::checkpoint_index(PrefixStoreRef checkpoint) const {
    if (!checkpoint.valid() || checkpoint.id > (uint64_t) kPrefixCheckpoints) return -1;
    return (int) checkpoint.id - 1;
}

void Inkling2SeqEngine::clear_deferred_checkpoint_ref(int cp_idx) {
    if (cp_idx < 0 || cp_idx >= kPrefixCheckpoints) return;
    for (int i = 0; i < n_slots_; ++i) {
        if (slot_state_[(size_t) i]->deferred_checkpoint == cp_idx) {
            slot_state_[(size_t) i]->deferred_checkpoint = -1;
        }
    }
}

void Inkling2SeqEngine::invalidate_slot_live_state(int slot) {
    if (slot < 0 || slot >= n_slots_) return;
    SlotState & st = *slot_state_[(size_t) slot];
    if (st.deferred_checkpoint >= 0 && st.deferred_checkpoint < kPrefixCheckpoints) {
        const int cp_idx = st.deferred_checkpoint;
        st.deferred_checkpoint = -1;
        free_inkling2_snapshot(owner_.snapshots_[cp_idx]);
    }
    st.last_committed_tokens.clear();
    st.live_dirty = true;
    st.swa_valid_start = 0;
    slot_caches_[(size_t) slot].tree.prefix_len = 0;
    slot_caches_[(size_t) slot].cur_pos = 0;
    slot_caches_[(size_t) slot].dspark_ctx_pos = 0;
}

bool Inkling2SeqEngine::flush_deferred_slot(int slot) {
    if (slot < 0 || slot >= n_slots_) return true;
    SlotState & st = *slot_state_[(size_t) slot];
    const int index = st.deferred_checkpoint;
    if (index < 0) return true;
    st.deferred_checkpoint = -1;
    if (index >= kPrefixCheckpoints) return false;
    Inkling2Snapshot & snap = owner_.snapshots_[index];
    if (!snap.deferred || snap.live_slot != slot) return true;
    const int tokens = snap.cur_pos;
    std::vector<int32_t> saved_tokens = std::move(snap.tokens);
    snap.live_slot = -1;
    snap.deferred = false;
    Inkling2Snapshot tmp;
    if (!save_checkpoint(slot, index, tmp, tokens, saved_tokens,
                         /*logits=*/nullptr, /*n_vocab=*/0, /*state_only=*/false)) {
        free_inkling2_snapshot(snap);
        return false;
    }
    free_inkling2_snapshot(snap);
    std::swap(snap, tmp);
    snap.used = true;
    snap.tokens = std::move(saved_tokens);
    snap.has_tokens = true;
    snap.deferred = false;
    snap.state_only = false;
    snap.live_slot = -1;
    snap.stored_bytes = snap.buf ? ggml_backend_buffer_get_size(snap.buf) : 0;
    std::fprintf(stderr,
        "[inkling2-pc] flushed deferred checkpoint=%d slot=%d tokens=%d bytes=%zu\n",
        index + 1, slot, tokens, snap.stored_bytes);
    return true;
}

void Inkling2SeqEngine::flush_all_deferred_slots() {
    for (int i = 0; i < n_slots_; ++i) {
        flush_deferred_slot(i);
    }
}

void Inkling2SeqEngine::invalidate_live_slots() {
    for (int i = 0; i < n_slots_; ++i) {
        flush_deferred_slot(i);
        SlotState & st = *slot_state_[(size_t) i];
        st.last_committed_tokens.clear();
        st.live_dirty = false;
        slot_caches_[(size_t) i].tree.prefix_len = 0;
        slot_caches_[(size_t) i].tree.draft_pref_start = 0;
        slot_caches_[(size_t) i].cur_pos = 0;
        slot_caches_[(size_t) i].dspark_ctx_pos = 0;
    }
}

bool Inkling2SeqEngine::clear_idle_slot(int slot) {
    if (slot < 0 || slot >= n_slots_ || slots_.slot(slot).active()) return false;
    SlotState & st = *slot_state_[(size_t) slot];
    const int cp_idx = st.deferred_checkpoint;
    if (cp_idx >= 0) {
        if (cp_idx >= kPrefixCheckpoints) return false;
        Inkling2Snapshot & snap = owner_.snapshots_[cp_idx];
        if (snap.deferred && snap.live_slot == slot) {
            const int tokens = snap.cur_pos;
            Inkling2Snapshot tmp;
            if (!save_checkpoint(slot, cp_idx, tmp, tokens, snap.tokens,
                                 /*logits=*/nullptr, /*n_vocab=*/0, /*state_only=*/false)) {
                free_inkling2_snapshot(tmp);
                return false;
            }
            std::vector<int32_t> saved_tokens = std::move(snap.tokens);
            st.deferred_checkpoint = -1;
            free_inkling2_snapshot(snap);
            std::swap(snap, tmp);
            snap.used = true;
            snap.tokens = std::move(saved_tokens);
            snap.has_tokens = true;
            snap.deferred = false;
            snap.state_only = false;
            snap.live_slot = -1;
            snap.stored_bytes = snap.buf ? ggml_backend_buffer_get_size(snap.buf) : 0;
            std::fprintf(stderr,
                "[inkling2-pc] flushed deferred checkpoint=%d slot=%d tokens=%d bytes=%zu\n",
                cp_idx + 1, slot, tokens, snap.stored_bytes);
        } else if (!flush_deferred_slot(slot)) {
            return false;
        }
    }
    Inkling2Cache & sc = slot_caches_[(size_t) slot];
    st.last_committed_tokens.clear();
    st.live_dirty = false;
    st.swa_valid_start = 0;
    sc.tree.prefix_len = 0;
    sc.tree.draft_pref_start = 0;
    sc.cur_pos = 0;
    sc.dspark_ctx_pos = 0;
    return true;
}

uint64_t Inkling2SeqEngine::host_state_bytes() const {
    uint64_t total = transfer_.allocated_bytes();
    for (int i = 0; i < n_slots_; ++i) {
        const SlotState & st = *slot_state_[(size_t) i];
        total += static_cast<uint64_t>(st.last_committed_tokens.capacity() * sizeof(int32_t));
    }
    return total;
}

void Inkling2SeqEngine::append_live_slots(
        std::vector<ModelBackend::MemoryReport::LiveSlot> & out) const {
    for (int i = 0; i < n_slots_; ++i) {
        const Inkling2Cache & sc = slot_caches_[(size_t) i];
        if (!sc.tree.active) continue;
        ModelBackend::MemoryReport::LiveSlot ls;
        ls.slot = i;
        ls.busy = slots_.slot(i).active();
        ls.tokens = sc.tree.prefix_len;
        ls.capacity_tokens = sc.max_ctx;
        out.push_back(ls);
    }
}

bool Inkling2SeqEngine::supports_prefix_store() const {
    return owner_.snap_backend_ != nullptr;
}

size_t Inkling2SeqEngine::estimate_prefix_store_bytes(int tokens) const {
    if (!supports_prefix_store() || tokens <= 0 || n_slots_ <= 0) return 0;
    const Inkling2Cache & ref = slot_caches_[0].tree.active ? slot_caches_[0] : multi_cache_;
    const size_t base = inkling2_snapshot_bytes_estimate(weights_, ref, tokens, /*state_only=*/false);
    return base > 0 ? base + (size_t) tokens * sizeof(int32_t) : 0;
}

size_t Inkling2SeqEngine::estimate_prefix_state_bytes(int tokens) const {
    if (!supports_prefix_store() || tokens <= 0 || n_slots_ <= 0) return 0;
    const Inkling2Cache & ref = slot_caches_[0].tree.active ? slot_caches_[0] : multi_cache_;
    const size_t base = inkling2_snapshot_bytes_estimate(weights_, ref, tokens, /*state_only=*/true);
    return base > 0 ? base + (size_t) tokens * sizeof(int32_t) : 0;
}

bool Inkling2SeqEngine::drop_prefix_kv(PrefixStoreRef checkpoint) {
    const int index = checkpoint_index(checkpoint);
    if (index < 0 || !estimate_prefix_state_bytes(checkpoint.tokens)) return false;
    Inkling2Snapshot & snap = owner_.snapshots_[index];
    if (snap.cur_pos != checkpoint.tokens || snap.cur_pos <= 0) return false;
    if (snap.deferred && snap.live_slot >= 0) {
        if (!flush_deferred_slot(snap.live_slot)) return false;
    }
    return drop_inkling2_snapshot_kv(snap, weights_);
}

bool Inkling2SeqEngine::prefix_checkpoint_restorable(PrefixStoreRef checkpoint) const {
    const int index = checkpoint_index(checkpoint);
    if (index < 0) return false;
    const Inkling2Snapshot & snap = owner_.snapshots_[index];
    if (snap.cur_pos != checkpoint.tokens || snap.cur_pos <= 0) return false;
    if (snap.has_tokens && snap.tokens.size() != (size_t) checkpoint.tokens) return false;
    if (snap.deferred) {
        if (snap.live_slot < 0 || snap.live_slot >= n_slots_) return false;
        return slot_state_[(size_t) snap.live_slot]->deferred_checkpoint == index &&
               slot_caches_[(size_t) snap.live_slot].tree.prefix_len == snap.cur_pos;
    }
    return snap.ctx != nullptr && snap.buf != nullptr;
}

void Inkling2SeqEngine::discard_prefix_store(PrefixStoreRef checkpoint) {
    const int index = checkpoint_index(checkpoint);
    if (index < 0) return;
    Inkling2Snapshot & snap = owner_.snapshots_[index];
    if (!checkpoint_active(snap)) {
        clear_deferred_checkpoint_ref(index);
        free_inkling2_snapshot(snap);
        return;
    }
    if (snap.cur_pos == checkpoint.tokens) {
        clear_deferred_checkpoint_ref(index);
        free_inkling2_snapshot(snap);
    }
}

bool Inkling2SeqEngine::save_checkpoint(int slot, int cp_idx,
                                        Inkling2Snapshot & destination,
                                        int tokens,
                                        const std::vector<int32_t> & token_ids,
                                        const float * logits, int n_vocab,
                                        bool state_only) {
    if (slot < 0 || slot >= n_slots_) return false;
    const Inkling2Cache & sc = slot_caches_[(size_t) slot];
    if (!owner_.snap_backend_ || !sc.tree.active || tokens <= 0 ||
        tokens != sc.tree.prefix_len || tokens > sc.max_ctx ||
        (int) token_ids.size() != tokens) {
        return false;
    }

    const Inkling2Snapshot * anc = nullptr;
    if (!state_only) {
        for (int i = 0; i < kPrefixCheckpoints; ++i) {
            if (i == cp_idx || i == ModelBackend::kMaxSlots - 1) continue;
            const Inkling2Snapshot & cand = owner_.snapshots_[i];
            if (&cand == &destination || cand.deferred || cand.state_only ||
                cand.layout_kind != 1 || !cand.ctx || !cand.buf ||
                !ggml_backend_buffer_is_host(cand.buf) || !cand.has_tokens) {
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

    const int32_t last_tok = token_ids.empty() ? -1 : token_ids.back();
    return save_inkling2_snapshot(weights_, sc, owner_.snap_backend_, destination,
                                  logits, n_vocab, last_tok, anc, &transfer_, state_only);
}

PrefixStoreEvent Inkling2SeqEngine::capture_inline_prefix(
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
    if (!ticket.valid() || index < 0 || slot < 0 || slot >= n_slots_ ||
        !slots_.slot(slot).active()) {
        event.error = "invalid prefix capture boundary";
        event.elapsed_us = elapsed_us();
        return event;
    }
    SlotState & st = *slot_state_[(size_t) slot];
    Inkling2Cache & sc = slot_caches_[(size_t) slot];
    if (sc.tree.prefix_len != ticket.checkpoint.tokens ||
        st.prefill_pos != ticket.checkpoint.tokens ||
        ticket.checkpoint.tokens <= 0 ||
        ticket.checkpoint.tokens > (int) st.prompt.size()) {
        event.error = "prefix capture is not at a prefill boundary";
        event.elapsed_us = elapsed_us();
        return event;
    }
    Inkling2Snapshot & destination = owner_.snapshots_[index];
    if (destination.deferred && destination.live_slot >= 0 &&
        destination.live_slot != slot) {
        flush_deferred_slot(destination.live_slot);
    }
    std::vector<int32_t> tokens(st.prompt.begin(), st.prompt.begin() + ticket.checkpoint.tokens);
    const float * lp = logits.empty() ? nullptr : logits.data();
    const int n_vocab = logits.empty() ? 0 : (int) logits.size();
    Inkling2Snapshot tmp;
    if (!save_checkpoint(slot, index, tmp, ticket.checkpoint.tokens, tokens,
                         lp, n_vocab, /*state_only=*/false)) {
        event.error = "inkling2 prefix capture failed";
        event.elapsed_us = elapsed_us();
        return event;
    }
    free_inkling2_snapshot(owner_.displaced_snapshots_[index]);
    if (destination.ctx != nullptr) {
        std::swap(owner_.displaced_snapshots_[index], destination);
    }
    clear_deferred_checkpoint_ref(index);
    free_inkling2_snapshot(destination);
    std::swap(destination, tmp);
    destination.used = true;
    destination.tokens = std::move(tokens);
    destination.has_tokens = true;
    destination.deferred = false;
    destination.state_only = false;
    destination.live_slot = -1;
    destination.stored_bytes = destination.buf ? ggml_backend_buffer_get_size(destination.buf) : 0;

    event.status = PrefixStoreEvent::Status::saved;
    event.bytes = estimate_prefix_store_bytes(ticket.checkpoint.tokens);
    event.elapsed_us = elapsed_us();
    std::fprintf(stderr,
        "[inkling2-pc] saved checkpoint=%llu slot=%d tokens=%d bytes=%zu time_ms=%.1f\n",
        (unsigned long long) ticket.checkpoint.id, slot, ticket.checkpoint.tokens,
        event.bytes, (double) event.elapsed_us / 1000.0);
    return event;
}

bool Inkling2SeqEngine::arm_followup_capture(
        int slot, PrefixCaptureTicket ticket, int restored_tokens) {
    if (slot < 0 || slot >= n_slots_ || !slots_.slot(slot).active()) return false;
    if (!ticket.valid() || checkpoint_index(ticket.checkpoint) < 0) return false;
    BatchSlot & sl = slots_.slot(slot);
    SlotState & st = *slot_state_[(size_t) slot];
    if (ticket.checkpoint.tokens <= restored_tokens ||
        ticket.checkpoint.tokens <= st.prefill_pos ||
        ticket.checkpoint.tokens > sl.prompt_len) {
        return false;
    }
    sl.pending_capture = ticket;
    return true;
}

bool Inkling2SeqEngine::slot_committed_history(
        int slot, std::vector<int32_t> & out) const {
    if (slot < 0 || slot >= n_slots_ || !slots_.slot(slot).decoding()) return false;
    const BatchSlot & sl = slots_.slot(slot);
    const Inkling2Cache & sc = slot_caches_[(size_t) slot];
    const int pos = sc.tree.prefix_len;
    if (pos <= 0 || pos != sl.cur_pos || (int) sl.sample_history.size() != pos) return false;
    out = sl.sample_history;
    return true;
}

PrefixStoreEvent Inkling2SeqEngine::capture_slot_prefix(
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
    if (!ticket.valid() || index < 0 || slot < 0 || slot >= n_slots_ ||
        !slots_.slot(slot).active()) {
        event.error = "invalid prefix capture";
        event.elapsed_us = elapsed_us();
        return event;
    }
    SlotState & st = *slot_state_[(size_t) slot];
    if (st.live_dirty) {
        event.error = "slot state is invalid";
        event.elapsed_us = elapsed_us();
        return event;
    }
    std::vector<int32_t> tokens;
    if (!slot_committed_history(slot, tokens) ||
        slot_caches_[(size_t) slot].tree.prefix_len != ticket.checkpoint.tokens ||
        tokens.size() != (size_t) ticket.checkpoint.tokens || tokens.empty()) {
        event.error = "prefix capture does not match the committed history";
        event.elapsed_us = elapsed_us();
        return event;
    }
    if (st.deferred_checkpoint >= 0 && st.deferred_checkpoint != index) {
        flush_deferred_slot(slot);
    }
    Inkling2Snapshot & destination = owner_.snapshots_[index];
    if (destination.deferred && destination.live_slot >= 0 &&
        destination.live_slot != slot) {
        flush_deferred_slot(destination.live_slot);
    }
    free_inkling2_snapshot(owner_.displaced_snapshots_[index]);
    if (destination.ctx != nullptr) {
        std::swap(owner_.displaced_snapshots_[index], destination);
    }
    clear_deferred_checkpoint_ref(index);
    free_inkling2_snapshot(destination);
    destination.used = true;
    destination.layout_kind = 1;
    destination.cur_pos = (int) tokens.size();
    destination.swa_rows = std::min(destination.cur_pos, weights_.swa_window);
    destination.draft_pref_start = slot_caches_[(size_t) slot].tree.draft_pref_start;
    destination.draft_rows = std::min(std::max(0, destination.cur_pos - destination.draft_pref_start), 2048);
    destination.dspark_ctx_pos = 0;
    destination.last_tok = tokens.back();
    destination.tokens = std::move(tokens);
    destination.has_tokens = true;
    destination.deferred = true;
    destination.state_only = false;
    destination.live_slot = slot;
    destination.stored_bytes = estimate_prefix_store_bytes(destination.cur_pos);
    st.deferred_checkpoint = index;

    event.status = PrefixStoreEvent::Status::saved;
    event.bytes = destination.stored_bytes;
    event.elapsed_us = elapsed_us();
    std::fprintf(stderr,
        "[inkling2-pc] deferred checkpoint=%llu slot=%d tokens=%d bytes=%zu time_ms=%.1f\n",
        (unsigned long long) ticket.checkpoint.id, slot, ticket.checkpoint.tokens,
        event.bytes, (double) event.elapsed_us / 1000.0);
    return event;
}

BatchEngine::AdmitResult Inkling2SeqEngine::admit(
        uint64_t request_id,
        const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler) {
    PrefixStorePlan empty_plan;
    return admit_with_prefix(request_id, prompt, sampler, empty_plan);
}

BatchEngine::AdmitResult Inkling2SeqEngine::admit_with_prefix(
        uint64_t request_id,
        const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler,
        const PrefixStorePlan & plan) {
    for (int32_t tok : prompt) {
        if (tok < 0 || tok >= weights_.n_vocab_unpadded) {
            AdmitResult inv;
            inv.status = AdmitResult::Status::failed;
            inv.error = "inkling2 prompt contains an invalid token id";
            return inv;
        }
    }
    const int index = plan.restore.valid() ? checkpoint_index(plan.restore) : -1;
    const int R = plan.restore.tokens;
    const bool prefix_ok = index >= 0 && R > 0 && R < (int) prompt.size() &&
        prefix_checkpoint_restorable(plan.restore) &&
        (!owner_.snapshots_[index].has_tokens ||
         (owner_.snapshots_[index].tokens.size() == (size_t) R &&
          std::equal(owner_.snapshots_[index].tokens.begin(),
                     owner_.snapshots_[index].tokens.end(), prompt.begin())));
    const int restore_tokens = prefix_ok ? R : 0;
    const int preferred = pick_slot(prompt, restore_tokens);
    if (preferred < 0) {
        AdmitResult busy;
        busy.status = AdmitResult::Status::busy;
        busy.error = "all inkling2 slots are busy";
        return busy;
    }
    AdmitResult res = slots_.admit(request_id, prompt, sampler, 0, preferred);
    if (res.status != AdmitResult::Status::admitted) return res;
    if (res.slot < 0 || res.slot >= n_slots_ || !slot_caches_[(size_t) res.slot].tree.active) {
        slots_.retire(res.slot);
        res.status = AdmitResult::Status::failed;
        res.error = "inkling2 slot view not initialized";
        return res;
    }
    if (pool_.reserve_capacity(slots_.slot(res.slot).handle, (uint32_t) max_context()) != PagedKvStatus::Ok) {
        slots_.retire(res.slot);
        res.status = AdmitResult::Status::busy;
        res.error = "inkling2 full-context reservation unavailable";
        return res;
    }

    const int slot = res.slot;
    SlotState & st = *slot_state_[(size_t) slot];
    Inkling2Cache & sc = slot_caches_[(size_t) slot];
    reset_slot_session(slot);
    st.prompt = prompt;
    st.prefill_pos = 0;
    st.draft_window_rebased = false;
    st.stats = {};
    st.last_reported_draft_slots = 0;
    st.last_used_seq = ++use_seq_;
    slots_.slot(slot).pending_capture = {};

    if (!plan.restore.valid()) {
        flush_deferred_slot(slot);
        reset_inkling2_cache(sc);
        st.last_committed_tokens.clear();
        st.live_dirty = false;
        st.swa_valid_start = 0;
        if (arm_followup_capture(slot, plan.capture, 0)) {
            res.prefix_store.capture = plan.capture;
        }
        return res;
    }

    const auto started = std::chrono::steady_clock::now();
    auto elapsed_us = [&started] {
        return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count();
    };

    const int cur_live = sc.tree.prefix_len;
    const bool live_match = prefix_ok && !st.live_dirty &&
        cur_live >= R &&
        (int) st.last_committed_tokens.size() >= R &&
        std::equal(prompt.begin(), prompt.begin() + R, st.last_committed_tokens.begin());
    const bool fast_a = live_match && cur_live == R &&
        (int) st.last_committed_tokens.size() == R;
    const bool fast_b = live_match && !fast_a;

    bool restored = false;
    if (fast_a) {
        if (st.deferred_checkpoint == index) {
            st.deferred_checkpoint = -1;
            free_inkling2_snapshot(owner_.snapshots_[index]);
        } else if (st.deferred_checkpoint >= 0) {
            flush_deferred_slot(slot);
        }
        auto seed = slots_.seed_restored_prefix(slot, R);
        if (seed.ok) {
            reset_inkling2_tree_scratch(sc);
            sc.tree.prefix_len = R;
            sc.cur_pos = R;
            sc.dspark_ctx_pos = R;
            st.prefill_pos = R;
            st.live_dirty = false;
            restored = true;
            res.prefix_store.restored = plan.restore;
            std::fprintf(stderr,
                "[inkling2-pc] l1-hit (0ms) checkpoint=%llu slot=%d tokens=%d\n",
                (unsigned long long) plan.restore.id, slot, R);
        }
    } else if (fast_b) {
        if (st.deferred_checkpoint >= 0 && st.deferred_checkpoint != index) {
            flush_deferred_slot(slot);
        }
        Inkling2Snapshot & cp = owner_.snapshots_[index];
        bool donor_ok = true;
        if (cp.deferred) {
            donor_ok = cp.live_slot >= 0 && cp.live_slot < n_slots_ &&
                       flush_deferred_slot(cp.live_slot);
        }
        if (donor_ok && !cp.deferred) {
            const bool skip_global_kv = true;
            const int swa_min_need = std::max(0, R - weights_.swa_window);
            const int effective_swa_start = std::max(st.swa_valid_start, cur_live - sc.swa_cap);
            const bool skip_swa_kv = (swa_min_need >= effective_swa_start);
            const bool skip_draft_kv = (sc.tree.draft_pref_start <= R);
            if (restore_inkling2_snapshot(weights_, cp, sc, /*kv_source=*/nullptr,
                                          skip_global_kv, skip_swa_kv, skip_draft_kv,
                                          &transfer_)) {
                auto seed = slots_.seed_restored_prefix(slot, R);
                if (seed.ok) {
                    reset_inkling2_tree_scratch(sc);
                    if ((int) st.last_committed_tokens.size() > R) {
                        st.last_committed_tokens.resize((size_t) R);
                    }
                    st.swa_valid_start = skip_swa_kv
                        ? effective_swa_start
                        : std::max(0, R - cp.swa_rows);
                    st.prefill_pos = R;
                    st.live_dirty = false;
                    restored = true;
                    res.prefix_store.restored = plan.restore;
                    const uint64_t us = elapsed_us();
                    std::fprintf(stderr,
                        "[inkling2-pc] l1-kv-skip checkpoint=%llu slot=%d tokens=%d skip_swa=%d skip_draft=%d time_ms=%.1f\n",
                        (unsigned long long) plan.restore.id, slot, R,
                        skip_swa_kv ? 1 : 0, skip_draft_kv ? 1 : 0,
                        (double) us / 1000.0);
                }
            }
        }
    } else if (prefix_ok) {
        flush_deferred_slot(slot);
        Inkling2Snapshot & cp = owner_.snapshots_[index];
        bool donor_ok = true;
        if (cp.deferred) {
            donor_ok = cp.live_slot >= 0 && cp.live_slot < n_slots_ &&
                       flush_deferred_slot(cp.live_slot);
        }
        const Inkling2Snapshot * kv_source = nullptr;
        if (donor_ok && !cp.deferred && cp.state_only) {
            const int kv_index = checkpoint_index(plan.restore_kv);
            if (kv_index >= 0 && kv_index != index) {
                Inkling2Snapshot & kv_cp = owner_.snapshots_[kv_index];
                if (kv_cp.deferred && kv_cp.live_slot >= 0 && kv_cp.live_slot < n_slots_) {
                    flush_deferred_slot(kv_cp.live_slot);
                }
                const bool kv_tokens_ok = !cp.has_tokens || !kv_cp.has_tokens ||
                    (kv_cp.tokens.size() >= (size_t) R &&
                     std::equal(cp.tokens.begin(), cp.tokens.end(), kv_cp.tokens.begin()));
                if (!kv_cp.deferred && !kv_cp.state_only &&
                    kv_cp.ctx && kv_cp.buf &&
                    kv_cp.cur_pos >= R && kv_tokens_ok) {
                    kv_source = &kv_cp;
                }
            }
        }
        if (donor_ok && !cp.deferred && (!cp.state_only || kv_source != nullptr)) {
            if (restore_inkling2_snapshot(weights_, cp, sc, kv_source,
                                          /*skip_global_kv=*/false,
                                          /*skip_swa_kv=*/false,
                                          /*skip_draft_kv=*/false,
                                          &transfer_)) {
                auto seed = slots_.seed_restored_prefix(slot, R);
                if (seed.ok) {
                    reset_inkling2_tree_scratch(sc);
                    if (cp.has_tokens) {
                        st.last_committed_tokens = cp.tokens;
                    } else {
                        st.last_committed_tokens.assign(prompt.begin(), prompt.begin() + R);
                    }
                    st.swa_valid_start = std::max(0, R - cp.swa_rows);
                    st.prefill_pos = R;
                    st.live_dirty = false;
                    restored = true;
                    res.prefix_store.restored = plan.restore;
                    const uint64_t us = elapsed_us();
                    std::fprintf(stderr,
                        "[inkling2-pc] restored checkpoint=%llu slot=%d tokens=%d time_ms=%.1f\n",
                        (unsigned long long) plan.restore.id, slot, R,
                        (double) us / 1000.0);
                }
            }
        }
    }

    if (!restored) {
        if (prefix_ok) discard_prefix_store(plan.restore);
        flush_deferred_slot(slot);
        reset_inkling2_cache(sc);
        st.last_committed_tokens.clear();
        st.live_dirty = false;
        st.swa_valid_start = 0;
        st.prefill_pos = 0;
        res.prefix_store.invalidated = plan.restore;
    }

    res.prefix_store.restore_attempted = true;
    res.prefix_store.restore_elapsed_us = elapsed_us();
    if (!res.prefix_store.invalidated.valid() &&
        arm_followup_capture(slot, plan.capture, res.prefix_store.restored.tokens)) {
        res.prefix_store.capture = plan.capture;
    }
    return res;
}

StepPlanLimits Inkling2SeqEngine::step_plan_limits(int decode_rows) const {
    (void) decode_rows;
    StepPlanLimits lim;
    lim.max_prefill_sequences = 1;
    lim.max_prefill_tokens_per_sequence = prefill_chunk_;
    lim.max_prefill_tokens_total = prefill_chunk_;
    lim.prefill_allocation_quantum = prefill_chunk_;
    lim.prefill_time_share = 1.0;
    lim.time_share_prompt_tokens = 0;
    return lim;
}

bool Inkling2SeqEngine::reserve_decode(const StepPlan & plan) {
    std::vector<int> growth((size_t) n_slots_, 0);
    for (const StepInput & in : plan.decode) {
        if (in.slot < 0 || in.slot >= n_slots_) return false;
        const int rem = std::max(0, max_context() - slots_.slot(in.slot).cur_pos);
        if (rem <= 0) return false;
        growth[(size_t) in.slot] = std::min(rem, in.allow_speculation ? max_decode_tokens() : 1);
    }
    return slots_.reserve_decode(growth);
}

void Inkling2SeqEngine::retire(int slot) {
    if (slot >= 0 && slot < n_slots_) {
        BatchSlot & sl = slots_.slot(slot);
        SlotState & st = *slot_state_[(size_t) slot];
        Inkling2Cache & sc = slot_caches_[(size_t) slot];
        if (sl.active()) {
            std::vector<int32_t> committed;
            if (!st.live_dirty && sc.tree.prefix_len > 0 && slot_committed_history(slot, committed)) {
                st.swa_valid_start = std::max(st.swa_valid_start, sc.tree.prefix_len - sc.swa_cap);
                st.last_committed_tokens = std::move(committed);
            } else {
                if (st.deferred_checkpoint >= 0 && st.deferred_checkpoint < kPrefixCheckpoints) {
                    const int cp_idx = st.deferred_checkpoint;
                    st.deferred_checkpoint = -1;
                    free_inkling2_snapshot(owner_.snapshots_[cp_idx]);
                    owner_.snapshot_drop_displaced(cp_idx);
                }
                st.last_committed_tokens.clear();
                st.swa_valid_start = 0;
                sc.tree.prefix_len = 0;
                sc.cur_pos = 0;
                sc.dspark_ctx_pos = 0;
            }
            st.last_used_seq = ++use_seq_;
        }
        reset_slot_session(slot);
        st.prompt.clear();
        st.prefill_pos = 0;
    }
    slots_.retire(slot);
}

BatchEngine::StepResult Inkling2SeqEngine::step(const StepPlan & plan) {
    StepResult result;
    auto rollback_step_captures = [&]() {
        for (auto it = result.prefills.rbegin(); it != result.prefills.rend(); ++it) {
            if (it->prefix_store.status != PrefixStoreEvent::Status::saved) continue;
            const int cp_idx = checkpoint_index(it->prefix_store.ticket.checkpoint);
            if (cp_idx < 0) continue;
            clear_deferred_checkpoint_ref(cp_idx);
            free_inkling2_snapshot(owner_.snapshots_[cp_idx]);
            if (owner_.displaced_snapshots_[cp_idx].ctx != nullptr) {
                std::swap(owner_.snapshots_[cp_idx], owner_.displaced_snapshots_[cp_idx]);
            }
            free_inkling2_snapshot(owner_.displaced_snapshots_[cp_idx]);
            it->prefix_store = {};
        }
    };

    // ── 0. Pre-mutation validation ───────────────────────────────────────
    std::vector<uint8_t> seen_dec((size_t) n_slots_, 0);
    std::vector<uint8_t> seen_pre((size_t) n_slots_, 0);
    for (const StepInput & in : plan.decode) {
        if (in.slot < 0 || in.slot >= n_slots_) {
            result.error = "inkling2 step: decode slot out of range";
            return result;
        }
        if (in.token < 0 || in.token >= weights_.n_vocab_unpadded) {
            result.error = "inkling2 step: decode token out of range";
            return result;
        }
        if (seen_dec[(size_t) in.slot]) {
            result.error = "inkling2 step: duplicate decode slot";
            return result;
        }
        if (!slots_.slot(in.slot).decoding()) {
            result.error = "inkling2 step: decode slot is not in decode phase";
            return result;
        }
        seen_dec[(size_t) in.slot] = 1;
    }
    for (const PrefillSlice & sl : plan.prefills) {
        if (sl.slot < 0 || sl.slot >= n_slots_ || sl.max_tokens <= 0) {
            result.error = "inkling2 step: invalid prefill slice";
            return result;
        }
        if (seen_dec[(size_t) sl.slot] || seen_pre[(size_t) sl.slot]) {
            result.error = "inkling2 step: slot assigned more than once";
            return result;
        }
        if (!slots_.slot(sl.slot).prefilling()) {
            result.error = "inkling2 step: prefill slot is not in prefill phase";
            return result;
        }
        seen_pre[(size_t) sl.slot] = 1;
    }
    for (int s = 0; s < n_slots_; ++s) {
        if (slots_.slot(s).decoding() && !seen_dec[(size_t) s]) {
            result.error = "inkling2 step: plan omits a decoding slot";
            return result;
        }
    }

    const int n_vocab = weights_.n_vocab_unpadded;

    // ── 1. Prefill selected prompt slices (zero-copy per-slot cache views) ──
    for (const PrefillSlice & slice : plan.prefills) {
        const int s = slice.slot;
        BatchSlot & sl = slots_.slot(s);
        SlotState & st = *slot_state_[(size_t) s];
        Inkling2Cache & sc = slot_caches_[(size_t) s];

        const int rem = sl.prompt_len - st.prefill_pos;
        int take = std::min(rem, slice.max_tokens);
        if (sl.pending_capture.valid() && st.prefill_pos < sl.pending_capture.checkpoint.tokens) {
            take = std::min(take, sl.pending_capture.checkpoint.tokens - st.prefill_pos);
        }
        if (take <= 0) {
            PrefillOutput po;
            po.slot = s;
            po.status = PrefillOutput::Status::failed;
            po.error = "inkling2 prefill: no remaining prompt tokens";
            result.prefills.push_back(std::move(po));
            continue;
        }
        if (!st.draft_window_rebased) {
            if (!rebase_inkling2_draft_window(sc, st.prefill_pos, sl.prompt_len, resolve_draft_window())) {
                invalidate_slot_live_state(s);
                rollback_step_captures();
                result.decode.clear();
                result.prefills.clear();
                result.error = "inkling2 rebase draft window failed";
                return result;
            }
            st.draft_window_rebased = true;
        }

        const bool is_last = (st.prefill_pos + take >= sl.prompt_len);
        const bool is_greedy = !sl.sampler.needs_logit_processing();
        int32_t first_tok = -1;
        std::vector<float> last_logits;
        const bool ok = inkling2_2dsd_prefill_chunk(
            backend_, weights_, sc,
            st.prompt.data() + st.prefill_pos, take, st.prefill_pos,
            is_last, first_tok, (is_last && !is_greedy) ? &last_logits : nullptr);
        if (!ok) {
            invalidate_slot_live_state(s);
            rollback_step_captures();
            result.decode.clear();
            result.prefills.clear();
            result.error = "inkling2 2dsd prefill chunk failed";
            return result;
        }

        auto chunk_res = slots_.append_prefill(s, take);
        if (!chunk_res.ok) {
            invalidate_slot_live_state(s);
            rollback_step_captures();
            result.decode.clear();
            result.prefills.clear();
            result.error = "inkling2 slot manager append_prefill failed";
            return result;
        }
        st.prefill_pos += take;

        PrefillOutput po;
        po.slot = s;
        if (sl.pending_capture.valid() &&
            st.prefill_pos == sl.pending_capture.checkpoint.tokens) {
            const PrefixCaptureTicket ticket = sl.pending_capture;
            sl.pending_capture = {};
            po.prefix_store = capture_inline_prefix(s, ticket, last_logits);
        }
        if (is_last) {
            if (!is_greedy && !last_logits.empty()) {
                auto ph = sl.penalty_history();
                first_tok = sample_logits(last_logits.data(), n_vocab, sl.sampler, ph, sl.rng);
            }
            slots_.commit_prefill(s);
            po.status = PrefillOutput::Status::completed;
            po.token = first_tok;
        } else {
            po.status = PrefillOutput::Status::advanced;
        }
        result.prefills.push_back(std::move(po));
    }

    if (plan.decode.empty()) return result;

    // ── 2. Prepare decoding sessions for this cohort ─────────────────────
    const int n_dec = (int) plan.decode.size();
    const Inkling2TwoDSDConfig base_cfg = inkling2_2dsd_config_for_concurrency(
        weights_.n_passes, weights_.twodsd.block_size, n_dec);
    const bool allow_split = (weights_.expert_backend != nullptr && weights_.split_exp > 0);

    std::vector<DecodeOutput> dec_outs((size_t) n_dec);
    std::vector<int> pending_idx; // indices into plan.decode still awaiting commit this step
    pending_idx.reserve((size_t) n_dec);

    for (int i = 0; i < n_dec; ++i) {
        const StepInput & in = plan.decode[(size_t) i];
        const int s = in.slot;
        BatchSlot & sl = slots_.slot(s);
        SlotState & st = *slot_state_[(size_t) s];
        Inkling2Cache & sc = slot_caches_[(size_t) s];

        dec_outs[(size_t) i].slot = s;
        if (sc.tree.prefix_len >= max_context()) {
            dec_outs[(size_t) i].failed = true;
            dec_outs[(size_t) i].error = "inkling2 decode: context limit reached";
            continue;
        }

        Inkling2TwoDSDConfig slot_cfg = base_cfg;
        if (!in.allow_speculation) {
            slot_cfg.k = 1;
            slot_cfg.stage = Inkling2TwoDSDStage::Stage1;
        }

        const bool is_greedy = !sl.sampler.needs_logit_processing();
        const bool warm_match = (st.session != nullptr) &&
                                (st.session->cursor_token() == in.token) &&
                                (st.session->cursor_pos() == sc.tree.prefix_len) &&
                                (st.session->cursor_depth() >= 0) &&
                                (st.session->cursor_depth() < weights_.n_passes);
        if (warm_match) {
            st.session->update_config(slot_cfg);
            if (!in.allow_speculation) {
                st.session->clear_cursor_children();
            }
        } else {
            reset_slot_session(s);
            if (!is_greedy) {
                st.scratch_logits.resize((size_t) n_vocab);
                st.hooks.capture = [&st, &sl, n_vocab](int local_row_idx, Inkling2TwoDSDDepthRSample & out) {
                    out.top_cands.clear();
                    out.logits.clear();
                    if (!st.cur_batch_sample || !st.cur_global_readout_idx) return;
                    if (local_row_idx < 0 || local_row_idx >= (int) st.cur_global_readout_idx->size()) return;
                    const int g_idx = (*st.cur_global_readout_idx)[(size_t) local_row_idx];
                    if (st.cur_fast_gpu_active &&
                        (size_t) (g_idx + 1) * 516 <= st.cur_batch_sample->top_cands.size()) {
                        const int32_t * rc = st.cur_batch_sample->top_cands.data() + (size_t) g_idx * 516;
                        std::vector<std::pair<int32_t, float>> tmp_probs;
                        double tmp_cum = 0.0;
                        if (try_build_exact_cands_row(rc, sl.sampler, tmp_probs, tmp_cum)) {
                            out.top_cands.assign(rc, rc + 516);
                            return;
                        }
                    }
                    if (st.cur_batch_sample->logits_dev) {
                        out.logits.resize((size_t) n_vocab);
                        ggml_backend_tensor_get(
                            st.cur_batch_sample->logits_dev, out.logits.data(),
                            (size_t) g_idx * (size_t) n_vocab * sizeof(float),
                            (size_t) n_vocab * sizeof(float));
                    }
                };
                st.hooks.sample = [&st, &sl, n_vocab](const Inkling2TwoDSDDepthRSample & payload,
                                                      int32_t greedy_tok) -> int32_t {
                    if (payload.top_cands.size() >= 516) {
                        std::vector<std::pair<int32_t, float>> probs;
                        double cum = 0.0;
                        if (try_build_exact_cands_row(payload.top_cands.data(), sl.sampler, probs, cum)) {
                            std::uniform_real_distribution<double> u01(0.0, cum);
                            const double r = u01(sl.rng);
                            double acc = 0.0;
                            for (size_t j = 0; j < probs.size(); ++j) {
                                acc += probs[j].second;
                                if (r <= acc || j + 1 == probs.size()) return probs[j].first;
                            }
                        }
                    }
                    if (!payload.logits.empty()) {
                        std::memcpy(st.scratch_logits.data(), payload.logits.data(),
                                    (size_t) n_vocab * sizeof(float));
                        return sample_logits(st.scratch_logits.data(), n_vocab,
                                             sl.sampler, st.cur_penalty_hist, sl.rng);
                    }
                    return greedy_tok;
                };
            }
            st.session = std::make_unique<Inkling2TwoDSDSession>(
                *st.runner, slot_cfg, st.stats, max_context(),
                is_greedy ? nullptr : &st.hooks);
            std::string serr;
            if (!st.session->seed_cursor(in.token, sc.tree.prefix_len, serr)) {
                invalidate_slot_live_state(s);
                rollback_step_captures();
                result.decode.clear();
                result.prefills.clear();
                result.error = serr;
                return result;
            }
        }
        pending_idx.push_back(i);
    }

    // ── 3. Batched micro-step loop (1 GPU call in steady state, <= R on cold start) ─
    std::vector<int> prefix_lens((size_t) n_slots_, 0);
    for (int guard = 0; !pending_idx.empty() && guard < weights_.n_passes + 2; ++guard) {
        // 3a. Run per-slot drafter batches for any pending anchor events
        for (int idx : pending_idx) {
            const int s = plan.decode[(size_t) idx].slot;
            SlotState & st = *slot_state_[(size_t) s];
            std::vector<Inkling2TwoDSDDraftReq> reqs;
            std::vector<int> plan_heads, plan_widths;
            st.session->collect_draft_reqs(reqs, plan_heads, plan_widths);
            if (!reqs.empty()) {
                std::vector<Inkling2TwoDSDDraftOut> outs;
                if (!inkling2_2dsd_draft_batch(backend_, weights_, slot_caches_[(size_t) s], reqs, outs) ||
                    outs.size() != reqs.size()) {
                    for (int p : pending_idx) invalidate_slot_live_state(plan.decode[(size_t) p].slot);
                    rollback_step_captures();
                    result.decode.clear();
                    result.prefills.clear();
                    result.error = "inkling2 2dsd draft_batch failed";
                    return result;
                }
                ++st.stats.drafter_batches;
                st.session->apply_draft_outs(plan_heads, plan_widths, outs);
            }
        }

        // 3b. Pack active nodes from ALL pending slots into ONE batched target step
        std::vector<Inkling2TwoDSDNodeDesc> combined_descs;
        std::vector<int> desc_owner_idx;      // index into plan.decode
        std::vector<int> desc_local_pos;      // index into slot's active_ids
        std::vector<std::vector<int>> slot_active_ids((size_t) n_dec);
        uint32_t combined_mask = 0u;

        bool any_stochastic = false;
        bool all_fast_same_temp = true;
        float shared_fast_temp = 0.0f;

        for (int idx : pending_idx) {
            const int s = plan.decode[(size_t) idx].slot;
            const BatchSlot & sl = slots_.slot(s);
            SlotState & st = *slot_state_[(size_t) s];

            std::vector<Inkling2TwoDSDNodeDesc> descs;
            std::string cerr;
            if (!st.session->collect_active(slot_active_ids[(size_t) idx], descs, cerr)) {
                for (int p : pending_idx) invalidate_slot_live_state(plan.decode[(size_t) p].slot);
                rollback_step_captures();
                result.decode.clear();
                result.prefills.clear();
                result.error = cerr;
                return result;
            }
            combined_mask |= st.session->readout_mask();
            for (int r = 0; r < (int) descs.size(); ++r) {
                descs[(size_t) r].seq_slot = s;
                combined_descs.push_back(std::move(descs[(size_t) r]));
                desc_owner_idx.push_back(idx);
                desc_local_pos.push_back(r);
            }
            if (sl.sampler.needs_logit_processing()) {
                any_stochastic = true;
                if (!sampler_uses_fast_gpu(sl.sampler)) {
                    all_fast_same_temp = false;
                } else if (shared_fast_temp == 0.0f) {
                    shared_fast_temp = sl.sampler.temp;
                } else if (shared_fast_temp != sl.sampler.temp) {
                    all_fast_same_temp = false;
                }
            }
        }

        for (int s = 0; s < n_slots_; ++s) {
            prefix_lens[(size_t) s] = slot_caches_[(size_t) s].tree.prefix_len;
        }

        Inkling2TwoDSDAdvanceSampleOut batch_sample;
        batch_sample.fast_temp = (any_stochastic && all_fast_same_temp) ? shared_fast_temp : 0.0f;

        std::vector<int> global_readout_rows;
        std::vector<int32_t> global_readout_argmax;
        if (!inkling2_2dsd_advance_nodes_batched(
                backend_, weights_, multi_cache_, combined_descs,
                prefix_lens.data(), n_slots_, combined_mask, allow_split,
                global_readout_rows, global_readout_argmax,
                any_stochastic ? &batch_sample : nullptr)) {
            for (int p : pending_idx) invalidate_slot_live_state(plan.decode[(size_t) p].slot);
            rollback_step_captures();
            result.decode.clear();
            result.prefills.clear();
            result.error = "inkling2_2dsd_advance_nodes_batched failed";
            return result;
        }

        // 3c. Demultiplex readouts back to each pending slot
        std::vector<std::vector<int>> per_slot_rrows((size_t) n_dec);
        std::vector<std::vector<int32_t>> per_slot_rargmax((size_t) n_dec);
        std::vector<std::vector<int>> per_slot_gidx((size_t) n_dec);
        for (int g = 0; g < (int) global_readout_rows.size(); ++g) {
            const int comb_r = global_readout_rows[(size_t) g];
            const int idx    = desc_owner_idx[(size_t) comb_r];
            per_slot_rrows[(size_t) idx].push_back(desc_local_pos[(size_t) comb_r]);
            per_slot_rargmax[(size_t) idx].push_back(global_readout_argmax[(size_t) g]);
            per_slot_gidx[(size_t) idx].push_back(g);
        }

        // 3d. Verify each pending slot and collect outputs for slots that committed >= 1 token
        std::vector<int> next_pending;
        next_pending.reserve(pending_idx.size());

        for (int idx : pending_idx) {
            const StepInput & in = plan.decode[(size_t) idx];
            const int s = in.slot;
            BatchSlot & sl = slots_.slot(s);
            SlotState & st = *slot_state_[(size_t) s];
            Inkling2Cache & sc = slot_caches_[(size_t) s];

            ++st.stats.target_calls;
            st.stats.target_cells += (long long) slot_active_ids[(size_t) idx].size();

            st.cur_batch_sample = any_stochastic ? &batch_sample : nullptr;
            st.cur_global_readout_idx = &per_slot_gidx[(size_t) idx];
            st.cur_fast_gpu_active = (batch_sample.fast_temp > 0.0f) && sampler_uses_fast_gpu(sl.sampler);

            // Prepare live penalty history (generated tokens so far + fed token `in.token`)
            st.cur_penalty_hist.clear();
            if (sl.sampler.needs_logit_processing()) {
                st.cur_penalty_hist = sl.penalty_history();
                st.cur_penalty_hist.push_back(in.token);
            }

            const int rem_ctx = std::max(1, max_context() - sc.tree.prefix_len);
            const int max_emit = in.allow_speculation ? std::min(max_decode_tokens(), rem_ctx) : 1;
            std::vector<int32_t> emitted;
            auto on_commit = [&](int32_t & tok) -> bool {
                emitted.push_back(tok);
                if (sl.sampler.needs_logit_processing()) {
                    st.cur_penalty_hist.push_back(tok);
                }
                if ((int) emitted.size() >= max_emit) return false;
                if (token_is_eos(tok)) return false;
                return true;
            };

            bool stopped = false;
            std::string verr;
            const bool ok = st.session->apply_step_and_verify(
                slot_active_ids[(size_t) idx],
                per_slot_rrows[(size_t) idx],
                per_slot_rargmax[(size_t) idx],
                on_commit, stopped, verr);

            st.cur_batch_sample = nullptr;
            st.cur_global_readout_idx = nullptr;
            st.cur_fast_gpu_active = false;

            if (!ok) {
                for (int p : pending_idx) invalidate_slot_live_state(plan.decode[(size_t) p].slot);
                rollback_step_captures();
                result.decode.clear();
                result.prefills.clear();
                result.error = verr;
                return result;
            }

            if (!emitted.empty()) {
                // Commit fed token + any accepted speculative children to SeqSlotManager
                std::vector<int32_t> kv_tokens;
                kv_tokens.reserve(emitted.size());
                kv_tokens.push_back(in.token);
                for (size_t j = 0; j + 1 < emitted.size(); ++j) {
                    kv_tokens.push_back(emitted[j]);
                }
                auto app = slots_.append_tokens(s, kv_tokens.data(), (int) kv_tokens.size());
                if (!app.ok) {
                    invalidate_slot_live_state(s);
                    rollback_step_captures();
                    result.decode.clear();
                    result.prefills.clear();
                    result.error = "inkling2 slot manager append_tokens failed";
                    return result;
                }
                slots_.commit_step(s);

                DecodeOutput & out = dec_outs[(size_t) idx];
                out.token = emitted.back();
                out.committed_tokens.assign(emitted.begin(), emitted.end() - 1);
                out.spec_accepted = (int) out.committed_tokens.size();
                if (in.allow_speculation) {
                    const long long delta = st.stats.draft_slots - st.last_reported_draft_slots;
                    out.spec_offered = std::max(out.spec_accepted, (int) std::max<long long>(0, delta));
                } else {
                    out.spec_offered = 0;
                }
                st.last_reported_draft_slots = st.stats.draft_slots;
            } else {
                next_pending.push_back(idx);
            }
        }
        pending_idx = std::move(next_pending);
    }

    if (!pending_idx.empty()) {
        for (int p : pending_idx) invalidate_slot_live_state(plan.decode[(size_t) p].slot);
        rollback_step_captures();
        result.decode.clear();
        result.prefills.clear();
        result.error = "inkling2 2dsd step failed to produce output within R micro-steps";
        return result;
    }

    result.decode = std::move(dec_outs);
    return result;
}

} // namespace luce::common
