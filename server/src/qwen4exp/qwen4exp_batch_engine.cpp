#include "qwen4exp_batch_engine.h"

#include "common/sampler.h"
#include "qwen4exp_graph.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <utility>

namespace luce::common {

namespace {
// The MTP slot's pending pairs beside other requests run through the draft layer once this many accumulate.
constexpr size_t kMtpPendingPairs = 64;

uint32_t pool_blocks(int max_ctx, size_t slots) {
    if (max_ctx <= 0 || slots == 0 ||
        slots > std::numeric_limits<uint32_t>::max()) return 0;
    const uint64_t blocks_per_slot =
        (uint64_t(max_ctx) + 255) / 256;
    const uint64_t blocks = blocks_per_slot * slots;
    return blocks <= std::numeric_limits<uint32_t>::max()
        ? (uint32_t)blocks : 0;
}
} // namespace

Qwen4ExpBatchEngine::Qwen4ExpBatchEngine(
        ggml_backend_t backend, const Qwen4ExpWeights & weights,
        std::vector<Qwen4ExpCache *> caches, int max_ctx, int prefill_granule,
        size_t prefix_allowance, int verify_width, AdaptiveSpecWidth * mtp_width,
        SpecWidthCostMemory * mtp_costs, ggml_backend_t snapshot_store, PromptLookupPolicy * lookup_policy,
        Q4RecallConfig recall, const void * image_owner, ImageEncoder encode_images)
    : backend_(backend), store_(snapshot_store ? snapshot_store : backend), weights_(weights),
      caches_(std::move(caches)),
      pool_(pool_blocks(max_ctx, caches_.size()),
            (uint32_t)caches_.size(), 256),
      slots_(pool_, max_ctx),
      prefill_granule_(std::max(prefill_granule, 1)),
      prefix_allowance_(prefix_allowance),
      own_checkpoints_((size_t)kPrefixCheckpoints),
      own_displaced_((size_t)kPrefixCheckpoints),
      checkpoints_(own_checkpoints_.data()),
      displaced_(own_displaced_.data()),
      prefill_cuts_(caches_.size()),
      mtp_slot_(verify_width != 1 && !caches_.empty() && caches_[0] &&
                qwen4exp_verify_supported(*caches_[0]) ? 0 : -1),
      verify_width_(verify_width),
      mtp_(caches_.size()),
      spec_arbiter_(kQwen4ExpMaxBatchedSlots),
      mtp_width_(mtp_width ? mtp_width : &own_mtp_width_),
      mtp_costs_(mtp_costs ? mtp_costs : &own_mtp_costs_),
      lookup_policy_(verify_width == 0 ? lookup_policy : nullptr),
      next_inputs_(caches_.size()),
      image_owner_(image_owner),
      encode_images_(std::move(encode_images)),
      slot_images_(caches_.size()),
      slot_live_tokens_(caches_.size()),
      slot_last_used_seq_(caches_.size(), 0),
      slot_live_has_images_(caches_.size(), false),
      slot_live_mtp_valid_(caches_.size(), false),
      recall_(recall),
      recall_state_(caches_.size()) {
    size_t dev_free = 0, dev_total = 0;
    if (backend_) ggml_backend_dev_memory(ggml_backend_get_device(backend_), &dev_free, &dev_total);
    const size_t cap = (size_t)MoeSpecBufferPolicy::verify_workspace_cache_cap(dev_total, (int)caches_.size());
    verify_workspaces_.resize(cap);
    verify_ws_lru_.assign(cap, 0);
}

Qwen4ExpBatchEngine::~Qwen4ExpBatchEngine() {
    for (int s = 0; s < (int)next_inputs_.size(); ++s) clear_lookahead(s);
    stop_lookahead_worker();
    for (int s = 0; s < (int)recall_state_.size(); ++s) clear_recall(s);
    ggml_backend_synchronize(backend_);
    for (Qwen4ExpSnapshot & checkpoint : own_checkpoints_) free_qwen4exp_snapshot(checkpoint);
    for (Qwen4ExpSnapshot & checkpoint : own_displaced_) free_qwen4exp_snapshot(checkpoint);
    clear_qwen4exp_batched_decode_workspace(decode_workspace_);
    for (auto & ws : verify_workspaces_) clear_qwen4exp_batched_decode_workspace(ws);
    for (auto & ws : draft_workspace_) clear_qwen4exp_batched_decode_workspace(ws);
}

std::future<Qwen4ExpInputs> Qwen4ExpBatchEngine::submit_lookahead(
        int slot, std::vector<int32_t> tokens, std::vector<int32_t> ple_prev,
        std::shared_ptr<std::atomic<bool>> cancelled) {
    LookaheadJob job;
    job.slot = slot;
    job.tokens = std::move(tokens);
    job.ple_prev = std::move(ple_prev);
    job.cancelled = std::move(cancelled);
    std::future<Qwen4ExpInputs> fut = job.promise.get_future();
    {
        std::lock_guard<std::mutex> lock(lookahead_mu_);
        if (!lookahead_thread_.joinable()) {
            lookahead_stop_ = false;
            lookahead_thread_ = std::thread([this] {
                for (;;) {
                    LookaheadJob current;
                    {
                        std::unique_lock<std::mutex> ul(lookahead_mu_);
                        lookahead_cv_.wait(ul, [this] {
                            return lookahead_stop_ || !lookahead_queue_.empty();
                        });
                        if (lookahead_stop_ && lookahead_queue_.empty()) return;
                        current = std::move(lookahead_queue_.front());
                        lookahead_queue_.pop_front();
                        lookahead_busy_ = true;
                    }
                    if (current.cancelled && current.cancelled->load(std::memory_order_acquire)) {
                        current.promise.set_value(Qwen4ExpInputs{});
                    } else {
                        try {
                            current.promise.set_value(qwen4exp_prepare_inputs(
                                weights_, current.tokens.data(), (int)current.tokens.size(),
                                current.ple_prev));
                        } catch (...) {
                            current.promise.set_exception(std::current_exception());
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lock2(lookahead_mu_);
                        lookahead_busy_ = false;
                        if (lookahead_queue_.empty()) lookahead_idle_cv_.notify_all();
                    }
                }
            });
        }
        lookahead_queue_.push_back(std::move(job));
    }
    lookahead_cv_.notify_one();
    return fut;
}

void Qwen4ExpBatchEngine::clear_lookahead(int slot) {
    if (slot < 0 || slot >= (int)next_inputs_.size()) return;
    if (next_inputs_[(size_t)slot].cancelled) {
        next_inputs_[(size_t)slot].cancelled->store(true, std::memory_order_release);
    }
    {
        std::lock_guard<std::mutex> lock(lookahead_mu_);
        lookahead_queue_.erase(
            std::remove_if(lookahead_queue_.begin(), lookahead_queue_.end(),
                           [slot](const LookaheadJob & j) {
                               return j.slot == slot ||
                                      (j.cancelled && j.cancelled->load(std::memory_order_acquire));
                           }),
            lookahead_queue_.end());
    }
    next_inputs_[(size_t)slot] = InputGather{};
}

void Qwen4ExpBatchEngine::wait_lookahead_idle() {
    std::unique_lock<std::mutex> ul(lookahead_mu_);
    lookahead_queue_.clear();   // discard unstarted jobs so release does not wait for them
    lookahead_idle_cv_.wait(ul, [this] { return !lookahead_busy_ && lookahead_queue_.empty(); });
}

void Qwen4ExpBatchEngine::stop_lookahead_worker() {
    std::thread worker;
    {
        std::lock_guard<std::mutex> lock(lookahead_mu_);
        lookahead_queue_.clear();
        if (!lookahead_thread_.joinable()) return;
        lookahead_stop_ = true;
        worker = std::move(lookahead_thread_);
    }
    lookahead_cv_.notify_all();
    if (worker.joinable()) worker.join();
}

void Qwen4ExpBatchEngine::clear_recall(int slot) {
    if (slot < 0 || slot >= (int)recall_state_.size()) return;
    RecallState & rs = recall_state_[(size_t)slot];
    if (rs.mid_probes > 0) {
        std::fprintf(stderr, "[q4-mid-recall] slot=%d probes=%d page_ins=%d ms=%.1f\n",
                     slot, rs.mid_probes, rs.mid_page_ins, rs.mid_recall_ms);
    }
    free_qwen4exp_snapshot(rs.tail_snap);
    rs.hook.reset();
    rs.scores.clear();
    rs.mid_probes = rs.mid_page_ins = 0;
    rs.mid_recall_ms = 0.0;
    rs.recall = false;
    rs.tail_armed = false;
    rs.restored_pos = 0;
    rs.tail_pos = -1;
    rs.tail_path = Q4TailPath::Off;
    rs.tail_stage = Q4TailStage::Planned;
    rs.tail_mtp = {};
    rs.tail_mtp_live = false;
    if (slot < (int)caches_.size() && caches_[(size_t)slot]) {
        caches_[(size_t)slot]->recall_capture = false;
        caches_[(size_t)slot]->pool_prompt_dense = false;
        caches_[(size_t)slot]->recall_q_n = 0;
        caches_[(size_t)slot]->decode_recall_n = 0;
        caches_[(size_t)slot]->decode_recall_pos0 = 0;
    }
}

void Qwen4ExpBatchEngine::maybe_mid_decode_recall(int slot, int retained) {
    if (recall_.mode != 2 || slot < 0 || slot >= (int)caches_.size() || !caches_[(size_t)slot]) return;
    Qwen4ExpCache & cache = *caches_[(size_t)slot];
    if (!cache.kvflash || !cache.pool_qsa || cache.recall_queries <= 0) return;
    const int stride = std::min(16, std::max(1, cache.recall_queries - QWEN4EXP_MTP_MAX_VERIFY));
    cache.decode_recall_n += retained;
    if (cache.decode_recall_n < stride) return;
    if (q4_recall_pages(cache.cur_pos, cache.kvflash->pool_tokens())) {
        RecallState & rs = recall_state_[(size_t)slot];
        if (!rs.hook) rs.hook.emplace(*cache.kvflash);
        const int prompt_chunks = (slots_.slot(slot).prompt_len + cache.kvflash->chunk_tokens() - 1) /
                                  cache.kvflash->chunk_tokens();
        rs.mid_page_ins += qwen4exp_mid_decode_recall(
            backend_, weights_, cache, rs.scores, prompt_chunks, /*max_page_ins=*/8, &rs.mid_recall_ms);
        ++rs.mid_probes;
    }
    cache.decode_recall_n = 0;
    cache.decode_recall_pos0 = cache.cur_pos;
}

void Qwen4ExpBatchEngine::arm_recall(int slot) {
    clear_recall(slot);
    if (slot < 0 || slot >= (int)caches_.size() || !caches_[(size_t)slot]) return;
    Qwen4ExpCache & cache = *caches_[(size_t)slot];
    const BatchSlot & seq = slots_.slot(slot);
    const bool recall_on = recall_.mode > 0 && cache.recall_queries > 0;
    const int pool_tokens = cache.kvflash ? cache.kvflash->pool_tokens() : 0;
    RecallState & rs = recall_state_[(size_t)slot];
    rs.recall = recall_on && q4_recall_pages(seq.prompt_len, pool_tokens);
    rs.tail_armed = recall_on && recall_.mode == 2 && cache.kvflash != nullptr;
    rs.restored_pos = seq.cur_pos;
    rs.tail_path = rs.tail_armed
        ? q4_recall_tail_path(seq.cur_pos, seq.prompt_len, recall_.tail, pool_tokens, /*n_gen=*/1)
        : Q4TailPath::Off;
    rs.tail_pos = rs.tail_path == Q4TailPath::TwoPass
        ? q4_recall_tail_pos(seq.cur_pos, seq.prompt_len, recall_.tail, pool_tokens) : -1;
    std::vector<int> & cuts = prefill_cuts_[(size_t)slot];
    cuts = q4_prefill_cuts(std::move(cuts), seq.cur_pos, -1,
                           rs.recall ? seq.prompt_len - recall_.queries : -1, rs.tail_pos);
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
}

void Qwen4ExpBatchEngine::clear_slot_images(int slot) {
    if (slot < 0 || slot >= (int)slot_images_.size()) return;
    slot_images_[(size_t)slot] = SlotImages{};
}

void Qwen4ExpBatchEngine::release_device_state() {
    for (int s = 0; s < (int)next_inputs_.size(); ++s) clear_lookahead(s);
    wait_lookahead_idle();   // ensure no lookahead gather still reads the PLE table
    for (int s = 0; s < (int)recall_state_.size(); ++s) clear_recall(s);
    for (int s = 0; s < (int)slot_images_.size(); ++s) clear_slot_images(s);
    for (auto & toks : slot_live_tokens_) toks.clear();
    std::fill(slot_last_used_seq_.begin(), slot_last_used_seq_.end(), 0);
    std::fill(slot_live_has_images_.begin(), slot_live_has_images_.end(), false);
    std::fill(slot_live_mtp_valid_.begin(), slot_live_mtp_valid_.end(), false);
    slot_use_seq_ = 0;
    ggml_backend_synchronize(backend_);
    clear_qwen4exp_batched_decode_workspace(decode_workspace_);
    for (auto & ws : verify_workspaces_) clear_qwen4exp_batched_decode_workspace(ws);
    std::fill(verify_ws_lru_.begin(), verify_ws_lru_.end(), 0);
    for (auto & ws : draft_workspace_) clear_qwen4exp_batched_decode_workspace(ws);
}

bool Qwen4ExpBatchEngine::clear_idle_slot(int slot) {
    if (slot < 0 || slot >= slot_count() || slots_.is_active(slot)) return false;
    slot_live_tokens_[(size_t)slot].clear();
    slot_live_has_images_[(size_t)slot] = false;
    slot_live_mtp_valid_[(size_t)slot] = false;
    if (slot < (int)caches_.size() && caches_[(size_t)slot]) {
        reset_qwen4exp_state(backend_, *caches_[(size_t)slot]);
    }
    return true;
}

void Qwen4ExpBatchEngine::append_live_slots(
        std::vector<ModelBackend::MemoryReport::LiveSlot> & out) const {
    const int n = slot_count();
    out.reserve(out.size() + (size_t)n);
    for (int i = 0; i < n; ++i) {
        const bool busy = slots_.is_active(i);
        const int cap = (i < (int)caches_.size() && caches_[(size_t)i])
            ? caches_[(size_t)i]->max_ctx : 0;
        const int tokens = busy
            ? slots_.slot(i).cur_pos
            : ((i < (int)caches_.size() && caches_[(size_t)i]) ? caches_[(size_t)i]->cur_pos : 0);
        out.push_back({i, busy, tokens, cap});
    }
}

void Qwen4ExpBatchEngine::use_backend_snapshots(Qwen4ExpSnapshot * checkpoints, Qwen4ExpSnapshot * displaced) {
    for (int i = 0; i < kPrefixCheckpoints; ++i) {
        free_qwen4exp_snapshot(own_checkpoints_[(size_t)i]);
        free_qwen4exp_snapshot(own_displaced_[(size_t)i]);
    }
    checkpoints_ = checkpoints;
    displaced_ = displaced;
}

bool Qwen4ExpBatchEngine::mtp_capable(int slot) const {
    return verify_width_ != 1 && slot >= 0 && slot < (int)caches_.size() && caches_[(size_t)slot] &&
        qwen4exp_verify_supported(*caches_[(size_t)slot]);
}

bool Qwen4ExpBatchEngine::token_is_eos(int32_t token) const {
    return token == weights_.eos_id || token == weights_.eos_chat_id;
}

BatchEngine::AdmitResult Qwen4ExpBatchEngine::admit(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler) {
    return admit_cold(request_id, prompt, sampler);
}

BatchEngine::AdmitResult Qwen4ExpBatchEngine::admit_images(
        uint64_t request_id,
        const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler,
        const ImagePromptHandle & images,
        const PrefixStorePlan * prefix) {
    AdmitResult refused;
    refused.status = AdmitResult::Status::failed;
    if (!supports_images()) {
        refused.error = "this engine does not serve image requests";
        return refused;
    }
    const auto * payload = dynamic_cast<const Qwen35ImagePrompt *>(images.get());
    if (!payload || payload->owner != image_owner_ || !payload->matches(prompt)) {
        refused.error = "image binding does not match this prompt";
        return refused;
    }
    // Claim the slot first: a busy pool defers the request and retries it,
    // and encoding before that would rerun the tower on every retry.
    const int first_img = payload->first_image_begin();
    const bool use_prefix = prefix && first_img > 0 &&
        (prefix->restore.valid() || prefix->capture.valid()) &&
        (!prefix->restore.valid() || prefix->restore.tokens <= first_img) &&
        (!prefix->capture.valid() || prefix->capture.checkpoint.tokens <= first_img);
    AdmitResult result = use_prefix
        ? admit_with_prefix(request_id, prompt, sampler, *prefix)
        : admit(request_id, prompt, sampler);
    if (result.status != AdmitResult::Status::admitted) return result;
    Qwen35ImageRows rows;
    std::string error = "image encoding failed";
    if (!encode_images_(*payload, rows, error)) {
        retire(result.slot);
        refused.error = error;
        return refused;
    }
    if (slot_images_.size() < static_cast<size_t>(slots_.slot_count())) {
        slot_images_.resize(static_cast<size_t>(slots_.slot_count()));
    }
    SlotImages & state = slot_images_[static_cast<size_t>(result.slot)];
    state.payload = images;
    state.rows = std::move(rows);
    state.rows.prompt = payload;
    state.first_image_begin = first_img;
    caches_[static_cast<size_t>(result.slot)]->rope.set_prompt(payload->positions, first_img);
    return result;
}

BatchEngine::AdmitResult Qwen4ExpBatchEngine::admit_cold(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, bool reset_state, int restore_tokens) {
    for (int32_t token : prompt) {
        if (token < 0 || token >= weights_.n_vocab) {
            AdmitResult invalid;
            invalid.status = AdmitResult::Status::failed;
            invalid.error = "qwen4exp prompt contains an invalid token id";
            return invalid;
        }
    }
    const int n_slots = slot_count();
    std::vector<IdleSlotCandidate> candidates((size_t)n_slots);
    for (int i = 0; i < n_slots; ++i) {
        candidates[(size_t)i].occupied = slots_.is_active(i);
        candidates[(size_t)i].committed_tokens =
            slot_live_has_images_[(size_t)i] ? nullptr : &slot_live_tokens_[(size_t)i];
        candidates[(size_t)i].last_used_seq = slot_last_used_seq_[(size_t)i];
    }
    const int preferred = select_idle_slot(candidates.data(), n_slots, prompt, restore_tokens);
    AdmitResult result = slots_.admit(request_id, prompt, sampler, /*pre_shared_blocks=*/0, preferred);
    if (result.status != AdmitResult::Status::admitted) return result;
    if (!backend_ || result.slot < 0 ||
        result.slot >= (int)caches_.size() || !caches_[(size_t)result.slot] ||
        caches_[(size_t)result.slot]->max_ctx < max_context()) {
        slots_.retire(result.slot);
        result.status = AdmitResult::Status::failed;
        result.error = "invalid qwen4exp full-cache slot";
        return result;
    }
    if (pool_.reserve_capacity(slots_.slot(result.slot).handle,
                               (uint32_t)max_context()) != PagedKvStatus::Ok) {
        slots_.retire(result.slot);
        result.status = AdmitResult::Status::busy;
        result.error = "qwen4exp full-context reservation unavailable";
        return result;
    }
    slot_last_used_seq_[(size_t)result.slot] = ++slot_use_seq_;
    if (reset_state) {
        slot_live_tokens_[(size_t)result.slot].clear();
        slot_live_has_images_[(size_t)result.slot] = false;
        slot_live_mtp_valid_[(size_t)result.slot] = mtp_capable(result.slot);
        reset_qwen4exp_state(backend_, *caches_[(size_t)result.slot]);
    }
    clear_slot_images(result.slot);
    prefill_cuts_[(size_t)result.slot].clear();
    if (mtp_capable(result.slot)) {
        MtpState & m = mtp_[(size_t)result.slot];
        m = MtpState{};
        m.live = true;
        m.vocab_owner = weights_.mtp_vocab_dyn.alloc_owner();
        m.context = (int)prompt.size();
        if (result.slot == mtp_slot_ && verify_width_ == 0) {   // as the single-slot loop starts a request
            mtp_costs_->load(*mtp_width_, m.context);
            mtp_width_->carry_acceptance(QWEN4EXP_MTP_CARRIED_TRIALS);
        }
    }
    arm_recall(result.slot);
    return result;
}

size_t Qwen4ExpBatchEngine::estimate_prefix_store_bytes(int tokens) const {
    if (caches_.empty() || !caches_[0] || tokens <= 0) return 0;
    size_t host = 0;
    const size_t copies = qwen4exp_snapshot_bytes(store_, *caches_[0], tokens, &host,
                                                  /*rows=*/true, /*include_pager=*/true);
    if (!copies) return 0;
    return copies + host + (size_t(tokens) + std::max(0, weights_.ple_ngram_size - 1)) * sizeof(int32_t);
}

int Qwen4ExpBatchEngine::checkpoint_index(PrefixStoreRef checkpoint) const {
    if (!checkpoint.valid() || checkpoint.id > (uint64_t)kPrefixCheckpoints) return -1;
    return (int)checkpoint.id - 1;
}

void Qwen4ExpBatchEngine::discard_prefix_store(PrefixStoreRef checkpoint) {
    const int index = checkpoint_index(checkpoint);
    if (index >= 0 && checkpoints_[(size_t)index].buf &&
        checkpoints_[(size_t)index].cur_pos == checkpoint.tokens)
        free_qwen4exp_snapshot(checkpoints_[(size_t)index]);
}

size_t Qwen4ExpBatchEngine::estimate_prefix_state_bytes(int tokens) const {
    // A KVFlash pool keeps its checkpoints whole (Qwen4ExpBackend::snapshot_state_bytes_estimate).
    if (caches_.empty() || !caches_[0] || caches_[0]->kvflash || tokens <= 0) return 0;
    size_t host = 0;
    const size_t copies = qwen4exp_snapshot_bytes(store_, *caches_[0], tokens, &host, /*rows=*/false);
    if (!copies) return 0;
    return copies + host + (size_t(tokens) + std::max(0, weights_.ple_ngram_size - 1)) * sizeof(int32_t);
}

// The first slot's cache has every layer a checkpoint can hold, the MTP draft layer's too. The allowance counts the
// smaller buffer from here on (capture_prefix sums the resident buffers).
bool Qwen4ExpBatchEngine::drop_prefix_kv(PrefixStoreRef checkpoint) {
    const int index = checkpoint_index(checkpoint);
    if (index < 0 || !estimate_prefix_state_bytes(checkpoint.tokens)) return false;
    Qwen4ExpSnapshot & s = checkpoints_[(size_t)index];
    return s.buf && s.cur_pos == checkpoint.tokens && drop_qwen4exp_snapshot_rows(*caches_[0], s);
}

// A checkpoint restores only into a cold slot and only when its tokens are the
// prompt's own prefix; any failure leaves the slot cold.
bool Qwen4ExpBatchEngine::restore_prefix(int slot, const std::vector<int32_t> & prompt,
                                       PrefixStoreRef checkpoint, PrefixStoreRef rows) {
    const int index = checkpoint_index(checkpoint);
    if (index < 0 || checkpoint.tokens >= (int)prompt.size()) return false;
    const Qwen4ExpSnapshot & s = checkpoints_[(size_t)index];
    if (!s.buf || s.cur_pos != checkpoint.tokens ||
        s.tokens.size() != (size_t)checkpoint.tokens ||
        !std::equal(s.tokens.begin(), s.tokens.end(), prompt.begin())) return false;
    // A state-only checkpoint takes its rows from the deeper one the plan names; a stale name fails the restore.
    const int rows_index = checkpoint_index(rows);
    const Qwen4ExpSnapshot * rows_from = rows_index >= 0 && rows_index != index &&
        checkpoints_[(size_t)rows_index].cur_pos == rows.tokens ? &checkpoints_[(size_t)rows_index] : nullptr;
    Qwen4ExpCache & cache = *caches_[(size_t)slot];
    const bool snap_needs_mtp =
        s.mtp && cache.mtp_k && (!rows_from || rows_from->mtp) && s.mtp_prev_pos >= 0;
    const bool live_mtp_ok =
        slot_live_mtp_valid_[(size_t)slot] && cache.mtp_prev_pos >= s.cur_pos - 1;
    const bool skip_live_kv =
        !s.rows_in_pager && !cache.kvflash && !slot_live_has_images_[(size_t)slot] &&
        cache.cur_pos >= s.cur_pos &&
        slot_live_tokens_[(size_t)slot].size() >= s.tokens.size() &&
        s.tokens.size() == (size_t)s.cur_pos &&
        cache.kv_bucket_base == s.kv_bucket_base &&
        std::equal(s.tokens.begin(), s.tokens.end(), slot_live_tokens_[(size_t)slot].begin()) &&
        (!snap_needs_mtp || live_mtp_ok);
    if (!restore_qwen4exp_snapshot(backend_, s, cache, rows_from, skip_live_kv)) {
        slot_live_tokens_[(size_t)slot].clear();
        slot_live_has_images_[(size_t)slot] = false;
        slot_live_mtp_valid_[(size_t)slot] = false;
        reset_qwen4exp_state(backend_, cache);
        return false;
    }
    if (!slots_.seed_restored_prefix(slot, checkpoint.tokens).ok) {
        slot_live_tokens_[(size_t)slot].clear();
        slot_live_has_images_[(size_t)slot] = false;
        slot_live_mtp_valid_[(size_t)slot] = false;
        reset_qwen4exp_state(backend_, cache);
        return false;
    }
    slot_live_tokens_[(size_t)slot] = s.tokens;
    slot_live_has_images_[(size_t)slot] = false;
    slot_live_mtp_valid_[(size_t)slot] = snap_needs_mtp && cache.mtp_prev_pos >= 0;
    return true;
}

bool Qwen4ExpBatchEngine::arm_followup_capture(
        int slot, PrefixCaptureTicket ticket, int restored_tokens) {
    if (slot < 0 || slot >= slots_.slot_count() || !slots_.is_prefilling(slot)) return false;
    if (slot < (int)slot_images_.size() && slot_images_[(size_t)slot].payload) {
        const int first_img = slot_images_[(size_t)slot].first_image_begin;
        if (first_img <= 0 || ticket.checkpoint.tokens > first_img) return false;
    }
    const BatchSlot & seq = slots_.slot(slot);
    if (!ticket.valid() || checkpoint_index(ticket.checkpoint) < 0 ||
        ticket.checkpoint.tokens <= restored_tokens ||
        ticket.checkpoint.tokens <= seq.cur_pos ||
        ticket.checkpoint.tokens > seq.prompt_len) return false;
    slots_.slot(slot).pending_capture = ticket;
    return true;
}

BatchEngine::AdmitResult Qwen4ExpBatchEngine::admit_with_prefix(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, const PrefixStorePlan & plan) {
    const int cp_idx = checkpoint_index(plan.restore);
    const bool cp_ok = cp_idx >= 0 && plan.restore.tokens >= 0 &&
                       plan.restore.tokens < (int)prompt.size() &&
                       checkpoints_[(size_t)cp_idx].buf &&
                       checkpoints_[(size_t)cp_idx].cur_pos == plan.restore.tokens &&
                       checkpoints_[(size_t)cp_idx].tokens.size() == (size_t)plan.restore.tokens &&
                       std::equal(checkpoints_[(size_t)cp_idx].tokens.begin(),
                                  checkpoints_[(size_t)cp_idx].tokens.end(),
                                  prompt.begin());
    const int restore_tokens =
        (plan.restore.valid() && prefix_checkpoint_restorable(plan.restore) && cp_ok)
            ? plan.restore.tokens : 0;
    AdmitResult result = admit_cold(request_id, prompt, sampler,
                                    /*reset_state=*/!plan.restore.valid(), restore_tokens);
    if (result.status != AdmitResult::Status::admitted) return result;
    const int slot = result.slot;
    slots_.slot(slot).pending_capture = {};
    prefill_cuts_[(size_t)slot] = plan.restore_points;
    std::sort(prefill_cuts_[(size_t)slot].begin(), prefill_cuts_[(size_t)slot].end());
    if (plan.restore.valid()) {
        const auto started = std::chrono::steady_clock::now();
        const bool restored = restore_prefix(slot, prompt, plan.restore, plan.restore_kv);
        const uint64_t elapsed_us = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count();
        if (restored) {
            result.prefix_store.restored = plan.restore;
            std::fprintf(stderr, "[qwen4exp-seq] restored checkpoint=%llu slot=%d tokens=%d time_ms=%.1f\n",
                (unsigned long long)plan.restore.id, slot, plan.restore.tokens, (double)elapsed_us / 1000.0);
        } else {
            slot_live_tokens_[(size_t)slot].clear();
            slot_live_has_images_[(size_t)slot] = false;
            slot_live_mtp_valid_[(size_t)slot] = false;
            reset_qwen4exp_state(backend_, *caches_[(size_t)slot]);
            discard_prefix_store(plan.restore);
            result.prefix_store.invalidated = plan.restore;
        }
        result.prefix_store.restore_attempted = true;
        result.prefix_store.restore_elapsed_us = elapsed_us;
    }
    if (!result.prefix_store.invalidated.valid() &&
        arm_followup_capture(slot, plan.capture, result.prefix_store.restored.tokens)) {
        result.prefix_store.capture = plan.capture;
    }
    arm_recall(slot);
    return result;
}

// A prompt chunk of the MTP slot, as the single-slot loop runs it: chunks
// fill the draft layer's K/V inline and keep the last trunk row pending; a
// one-row chunk catches its pair up through the draft layer instead. The
// pending row before the chunk is the cache's (mtp_prev_hidden at
// mtp_prev_pos), so a cache restored from a prefix snapshot keeps drafting; a
// cache without that row prefills plainly and its request decodes undrafted.
bool Qwen4ExpBatchEngine::mtp_prefill(int slot, const int32_t * tokens, int n, int pos0,
                                    std::vector<float> & logits, const Qwen4ExpInputs * inputs) {
    const size_t hd = (size_t)weights_.n_embd * weights_.n_hc;
    Qwen4ExpCache & cache = *caches_[(size_t)slot];
    MtpState & m = mtp_[(size_t)slot];
    Qwen4ExpMtpPending & pending = m.pending;
    pending.tok.clear();
    if (pos0 > 0 && cache.mtp_prev_pos != pos0 - 1) {
        m.live = false;
        slot_live_mtp_valid_[(size_t)slot] = false;
        pending.h.clear();
        return qwen4exp_forward(backend_, weights_, cache, tokens, n, pos0, logits, nullptr, false, false, inputs).ok;
    }
    pending.h.resize(pos0 > 0 ? hd : 0);
    if (pos0 > 0) ggml_backend_tensor_get(cache.mtp_prev_hidden, pending.h.data(), 0, hd * sizeof(float));
    pending.pos = std::max(0, pos0 - 1);
    std::vector<float> hidden;
    if (n > 1) {
        if (!qwen4exp_forward(backend_, weights_, cache, tokens, n, pos0, logits, &hidden, false, true, inputs).ok)
            return false;
        pending.h.swap(hidden);
        pending.pos = pos0 + n - 1;
        return true;
    }
    if (!qwen4exp_forward(backend_, weights_, cache, tokens, 1, pos0, logits, &hidden, false, false, inputs).ok)
        return false;
    if (pos0 > 0) pending.tok.assign(tokens, tokens + 1);
    pending.h.insert(pending.h.end(), hidden.begin(), hidden.end());
    const float * emb_override = (pos0 > 0 && inputs && inputs->emb.size() == (size_t)weights_.n_embd)
        ? inputs->emb.data() : nullptr;
    if (!qwen4exp_mtp_catch_up(backend_, weights_, cache, pending, 0,
                               std::numeric_limits<int>::max(), emb_override) ||
        pending.h.size() != hd) return false;
    ggml_backend_tensor_set(cache.mtp_prev_hidden, pending.h.data(), 0, hd * sizeof(float));
    cache.mtp_prev_pos = pos0;
    return true;
}

bool Qwen4ExpBatchEngine::mtp_eligible(const StepPlan & plan) const {
    return mtp_slot_ >= 0 && mtp_[(size_t)mtp_slot_].live && plan.prefills.empty() &&
        plan.decode.size() == 1 && plan.decode[0].slot == mtp_slot_ &&
        plan.decode[0].allow_speculation;
}

// The MTP slot alone takes the single-slot loop's step (qwen4exp_mtp_step). The
// accepted drafts are durable children of the output; the last emitted token
// stays pending for the scheduler, as in one-token decode.
BatchEngine::StepResult Qwen4ExpBatchEngine::mtp_step(const StepInput & input) {
    StepResult result;
    const int id = input.slot;
    Qwen4ExpCache & cache = *caches_[(size_t)id];
    BatchSlot & slot = slots_.slot(id);
    MtpState & m = mtp_[(size_t)id];
    const int pos = slot.cur_pos;
    const auto t0 = std::chrono::steady_clock::now();
    auto verify_builds = [&cache] {
        uint64_t n = 0;
        for (const auto & ws : cache.verify_workspace) n += ws.builds;
        return n;
    };
    const uint64_t builds0 = verify_builds();

    // Rows are sampled as one-token decode would, each after its own fed token, up to EOS, and read only when
    // sampled. Greedy rows take the device's pick (token already holds it), the lowest id of the maximum as
    // max_element finds it; a top_k draw first tries the row's top candidates (sample_logits_top). Kill switch:
    // LUCE_GPU_ARGMAX=0 reads every row back.
    const Qwen4ExpRows rows = qwen4exp_rows_for(slot.sampler);
    const int top_n = rows == Qwen4ExpRows::lazy ? sample_logits_top_n(slot.sampler, weights_.n_vocab) : 0;
    const size_t history0 = slot.sample_history.size();
    auto sample_row = [&](int32_t fed, const Qwen4ExpRow & row, int32_t & token) {
        return sample_verify_row(slot, fed, row, token);
    };
    // Prompt lookup drafts, when the policy expects them to commit more tokens per ms than the MTP's this round. The
    // index catches up with the tokens the slot committed since its last round (also in multi-slot steps), then
    // takes the token fed now.
    const int max_k = max_context() - pos - 1;
    std::array<int32_t, QWEN4EXP_MTP_MAX_DRAFT> look{};
    int look_match = 0;
    PromptLookupPolicy::Pick pick;
    if (lookup_policy_) {
        if (m.lookup_len > history0) {   // cannot happen while the request lives; start over to be safe
            m.lookup.reset();
            m.lookup_len = 0;
        }
        m.lookup.append(slot.sample_history.data() + m.lookup_len, history0 - m.lookup_len);
        m.lookup.append(&input.token, 1);
        m.lookup_len = history0 + 1;   // the fed token is committed with this round's tokens
        const int look_k = max_k > 0 ? m.lookup.propose(std::min(max_k, cache.mtp_draft), look.data(), look_match)
                                     : 0;
        if (look_k > 0) {
            pick = lookup_policy_->choose(mtp_width_->next_width_cost_aware({}, cache.mtp_draft + 1), look_k,
                                          look_match);
        }
    }
    m.pending.tok.push_back(input.token);
    if (m.vocab_owner != 0 && weights_.mtp_vocab_dyn.owner_id != m.vocab_owner) {
        qwen4exp_mtp_vocab_reset(backend_, weights_, m.vocab_owner,
                                 slot.sample_history.data(), (int) slot.sample_history.size());
        qwen4exp_mtp_vocab_observe(backend_, weights_, m.vocab_owner, &input.token, 1);
    }
    std::vector<float> logits;
    Qwen4ExpMtpStep step;
    Qwen4ExpStochasticSpec stoch;
    stoch.sampler = &slot.sampler;
    stoch.history = &slot.sample_history;
    stoch.rng = &slot.rng;
    stoch.on_token = [&](int32_t & tok) { return !token_is_eos(tok); };
    const bool ok = qwen4exp_mtp_step(backend_, weights_, cache, pos, input.token, max_k,
                                      verify_width_ == 0 ? mtp_width_ : nullptr, &m.pending, sample_row,
                                      logits, step, {}, pick.lookup ? look.data() : nullptr,
                                      pick.lookup ? pick.width - 1 : 0, rows, top_n, &stoch);
    slot.sample_history.resize(history0);
    if (!ok) {
        result.error = step.error;
        return result;
    }
    if (lookup_policy_ && step.k > 0) {
        lookup_policy_->observe(step.lookup, step.k + 1, step.decision.n_accepted, look_match, step.round_ms);
        if (step.lookup) {
            ++m.lookup_rounds;
            m.lookup_drafts += step.k;
            m.lookup_accepted += step.decision.n_accepted;
        }
    }
    m.pending.tok.pop_back();   // the scheduler feeds it back as the next step's token
    ggml_backend_synchronize(backend_);
    const Qwen4ExpMtpAcceptance & decision = step.decision;
    const int retained = decision.n_emitted;
    if (m.vocab_owner != 0 && retained > 0) {
        qwen4exp_mtp_vocab_observe(backend_, weights_, m.vocab_owner,
                                   decision.emitted.data(), retained);
    }
    std::array<int32_t, QWEN4EXP_MTP_MAX_VERIFY> fed{};
    fed[0] = input.token;
    std::copy(decision.emitted.begin(), decision.emitted.begin() + retained - 1, fed.begin() + 1);
    cache.cur_pos = pos + retained;
    const auto appended = slots_.append_tokens(id, fed.data(), retained);
    if (!appended.ok || appended.position != pos) {
        result.error = "qwen4exp MTP reservation failed";
        return result;
    }
    slots_.commit_step(id);
    maybe_mid_decode_recall(id, retained);

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    m.draft_s += step.draft_s;
    m.verify_s += step.verify_s;
    m.verify_builds += verify_builds() - builds0;
    ++m.steps;
    m.drafts += step.k;
    m.accepted += decision.n_accepted;
    m.tokens += retained;
    m.decode_s += ms / 1e3;

    DecodeOutput output;
    output.slot = id;
    output.token = decision.emitted[(size_t)retained - 1];
    output.committed_tokens.assign(decision.emitted.begin(), decision.emitted.begin() + retained - 1);
    output.spec_offered = step.k;
    output.spec_accepted = decision.n_accepted;
    result.decode.push_back(std::move(output));
    return result;
}

bool Qwen4ExpBatchEngine::sample_verify_row(BatchSlot & slot, int32_t fed, const Qwen4ExpRow & row, int32_t & token) {
    slot.sample_history.push_back(fed);
    if (row.picked) return !token_is_eos(token);
    const int t = row.top_n > 0 ? sample_logits_top(row.top_vals, row.top_ids, row.top_n, weights_.n_vocab,
                                                    slot.sampler, slot.sample_history, slot.rng) : -1;
    if (t >= 0) {
        token = t;
    } else {
        const float * logits = row.logits();
        token = slot.sampler.needs_logit_processing()
            ? sample_logits(logits, weights_.n_vocab, slot.sampler, slot.sample_history, slot.rng)
            : (int32_t)(std::max_element(logits, logits + weights_.n_vocab) - logits);
    }
    return !token_is_eos(token);
}

int Qwen4ExpBatchEngine::batched_verify_rows(const StepPlan & plan, int width) const {
    if (width <= 0 || decode_mode_ == DecodeMode::plain) return 0;
    return decode_mode_ == DecodeMode::verify || spec_arbiter_.verify_pays((int)plan.decode.size()) ? width : 0;
}

int Qwen4ExpBatchEngine::batched_verify_width(const StepPlan & plan) const {
    if (!plan.prefills.empty() || plan.decode.empty() ||
        plan.decode.size() > (size_t)kQwen4ExpMaxBatchedSlots || mtp_eligible(plan)) return 0;
    int rows = kQwen4ExpBatchedVerifyRows;
    std::array<Qwen4ExpCache *, kQwen4ExpMaxBatchedSlots> caches{};
    std::array<int32_t, kQwen4ExpMaxBatchedSlots> positions{};
    int n = 0;
    for (const StepInput & input : plan.decode) {
        const BatchSlot & slot = slots_.slot(input.slot);
        if (!mtp_[(size_t)input.slot].live || !input.allow_speculation) return 0;
        // Each cache's rollback rows bound its verify (a fixed --verify-width of 2 or 3 leaves 2 or 3).
        rows = std::min({rows, max_context() - slot.cur_pos, caches_[(size_t)input.slot]->mtp_draft + 1});
        caches[(size_t)n] = caches_[(size_t)input.slot];
        positions[(size_t)n] = slot.cur_pos;
        ++n;
    }
    if (rows < 2 || !qwen4exp_verify_batched_supported(backend_, weights_, caches.data(), positions.data(),
                                                       n, rows)) return 0;
    return rows;
}

size_t Qwen4ExpBatchEngine::select_verify_workspace(Qwen4ExpCache * const * caches, const int32_t * positions,
                                                    int n_slots, int rows, int top_n) {
    if (verify_workspaces_.empty()) {
        verify_workspaces_.resize(1);
        verify_ws_lru_.assign(1, 0);
    }
    for (size_t i = 0; i < verify_workspaces_.size(); ++i) {
        if (qwen4exp_verify_batched_matches(verify_workspaces_[i], backend_, weights_, caches, positions,
                                            n_slots, rows, top_n)) {
            verify_ws_lru_[i] = ++verify_ws_clock_;
            return i;
        }
    }
    size_t victim = 0;
    for (size_t i = 0; i < verify_workspaces_.size(); ++i) {
        if (!verify_workspaces_[i].gf) {
            victim = i;
            break;
        }
        if (verify_ws_lru_[i] < verify_ws_lru_[victim]) victim = i;
    }
    verify_ws_lru_[victim] = ++verify_ws_clock_;
    return victim;
}

// Every decoding slot drafts rows - 1 tokens from its pending pairs and the graph verifies all of them at once. Each
// slot then keeps its accepted prefix as its solo verify would (the accepted drafts and the verified token, the
// trunk rows as pending pairs, the rollback to the last kept row).
BatchEngine::StepResult Qwen4ExpBatchEngine::batched_verify_step(const StepPlan & plan, int rows) {
    StepResult result;
    const auto t0 = std::chrono::steady_clock::now();
    const int n = (int)plan.decode.size();
    const int k = rows - 1;
    const size_t hd = (size_t)weights_.n_embd * weights_.n_hc;
    std::array<Qwen4ExpCache *, kQwen4ExpMaxBatchedSlots> caches{};
    std::array<int32_t, kQwen4ExpMaxBatchedSlots> positions{};
    std::array<const int32_t *, kQwen4ExpMaxBatchedSlots> draft_tok{};
    std::array<const float *, kQwen4ExpMaxBatchedSlots> draft_h{};
    std::array<int, kQwen4ExpMaxBatchedSlots> draft_n{}, draft_pos{};
    std::vector<int32_t> & tokens = verify_tokens_scratch_;
    tokens.resize((size_t)n * rows);
    std::vector<std::vector<int32_t>> & drafts = verify_drafts_scratch_;
    for (int s = 0; s < n; ++s) {
        const StepInput & input = plan.decode[(size_t)s];
        Qwen4ExpCache & cache = *caches_[(size_t)input.slot];
        Qwen4ExpMtpPending & pending = mtp_[(size_t)input.slot].pending;
        caches[(size_t)s] = &cache;
        positions[(size_t)s] = slots_.slot(input.slot).cur_pos;
        pending.tok.push_back(input.token);
        // After a stretch of plain decode, fold all but the last pair first: a draft catches up at most a verify's.
        if (pending.tok.size() > (size_t)cache.mtp_draft + 1 &&
            !qwen4exp_mtp_catch_up(backend_, weights_, cache, pending, 1)) {
            result.error = "qwen4exp MTP catch-up failed";
            return result;
        }
        draft_tok[(size_t)s] = pending.tok.data();
        draft_h[(size_t)s] = pending.h.data();
        draft_n[(size_t)s] = (int)pending.tok.size();
        draft_pos[(size_t)s] = pending.pos;
    }
    // Every slot's drafts: each slot's first rank, then each later rank once for all slots.
    qwen4exp_mtp_vocab_restore_canonical(backend_, weights_);
    if (draft_workspace_.size() < (size_t)k) draft_workspace_.resize((size_t)k);
    if (!qwen4exp_mtp_draft_slots(backend_, weights_, caches.data(), draft_tok.data(), draft_h.data(), draft_n.data(),
                                  draft_pos.data(), n, k, draft_workspace_, drafts)) {
        result.error = "qwen4exp MTP draft failed";
        return result;
    }
    for (int s = 0; s < n; ++s) {
        tokens[(size_t)s * rows] = plan.decode[(size_t)s].token;
        std::copy(drafts[(size_t)s].begin(), drafts[(size_t)s].end(), tokens.begin() + (std::ptrdiff_t)s * rows + 1);
    }
    const auto t_draft = std::chrono::steady_clock::now();
    // Rows reach each slot's sampler as its solo verify hands them over (Qwen4ExpRows): the device's picks for an
    // argmax sampler, else the step's largest candidate count first and the whole row on demand. One count serves
    // every slot (the graph takes one top-k): sample_logits_top draws exactly from any count at least its sampler's
    // sample_logits_top_n, and reads the whole row when the candidates do not settle the draw.
    std::array<Qwen4ExpRows, kQwen4ExpMaxBatchedSlots> how{};
    Qwen4ExpRowOutputs out;
    for (int s = 0; s < n; ++s) {
        const SamplerCfg & sampler = slots_.slot(plan.decode[(size_t)s].slot).sampler;
        how[(size_t)s] = qwen4exp_rows_for(sampler);
        if (how[(size_t)s] == Qwen4ExpRows::lazy)
            out.top_n = std::max(out.top_n, sample_logits_top_n(sampler, weights_.n_vocab));
    }
    std::vector<float> & hidden = verify_hidden_scratch_;
    hidden.clear();
    const size_t ws_idx = select_verify_workspace(caches.data(), positions.data(), n, rows, out.top_n);
    last_verify_ws_ = ws_idx;
    Qwen4ExpBatchedDecodeWorkspace & verify_ws = verify_workspaces_[ws_idx];
    if (!qwen4exp_verify_batched(backend_, weights_, caches.data(), tokens.data(), positions.data(), n, rows,
                                 verify_ws, out, hidden).ok ||
        out.greedy.size() != (size_t)n * rows || hidden.size() != hd * n * rows) {
        result.error = "qwen4exp batched verify failed";
        return result;
    }
    std::vector<float> & row_logits = verify_row_logits_scratch_;
    int row_read = -1;   // the row row_logits holds
    const auto t_verify = std::chrono::steady_clock::now();
    long long emitted_total = 0;
    for (int s = 0; s < n; ++s) {
        const StepInput & input = plan.decode[(size_t)s];
        const int id = input.slot;
        const int pos = positions[(size_t)s];
        Qwen4ExpCache & cache = *caches[(size_t)s];
        MtpState & m = mtp_[(size_t)id];
        BatchSlot & slot = slots_.slot(id);
        const size_t history0 = slot.sample_history.size();
        std::array<int32_t, QWEN4EXP_MTP_MAX_VERIFY> samples{};
        Qwen4ExpMtpAcceptance decision;
        bool read_ok = true;
        for (int i = 0; i < rows; ++i) {
            const int r = s * rows + i;
            Qwen4ExpRow row;
            if (how[(size_t)s] == Qwen4ExpRows::greedy) {
                row.picked = true;
                samples[(size_t)i] = out.greedy[(size_t)r];
            } else {
                row.read = [&, r] {
                    if (row_read != r) {
                        read_ok = read_ok && qwen4exp_verify_batched_row(verify_ws, weights_, r, row_logits);
                        row_read = r;
                    }
                    return (const float *)row_logits.data();
                };
                if (how[(size_t)s] == Qwen4ExpRows::lazy && out.top_n > 0) {
                    row.top_n = out.top_n;
                    row.top_vals = out.top_vals.data() + (size_t)r * out.top_n;
                    row.top_ids = out.top_ids.data() + (size_t)r * out.top_n;
                }
            }
            const bool more = sample_verify_row(slot, tokens[(size_t)r], row, samples[(size_t)i]);
            decision = qwen4exp_mtp_accept(drafts[(size_t)s].data(), k, samples.data(), i + 1);
            if (!more || decision.n_accepted != i + 1) break;
        }
        slot.sample_history.resize(history0);
        if (!read_ok) {
            result.error = "qwen4exp batched verify row read failed";
            return result;
        }
        const int retained = decision.n_emitted;
        // The trunk rows of the kept tokens become the pending pairs, as after a solo verify; the last emitted token
        // is the scheduler's to feed back.
        const float * h = hidden.data() + (size_t)s * rows * hd;
        m.pending.h.assign(h, h + (size_t)retained * hd);
        m.pending.tok.assign(decision.emitted.begin(), decision.emitted.begin() + retained);
        m.pending.pos = pos;
        m.pending.tok.pop_back();
        if (!qwen4exp_verify_rollback(backend_, weights_, cache, pos, retained)) {
            result.error = "qwen4exp verify rollback failed";
            return result;
        }
        std::array<int32_t, QWEN4EXP_MTP_MAX_VERIFY> fed{};
        fed[0] = input.token;
        std::copy(decision.emitted.begin(), decision.emitted.begin() + retained - 1, fed.begin() + 1);
        const auto appended = slots_.append_tokens(id, fed.data(), retained);
        if (!appended.ok || appended.position != pos) {
            result.error = "qwen4exp MTP reservation failed";
            return result;
        }
        slots_.commit_step(id);
        maybe_mid_decode_recall(id, retained);
        ++m.steps;
        m.drafts += k;
        m.accepted += decision.n_accepted;
        m.tokens += retained;
        emitted_total += retained;
        DecodeOutput output;
        output.slot = id;
        output.token = decision.emitted[(size_t)retained - 1];
        output.committed_tokens.assign(decision.emitted.begin(), decision.emitted.begin() + retained - 1);
        output.spec_offered = k;
        output.spec_accepted = decision.n_accepted;
        result.decode.push_back(std::move(output));
    }
    ggml_backend_synchronize(backend_);
    const auto t1 = std::chrono::steady_clock::now();
    const double step_s = std::chrono::duration<double>(t1 - t0).count();
    for (const StepInput & input : plan.decode) mtp_[(size_t)input.slot].decode_s += step_s;
    ++batched_.steps;
    batched_.slots += n;
    batched_.tokens += emitted_total;
    batched_.step_s += step_s;
    spec_arbiter_.record(n, true, (double)emitted_total, step_s);
    batched_.draft_s += std::chrono::duration<double>(t_draft - t0).count();
    batched_.verify_s += std::chrono::duration<double>(t_verify - t_draft).count();
    return result;
}

PrefixStoreEvent Qwen4ExpBatchEngine::capture_prefix(int slot, PrefixCaptureTicket ticket) {
    PrefixStoreEvent event;
    event.ticket = ticket;
    event.status = PrefixStoreEvent::Status::failed;
    const int index = checkpoint_index(ticket.checkpoint);
    if (!ticket.valid() || index < 0 || !slots_.is_prefilling(slot) ||
        slots_.slot(slot).cur_pos != ticket.checkpoint.tokens ||
        caches_[(size_t)slot]->cur_pos != ticket.checkpoint.tokens) {
        event.error = "invalid prefix capture boundary";
        return event;
    }
    if (slot < (int)slot_images_.size() && slot_images_[(size_t)slot].payload) {
        const int first_img = slot_images_[(size_t)slot].first_image_begin;
        if (first_img <= 0 || ticket.checkpoint.tokens > first_img) {
            event.error = "prefix capture cannot cross an image";
            return event;
        }
    }
    const auto started = std::chrono::steady_clock::now();
    auto elapsed_us = [&started] {
        return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count();
    };
    // The capture replaces checkpoint `index`; every other resident one counts against the allowance, and so do the
    // replaced ones the scheduler has not claimed yet. The one `index` replaced before is freed now.
    free_qwen4exp_snapshot(displaced_[index]);
    size_t resident = 0;
    for (size_t i = 0; i < (size_t)kPrefixCheckpoints; ++i) {
        if (i != (size_t)index && checkpoints_[i].buf)
            resident += qwen4exp_snapshot_resident_bytes(checkpoints_[i]);
        if (displaced_[i].buf) resident += qwen4exp_snapshot_resident_bytes(displaced_[i]);
    }
    const size_t need = estimate_prefix_store_bytes(ticket.checkpoint.tokens);
    if (!need || resident > prefix_allowance_ || need > prefix_allowance_ - resident) {
        event.elapsed_us = elapsed_us();
        event.error = "qwen4exp prefix checkpoint allowance exhausted";
        return event;
    }
    Qwen4ExpSnapshot & s = checkpoints_[(size_t)index];
    const Qwen4ExpCache & cache = *caches_[(size_t)slot];
    const std::vector<int32_t> & history = slots_.slot(slot).sample_history;
    const size_t n_tok = (size_t)ticket.checkpoint.tokens;
    const Qwen4ExpSnapshot * ancestor = nullptr;
    for (int i = 0; i < kPrefixCheckpoints; ++i) {
        if (i == index) continue;
        const Qwen4ExpSnapshot & cand = checkpoints_[(size_t)i];
        if (!cand.buf || cand.state_only || cand.rows_in_pager || cand.kvflash_snap || cand.cur_pos <= 0 ||
            cand.cur_pos > cache.cur_pos || cand.indexer_blocks > cache.indexer_blocks) continue;
        if (cand.tokens.size() != (size_t)cand.cur_pos || cand.tokens.size() > n_tok ||
            cand.tokens.size() > history.size()) continue;
        if (!std::equal(cand.tokens.begin(), cand.tokens.end(), history.begin())) continue;
        if (!ancestor || cand.cur_pos > ancestor->cur_pos) ancestor = &cand;
    }
    // The checkpoint this capture replaces waits for the scheduler, which writes it to disk when it is worth keeping.
    if (s.buf) std::swap(s, displaced_[index]);
    if (!save_qwen4exp_snapshot(backend_, store_, cache, s,
                                ancestor, /*capture_pager=*/true)) {
        // A failed capture leaves the checkpoint it would have replaced, as the scheduler's index does.
        free_qwen4exp_snapshot(s);
        std::swap(s, displaced_[index]);
        event.elapsed_us = elapsed_us();
        event.error = "qwen4exp prefix capture failed";
        return event;
    }
    s.rope.clear();   // prefix checkpoints are pure text and never cross an image
    s.tokens.assign(history.begin(), history.begin() + ticket.checkpoint.tokens);
    event.status = PrefixStoreEvent::Status::saved;
    event.bytes = qwen4exp_snapshot_resident_bytes(s);
    event.elapsed_us = elapsed_us();
    std::fprintf(stderr, "[qwen4exp-seq] saved checkpoint=%llu slot=%d tokens=%d bytes=%zu time_ms=%.1f\n",
        (unsigned long long)ticket.checkpoint.id, slot, ticket.checkpoint.tokens, event.bytes,
        (double)event.elapsed_us / 1000.0);
    return event;
}

Qwen4ExpInputs Qwen4ExpBatchEngine::prompt_inputs(int slot, const Qwen4ExpForwardSegment & segment) {
    const std::vector<int32_t> & ple_prev = segment.cache->ple_prev;
    InputGather & next = next_inputs_[(size_t)slot];
    Qwen4ExpInputs inputs;
    // The lookahead serves this chunk only when it was gathered for exactly it (the inputs depend on nothing else).
    if (next.inputs.valid() && next.pos0 == segment.pos0 && next.ple_prev == ple_prev &&
        std::equal(next.tokens.begin(), next.tokens.end(), segment.tokens, segment.tokens + segment.n_tokens)) {
        try {
            inputs = next.inputs.get();
        } catch (...) {   // the gather failed (memory, a reader thread): gather inline, as without the lookahead
            inputs = Qwen4ExpInputs{};
        }
    }
    clear_lookahead(slot);   // cancel/evict any stale or missed lookahead before inline fallback or resubmission
    if (!inputs.ok) inputs = qwen4exp_prepare_inputs(weights_, segment.tokens, segment.n_tokens, ple_prev);
    if (inputs.ok && slot >= 0 && slot < (int)slot_images_.size() && slot_images_[(size_t)slot].payload) {
        slot_images_[(size_t)slot].rows.overwrite(
            inputs.emb.data(), segment.pos0, segment.n_tokens, weights_.n_embd);
    }
    // The slot's next chunk as the next step plans it when nothing else changes (this chunk is appended already): a
    // whole granule, cut at the slot's restore points and capture boundary (prefill_segment). The step limits grant
    // every prefilling sequence a whole granule (step_plan_limits), so it is the next slice unless the scheduler
    // grants less; then the next chunk misses and is gathered inline.
    const BatchSlot & s = slots_.slot(slot);
    const int n = inputs.ok && s.cur_pos < s.prompt_len ? prefill_segment(slot, prefill_granule_) : 0;
    if (n > 0) {
        next.pos0 = s.cur_pos;
        next.tokens.assign(s.sample_history.begin() + s.cur_pos, s.sample_history.begin() + s.cur_pos + n);
        next.ple_prev = inputs.ple_prev;
        next.cancelled = std::make_shared<std::atomic<bool>>(false);
        try {
            next.inputs = submit_lookahead(slot, next.tokens, next.ple_prev, next.cancelled);
        } catch (const std::exception &) {   // no thread for it (std::system_error): the next chunk is gathered inline
            clear_lookahead(slot);
        }
    }
    return inputs;
}

int Qwen4ExpBatchEngine::prefill_segment(int slot, int max_tokens) const {
    const BatchSlot & s = slots_.slot(slot);
    int end = std::min({s.prompt_len, s.cur_pos + max_tokens, s.cur_pos + prefill_granule_});
    for (int cut : prefill_cuts_[(size_t)slot]) {
        if (cut > s.cur_pos) {
            end = std::min(end, cut);
            break;
        }
    }
    const PrefixCaptureTicket & capture = s.pending_capture;
    if (capture.valid() && s.cur_pos < capture.checkpoint.tokens)
        end = std::min(end, capture.checkpoint.tokens);
    return end - s.cur_pos;
}

// One granule per prompt forward, whatever the step carries. While slots
// decode, one granule in total per step bounds the hold on the live streams,
// and beside a prompt of more than 8192 new tokens (a document, not an agent's
// next step) they then decode alone for as long as the granule took: a granule
// pays the whole expert read, so a shorter one would not let them run faster,
// and a long prompt would otherwise give them one token per granule.
StepPlanLimits Qwen4ExpBatchEngine::step_plan_limits(int decode_rows) const {
    const int prefill_slots = slot_count() - std::clamp(decode_rows, 0, slot_count());
    if (decode_rows > 0) {
        // Keep one granule total per mixed step to bound decode pause, while
        // admitting up to prefill_slots sequences in 512-token quanta so
        // concurrent arrivals / short tails pack into a single MoE sweep.
        const int quantum = std::min(prefill_granule_, 512);
        return {prefill_slots, prefill_granule_, prefill_granule_, quantum,
                /*prefill_time_share=*/0.5, /*time_share_prompt_tokens=*/8192};
    }
    return {prefill_slots, prefill_granule_, prefill_slots * prefill_granule_, prefill_granule_};
}

bool Qwen4ExpBatchEngine::reserve_decode(const StepPlan & plan) {
    const StepPlanLimits limits = step_plan_limits((int)plan.decode.size());
    const bool solo_mtp = mtp_eligible(plan);
    const int verify_rows = (solo_mtp || decode_mode_ == DecodeMode::plain)
        ? 0
        : batched_verify_rows(plan, batched_verify_width(plan));
    if (!build_decode_reserve_growth(
            plan, slots_, limits, weights_.n_vocab, step_scratch_,
            [&](size_t, const StepInput & input) {
                if (solo_mtp) {
                    return std::max(1, std::min(caches_[(size_t)input.slot]->mtp_draft + 1,
                                                max_context() - slots_.slot(input.slot).cur_pos));
                }
                return verify_rows > 0 ? verify_rows : 1;
            })) {
        return false;
    }
    return slots_.reserve_decode(step_scratch_.reserve_growth);
}

BatchEngine::StepResult Qwen4ExpBatchEngine::step(const StepPlan & plan) {
    StepResult result;
    auto fail = [&result](const char * message) -> StepResult {
        result.decode.clear();
        result.prefills.clear();
        result.error = message;
        return std::move(result);
    };

    if (!backend_) return fail("qwen4exp backend is not initialized");
    // A replaced checkpoint the scheduler did not claim after the last step (a capture it could not match) goes now.
    for (int i = 0; i < kPrefixCheckpoints; ++i) free_qwen4exp_snapshot(displaced_[i]);

    const StepPlanLimits limits = step_plan_limits((int)plan.decode.size());
    if (const char * err = validate_step_plan(plan, slots_, limits, weights_.n_vocab, step_scratch_)) {
        return fail(err);
    }
    for (const StepInput & input : plan.decode) {
        if (!caches_[(size_t)input.slot] ||
            caches_[(size_t)input.slot]->cur_pos !=
                slots_.slot(input.slot).cur_pos ||
            slots_.slot(input.slot).cur_pos >= max_context())
            return fail("invalid or duplicate qwen4exp decode row");
    }
    for (const PrefillSlice & slice : plan.prefills) {
        const int remaining = slots_.slot(slice.slot).prompt_len - slots_.slot(slice.slot).cur_pos;
        if (remaining <= 0 ||
            !caches_[(size_t)slice.slot] ||
            caches_[(size_t)slice.slot]->cur_pos !=
                slots_.slot(slice.slot).cur_pos)
            return fail("invalid qwen4exp prefill slice");
    }
    if (plan.decode.empty() && plan.prefills.empty()) return result;
    if (mtp_eligible(plan)) return mtp_step(plan.decode[0]);
    if (plan.decode.size() > 1 || !plan.prefills.empty()) {
        qwen4exp_mtp_vocab_restore_canonical(backend_, weights_);
    }
    const int verify_w = batched_verify_width(plan);
    if (const int rows = batched_verify_rows(plan, verify_w)) return batched_verify_step(plan, rows);
    // A step that could have verified drafts: its time and tokens rate the plain mode (spec_arbiter_), once it succeeded.
    const bool rate_plain = verify_w > 0;
    const auto plain_t0 = std::chrono::steady_clock::now();

    std::vector<PendingPrefill> & pending_prefills = pending_prefills_scratch_;
    std::vector<Qwen4ExpForwardSegment> & forward_segments = forward_segments_scratch_;
    std::vector<size_t> & decode_rows = decode_rows_scratch_;
    std::vector<int> & decode_positions = decode_positions_scratch_;
    pending_prefills.clear();
    forward_segments.clear();
    decode_rows.clear();
    decode_positions.clear();
    pending_prefills.reserve(plan.prefills.size());
    forward_segments.reserve(plan.decode.size() + plan.prefills.size());
    decode_rows.reserve(plan.decode.size());
    decode_positions.reserve(plan.decode.size());

    // Keeps slots_ as it was if staging or the batched forward fails before commit.
    BatchSlotManager::StagedAppends staged_rollback(
        slots_, staged_decode_, staged_prefill_,
        plan.decode.size(), plan.prefills.size());

    for (const StepInput & input : plan.decode) {
        const auto appended = slots_.append_token(input.slot, input.token);
        if (!appended.ok) {
            result.state_clean = true;
            return fail("qwen4exp decode reservation failed");
        }
        staged_rollback.decode(input.slot);
        decode_positions.push_back(appended.position);
        decode_rows.push_back(forward_segments.size());
        forward_segments.push_back({
            caches_[(size_t)input.slot], &input.token,
            1, appended.position});
    }
    for (const PrefillSlice & slice : plan.prefills) {
        const BatchSlot & before = slots_.slot(slice.slot);
        const int count = prefill_segment(slice.slot, slice.max_tokens);
        if (count <= 0) {
            result.state_clean = true;
            return fail("qwen4exp prefill made no progress");
        }
        const int pos = before.cur_pos;
        const int32_t * tokens_ptr = before.sample_history.data() + pos;
        const BatchSlotManager::PrefillChunk appended =
            slots_.append_prefill(slice.slot, count);
        if (!appended.ok) {
            result.state_clean = true;
            return fail("qwen4exp prefill reservation failed");
        }
        staged_rollback.prefill(slice.slot, count);
        if (appended.rows.size() != (size_t) count) {
            result.state_clean = true;
            return fail("qwen4exp prefill reservation failed");
        }
        const size_t segment_index = forward_segments.size();
        forward_segments.push_back({
            caches_[(size_t) slice.slot], tokens_ptr,
            count, pos});
        const bool complete = slots_.slot(slice.slot).cur_pos ==
                              slots_.slot(slice.slot).prompt_len;
        pending_prefills.push_back({slice.slot, count, complete, false, {}, segment_index});
    }

    std::vector<std::vector<float>> & logits = logits_scratch_;
    std::vector<int32_t> & greedy = greedy_scratch_;   // the batched decode's picks, when its greedy rows stayed on the device
    greedy.clear();
    if (!plan.decode.empty()) {
        std::vector<int32_t> & tokens = dec_tokens_scratch_;
        std::vector<int32_t> & positions = dec_positions_scratch_;
        std::vector<Qwen4ExpCache *> & caches = dec_caches_scratch_;
        tokens.clear();
        positions.clear();
        caches.clear();
        tokens.reserve(plan.decode.size());
        positions.reserve(plan.decode.size());
        caches.reserve(plan.decode.size());
        int draft_count = 0;
        int single_draft_idx = -1;
        for (size_t i = 0; i < plan.decode.size(); ++i) {
            tokens.push_back(plan.decode[i].token);
            positions.push_back(decode_positions[i]);
            caches.push_back(caches_[(size_t) plan.decode[i].slot]);
            if (mtp_[(size_t)plan.decode[i].slot].live) {
                ++draft_count;
                single_draft_idx = (int)i;
            }
        }
        const int hidden_slot = draft_count == 1 ? single_draft_idx : -1;
        // The drafting slots' trunk rows keep their draft layers caught up for their next verify.
        std::vector<float> & hidden = dec_hidden_scratch_;
        std::vector<uint8_t> & sampled = dec_sampled_scratch_;
        hidden.clear();
        sampled.resize(plan.decode.size());
        for (size_t i = 0; i < plan.decode.size(); ++i)
            sampled[i] = slots_.slot(plan.decode[i].slot).sampler.needs_logit_processing() ? 1 : 0;
        const auto forward = qwen4exp_forward_batched(
            backend_, weights_, caches.data(), tokens.data(), positions.data(),
            (int)tokens.size(), decode_workspace_, logits, hidden_slot,
            draft_count > 0 ? &hidden : nullptr, &greedy, sampled.data());
        if (!forward.ok || logits.size() != tokens.size() || (!greedy.empty() && greedy.size() != tokens.size()))
            return fail("qwen4exp batched decode forward failed");
        for (size_t i = 0; i < plan.decode.size(); ++i) {
            const bool picked = !greedy.empty() &&
                                !slots_.slot(plan.decode[i].slot).sampler.needs_logit_processing();
            if (!picked && logits[i].size() != (size_t) weights_.n_vocab)
                return fail("qwen4exp forward returned malformed logits");
        }
        const size_t hd = (size_t)weights_.n_embd * weights_.n_hc;
        const size_t expected_hidden = (size_t)(draft_count == 1 ? 1 : plan.decode.size()) * hd;
        for (size_t i = 0; draft_count > 0 && i < plan.decode.size(); ++i) {
            const int id = plan.decode[i].slot;
            MtpState & m = mtp_[(size_t)id];
            if (!m.live) continue;
            Qwen4ExpMtpPending & pending = m.pending;
            pending.tok.push_back(tokens[i]);
            if (hidden.size() != expected_hidden) {
                m.live = false;   // no trunk row: this request decodes without drafts from here on
                slot_live_mtp_valid_[(size_t)id] = false;
            } else {
                const size_t row_off = (draft_count == 1 ? 0 : i) * hd;
                pending.h.insert(pending.h.end(), hidden.begin() + (std::ptrdiff_t)row_off,
                                 hidden.begin() + (std::ptrdiff_t)(row_off + hd));
                if (pending.tok.size() >= kMtpPendingPairs &&
                    !qwen4exp_mtp_catch_up(backend_, weights_, *caches_[(size_t)id], pending, 0))
                    return fail("qwen4exp MTP catch-up failed");
            }
        }
    }
    logits.resize(forward_segments.size());
    if (!pending_prefills.empty()) {
        struct PreparedPrefill {
            size_t seg_idx = 0;
            size_t pending_idx = 0;
            int slot = -1;
            bool captured = false;
            bool use_mtp = false;
            bool solo_only = false;
            Qwen4ExpInputs inputs;
        };
        std::vector<PreparedPrefill> prepared(pending_prefills.size());
        for (size_t p = 0; p < pending_prefills.size(); ++p) {
            PendingPrefill & pending = pending_prefills[p];
            const size_t seg_idx = pending.segment;
            const auto & segment = forward_segments[seg_idx];
            const int id = pending.slot;
            Qwen4ExpCache & cache = *segment.cache;
            RecallState & rs = recall_state_[(size_t)id];
            const BatchSlot & seq = slots_.slot(id);
            if (rs.tail_pos >= 0 && segment.pos0 == rs.tail_pos && !rs.tail_snap.buf) {
                if (save_qwen4exp_snapshot(backend_, store_, cache, rs.tail_snap)) {
                    rs.tail_mtp = mtp_[(size_t)id].pending;
                    rs.tail_mtp_live = mtp_[(size_t)id].live;
                } else {
                    rs.tail_pos = -1;
                    rs.tail_stage = Q4TailStage::SnapFailed;
                }
            }
            const bool in_tail = rs.recall && !rs.hook && segment.pos0 >= seq.prompt_len - recall_.queries;
            if (in_tail && q4_recall_run_breaks(segment.n_tokens, segment.pos0 + segment.n_tokens, seq.prompt_len))
                cache.recall_q_n = 0;
            const bool captured = in_tail && segment.n_tokens > 1;
            PreparedPrefill & prep = prepared[p];
            prep.seg_idx = seg_idx;
            prep.pending_idx = p;
            prep.slot = id;
            prep.captured = captured;
            prep.inputs = prompt_inputs(id, segment);
            if (mtp_[(size_t)id].live) {
                if (segment.pos0 > 0 && cache.mtp_prev_pos != segment.pos0 - 1) {
                    mtp_[(size_t)id].live = false;
                    slot_live_mtp_valid_[(size_t)id] = false;
                    mtp_[(size_t)id].pending.h.clear();
                } else if (segment.n_tokens == 1) {
                    prep.solo_only = true;
                } else {
                    prep.use_mtp = true;
                }
            }
            if (!prep.inputs.ok || (captured && cache.recall_q.empty()) ||
                (id < (int)slot_images_.size() && slot_images_[(size_t)id].payload) ||
                cache.rope.active()) {
                prep.solo_only = true;
            }
        }

        auto run_solo_prefill = [&](const PreparedPrefill & prep) {
            const auto & segment = forward_segments[prep.seg_idx];
            PendingPrefill & pending = pending_prefills[prep.pending_idx];
            Qwen4ExpCache & cache = *segment.cache;
            cache.recall_capture = prep.captured;
            const bool ok = mtp_[(size_t)prep.slot].live
                ? mtp_prefill(prep.slot, segment.tokens, segment.n_tokens, segment.pos0,
                              logits[prep.seg_idx], &prep.inputs)
                : qwen4exp_forward(backend_, weights_, cache, segment.tokens,
                                   segment.n_tokens, segment.pos0, logits[prep.seg_idx],
                                   nullptr, false, false, &prep.inputs).ok;
            cache.recall_capture = false;
            if (!ok || logits[prep.seg_idx].size() != (size_t)weights_.n_vocab) {
                cache.cur_pos = segment.pos0;
                pending.failed = true;
                pending.complete = false;
                pending.error = !ok ? "qwen4exp solo prefill forward failed"
                                    : "qwen4exp forward returned malformed logits";
                return;
            }
            if (prep.captured) {
                if (cache.recall_q_n == 0) cache.recall_q_pos0 = segment.pos0;
                cache.recall_q_n += segment.n_tokens;
            }
        };

        // Pack eligible multi-slot prefill segments into balanced waves so
        // dense projections and MoE routed experts are read once per group
        // instead of once per sequence.
        std::vector<size_t> packable;
        std::vector<size_t> solo_list;
        packable.reserve(prepared.size());
        for (size_t p = 0; p < prepared.size(); ++p) {
            if (prepared[p].solo_only) solo_list.push_back(p);
            else packable.push_back(p);
        }
        std::stable_sort(packable.begin(), packable.end(), [&](size_t a, size_t b) {
            return forward_segments[prepared[a].seg_idx].n_tokens >
                   forward_segments[prepared[b].seg_idx].n_tokens;
        });

        const bool expert_offload = weights_.experts_offloaded();
        const int max_group_tokens = std::max(prefill_granule_, 1);
        const int max_wave_tokens = expert_offload ? 2 * max_group_tokens : max_group_tokens;

        auto fits_in_wave = [&](const std::vector<size_t> & wave, size_t cand) -> bool {
            if (wave.empty()) return true;
            if ((int)wave.size() + 1 > kQwen4ExpMaxBatchedSlots) return false;
            const Qwen4ExpCache * c0 = forward_segments[prepared[wave[0]].seg_idx].cache;
            const Qwen4ExpCache * cc = forward_segments[prepared[cand].seg_idx].cache;
            if (c0->remote_layers != cc->remote_layers) return false;
            int total = forward_segments[prepared[cand].seg_idx].n_tokens;
            for (size_t idx : wave) total += forward_segments[prepared[idx].seg_idx].n_tokens;
            if (total > max_wave_tokens) return false;
            if (!expert_offload) return true;
            // Verify balanced 2-group bin packing keeps each pipeline group <= prefill_granule_.
            std::vector<int> lens;
            lens.reserve(wave.size() + 1);
            for (size_t idx : wave) lens.push_back(forward_segments[prepared[idx].seg_idx].n_tokens);
            lens.push_back(forward_segments[prepared[cand].seg_idx].n_tokens);
            std::sort(lens.begin(), lens.end(), std::greater<int>());
            int b0 = 0, b1 = 0;
            for (int len : lens) {
                if (b0 <= b1) b0 += len; else b1 += len;
            }
            return std::max(b0, b1) <= max_group_tokens;
        };

        std::vector<std::vector<size_t>> waves;
        for (size_t idx : packable) {
            bool placed = false;
            for (auto & wave : waves) {
                if (fits_in_wave(wave, idx)) {
                    wave.push_back(idx);
                    placed = true;
                    break;
                }
            }
            if (!placed) waves.push_back({idx});
        }

        for (const auto & wave : waves) {
            if (wave.size() < 2) {
                run_solo_prefill(prepared[wave[0]]);
                continue;
            }
            std::vector<Qwen4ExpPrefillRequest> reqs(wave.size());
            bool any_mtp = false;
            for (size_t k = 0; k < wave.size(); ++k) {
                const PreparedPrefill & prep = prepared[wave[k]];
                const auto & segment = forward_segments[prep.seg_idx];
                const PendingPrefill & pending = pending_prefills[prep.pending_idx];
                reqs[k].cache = segment.cache;
                reqs[k].tokens = segment.tokens;
                reqs[k].n_tokens = segment.n_tokens;
                reqs[k].pos0 = segment.pos0;
                reqs[k].inputs = &prep.inputs;
                reqs[k].mtp_prefill = prep.use_mtp;
                reqs[k].need_logits = pending.complete;
                reqs[k].recall_capture = prep.captured;
                any_mtp = any_mtp || prep.use_mtp;
            }
            std::vector<std::vector<float>> wave_logits;
            std::vector<std::vector<float>> wave_hidden;
            bool packed_mutated = false;
            const bool packed_ok = qwen4exp_prefill_batched(
                backend_, weights_, reqs.data(), (int)reqs.size(), wave_logits,
                any_mtp ? &wave_hidden : nullptr, &packed_mutated);
            if (!packed_ok || wave_logits.size() != wave.size()) {
                if (!packed_mutated) {
                    for (size_t idx : wave) run_solo_prefill(prepared[idx]);
                } else {
                    for (size_t idx : wave) {
                        const PreparedPrefill & prep = prepared[idx];
                        PendingPrefill & pending = pending_prefills[prep.pending_idx];
                        slot_live_tokens_[(size_t)prep.slot].clear();
                        slot_live_has_images_[(size_t)prep.slot] = false;
                        slot_live_mtp_valid_[(size_t)prep.slot] = false;
                        reset_qwen4exp_state(backend_, *forward_segments[prep.seg_idx].cache);
                        pending.failed = true;
                        pending.complete = false;
                        pending.error = "qwen4exp packed prefill failed after state mutation";
                    }
                }
                continue;
            }
            for (size_t k = 0; k < wave.size(); ++k) {
                const PreparedPrefill & prep = prepared[wave[k]];
                const auto & segment = forward_segments[prep.seg_idx];
                PendingPrefill & pending = pending_prefills[prep.pending_idx];
                Qwen4ExpCache & cache = *segment.cache;
                logits[prep.seg_idx] = std::move(wave_logits[k]);
                if (pending.complete && logits[prep.seg_idx].size() != (size_t)weights_.n_vocab) {
                    pending.failed = true;
                    pending.complete = false;
                    pending.error = "qwen4exp packed prefill returned malformed logits";
                    continue;
                }
                if (prep.use_mtp) {
                    MtpState & m = mtp_[(size_t)prep.slot];
                    m.pending.tok.clear();
                    m.pending.h.swap(wave_hidden[k]);
                    m.pending.pos = segment.pos0 + segment.n_tokens - 1;
                }
                if (prep.captured) {
                    if (cache.recall_q_n == 0) cache.recall_q_pos0 = segment.pos0;
                    cache.recall_q_n += segment.n_tokens;
                }
            }
        }
        for (size_t idx : solo_list) run_solo_prefill(prepared[idx]);
    }
    staged_rollback.commit();
    // All preceding decode/prefill forward calls synchronized via compute_and_queue_reads().
    for (size_t i = 0; i < plan.decode.size(); ++i) {
        const Qwen4ExpForwardSegment & segment = forward_segments[i];
        segment.cache->cur_pos = segment.pos0 + segment.n_tokens;
    }
    for (const PendingPrefill & pending : pending_prefills) {
        if (pending.failed) continue;
        const Qwen4ExpForwardSegment & segment = forward_segments[pending.segment];
        segment.cache->cur_pos = segment.pos0 + segment.n_tokens;
    }

    result.decode.reserve(plan.decode.size());
    for (size_t i = 0; i < plan.decode.size(); ++i) {
        const int slot_id = plan.decode[i].slot;
        BatchSlot & slot = slots_.slot(slot_id);
        slots_.commit_step(slot_id);
        maybe_mid_decode_recall(slot_id, 1);
        DecodeOutput output;
        output.slot = slot_id;
        const std::vector<float> & row = logits[decode_rows[i]];
        output.token = slot.sampler.needs_logit_processing()
            ? sample_logits(row.data(), weights_.n_vocab, slot.sampler,
                            slot.sample_history, slot.rng)
            : !greedy.empty() ? greedy[i]
            : (int32_t)(std::max_element(row.begin(), row.end()) - row.begin());
        result.decode.push_back(std::move(output));
    }
    for (const PendingPrefill & pending : pending_prefills) {
        PrefillOutput output;
        output.slot = pending.slot;
        if (pending.failed) {
            slots_.slot(pending.slot).pending_capture = {};
            slots_.rollback_prefill(pending.slot, pending.count);
            slot_live_tokens_[(size_t)pending.slot].clear();
            slot_live_has_images_[(size_t)pending.slot] = false;
            slot_live_mtp_valid_[(size_t)pending.slot] = false;
            reset_qwen4exp_state(backend_, *caches_[(size_t)pending.slot]);
            clear_lookahead(pending.slot);
            clear_recall(pending.slot);
            output.status = PrefillOutput::Status::failed;
            output.error = pending.error;
            result.prefills.push_back(std::move(output));
            continue;
        }
        auto maybe_capture = [&] {
            const PrefixCaptureTicket capture = slots_.slot(pending.slot).pending_capture;
            if (capture.valid() &&
                slots_.slot(pending.slot).cur_pos == capture.checkpoint.tokens) {
                output.prefix_store = capture_prefix(pending.slot, capture);
                slots_.slot(pending.slot).pending_capture = {};
            }
        };
        if (!pending.complete) {
            maybe_capture();
        } else {
            BatchSlot & slot = slots_.slot(pending.slot);
            RecallState & rs = recall_state_[(size_t)pending.slot];
            Qwen4ExpCache & cache = *caches_[(size_t)pending.slot];
            if (rs.recall && !rs.hook) {
                const int replay_from = rs.tail_snap.buf ? rs.tail_pos : -1;
                qwen4exp_run_indexer_recall(backend_, weights_, cache, recall_.mode, rs.hook, replay_from, &rs.scores);
                if (rs.tail_snap.buf) {
                    if (rs.hook.has_value()) {
                        const bool restored = restore_qwen4exp_snapshot(
                            backend_, rs.tail_snap, cache, nullptr, false, /*refill_pager=*/false);
                        free_qwen4exp_snapshot(rs.tail_snap);
                        rs.tail_stage = restored ? Q4TailStage::Rewound : Q4TailStage::RewindFailed;
                        if (!restored) {
                            if (rs.tail_armed) {
                                const int pool_tokens = cache.kvflash ? cache.kvflash->pool_tokens() : 0;
                                std::fprintf(stderr, "[q4-tail] slot=%d %s status=no-replay recalled=%d (prompt=%d restored=%d pool=%d tail=%d)\n",
                                             pending.slot, q4_tail_outcome(rs.tail_path, rs.tail_stage),
                                             (int)rs.hook.has_value(), slot.prompt_len, rs.restored_pos, pool_tokens, recall_.tail);
                            }
                            slots_.slot(pending.slot).pending_capture = {};
                            slots_.rollback_prefill(pending.slot, pending.count);
                            slot_live_tokens_[(size_t)pending.slot].clear();
                            slot_live_has_images_[(size_t)pending.slot] = false;
                            slot_live_mtp_valid_[(size_t)pending.slot] = false;
                            reset_qwen4exp_state(backend_, cache);
                            clear_lookahead(pending.slot);
                            clear_recall(pending.slot);
                            output.status = PrefillOutput::Status::failed;
                            output.error = "qwen4exp recall tail snapshot restore failed";
                            result.prefills.push_back(std::move(output));
                            continue;
                        }
                        if (restored) {
                            mtp_[(size_t)pending.slot].pending = rs.tail_mtp;
                            mtp_[(size_t)pending.slot].live = rs.tail_mtp_live;
                            cache.recall_q_n = 0;
                            clear_lookahead(pending.slot);
                            bool replay_failed = false;
                            for (int p = rs.tail_pos; p < slot.prompt_len;) {
                                const int chunk_n = std::min(prefill_granule_, slot.prompt_len - p);
                                Qwen4ExpInputs replay_in = qwen4exp_prepare_inputs(
                                    weights_, slot.sample_history.data() + p, chunk_n, cache.ple_prev);
                                if (!replay_in.ok) {
                                    output.error = "qwen4exp recall tail input prepare failed";
                                    replay_failed = true;
                                    break;
                                }
                                if (pending.slot < (int)slot_images_.size() &&
                                    slot_images_[(size_t)pending.slot].payload) {
                                    slot_images_[(size_t)pending.slot].rows.overwrite(
                                        replay_in.emb.data(), p, chunk_n, weights_.n_embd);
                                }
                                cache.pool_prompt_dense = true;
                                const bool ok = mtp_[(size_t)pending.slot].live
                                    ? mtp_prefill(pending.slot, slot.sample_history.data() + p, chunk_n, p,
                                                  logits[pending.segment], &replay_in)
                                    : qwen4exp_forward(backend_, weights_, cache, slot.sample_history.data() + p, chunk_n, p,
                                                       logits[pending.segment], nullptr, false, false, &replay_in).ok;
                                cache.pool_prompt_dense = false;
                                if (!ok || logits[pending.segment].size() != (size_t)weights_.n_vocab) {
                                    output.error = "qwen4exp recall tail replay failed";
                                    replay_failed = true;
                                    break;
                                }
                                p += chunk_n;
                                cache.cur_pos = p;
                            }
                            if (replay_failed) {
                                slots_.slot(pending.slot).pending_capture = {};
                                slots_.rollback_prefill(pending.slot, pending.count);
                                slot_live_tokens_[(size_t)pending.slot].clear();
                                slot_live_has_images_[(size_t)pending.slot] = false;
                                slot_live_mtp_valid_[(size_t)pending.slot] = false;
                                reset_qwen4exp_state(backend_, cache);
                                clear_lookahead(pending.slot);
                                clear_recall(pending.slot);
                                output.status = PrefillOutput::Status::failed;
                                result.prefills.push_back(std::move(output));
                                continue;
                            }
                            ggml_backend_synchronize(backend_);
                        }
                    } else {
                        rs.tail_stage = Q4TailStage::NothingRecalled;
                        free_qwen4exp_snapshot(rs.tail_snap);
                    }
                }
            }
            if (rs.tail_armed) {
                const int pool_tokens = cache.kvflash ? cache.kvflash->pool_tokens() : 0;
                const char * status = rs.tail_stage == Q4TailStage::RewindFailed ? "no-replay" : "ok";
                std::fprintf(stderr, "[q4-tail] slot=%d %s status=%s recalled=%d (prompt=%d restored=%d pool=%d tail=%d)\n",
                             pending.slot, q4_tail_outcome(rs.tail_path, rs.tail_stage), status,
                             (int)rs.hook.has_value(), slot.prompt_len, rs.restored_pos, pool_tokens, recall_.tail);
            }
            maybe_capture();
            output.status = PrefillOutput::Status::completed;
            const std::vector<float> & row = logits[pending.segment];
            output.token = slot.sampler.needs_logit_processing()
                ? sample_logits(row.data(), weights_.n_vocab,
                                slot.sampler, slot.sample_history, slot.rng)
                : (int32_t)(std::max_element(row.begin(), row.end()) - row.begin());
            slots_.commit_prefill(pending.slot);
            cache.decode_recall_n = 0;
            cache.decode_recall_pos0 = slot.prompt_len;
        }
        result.prefills.push_back(std::move(output));
    }
    if (rate_plain) {
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - plain_t0).count();
        spec_arbiter_.record((int)plan.decode.size(), false, (double)plan.decode.size(), s);
        ++batched_.plain_steps;
    }
    return result;
}

void Qwen4ExpBatchEngine::retire(int slot) {
    if (slot < 0 || slot >= slot_count()) return;
    MtpState & m = mtp_[(size_t)slot];
    const bool was_mtp_live = m.live;
    if (m.context > 0) {
        if (m.drafts > 0) {
            std::fprintf(stderr,
                "[qwen4exp-mtp] slot=%d drafts=%lld accepted=%lld rate=%.3f tokens_per_step=%.3f "
                "decode=%.2f tok/s mtp_steps=%lld live=%d step_ms=%.1f draft_ms=%.1f verify_ms=%.1f "
                "verify_builds=%llu batched_builds=%llu batched_replays=%llu lookup_rounds=%lld lookup_drafts=%lld "
                "lookup_accepted=%lld\n",
                slot, m.drafts, m.accepted, (double)m.accepted / (double)m.drafts,
                m.steps > 0 ? (double)m.tokens / (double)m.steps : 0.0,
                m.decode_s > 0.0 ? (double)m.tokens / m.decode_s : 0.0, m.steps, (int)m.live,
                1e3 * m.decode_s / (double)m.steps, 1e3 * m.draft_s / (double)m.steps,
                1e3 * m.verify_s / (double)m.steps, (unsigned long long)m.verify_builds,
                (unsigned long long)decode_workspace_.builds, (unsigned long long)decode_workspace_.replays,
                m.lookup_rounds, m.lookup_drafts, m.lookup_accepted);
        }
        if (slot == mtp_slot_ && verify_width_ == 0) mtp_costs_->store(*mtp_width_, m.context);
        if (m.vocab_owner != 0 && weights_.mtp_vocab_dyn.owner_id == m.vocab_owner) {
            qwen4exp_mtp_vocab_restore_canonical(backend_, weights_);
        }
        m = MtpState{};
    }
    clear_lookahead(slot);   // its next chunk is not coming: cancel/drop lookahead for this slot
    // The batched steps' summary once no other request is left: one line per busy stretch.
    bool last = true;
    for (int s = 0; s < slot_count(); ++s) last = last && (s == slot || !slots_.is_active(s));
    if (last && batched_.steps > 0) {
        uint64_t verify_builds_total = 0, verify_replays_total = 0;
        for (const auto & ws : verify_workspaces_) {
            verify_builds_total += ws.builds;
            verify_replays_total += ws.replays;
        }
        std::fprintf(stderr,
            "[qwen4exp-mtp] batched verify steps=%lld slots=%.2f tokens_per_step=%.2f step_ms=%.1f draft_ms=%.1f "
            "verify_ms=%.1f builds=%llu replays=%llu ws_cache=%zu plain_steps=%lld\n",
            batched_.steps, (double)batched_.slots / (double)batched_.steps,
            (double)batched_.tokens / (double)batched_.steps, 1e3 * batched_.step_s / (double)batched_.steps,
            1e3 * batched_.draft_s / (double)batched_.steps, 1e3 * batched_.verify_s / (double)batched_.steps,
            (unsigned long long)verify_builds_total, (unsigned long long)verify_replays_total,
            verify_workspaces_.size(), batched_.plain_steps);
        const auto & rates = spec_arbiter_.rates();
        for (int k = 2; k < (int)rates.size(); ++k) {
            const auto & r = rates[(size_t)k];
            if (r.steps == 0) continue;
            std::fprintf(stderr, "[qwen4exp-mtp] %d at once: verify %.1f tok/s (%lld steps), plain %.1f tok/s (%lld)\n",
                k, r.verify_s > 0 ? r.verify_tokens / r.verify_s : 0.0, r.verify_steps,
                r.plain_s > 0 ? r.plain_tokens / r.plain_s : 0.0, r.plain_steps);
        }
    }
    if (last) batched_ = {};
    if (slots_.is_active(slot)) {
        Qwen4ExpCache & cache = *caches_[(size_t)slot];
        const bool has_images =
            (slot < (int)slot_images_.size() && slot_images_[(size_t)slot].payload != nullptr) ||
            cache.rope.active() || cache.rope.has_images();
        if (!has_images && !cache.kvflash && cache.cur_pos > 0) {
            const auto & hist = slots_.slot(slot).sample_history;
            if ((size_t)cache.cur_pos <= hist.size()) {
                slot_live_tokens_[(size_t)slot].assign(
                    hist.begin(), hist.begin() + static_cast<std::ptrdiff_t>(cache.cur_pos));
                slot_live_mtp_valid_[(size_t)slot] =
                    was_mtp_live && cache.mtp_k != nullptr && cache.mtp_prev_pos >= 0;
            } else {
                slot_live_tokens_[(size_t)slot].clear();
                slot_live_mtp_valid_[(size_t)slot] = false;
            }
        } else {
            slot_live_tokens_[(size_t)slot].clear();
            slot_live_mtp_valid_[(size_t)slot] = false;
        }
        slot_live_has_images_[(size_t)slot] = has_images;
        slot_last_used_seq_[(size_t)slot] = ++slot_use_seq_;
    }
    clear_recall(slot);
    clear_slot_images(slot);
    if (slots_.is_active(slot)) slots_.retire(slot);
    prefill_cuts_[(size_t)slot].clear();
}

} // namespace luce::common
