#include "common/batching/batch_slot_manager.h"

#include <algorithm>
#include <cstdio>
#include <new>

namespace luce::common {

int select_idle_slot(const IdleSlotCandidate * candidates,
                     int count,
                     const std::vector<int32_t> & prompt,
                     int restore_tokens) {
    if (!candidates || count <= 0) return -1;

    const bool can_reuse =
        restore_tokens > 0 && static_cast<size_t>(restore_tokens) < prompt.size();
    const size_t restore_len = can_reuse ? static_cast<size_t>(restore_tokens) : 0;

    int best_exact = -1;
    uint64_t best_exact_seq = 0;
    int best_kv = -1;
    size_t best_kv_lcp = 0;
    uint64_t best_kv_seq = 0;
    int first_empty = -1;
    int best_lru = -1;
    uint64_t best_lru_seq = 0;

    for (int i = 0; i < count; ++i) {
        const IdleSlotCandidate & cand = candidates[i];
        if (cand.occupied) continue;

        const bool is_empty = !cand.committed_tokens || cand.committed_tokens->empty();
        if (is_empty) {
            if (first_empty < 0) first_empty = i;
        } else if (can_reuse) {
            const std::vector<int32_t> & tok = *cand.committed_tokens;
            const size_t max_lcp = std::min(prompt.size() - 1, tok.size());
            size_t lcp = 0;
            while (lcp < max_lcp && tok[lcp] == prompt[lcp]) {
                ++lcp;
            }
            if (tok.size() == restore_len && lcp == tok.size()) {
                if (best_exact < 0 || cand.last_used_seq < best_exact_seq) {
                    best_exact = i;
                    best_exact_seq = cand.last_used_seq;
                }
            } else if (lcp >= restore_len) {
                if (best_kv < 0 || lcp > best_kv_lcp ||
                    (lcp == best_kv_lcp && cand.last_used_seq < best_kv_seq)) {
                    best_kv = i;
                    best_kv_lcp = lcp;
                    best_kv_seq = cand.last_used_seq;
                }
            }
        }

        if (best_lru < 0 || cand.last_used_seq < best_lru_seq) {
            best_lru = i;
            best_lru_seq = cand.last_used_seq;
        }
    }

    if (best_exact >= 0) return best_exact;
    if (best_kv >= 0) return best_kv;
    if (first_empty >= 0) return first_empty;
    return best_lru;
}

BatchSlotManager::BatchSlotManager(PagedKvPool & pool, int max_ctx)
    : owned_kv_(std::make_unique<PoolSlotKv>(pool)), pool_(&pool), kv_(*owned_kv_), max_ctx_(max_ctx) {
    slots_.assign(pool.max_sequences(), BatchSlot{});
    topups_.reserve(slots_.size());
}

BatchSlotManager::BatchSlotManager(SlotKv & kv, int max_ctx)
    : pool_(nullptr), kv_(kv), max_ctx_(max_ctx) {
    slots_.assign(kv.max_sequences(), BatchSlot{});
    topups_.reserve(slots_.size());
}

BatchSlotManager::~BatchSlotManager() {
    for (int slot = 0; slot < static_cast<int>(slots_.size()); ++slot) {
        retire(slot);
    }
}

int BatchSlotManager::decoding_count() const {
    int n = 0;
    for (const BatchSlot & s : slots_) {
        n += s.decoding() ? 1 : 0;
    }
    return n;
}

uint32_t BatchSlotManager::decode_headroom_capacity(int logical_tokens) const {
    const uint64_t cap = max_resident_tokens_ > 0
        ? static_cast<uint64_t>(std::min(max_ctx_, max_resident_tokens_))
        : static_cast<uint64_t>(max_ctx_);
    const uint64_t extended =
        static_cast<uint64_t>(std::max(0, logical_tokens)) +
        kv_.block_size();
    return static_cast<uint32_t>(std::min<uint64_t>(cap, extended));
}

bool BatchSlotManager::capacity_fits_pool(uint32_t token_capacity) const {
    const uint64_t blocks = token_capacity == 0 ? 0 :
        1 + (static_cast<uint64_t>(token_capacity) - 1) /
                kv_.block_size();
    return blocks <= kv_.physical_block_count();
}

PagedKvStatus BatchSlotManager::protect_decode_headroom() {
    topups_.clear();
    uint64_t total_additional = 0;
    const uint64_t block_size = kv_.block_size();
    for (const BatchSlot & slot : slots_) {
        if (!slot.decoding()) continue;
        const uint32_t capacity = decode_headroom_capacity(slot.cur_pos);
        if (!capacity_fits_pool(capacity)) continue;

        uint32_t owned_blocks = 0;
        const PagedKvStatus status =
            kv_.owned_block_count(slot.handle, owned_blocks);
        if (status != PagedKvStatus::Ok) return status;
        const uint64_t target_blocks = capacity == 0 ? 0 :
            1 + (static_cast<uint64_t>(capacity) - 1) / block_size;
        if (target_blocks <= owned_blocks) continue;
        const uint32_t additional =
            static_cast<uint32_t>(target_blocks - owned_blocks);
        total_additional += additional;
        topups_.push_back({slot.handle, capacity});
    }

    // Preflight the whole cohort before moving a block, so a failed admission
    // attempt cannot protect only whichever decoder happened to be visited
    // first.
    if (total_additional > kv_.free_block_count()) {
        return PagedKvStatus::BlocksExhausted;
    }
    for (const TopUp & topup : topups_) {
        const PagedKvStatus status =
            kv_.reserve_capacity(topup.handle, topup.token_capacity);
        if (status != PagedKvStatus::Ok) return status;
    }
    return PagedKvStatus::Ok;
}

bool BatchSlotManager::is_active(int slot) const {
    return slot >= 0 && slot < (int)slots_.size() &&
           slots_[(size_t)slot].active();
}

bool BatchSlotManager::is_prefilling(int slot) const {
    return is_active(slot) && slots_[(size_t)slot].prefilling();
}

bool BatchSlotManager::has_prefill_prompt_at_least(int tokens) const {
    if (tokens <= 0) return true;
    return std::any_of(slots_.begin(), slots_.end(),
        [tokens](const BatchSlot & slot) {
            return slot.prefilling() && slot.prompt_len >= tokens;
        });
}

BatchEngine::AdmitResult BatchSlotManager::admit(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, uint32_t pre_shared_blocks,
        int preferred_slot) {
    using AdmitStatus = BatchEngine::AdmitResult::Status;
    BatchEngine::AdmitResult r;
    // Parked requests already own a response and must resume before new
    // admissions may consume the blocks released by their peers.
    if (std::any_of(slots_.begin(), slots_.end(),
                    [](const BatchSlot & s) { return s.parked(); })) {
        r.status = AdmitStatus::busy;
        r.error = "parked requests have priority on KV capacity";
        return r;
    }
    if (prompt.empty()) {
        r.error = "empty prompt";
        return r;
    }
    if (prompt.size() > static_cast<size_t>(max_ctx_)) {
        r.status = AdmitStatus::capacity_exceeded;
        r.error = "prompt exceeds max_ctx";
        return r;
    }
    const int prompt_len = static_cast<int>(prompt.size());
    const int resident_prompt_len = max_resident_tokens_ > 0
        ? std::min(prompt_len, max_resident_tokens_) : prompt_len;

    // A prompt larger than the whole pool can NEVER be admitted; waiting
    // for other sequences to drain would stall the queue forever and then
    // fail anyway. Hard-fail it up front instead of reporting busy.
    const uint64_t pool_capacity =
        (uint64_t)kv_.physical_block_count() * kv_.block_size();
    if ((uint64_t)resident_prompt_len > pool_capacity) {
        r.status = AdmitStatus::capacity_exceeded;
        r.error = "prompt needs " + std::to_string(prompt_len) +
                  " KV tokens but the pool holds " +
                  std::to_string(pool_capacity) +
                  "; raise --kv-pool-tokens or shorten the prompt";
        return r;
    }

    int slot = -1;
    if (preferred_slot >= 0 && preferred_slot < (int)slots_.size() &&
        !slots_[(size_t)preferred_slot].active()) {
        slot = preferred_slot;
    } else {
        for (int i = 0; i < (int)slots_.size(); i++) {
            if (!slots_[(size_t)i].active()) { slot = i; break; }
        }
    }
    if (slot < 0) {
        r.status = AdmitStatus::busy;
        r.error = "all decode slots are busy";
        return r;
    }

    // A newly freed block belongs to any older decoder missing its rolling
    // next-page reserve before it can belong to this admission.
    const PagedKvStatus headroom_status = protect_decode_headroom();
    if (headroom_status != PagedKvStatus::Ok) {
        r.status = headroom_status == PagedKvStatus::BlocksExhausted
            ? AdmitStatus::busy : AdmitStatus::failed;
        r.error = r.status == AdmitStatus::busy
            ? "existing decoders need the available KV headroom"
            : paged_kv_status_string(headroom_status);
        return r;
    }

    PagedKvSequenceHandle handle;
    uint32_t reservation_capacity =
        decode_headroom_capacity(resident_prompt_len);
    if (!capacity_fits_pool(reservation_capacity)) {
        // The prompt itself fits, but this physical pool can never hold its
        // following page. Preserve useful prompt-only behavior and report
        // decode exhaustion later if the sequence reaches that boundary.
        reservation_capacity = static_cast<uint32_t>(resident_prompt_len);
    }
    const uint32_t max_pre_shared =
        static_cast<uint32_t>(resident_prompt_len) / kv_.block_size();
    const uint32_t discount_blocks = std::min(pre_shared_blocks, max_pre_shared);
    uint32_t acquire_capacity = reservation_capacity;
    if (discount_blocks > 0) {
        const uint32_t total_blocks = reservation_capacity == 0 ? 0 :
            1 + (reservation_capacity - 1) / kv_.block_size();
        const uint32_t private_blocks =
            total_blocks > discount_blocks ? total_blocks - discount_blocks : 0;
        acquire_capacity = private_blocks * kv_.block_size();
    }
    const PagedKvStatus status = kv_.acquire_reserved(
        request_id, acquire_capacity, handle);
    if (status != PagedKvStatus::Ok) {
        r.status = status == PagedKvStatus::SequenceSlotsExhausted ||
                           status == PagedKvStatus::BlocksExhausted
            ? AdmitStatus::busy : AdmitStatus::failed;
        r.error = status == PagedKvStatus::BlocksExhausted
            ? "not enough unreserved KV blocks for the prompt and decode headroom"
            : paged_kv_status_string(status);
        return r;
    }

    BatchSlot & s = slots_[(size_t)slot];
    s.phase = BatchSlotPhase::prefill;
    s.handle = handle;
    s.cur_pos = 0;
    s.original_prompt_len = prompt_len;
    s.prompt_len = prompt_len;
    s.sampler = sampler;
    s.sample_history.assign(prompt.begin(), prompt.end());
    // Same predicate the engine uses to pick CPU sampling over GPU argmax:
    // a seed only means anything when the sampler actually draws. Without
    // one, each request gets its own stream, as on the single-lane path.
    // Greedy slots never draw, so skip the entropy syscall and MT19937 init.
    if (sampler.needs_logit_processing()) {
        s.rng.seed(request_rng_seed(sampler));
    }

    r.status = AdmitStatus::admitted;
    r.slot = slot;
    return r;
}

bool BatchSlotManager::append_prefill_into(
        int slot, int n_tokens,
        std::vector<int64_t> & out_rows,
        std::vector<int32_t> & out_new_blocks,
        int & out_first_new_block) {
    out_rows.clear();
    out_new_blocks.clear();
    out_first_new_block = -1;
    if (!is_prefilling(slot) || n_tokens < 1) return false;

    BatchSlot & s = slots_[(size_t)slot];
    if (s.cur_pos > s.prompt_len ||
        n_tokens > s.prompt_len - s.cur_pos) {
        return false;
    }

    if (pool_) {
        const PagedKvStatus status = pool_->append_rows_into(
            s.handle, static_cast<uint32_t>(n_tokens),
            out_rows, out_new_blocks, out_first_new_block,
            static_cast<uint32_t>(s.cur_pos));
        if (status != PagedKvStatus::Ok) {
            if (status == PagedKvStatus::BlocksExhausted) {
                std::fprintf(stderr,
                    "[parallel] reserved prefill capacity missing for slot %d\n",
                    slot);
            }
            return false;
        }
    } else {
        PagedKvAppendResult app = kv_.append(s.handle, static_cast<uint32_t>(n_tokens));
        if (!app) {
            // Admission reserved the whole prompt. Treat exhaustion here as a
            // broken invariant, not a retryable condition: retrying a batch of
            // all-prefill slots without any decoder able to retire would livelock.
            if (app.status == PagedKvStatus::BlocksExhausted) {
                std::fprintf(stderr,
                    "[parallel] reserved prefill capacity missing for slot %d\n",
                    slot);
            }
            return false;
        }

        out_rows.reserve(app.write_slots.size());
        const uint32_t bsz = kv_.block_size();
        for (const PagedKvWriteSlot & write : app.write_slots) {
            out_rows.push_back(static_cast<int64_t>(write.physical_token_index));
            if (write.block_offset == 0) {
                if (out_first_new_block < 0) {
                    out_first_new_block =
                        static_cast<int>(write.logical_position / bsz);
                }
                out_new_blocks.push_back(static_cast<int32_t>(write.physical_block));
            }
        }
    }
    s.cur_pos += n_tokens;
    return true;
}

BatchSlotManager::PrefillChunk BatchSlotManager::append_prefill(
        int slot, int n_tokens) {
    PrefillChunk out;
    out.ok = append_prefill_into(
        slot, n_tokens, out.rows, out.new_blocks, out.first_new_block);
    return out;
}

bool BatchSlotManager::rollback_prefill(int slot, int n_tokens) {
    if (!is_prefilling(slot) || n_tokens < 1) return false;
    BatchSlot & s = slots_[(size_t)slot];
    if (n_tokens > s.cur_pos) return false;
    const PagedKvStatus status =
        kv_.rollback_append(s.handle, static_cast<uint32_t>(n_tokens));
    if (status != PagedKvStatus::Ok) {
        std::fprintf(stderr,
            "[parallel] slot %d prefill rollback failed: %s\n",
            slot, paged_kv_status_string(status));
        return false;
    }
    s.cur_pos -= n_tokens;
    return true;
}

bool BatchSlotManager::push_prefill_token(int slot, int32_t token) {
    if (!is_prefilling(slot) || token < 0) return false;
    BatchSlot & s = slots_[(size_t)slot];
    if (s.cur_pos != s.prompt_len || s.prompt_len >= max_ctx_) return false;
    s.sample_history.push_back(token);
    ++s.prompt_len;
    return true;
}

void BatchSlotManager::pop_prefill_token(int slot) {
    if (!is_prefilling(slot)) return;
    BatchSlot & s = slots_[(size_t)slot];
    if (s.prompt_len > s.original_prompt_len &&
        s.sample_history.size() == static_cast<size_t>(s.prompt_len)) {
        s.sample_history.pop_back();
        --s.prompt_len;
    }
}
BatchSlotManager::PrefillChunk BatchSlotManager::seed_restored_prefix(
        int slot, int restored_tokens) {
    if (!is_prefilling(slot) || slots_[(size_t)slot].cur_pos != 0 ||
        restored_tokens <= 0 ||
        restored_tokens >= slots_[(size_t)slot].prompt_len) {
        return {};
    }
    return append_prefill(slot, restored_tokens);
}

BatchSlotManager::PrefillChunk BatchSlotManager::seed_shared_prefix(
        int slot, const uint32_t * shared_blocks, uint32_t shared_block_count,
        int restored_tokens) {
    PrefillChunk out;
    if (!is_prefilling(slot) || slots_[(size_t)slot].cur_pos != 0 ||
        restored_tokens <= 0 ||
        restored_tokens >= slots_[(size_t)slot].prompt_len) {
        return out;
    }
    BatchSlot & s = slots_[(size_t)slot];
    if (kv_.seed_shared_prefix(s.handle, shared_blocks, shared_block_count,
                               static_cast<uint32_t>(restored_tokens)) != PagedKvStatus::Ok) {
        return out;
    }
    PagedKvSequenceSnapshot snap;
    if (kv_.sequence(s.handle, snap) != PagedKvStatus::Ok) {
        return out;
    }
    out.first_new_block = 0;
    out.new_blocks.reserve(snap.block_table.size());
    for (uint32_t b : snap.block_table) {
        out.new_blocks.push_back(static_cast<int32_t>(b));
    }
    s.cur_pos = restored_tokens;
    out.ok = true;
    return out;
}

void BatchSlotManager::commit_prefill(int slot) {
    if (!is_prefilling(slot)) return;
    BatchSlot & s = slots_[(size_t)slot];
    if (s.cur_pos != s.prompt_len) return;
    s.phase = BatchSlotPhase::decode;
}

bool BatchSlotManager::append_tokens_into(
        int slot, const int32_t * fed_tokens, int n_tokens, StepAppend & out) {
    out.ok = false;
    out.busy = false;
    out.physical_row = -1;
    out.physical_rows.clear();
    out.count = 0;
    out.position = -1;
    out.new_block = -1;
    out.new_block_index = -1;
    out.new_blocks.clear();
    out.first_new_block = -1;

    if (!is_active(slot) || !slots_[(size_t)slot].decoding() ||
        !fed_tokens || n_tokens < 1) return false;
    BatchSlot & s = slots_[(size_t)slot];
    if (!s.staged_tokens.empty() || s.cur_pos > max_ctx_ ||
        n_tokens > max_ctx_ - s.cur_pos) {
        return false;
    }
    if (pool_) {
        const PagedKvStatus status = pool_->append_rows_into(
            s.handle, static_cast<uint32_t>(n_tokens),
            out.physical_rows, out.new_blocks, out.first_new_block,
            static_cast<uint32_t>(s.cur_pos));
        if (status != PagedKvStatus::Ok ||
            out.physical_rows.size() != static_cast<size_t>(n_tokens)) {
            out.busy = status == PagedKvStatus::BlocksExhausted;
            out.physical_rows.clear();
            out.new_blocks.clear();
            out.first_new_block = -1;
            return false;
        }
    } else {
        PagedKvAppendResult app = kv_.append(
            s.handle, static_cast<uint32_t>(n_tokens));
        if (!app || app.token_count != static_cast<uint32_t>(n_tokens)) {
            out.busy = app.status == PagedKvStatus::BlocksExhausted;
            return false;
        }
        if (app.write_slots.size() != static_cast<size_t>(n_tokens) ||
            app.write_slots.front().logical_position !=
                static_cast<uint32_t>(s.cur_pos) ||
            app.write_slots.back().logical_position !=
                static_cast<uint32_t>(s.cur_pos + n_tokens - 1)) {
            const PagedKvStatus rollback =
                kv_.rollback_append(s.handle, static_cast<uint32_t>(n_tokens));
            if (rollback != PagedKvStatus::Ok) {
                std::fprintf(stderr,
                    "[parallel] slot %d failed to roll back invalid append: %s\n",
                    slot, paged_kv_status_string(rollback));
            }
            return false;
        }

        out.physical_rows.reserve(app.write_slots.size());
        const uint32_t bsz = kv_.block_size();
        for (const PagedKvWriteSlot & write : app.write_slots) {
            out.physical_rows.push_back(
                static_cast<int64_t>(write.physical_token_index));
            if (write.block_offset == 0) {
                if (out.first_new_block < 0) {
                    out.first_new_block = static_cast<int>(
                        write.logical_position / bsz);
                }
                out.new_blocks.push_back(
                    static_cast<int32_t>(write.physical_block));
            }
        }
    }
    s.staged_tokens.assign(fed_tokens, fed_tokens + n_tokens);
    out.ok = true;
    out.count = n_tokens;
    out.physical_row = out.physical_rows.front();
    out.position = s.cur_pos;
    if (!out.new_blocks.empty()) {
        out.new_block = out.new_blocks.front();
        out.new_block_index = out.first_new_block;
    }
    return true;
}

BatchSlotManager::StepAppend BatchSlotManager::append_tokens(
        int slot, const int32_t * fed_tokens, int n_tokens) {
    StepAppend out;
    append_tokens_into(slot, fed_tokens, n_tokens, out);
    return out;
}

BatchSlotManager::StepAppend BatchSlotManager::append_token(
        int slot, int32_t fed_token) {
    StepAppend out;
    if (!is_active(slot) || !slots_[(size_t)slot].decoding()) return out;
    BatchSlot & s = slots_[(size_t)slot];
    if (!s.staged_tokens.empty() || s.cur_pos < 0 || s.cur_pos >= max_ctx_) {
        return out;
    }
    // Single-token fast path: endpoint-only append avoids allocating
    // write_slots, physical_rows, and new_blocks on every decode step.
    PagedKvAppendResult app = kv_.append(
        s.handle, 1u, /*only_first_last_slots=*/true);
    if (!app || app.token_count != 1u) {
        out.busy = app.status == PagedKvStatus::BlocksExhausted;
        return out;
    }
    if (app.first.logical_position != static_cast<uint32_t>(s.cur_pos)) {
        const PagedKvStatus rollback = kv_.rollback_append(s.handle, 1u);
        if (rollback != PagedKvStatus::Ok) {
            std::fprintf(stderr,
                "[parallel] slot %d failed to roll back invalid append: %s\n",
                slot, paged_kv_status_string(rollback));
        }
        return out;
    }
    s.staged_tokens.assign(1, fed_token);
    out.ok = true;
    out.count = 1;
    out.physical_row = static_cast<int64_t>(app.first.physical_token_index);
    out.position = s.cur_pos;
    if (app.first.block_offset == 0) {
        out.first_new_block = static_cast<int>(
            app.first.logical_position / kv_.block_size());
        out.new_block = static_cast<int32_t>(app.first.physical_block);
        out.new_block_index = out.first_new_block;
    }
    return out;
}

void BatchSlotManager::commit_step(int slot) {
    if (!is_active(slot)) return;
    BatchSlot & s = slots_[(size_t)slot];
    if (s.staged_tokens.empty()) return;
    s.sample_history.insert(
        s.sample_history.end(), s.staged_tokens.begin(),
        s.staged_tokens.end());
    s.cur_pos += static_cast<int>(s.staged_tokens.size());
    s.staged_tokens.clear();
}

bool BatchSlotManager::commit_step_prefix(int slot, int n_keep) {
    if (!is_active(slot)) return false;
    BatchSlot & s = slots_[(size_t)slot];
    const int staged = static_cast<int>(s.staged_tokens.size());
    if (staged <= 0 || n_keep < 1 || n_keep > staged) return false;
    const int drop = staged - n_keep;
    if (drop > 0) {
        const PagedKvStatus status =
            kv_.rollback_append(s.handle, static_cast<uint32_t>(drop));
        if (status != PagedKvStatus::Ok) {
            std::fprintf(stderr,
                "[parallel] slot %d staged prefix rollback failed (drop=%d): %s\n",
                slot, drop, paged_kv_status_string(status));
            return false;
        }
    }
    s.sample_history.insert(
        s.sample_history.end(), s.staged_tokens.begin(),
        s.staged_tokens.begin() + n_keep);
    s.cur_pos += n_keep;
    s.staged_tokens.clear();
    return true;
}

bool BatchSlotManager::rollback_step(int slot) {
    if (!is_active(slot)) return false;
    BatchSlot & s = slots_[(size_t)slot];
    if (s.staged_tokens.empty()) return false;
    const PagedKvStatus status = kv_.rollback_append(
        s.handle, static_cast<uint32_t>(s.staged_tokens.size()));
    if (status != PagedKvStatus::Ok) {
        std::fprintf(stderr,
            "[parallel] slot %d staged append rollback failed: %s\n",
            slot, paged_kv_status_string(status));
        return false;
    }
    s.staged_tokens.clear();
    return true;
}

bool BatchSlotManager::reserve_decode(const std::vector<int> & growth) {
    if (growth.size() != slots_.size()) return false;
    uint64_t additional = 0;
    for (size_t i = 0; i < slots_.size(); ++i) {
        const BatchSlot & s = slots_[i];
        const int tokens = growth[i];
        if (!s.decoding()) {
            if (tokens != 0) return false;
            continue;
        }
        if (tokens < 1 || !s.staged_tokens.empty() ||
            tokens > max_ctx_ - s.cur_pos) return false;
        uint32_t owned = 0;
        if (kv_.owned_block_count(s.handle, owned) != PagedKvStatus::Ok) return false;
        const uint64_t cap = max_resident_tokens_ > 0
            ? static_cast<uint64_t>(std::min(max_ctx_, max_resident_tokens_))
            : static_cast<uint64_t>(max_ctx_);
        const uint64_t extent = std::min<uint64_t>(
            static_cast<uint64_t>(s.cur_pos) + tokens, cap);
        const uint64_t needed = (extent + kv_.block_size() - 1) / kv_.block_size();
        if (needed > owned) additional += needed - owned;
    }
    if (additional > kv_.free_block_count()) return false;
    for (size_t i = 0; i < slots_.size(); ++i) {
        const BatchSlot & s = slots_[i];
        const uint64_t cap = max_resident_tokens_ > 0
            ? static_cast<uint64_t>(std::min(max_ctx_, max_resident_tokens_))
            : static_cast<uint64_t>(max_ctx_);
        const uint32_t res_cap = static_cast<uint32_t>(std::min<uint64_t>(
            static_cast<uint64_t>(s.cur_pos) + growth[i], cap));
        if (growth[i] && kv_.reserve_capacity(s.handle, res_cap) != PagedKvStatus::Ok) {
            return false; // preflight makes a capacity failure impossible
        }
    }
    return true;
}

bool BatchSlotManager::detach_kv(int slot) {
    if (!is_active(slot)) return false;
    BatchSlot & s = slots_[(size_t)slot];
    if (s.parked() || !s.staged_tokens.empty()) return false;
    if (kv_.clear(s.handle) != PagedKvStatus::Ok) return false;
    s.phase = BatchSlotPhase::suspended;
    return true;
}

uint32_t BatchSlotManager::resume_token_capacity(const BatchSlot & s) const {
    const int cap = max_resident_tokens_ > 0
        ? std::min(max_ctx_, max_resident_tokens_) : max_ctx_;
    const int eff_prompt = std::min(s.prompt_len, cap);
    if (s.recomputing()) {
        const uint32_t headroom = decode_headroom_capacity(eff_prompt);
        return capacity_fits_pool(headroom) ? headroom
                                            : (uint32_t)eff_prompt;
    }
    return static_cast<uint32_t>(
        std::max(eff_prompt, std::min(cap, s.cur_pos + 1)));
}

bool BatchSlotManager::attach_kv(int slot) {
    if (!is_active(slot)) return false;
    BatchSlot & s = slots_[(size_t)slot];
    if (!s.suspended()) return false;
    const uint32_t capacity = resume_token_capacity(s);
    try {
        if (kv_.reserve_capacity(s.handle, capacity) != PagedKvStatus::Ok) return false;
        if (!kv_.append(s.handle, static_cast<uint32_t>(s.cur_pos), true)) {
            kv_.clear(s.handle);
            return false;
        }
    } catch (const std::bad_alloc &) {
        // Restoring uses append's endpoint-only form: its only allocation is
        // block-table growth before any rows move. Return staged reservations
        // as well if metadata allocation fails, retaining the RAM checkpoint.
        kv_.clear(s.handle);
        throw;
    }
    s.phase = s.cur_pos < s.prompt_len ? BatchSlotPhase::prefill : BatchSlotPhase::decode;
    return true;
}

bool BatchSlotManager::evict_for_recompute(int slot, int32_t pending_token) {
    if (!is_active(slot)) return false;
    BatchSlot & s = slots_[(size_t)slot];
    if (s.recomputing() || !s.staged_tokens.empty()) return false;
    // A request that cannot fit the pool even alone can never resume;
    // refusing the eviction lets the caller terminate it honestly.
    const int64_t history =
        (int64_t)s.sample_history.size() + (pending_token >= 0 ? 1 : 0);
    const int64_t required = max_resident_tokens_ > 0
        ? std::min<int64_t>(history, max_resident_tokens_)
        : history;
    if (history < 1 || history > max_ctx_ ||
        !capacity_fits_pool((uint32_t)required)) return false;
    if (!s.suspended() &&
        kv_.clear(s.handle) != PagedKvStatus::Ok) return false;
    try {
        if (pending_token >= 0) s.sample_history.push_back(pending_token);
    } catch (const std::bad_alloc &) {
        return false; // may be left detached; the caller must retire it
    }
    s.prompt_len = (int)s.sample_history.size();
    s.cur_pos = 0;
    s.phase = BatchSlotPhase::recompute;
    return true;
}

bool BatchSlotManager::resume_recompute(int slot) {
    if (!is_active(slot)) return false;
    BatchSlot & s = slots_[(size_t)slot];
    if (!s.recomputing()) return false;
    try {
        if (kv_.reserve_capacity(s.handle, resume_token_capacity(s)) !=
            PagedKvStatus::Ok) {
            return false;
        }
    } catch (const std::bad_alloc &) {
        return false; // stays parked; retried on a later pass
    }
    s.phase = BatchSlotPhase::prefill;
    return true;
}

bool BatchSlotManager::kv_restore_feasible(int slot) const {
    if (!is_active(slot)) return false;
    const BatchSlot & s = slots_[(size_t)slot];
    if (!s.parked()) return false;
    const uint64_t capacity = resume_token_capacity(s);
    const uint64_t needed = capacity == 0 ? 0 :
        1 + (capacity - 1) / kv_.block_size();
    uint64_t active_residents = 0;
    for (const BatchSlot & o : slots_) {
        active_residents += o.active() && !o.parked() ? 1 : 0;
    }
    // Restoring into a tight pool while peers are actively decoding (especially
    // with speculative bursts) would immediately re-trigger suspension. Keep
    // hysteresis headroom proportional to resident count and resumed footprint;
    // when alone (active_residents == 0), a single growth block suffices.
    uint64_t margin = 1;
    if (active_residents > 0) {
        const uint64_t cohort = active_residents + 1;
        margin = std::max<uint64_t>(
            2 * cohort,
            std::min<uint64_t>(needed / 8, 64 * cohort));
    }
    return needed + margin <=
        static_cast<uint64_t>(kv_.free_block_count()) +
        kv_.reclaimable_block_count();
}

BatchEngine::KvOffloadFootprint BatchSlotManager::kv_offload_footprint(int slot) const {
    if (!is_active(slot)) return {0, 0};
    const BatchSlot & s = slots_[(size_t)slot];
    if (s.parked()) return {0, 0};
    uint32_t owned = 0, exclusive = 0;
    if (kv_.owned_block_count(s.handle, owned) != PagedKvStatus::Ok ||
        kv_.exclusive_block_count(s.handle, exclusive) != PagedKvStatus::Ok) {
        return {};
    }
    const int64_t block = static_cast<int64_t>(kv_.block_size());
    return {
        static_cast<int64_t>(owned) * block,
        static_cast<int64_t>(exclusive) * block,
    };
}

void BatchSlotManager::retire(int slot) {
    if (slot < 0 || slot >= (int)slots_.size()) return;
    BatchSlot & s = slots_[(size_t)slot];
    if (!s.active()) return;
    const PagedKvStatus status = kv_.release(s.handle);
    if (status != PagedKvStatus::Ok && status != PagedKvStatus::StaleHandle) {
        std::fprintf(stderr, "[parallel] slot %d release failed: %s\n",
                     slot, paged_kv_status_string(status));
    }
    // The history buffer is kept for the slot's next request unless one long
    // conversation grew it past kMaxRetainedHistory tokens.
    constexpr size_t kMaxRetainedHistory = 65536;
    std::vector<int32_t> history = std::move(s.sample_history);
    history.clear();
    if (history.capacity() > kMaxRetainedHistory) history = {};
    s = BatchSlot{};
    s.sample_history = std::move(history);
}


bool BatchSlotManager::rewind_to_prefill(int slot, int r_pos) {
    if (slot < 0 || slot >= (int)slots_.size()) return false;
    BatchSlot & s = slots_[(size_t)slot];
    if (!(s.decoding() || s.prefilling()) || r_pos < 0 || r_pos > s.original_prompt_len) return false;
    s.cur_pos = r_pos;
    s.prompt_len = s.original_prompt_len;
    if ((int)s.sample_history.size() > s.original_prompt_len) {
        s.sample_history.resize((size_t)s.original_prompt_len);
    }
    s.staged_tokens.clear();
    s.phase = BatchSlotPhase::prefill;
    return true;
}


bool BatchSlotManager::seed_evicted_prefix(
        int slot, int restored_tokens,
        const std::vector<uint8_t> & resident_mask,
        std::vector<uint32_t> & out_block_table) {
    if (!is_prefilling(slot) || slots_[(size_t)slot].cur_pos != 0 ||
        restored_tokens <= 0 || restored_tokens >= slots_[(size_t)slot].prompt_len) {
        return false;
    }
    BatchSlot & s = slots_[(size_t)slot];
    if (kv_.seed_evicted_prefix(s.handle, static_cast<uint32_t>(restored_tokens),
                                resident_mask, out_block_table) != PagedKvStatus::Ok) {
        return false;
    }
    s.cur_pos = restored_tokens;
    return true;
}

}  // namespace luce::common
