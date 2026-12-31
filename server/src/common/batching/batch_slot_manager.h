// BatchSlotManager — complete host-side state for each concurrent serving slot.
//
// Companion of PagedKvPool: the pool hands out sequence handles and physical
// blocks; this class owns everything else a slot needs between admission and
// retirement — the pool-handle lifecycle (including every error path), the
// admission arithmetic (context clamp, prompt reservation, and rolling decode
// headroom), on-demand block allocation, per-slot sampler/RNG/penalty-history
// state, and the position counters.
//
// It deliberately owns NO device state. Prefill/decode allocation returns
// physical rows and block-table deltas as plain vectors. Prompt, KV ownership,
// sampler, and progress live together here; the scheduler keeps
// only its coarse request phase.
//
// Not thread-safe; the single scheduler thread is the only caller.

#pragma once

#include "common/batching/prefix_store.h"
#include "common/batching/paged_kv_pool.h"
#include "common/batching/slot_kv.h"
#include "common/sampler.h"
#include "common/batching/batch_engine.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace luce::common {

enum class BatchSlotPhase {
    free,
    prefill,
    decode,
    suspended, // slot state retained; paged KV is held by the engine in RAM
    recompute, // like suspended, but no checkpoint: resume re-prefills history
};

struct IdleSlotCandidate {
    bool occupied = false;
    const std::vector<int32_t> * committed_tokens = nullptr;
    uint64_t last_used_seq = 0;
};

int select_idle_slot(const IdleSlotCandidate * candidates,
                     int count,
                     const std::vector<int32_t> & prompt,
                     int restore_tokens = 0);

struct BatchSlot {
    BatchSlotPhase phase = BatchSlotPhase::free;
    PagedKvSequenceHandle handle;
    // The original prompt boundary stays fixed for generation accounting.
    // prompt_len is the prefill endpoint and grows when history is replayed.
    int original_prompt_len = 0;
    int prompt_len = 0;
    int cur_pos = 0;
    SamplerCfg sampler;
    // Capture armed by the engine at admission; consumed at the matching
    // prefill boundary. Cleared on retire.
    PrefixCaptureTicket pending_capture;
    std::mt19937_64 rng{0x9E3779B97F4A7C15ull};
    // Penalty history is recorded as fed rather than sampled: the scheduler
    // may override a sample before the model consumes it.
    std::vector<int32_t> sample_history;
    // Decode rows reserved by the current target graph. They become durable
    // only after the graph and any speculative promotion succeed.
    std::vector<int32_t> staged_tokens;

    int generated_tokens() const {
        return sample_history.size() > (size_t)original_prompt_len
            ? (int)(sample_history.size() - (size_t)original_prompt_len)
            : 0;
    }

    struct PenaltyHistoryView {
        const int32_t * data = nullptr;
        size_t size = 0;
    };

    // Zero-copy view of the penalty history window (valid while sample_history
    // is not mutated).
    PenaltyHistoryView penalty_history_view() const {
        const int gen = generated_tokens();
        const int keep = std::max(0, std::min(gen, sampler.rep_window));
        return {
            keep > 0 ? sample_history.data() + (sample_history.size() - (size_t)keep) : nullptr,
            (size_t)keep,
        };
    }

    // Fill a caller-owned vector with the penalty history window, reusing its
    // capacity across steps.
    void copy_penalty_history(std::vector<int32_t> & out) const {
        const PenaltyHistoryView v = penalty_history_view();
        if (v.size == 0) {
            out.clear();
        } else {
            out.assign(v.data, v.data + v.size);
        }
    }

    // What the sampler's penalties read: the tokens generated for this
    // request (the prompt excluded, as on the single-lane path and in the
    // OpenAI meaning of presence/frequency penalties), cut to the sampler's
    // rep_window, which the sampler would apply anyway.
    std::vector<int32_t> penalty_history() const {
        const PenaltyHistoryView v = penalty_history_view();
        return v.size > 0
            ? std::vector<int32_t>(v.data, v.data + v.size)
            : std::vector<int32_t>{};
    }

    bool active() const { return phase != BatchSlotPhase::free; }
    bool prefilling() const { return phase == BatchSlotPhase::prefill; }
    bool decoding() const { return phase == BatchSlotPhase::decode; }
    bool suspended() const { return phase == BatchSlotPhase::suspended; }
    bool recomputing() const { return phase == BatchSlotPhase::recompute; }
    // Parked out of the paged pool, checkpointed or not. Parked slots are
    // excluded from batch work and block new admissions identically.
    bool parked() const { return suspended() || recomputing(); }
};

class BatchSlotManager {
public:
    // `max_ctx` is the per-sequence logical bound; slot count comes from the
    // pool's max_sequences. The pool must outlive the manager.
    BatchSlotManager(PagedKvPool & pool, int max_ctx);
    // Any allocator behind the SlotKv interface; it must outlive the manager.
    BatchSlotManager(SlotKv & kv, int max_ctx);
    ~BatchSlotManager();

    BatchSlotManager(const BatchSlotManager &) = delete;
    BatchSlotManager & operator=(const BatchSlotManager &) = delete;

    // Claim a free slot and atomically reserve all K/V blocks needed by the
    // known prompt plus its next logical decode page when that page can exist
    // in both max_ctx and the physical pool. Existing decoders are topped up
    // first, so a younger admission cannot steal their next-page headroom.
    // Prompts larger than the whole pool hard-fail; temporary capacity pressure
    // reports busy. Seeds sampling from sampler.seed, including zero. Greedy
    // slots never draw, so their RNG state is intentionally unspecified.
    // When `pre_shared_blocks > 0`, the caller will immediately bind that many
    // already-pinned shared full prefix blocks via seed_shared_prefix(), so
    // admission reserves only the remaining private blocks.
    BatchEngine::AdmitResult admit(uint64_t request_id,
                                 const std::vector<int32_t> & prompt,
                                 const SamplerCfg & sampler,
                                 uint32_t pre_shared_blocks = 0,
                                 int preferred_slot = -1);

    struct PrefillChunk {
        bool ok = false;
        std::vector<int64_t> rows;
        // Delta to patch into the slot's device block-table column.
        std::vector<int32_t> new_blocks;
        int first_new_block = -1;
    };

    // Append `n_tokens` more prompt rows for a prefilling slot. Physical block
    // ids come from the slot's admission reservation, so any append within the
    // admitted prompt is guaranteed not to wait on another sequence.
    PrefillChunk append_prefill(int slot, int n_tokens);

    // Zero-alloc variant writing directly into caller-owned scratch vectors.
    bool append_prefill_into(int slot, int n_tokens,
                             std::vector<int64_t> & out_rows,
                             std::vector<int32_t> & out_new_blocks,
                             int & out_first_new_block);

    // Rewind the most recent `n_tokens` prefill rows on a prefilling slot
    // after a failed forward, keeping the rewound pages reserved on the slot.
    bool rollback_prefill(int slot, int n_tokens);

    // Extend a prefilling slot's pending history by one generated preamble
    // token (e.g. KVFlash Mode 5 Think-then-Rewind-to-R) so append_prefill(1)
    // can commit it while the slot remains in prefill phase.
    bool push_prefill_token(int slot, int32_t token);
    void pop_prefill_token(int slot);
    // Record a finished prefill and expose the slot to decode.
    // Materialize a copied checkpoint into this request's freshly-reserved
    // physical pages. Valid only before ordinary prefill has advanced. The
    // returned rows and block-table delta are the destinations into which the
    // engine scatters the checkpoint's logical K/V rows. The slot remains in
    // prefill so the uncached suffix can continue normally.
    PrefillChunk seed_restored_prefix(int slot, int restored_tokens);

    // Zero-copy prefix restore: bind `shared_blocks[0..shared_block_count-1]`
    // directly into the slot's page table and allocate a private partial tail
    // block if `restored_tokens % block_size != 0`.
    PrefillChunk seed_shared_prefix(int slot, const uint32_t * shared_blocks,
                                    uint32_t shared_block_count,
                                    int restored_tokens);

    void commit_prefill(int slot);

    struct StepAppend {
        bool ok = false;
        bool busy = false;    // no physical block available right now
        int64_t physical_row = -1;
        std::vector<int64_t> physical_rows;
        int count = 0;
        int position = -1;   // logical position the fed token is written at
        int32_t new_block = -1;
        int new_block_index = -1;
        std::vector<int32_t> new_blocks;
        int first_new_block = -1;
    };

    StepAppend append_tokens(int slot, const int32_t * fed_tokens,
                             int n_tokens);
    bool append_tokens_into(int slot, const int32_t * fed_tokens,
                            int n_tokens, StepAppend & out);

    // Allocate decode cache rows and stage the fed tokens. Both history and
    // cur_pos wait for commit_step().
    StepAppend append_token(int slot, int32_t fed_token);

    // The batched step's compute succeeded: cur_pos += staged_tokens.size().
    void commit_step(int slot);

    // Commit only the leading `n_keep` staged decode tokens (1 <= n_keep <=
    // staged_tokens.size()), rolling back the rejected trailing tokens from
    // the paged KV pool.
    bool commit_step_prefix(int slot, int n_keep);

    bool rollback_step(int slot);

    // A step's appends, undone unless committed: a step that fails before its
    // compute leaves every slot as it was (StepResult::state_clean).
    class StagedAppends {
    public:
        StagedAppends(BatchSlotManager & slots, size_t decode, size_t prefills)
            : slots_(slots), decode_(owned_decode_), prefill_(owned_prefill_) {
            decode_.reserve(decode);
            prefill_.reserve(prefills);
        }
        StagedAppends(BatchSlotManager & slots,
                      std::vector<int> & decode_scratch,
                      std::vector<std::pair<int, int>> & prefill_scratch,
                      size_t decode, size_t prefills)
            : slots_(slots), decode_(decode_scratch), prefill_(prefill_scratch) {
            decode_.clear();
            prefill_.clear();
            decode_.reserve(decode);
            prefill_.reserve(prefills);
        }
        StagedAppends(const StagedAppends &) = delete;
        StagedAppends & operator=(const StagedAppends &) = delete;
        ~StagedAppends() {
            if (committed_) return;
            for (auto it = prefill_.rbegin(); it != prefill_.rend(); ++it) {
                slots_.rollback_prefill(it->first, it->second);
            }
            for (auto it = decode_.rbegin(); it != decode_.rend(); ++it) slots_.rollback_step(*it);
        }
        void decode(int slot) { decode_.push_back(slot); }
        void prefill(int slot, int n_tokens) { prefill_.emplace_back(slot, n_tokens); }
        void commit() { committed_ = true; }

    private:
        BatchSlotManager & slots_;
        std::vector<int> owned_decode_;
        std::vector<std::pair<int, int>> owned_prefill_;
        std::vector<int> & decode_;
        std::vector<std::pair<int, int>> & prefill_;
        bool committed_ = false;
    };

    // Tokens per slot for one decode step (zero for non-decoders). Preflight
    // the entire cohort before reserving anything; excludes parked slots.
    bool reserve_decode(const std::vector<int> & growth);

    // Engine copies the KV bytes before detach, and restores them after
    // attach, on the same worker thread. All other slot state stays in place.
    bool detach_kv(int slot);
    bool attach_kv(int slot);

    // Eviction without a checkpoint: release the slot's paged KV, fold the
    // scheduler-held pending token into sample_history, and park the slot in
    // the recompute phase. The folded history becomes the resume prompt, so
    // nothing emitted to the client is dropped. False leaves the slot
    // unchanged except possibly detached — the caller must retire it.
    bool evict_for_recompute(int slot, int32_t pending_token);
    // Reserve the folded history and re-enter the slot as an ordinary chunked
    // prefill, which rebuilds paged KV and slot-local model state together.
    // False means insufficient pool capacity; the slot stays parked.
    bool resume_recompute(int slot);
    // True when the parked slot's resume reservation fits free pool blocks
    // with hysteresis headroom for active residents — the scheduler's
    // early-resume probe ahead of a full drain.
    bool kv_restore_feasible(int slot) const;
    // Physical KV footprint (total vs. exclusive reclaimable tokens) for
    // shared-block-aware offload victim selection.
    BatchEngine::KvOffloadFootprint kv_offload_footprint(int slot) const;

    // Release the slot's blocks and clear its state. Safe on inactive slots
    // and after a failed admission/prefill.
    void retire(int slot);

    int slot_count() const { return (int)slots_.size(); }
    int max_context() const { return max_ctx_; }
    void set_max_resident_tokens(int tokens) { max_resident_tokens_ = std::max(0, tokens); }
    int max_resident_tokens() const { return max_resident_tokens_; }
    // Rewind a decoding slot back to prefill at `r_pos` (used by KVFlash Think-Rewind).
    // Caller must truncate KV residency / pool blocks to `r_pos` first.
    bool rewind_to_prefill(int slot, int r_pos);

    // Seed a newly admitted prefilling slot to `restored_tokens` with only the
    // blocks marked in `resident_mask` allocated in GPU VRAM.
    bool seed_evicted_prefix(int slot, int restored_tokens,
                             const std::vector<uint8_t> & resident_mask,
                             std::vector<uint32_t> & out_block_table);
    // Free counts the blocks neither appended nor reserved by any slot, plus
    // those only cached prefix pins hold (dropped on demand); a parked slot
    // holds none until it resumes.
    BatchEngine::KvPoolTokens kv_pool_tokens() const {
        const int64_t block = (int64_t)kv_.block_size();
        return {(int64_t)kv_.physical_block_count() * block,
                (int64_t)(kv_.free_block_count() + kv_.reclaimable_block_count()) * block};
    }
    int decoding_count() const;
    bool is_active(int slot) const;
    bool is_prefilling(int slot) const;
    bool has_prefill_prompt_at_least(int tokens) const;
    BatchSlot & slot(int i) { return slots_[(size_t)i]; }
    const BatchSlot & slot(int i) const { return slots_[(size_t)i]; }

private:
    // Logical extent whose block count includes the sequence's current pages
    // plus one future page, capped at max_ctx.
    uint32_t decode_headroom_capacity(int logical_tokens) const;
    bool capacity_fits_pool(uint32_t token_capacity) const;
    // Token capacity attach/resume must reserve for a parked slot.
    uint32_t resume_token_capacity(const BatchSlot & slot) const;

    // Atomically preflight and top up every decoding slot as one cohort before
    // a younger sequence may reserve capacity.
    PagedKvStatus protect_decode_headroom();

    struct TopUp {
        PagedKvSequenceHandle handle;
        uint32_t token_capacity = 0;
    };

    std::unique_ptr<SlotKv> owned_kv_;   // set by the PagedKvPool & constructor
    PagedKvPool * pool_ = nullptr;       // non-null when constructed from PagedKvPool
    SlotKv & kv_;
    int max_ctx_ = 0;
    int max_resident_tokens_ = 0;
    std::vector<BatchSlot> slots_;
    std::vector<TopUp> topups_;
};

}  // namespace luce::common
