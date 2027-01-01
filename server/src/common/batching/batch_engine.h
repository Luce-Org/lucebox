// BatchEngine — concurrent serving over decode slots (iteration-level
// scheduling), the boundary between the HTTP scheduler and a backend that can
// hold several live sequences at once.
//
// A backend qualifies when it can keep several independent sequences in a
// paged KV cache and execute a batched decode step. Any additional
// per-sequence model state is owned by the concrete engine, not by this
// interface. admit() claims a slot and queues its prompt without compute.
// Each step() then advances a scheduler-selected cohort of prompt slices
// alongside the complete live decode batch. Once a prefill completes, the
// scheduler advances that slot one token per step(), feeding each sampled
// token back as the next step's input — which is what lets it override a token
// (thinking-budget force-close) before it is committed to the cache.
//
// The split of duties is deliberate and is the reason this interface exists
// apart from ModelBackend:
//   scheduler   policy — who gets admitted, when a slot stops, what reaches
//               the client, how a slow reader is handled
//   engine      mechanism — KV blocks, backend-owned per-sequence state, the
//               batched forward, sampling
// Nothing above this interface knows about block tables, and nothing below it
// knows about sockets.
//
// Threading contract: every call comes from ONE thread — the same one that
// calls ModelBackend::generate() — so implementations need no locking.
//
// ── Adding a backend ────────────────────────────────────────────────────
// Implement this interface next to the model;
// qwen35/batching/qwen35_batch_engine.* is the worked example. Return it
// from ModelBackend::batch_engine(). Nothing else in the server changes:
// scheduler_loop() takes over the worker thread
// as soon as batch_engine() returns non-null.
//
// Reuse only genuinely model-neutral pieces such as PagedKvPool. Prompt and
// slot lifecycle state belongs beside the backend that interprets it; a new
// engine supplies that host record together with its device-side prefill,
// batched forward, and metadata uploads.
//
// What must never reach this interface, or anything above it: block tables,
// graph shapes, and per-sequence model state (recurrent/SSM/conv tensors,
// cache layout). A model that seems to need BatchEngine widened to serve
// concurrently is the signal that the split has slipped — the model-specific
// part belongs inside the engine, not in the contract.
//
// test/batch_engine_contract.h drives an engine through exactly the call
// sequence the scheduler makes and returns the violations it finds; run a new
// engine through it before wiring it up.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "common/image_prompt.h"
#include "common/sampler.h"
#include "prefix_store.h"

namespace luce::common {

// Model-neutral prefill planning for continuous batching. The scheduler owns
// arrival order and fairness; the engine advertises the useful work envelope
// and lowers the selected slices into its model-specific graph.
struct PrefillCandidate {
    int slot = -1;
    uint64_t order = 0;
};

struct PrefillSlice {
    int slot = -1;
    int max_tokens = 0;
    // Maximum generated tokens the engine may buffer/commit internally (e.g.
    // TF-Rewind preamble) before handing back to the scheduler without risking
    // a ThinkingBudget substitution or grammar divergence. -1 = unbounded.
    int max_tr_gen_tokens = -1;
};

struct StepPlanLimits {
    int max_prefill_sequences = 1;
    int max_prefill_tokens_per_sequence = 512;
    int max_prefill_tokens_total = 512;
    int prefill_allocation_quantum = 512;
    // While requests decode, the share of wall time a long prompt may take:
    // after each of its chunks, the decoding requests step alone for the
    // rest. 1: a prompt chunk rides every step.
    double prefill_time_share = 1.0;
    // Prompt work is long when the prompts still prefilling bring more new
    // tokens together than this; 0: more than one step's chunk
    // (max_prefill_tokens_per_sequence).
    int time_share_prompt_tokens = 0;
};

// Select the oldest eligible sequences, then distribute the step's token
// capacity in engine-owned quanta. Strict FIFO determines cohort membership;
// a rotating cursor prevents the oldest member from always winning a partial
// final round. Sorts `scratch_ordered` in place and populates `out_slices`
// without allocating once caller-owned vector capacities have warmed up.
inline void plan_prefill_slices_in_place(
        std::vector<PrefillCandidate> & scratch_ordered,
        const StepPlanLimits & limits,
        std::vector<PrefillSlice> & out_slices,
        size_t round_robin_start = 0) {
    out_slices.clear();
    if (scratch_ordered.empty() || limits.max_prefill_sequences <= 0 ||
        limits.max_prefill_tokens_per_sequence <= 0 ||
        limits.max_prefill_tokens_total <= 0 ||
        limits.prefill_allocation_quantum <= 0) {
        return;
    }

    // (order, slot) is a strict total order on PrefillCandidate{slot, order},
    // so std::sort produces identical output to std::stable_sort without
    // requesting a temporary merge buffer.
    std::sort(scratch_ordered.begin(), scratch_ordered.end(),
        [](const PrefillCandidate & a, const PrefillCandidate & b) {
            if (a.order != b.order) return a.order < b.order;
            return a.slot < b.slot;
        });

    const int selected = std::min(
        (int)scratch_ordered.size(), limits.max_prefill_sequences);
    const int64_t selected_capacity =
        (int64_t)selected * limits.max_prefill_tokens_per_sequence;
    int budget = (int)std::min<int64_t>(
        limits.max_prefill_tokens_total, selected_capacity);
    out_slices.reserve((size_t)selected);
    for (int i = 0; i < selected; ++i) {
        out_slices.push_back({scratch_ordered[(size_t)i].slot, 0});
    }

    while (budget > 0) {
        bool granted = false;
        for (size_t offset = 0; offset < out_slices.size(); ++offset) {
            const size_t idx =
                (round_robin_start + offset) % out_slices.size();
            PrefillSlice & slice = out_slices[idx];
            const int room =
                limits.max_prefill_tokens_per_sequence - slice.max_tokens;
            if (room <= 0) continue;
            const int grant = std::min({
                limits.prefill_allocation_quantum, room, budget});
            if (grant <= 0) continue;
            slice.max_tokens += grant;
            budget -= grant;
            granted = true;
            if (budget == 0) break;
        }
        if (!granted) break;
    }

    out_slices.erase(
        std::remove_if(out_slices.begin(), out_slices.end(),
            [](const PrefillSlice & slice) { return slice.max_tokens <= 0; }),
        out_slices.end());
}

inline void plan_prefill_slices_into(
        const std::vector<PrefillCandidate> & candidates,
        const StepPlanLimits & limits,
        std::vector<PrefillSlice> & slices,
        size_t round_robin_start = 0) {
    if (candidates.empty() || limits.max_prefill_sequences <= 0 ||
        limits.max_prefill_tokens_per_sequence <= 0 ||
        limits.max_prefill_tokens_total <= 0 ||
        limits.prefill_allocation_quantum <= 0) {
        slices.clear();
        return;
    }
    std::vector<PrefillCandidate> sorted(candidates.begin(), candidates.end());
    plan_prefill_slices_in_place(sorted, limits, slices, round_robin_start);
}

inline std::vector<PrefillSlice> plan_prefill_slices(
        const std::vector<PrefillCandidate> & candidates,
        const StepPlanLimits & limits,
        size_t round_robin_start = 0) {
    std::vector<PrefillSlice> slices;
    plan_prefill_slices_into(candidates, limits, slices, round_robin_start);
    return slices;
}

class BatchEngine {
public:
    virtual ~BatchEngine() = default;

    // Number of decode slots served concurrently. Fixed for the engine's
    // lifetime: the scheduler sizes its own per-slot array from this once and
    // then indexes it by the slot id admit() returns.
    virtual int slot_count() const = 0;
    // Per-sequence logical context bound. The scheduler owns generation
    // policy and clamps its output cap against this value after admission.
    virtual int max_context() const = 0;

    // The KV pool's capacity and the tokens no slot holds or has reserved,
    // published for a caller choosing an engine (GET /props "load"): a free
    // slot of a shared pool does not promise room for a long prompt. Both 0
    // when the engine keeps no pool.
    struct KvPoolTokens {
        int64_t total = 0;
        int64_t free = 0;
    };
    virtual KvPoolTokens kv_pool_tokens() const { return {}; }

    // Lightweight byte total of dynamic engine-owned allocations that can
    // change during ordinary step() calls (e.g. KVFlash live host chunks and
    // K2 device buffers). A change across step() triggers a /props -> memory
    // refresh in the scheduler.
    virtual uint64_t dynamic_memory_bytes() const { return 0; }

    struct AdmitResult {
        enum class Status {
            admitted,
            busy,
            capacity_exceeded, // prompt cannot fit even in an otherwise idle pool
            failed,
        };

        Status status = Status::failed;
        int slot = -1;
        std::string error;
        PrefixStoreAdmission prefix_store;
    };

    // Admit one request into a free slot and queue its prompt for chunked
    // prefill. No model compute is performed here. Implementations may reserve
    // persistent capacity atomically so that every admitted prompt can finish;
    // subsequent step() calls advance scheduler-selected prompt slices.
    //
    // `sampler` is the only source of truth for how the slot samples:
    // sampler.needs_logit_processing() selects CPU sampling over GPU argmax
    // AND decides whether sampler.seed is honoured. There is deliberately no
    // separate do_sample flag — a second copy of that one fact is something
    // an engine can disagree with, and the failure mode is silent (a seeded
    // request sampling nondeterministically, with no error anywhere).
    virtual AdmitResult admit(uint64_t request_id,
                              const std::vector<int32_t> & prompt,
                              const SamplerCfg & sampler) = 0;

    // Cold admission with the generation bound the scheduler has already
    // clamped (at most max_context - prompt + 1), for an engine that reserves
    // capacity for the whole request. `meta` carries the request's session
    // identity (empty when the client sent none). The default ignores both.
    // Image and prefix-store admissions carry neither.
    struct AdmitMeta { std::string sid, client; };
    virtual AdmitResult admit_bounded(uint64_t request_id,
                                      const std::vector<int32_t> & prompt,
                                      const SamplerCfg & sampler,
                                      int max_new_tokens,
                                      const AdmitMeta & meta = {}) {
        (void) max_new_tokens; (void) meta;
        return admit(request_id, prompt, sampler);
    }

    // Image requests. The engine keeps the payload with the slot for as long
    // as the slot lives, so a re-prefill after eviction sees the images again.
    // Engines without image support refuse; the server only routes images to
    // an engine that reports supports_images().
    virtual bool supports_images() const { return false; }
    virtual AdmitResult admit_images(uint64_t request_id,
                                     const std::vector<int32_t> & prompt,
                                     const SamplerCfg & sampler,
                                     const ImagePromptHandle & images,
                                     const PrefixStorePlan * prefix = nullptr) {
        (void) request_id; (void) prompt; (void) sampler; (void) images; (void) prefix;
        AdmitResult result;
        result.status = AdmitResult::Status::failed;
        result.error = "this engine does not serve image requests";
        return result;
    }

    // Optional prefix-checkpoint admission. Unsupported engines remain on
    // cold admission and never receive a plan from the scheduler.
    virtual bool supports_prefix_store() const { return false; }
    // True when the engine consumes cooperative KVFlash/PFlash score fields
    // in PrefixStorePlan (skip_mode5_drafter / pflash_chunk_scores) even if
    // prefix-cache checkpoints are disabled.
    virtual bool supports_coop_kvflash_scores() const { return false; }
    // Drain cache-slot indices whose backing checkpoints were asynchronously
    // dropped by the engine (e.g. a deferred L1 checkpoint that could not be
    // materialized when its live slot was overwritten or invalidated).
    virtual void drain_invalidated_prefix_slots(std::vector<int> & /*out_slots*/) {}
    // True when the engine accepts image-aware cache_key() token sequences in
    // scheduler prefix planning/capture/restore (RAM-only, no disk persistence)
    // instead of capping image requests at first_image_begin().
    virtual bool supports_image_prefix_keys() const { return false; }
    // True when checkpoint id N lives in the backend's snapshot slot N-1
    // (ModelBackend::snapshot_detach/snapshot_adopt reach it), which the
    // disk session cache needs.
    virtual bool prefix_store_in_backend_snapshots() const { return false; }
    // Conservative resident-byte estimate for one checkpoint. Returning zero
    // means the engine cannot safely participate in a configured byte budget.
    virtual size_t estimate_prefix_store_bytes(int) const { return 0; }
    // False when a resident checkpoint cannot be restored by this engine right
    // now (e.g. a dense over-pool snapshot under KVFlash without a chunk
    // archive), so KvCache::plan falls back to the next deepest usable hit.
    virtual bool prefix_checkpoint_restorable(PrefixStoreRef) const { return true; }
    virtual AdmitResult admit_with_prefix(
            uint64_t request_id,
            const std::vector<int32_t> & prompt,
            const SamplerCfg & sampler,
            const PrefixStorePlan &) {
        return admit(request_id, prompt, sampler);
    }

    // Release engine-owned payload without touching server policy metadata.
    virtual void discard_prefix_store(PrefixStoreRef) {}
    virtual bool arm_followup_capture(int /*slot*/, PrefixCaptureTicket /*ticket*/, int /*restored_tokens*/) { return false; }
    // Post-decode prefix capture: read the exact committed token history currently
    // held in `slot`'s live KV/recurrent state, and snapshot it before retire().
    virtual bool slot_committed_history(int /*slot*/, std::vector<int32_t> & /*out*/) const { return false; }
    // Committed prompt tokens during in-flight prefill (0 when unsupported or not safely capturable).
    virtual int slot_prefilled_tokens(int /*slot*/) const { return 0; }
    virtual PrefixStoreEvent capture_slot_prefix(int /*slot*/, PrefixCaptureTicket /*ticket*/) { return {}; }
    // State-only checkpoints. A checkpoint that a deeper one extends repeats
    // its attention rows: drop_prefix_kv() frees them and keeps what the
    // position alone determines, and a restore of it names the deeper
    // checkpoint in PrefixStorePlan::restore_kv. The estimate is the bytes
    // one holds; 0 when the engine takes none, and then drop_prefix_kv()
    // always fails and leaves the checkpoint whole.
    virtual size_t estimate_prefix_state_bytes(int) const { return 0; }
    virtual bool drop_prefix_kv(PrefixStoreRef) { return false; }

    struct StepInput {
        int     slot  = -1;
        int32_t token = -1;   // token to commit at this slot's next position
        // Scheduler-side hooks may replace the next token before it is fed
        // back. A speculative burst is unsafe while that authority is live.
        bool allow_speculation = true;
    };
    struct DecodeOutput {
        int     slot   = -1;
        // Final newly sampled token, pending until the scheduler feeds it
        // into the next step. Durable speculative children precede it.
        int32_t token  = -1;
        bool    failed = false;
        // Present when failed=true so the scheduler can report an honest
        // per-request error instead of silently truncating generation.
        std::string error;
        std::vector<int32_t> committed_tokens;
        // A speculative row's verifier positions this step, counted as the
        // engine's single-lane decode counts them for accept_rate: offered
        // (drafted) and accepted. The scheduler caps them by the request's
        // output budget and the tokens it took, as SpecAcceptanceStats
        // does. Both stay 0 when the row decoded one token without the
        // drafter.
        int spec_offered = 0;
        int spec_accepted = 0;
    };

    struct PrefillOutput {
        enum class Status {
            advanced,
            completed,
            failed,
        };

        int slot = -1;
        Status status = Status::advanced;
        // Present only for completed: the request's first sampled token,
        // pending until the scheduler feeds it into the next decode step.
        int32_t token = -1;
        // Present only for failed.
        std::string error;
        // A capture ending on this successfully-computed prefill boundary.
        // Capture failure does not fail generation: the scheduler invalidates
        // the reserved cache entry and continues the request cold.
        PrefixStoreEvent prefix_store;
        // Any durable preamble tokens already committed to the KV cache
        // (e.g. KVFlash Mode 5 Think-then-Rewind-to-R) preceding `token`.
        // Kept at the end so existing aggregate initializers stay valid.
        std::vector<int32_t> committed_tokens;
    };

    // One scheduler iteration owns both kinds of logical work. `decode` must
    // contain every currently decoding slot exactly once; `prefills` is the
    // bounded subset of pending prompt work selected by scheduler policy.
    // Device graph shapes, staging indices, cache blocks, and model state stay
    // behind the engine boundary.
    struct StepPlan {
        std::vector<StepInput>    decode;
        std::vector<PrefillSlice> prefills;
    };

    struct StepResult {
        std::vector<DecodeOutput>  decode;
        std::vector<PrefillOutput> prefills;
        // A non-empty error is fatal for the whole live cohort and carries
        // no usable row output. Validation
        // failures occur before mutation; a device/build/compute failure may
        // leave backend state partially advanced, so the caller must retire
        // every live sequence before invoking step() again — unless
        // `state_clean` is true, meaning the engine guarantees no live slot's
        // device or host state was mutated (e.g. pre-compute staging/graph
        // allocation failure cleanly rolled back), allowing the scheduler to
        // shed prefills and retry decode-only.
        std::string error;
        bool state_clean = false;

        bool ok() const { return error.empty(); }
    };

    // Useful per-step work envelope at the requested live decode width. The
    // scheduler fills this capacity and distributes it fairly; an engine may
    // advertise different sequence, per-sequence, and total-token limits for
    // idle, mixed, or larger decode buckets.
    virtual StepPlanLimits step_plan_limits(int decode_rows) const = 0;

    // A successful result returns one decode output for every decode input and
    // one explicit advanced/completed/failed result for every selected
    // prefill. Invalid plans return a fatal error without advancing state.
    // Runtime failures are terminal for the live cohort and may follow partial
    // backend mutation (exposing no consumable payload), unless
    // StepResult::state_clean is set to guarantee no live slot was mutated.
    virtual StepResult step(const StepPlan & plan) = 0;

    // Optional decode-growth protection. Reserve the whole next decode step
    // before any model computation or sampling. False means there is not
    // enough capacity; no partial reservation may be taken on that path.
    virtual bool reserve_decode(const StepPlan &) { return true; }

    // Maximum useful payload for up to slot_count()-1 suspended contexts.
    virtual size_t kv_offload_capacity() const { return 0; }

    struct KvOffloadState {
        bool parked = false;     // no paged KV, request state retained
        bool recompute = false;  // parked without a checkpoint; resume re-prefills
        size_t bytes = 0;        // checkpoint payload bytes (0 when recompute)
    };
    virtual KvOffloadState kv_offload_state(int) const { return {}; }

    // Physical KV pool footprint for victim ranking (offload and orphan
    // retirement): `total_tokens` counts all blocks held by the slot (including
    // shared prefix blocks); `reclaimable_tokens` counts only exclusive blocks
    // immediately returned to the free list if this slot is suspended, evicted,
    // or retired. Negative values mean the engine does not report per-slot
    // block sharing (fall back to admission order).
    struct KvOffloadFootprint {
        int64_t total_tokens = -1;
        int64_t reclaimable_tokens = -1;
    };
    virtual KvOffloadFootprint kv_offload_footprint(int) const { return {}; }

    // Suspend in place: retain the slot, sampler, recurrent/draft state and
    // request identity, but save paged KV to bounded host RAM and release its
    // physical blocks. Failure leaves the resident request unchanged.
    virtual bool offload_kv(int, size_t, std::string & error) {
        error = "engine does not support decode KV offload";
        return false;
    }
    // Restore into the same slot, possibly with different physical blocks.
    // False with an empty error means insufficient pool capacity. The host
    // checkpoint must survive a failed restore until retirement or retry.
    // A slot parked for recompute resumes through chunked prefill instead of
    // a copy; its retained history is replayed as the new prompt.
    virtual bool restore_kv(int, std::string & error) {
        error = "engine does not support decode KV restore";
        return false;
    }

    // Park a resident or suspended slot without a RAM checkpoint: release its
    // paged KV, fold pending_token into the retained history, and wait for
    // capacity like a suspended slot. restore_kv() resumes it through ordinary
    // chunked prefill, which rebuilds every layer of model state including
    // slot-local recurrent and draft tensors — implementations must reset
    // that state the way admit() does. False means the caller must retire
    // the slot; it may be left detached.
    virtual bool evict_kv(int, int32_t, std::string & error) {
        error = "engine does not support KV eviction";
        return false;
    }
    // False when the slot's KV cannot be rebuilt from its token history (for
    // example image rows that prefill from pixels): the scheduler then picks
    // another eviction victim.
    virtual bool kv_recomputable(int) const { return true; }

    // True when a parked slot's resume reservation fits current free pool
    // capacity with headroom for the resident cohort's next step — the
    // scheduler's early-resume probe ahead of a full drain. A conservative
    // false simply restores on drain only. This is a hint, not a reservation:
    // restore_kv() may still report insufficient capacity.
    virtual bool kv_restore_feasible(int) const { return false; }

    // Release a slot's KV blocks and mark it free. Safe on failed slots.
    virtual void retire(int slot) = 0;

    // Clear retained warm GPU state for an idle serving slot.
    // Returns false if `slot` is out of range or currently busy/occupied.
    virtual bool clear_idle_slot(int slot) { (void)slot; return false; }

    // EOS check for scheduler-side stop decisions.
    virtual bool token_is_eos(int32_t token) const = 0;

    // The most tokens one decode output carries (its committed_tokens and
    // final token); 0 when the engine does not say.
    virtual int max_decode_tokens() const { return 0; }
};

template <typename Advance>
inline bool consume_decode_output_tokens(
        const BatchEngine::DecodeOutput & output, Advance advance) {
    if (output.failed) return false;
    for (int32_t token : output.committed_tokens) {
        if (!advance(token)) return false;
    }
    return advance(output.token);
}

struct StepValidationScratch {
    std::vector<uint8_t> flags;
};

namespace detail {

inline std::string validate_step_result_with_flags(
        const BatchEngine::StepPlan & plan,
        const BatchEngine::StepResult & result,
        int slot_count,
        uint8_t * flags) {
    const bool payload_empty = result.decode.empty() && result.prefills.empty();
    constexpr uint8_t kDecodePlanned  = 1u << 0;
    constexpr uint8_t kSpecAllowed    = 1u << 1;
    constexpr uint8_t kPrefillPlanned = 1u << 2;
    constexpr uint8_t kDecodeSeen     = 1u << 3;
    constexpr uint8_t kPrefillSeen    = 1u << 4;

    for (const BatchEngine::StepInput & input : plan.decode) {
        if (input.slot < 0 || input.slot >= slot_count || input.token < 0)
            return "decode plan contains an invalid row";
        if (flags[(size_t)input.slot] & kDecodePlanned)
            return "decode plan contains a duplicate slot";
        flags[(size_t)input.slot] |=
            kDecodePlanned | (input.allow_speculation ? kSpecAllowed : 0);
    }
    for (const PrefillSlice & slice : plan.prefills) {
        if (slice.slot < 0 || slice.slot >= slot_count ||
            slice.max_tokens <= 0)
            return "prefill plan contains an invalid slice";
        if (flags[(size_t)slice.slot] & (kDecodePlanned | kPrefillPlanned))
            return "step plan assigns a slot more than once";
        flags[(size_t)slice.slot] |= kPrefillPlanned;
    }

    for (const BatchEngine::DecodeOutput & output : result.decode) {
        if (output.slot < 0 || output.slot >= slot_count ||
            !(flags[(size_t)output.slot] & kDecodePlanned))
            return "decode output names an unplanned slot";
        if (flags[(size_t)output.slot] & kDecodeSeen)
            return "step returned duplicate decode outputs";
        if (output.failed) {
            if (output.token >= 0 || !output.committed_tokens.empty() ||
                output.error.empty())
                return "failed decode has invalid payload";
        } else {
            if (output.token < 0 || !output.error.empty())
                return "successful decode has invalid payload";
            if (!(flags[(size_t)output.slot] & kSpecAllowed) &&
                !output.committed_tokens.empty())
                return "decode output burst violates disabled speculation";
            if (std::any_of(
                    output.committed_tokens.begin(),
                    output.committed_tokens.end(),
                    [](int32_t token) { return token < 0; }))
                return "decode output burst contains an invalid token";
        }
        flags[(size_t)output.slot] |= kDecodeSeen;
    }

    using PrefillStatus = BatchEngine::PrefillOutput::Status;
    for (const BatchEngine::PrefillOutput & output : result.prefills) {
        if (output.slot < 0 || output.slot >= slot_count ||
            !(flags[(size_t)output.slot] & kPrefillPlanned))
            return "prefill output names an unselected slot";
        if (flags[(size_t)output.slot] & kPrefillSeen)
            return "step returned duplicate prefill outputs";
        if (output.status != PrefillStatus::advanced &&
            output.status != PrefillStatus::completed &&
            output.status != PrefillStatus::failed)
            return "prefill output has an unknown status";
        if (output.status == PrefillStatus::advanced &&
            (output.token >= 0 || !output.committed_tokens.empty() || !output.error.empty()))
            return "advanced prefill carries completion payload";
        if (output.status == PrefillStatus::completed &&
            (output.token < 0 || !output.error.empty()))
            return "completed prefill has invalid payload";
        if (output.status == PrefillStatus::completed &&
            std::any_of(output.committed_tokens.begin(), output.committed_tokens.end(),
                        [](int32_t token) { return token < 0; }))
            return "completed prefill burst contains an invalid token";
        if (output.status == PrefillStatus::failed &&
            (output.token >= 0 || !output.committed_tokens.empty() || output.error.empty()))
            return "failed prefill has invalid payload";
        const PrefixStoreEvent & store = output.prefix_store;
        if (store.status == PrefixStoreEvent::Status::none) {
            if (store.ticket.id != 0 ||
                store.ticket.checkpoint.id != 0 ||
                store.ticket.checkpoint.tokens != 0 ||
                !store.error.empty() ||
                store.bytes != 0 || store.elapsed_us != 0)
                return "inactive prefix capture carries payload";
        } else {
            if (store.status != PrefixStoreEvent::Status::saved &&
                store.status != PrefixStoreEvent::Status::failed)
                return "prefix capture has an unknown status";
            if (!store.ticket.valid())
                return "prefix capture has an invalid ticket";
            if (output.status == PrefillStatus::failed)
                return "failed prefill carries a prefix capture";
            if (store.status == PrefixStoreEvent::Status::saved &&
                !store.error.empty())
                return "saved prefix capture carries an error";
            if (store.status == PrefixStoreEvent::Status::saved &&
                store.bytes == 0)
                return "saved prefix capture omits its byte size";
            if (store.status == PrefixStoreEvent::Status::failed &&
                store.error.empty())
                return "failed prefix capture omits its error";
            if (store.status == PrefixStoreEvent::Status::failed &&
                store.bytes != 0)
                return "failed prefix capture carries committed bytes";
        }
        flags[(size_t)output.slot] |= kPrefillSeen;
    }

    for (const BatchEngine::StepInput & input : plan.decode)
        if (!(flags[(size_t)input.slot] & kDecodeSeen))
            return "step omitted an output for a decode slot";
    for (const PrefillSlice & slice : plan.prefills)
        if (!(flags[(size_t)slice.slot] & kPrefillSeen))
            return "step omitted an output for a selected prefill";
    if (payload_empty && (!plan.decode.empty() || !plan.prefills.empty()))
        return "valid planned work returned no output";
    return {};
}

}  // namespace detail

// Validate the model-neutral step protocol before the scheduler consumes any
// output. Malformed row ownership is fatal because re-feeding a token after an
// omitted output would silently corrupt that sequence.
inline std::string validate_step_result(
        const BatchEngine::StepPlan & plan,
        const BatchEngine::StepResult & result,
        int slot_count,
        StepValidationScratch & scratch) {
    if (slot_count < 1) return "slot count must be positive";
    const bool payload_empty = result.decode.empty() && result.prefills.empty();
    if (!result.error.empty()) {
        return payload_empty ? std::string{}
                             : "fatal result exposes partial payload";
    }
    scratch.flags.assign((size_t)slot_count, 0);
    return detail::validate_step_result_with_flags(
        plan, result, slot_count, scratch.flags.data());
}

inline std::string validate_step_result(
        const BatchEngine::StepPlan & plan,
        const BatchEngine::StepResult & result,
        int slot_count) {
    if (slot_count < 1) return "slot count must be positive";
    const bool payload_empty = result.decode.empty() && result.prefills.empty();
    if (!result.error.empty()) {
        return payload_empty ? std::string{}
                             : "fatal result exposes partial payload";
    }
    constexpr int kStackSlots = 128;
    if (slot_count <= kStackSlots) {
        uint8_t stack[kStackSlots];
        std::memset(stack, 0, (size_t)slot_count);
        return detail::validate_step_result_with_flags(
            plan, result, slot_count, stack);
    }
    std::vector<uint8_t> heap((size_t)slot_count, 0);
    return detail::validate_step_result_with_flags(
        plan, result, slot_count, heap.data());
}

}  // namespace luce::common
