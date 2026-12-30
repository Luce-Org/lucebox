#pragma once

#include "common/adaptive_spec_width.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cmath>
#include <vector>

namespace luce::common {

constexpr int QWEN4EXP_MTP_MAX_DRAFT = 7;
constexpr int QWEN4EXP_MTP_MAX_VERIFY = QWEN4EXP_MTP_MAX_DRAFT + 1;

// The verify-width controller of qwen4exp's MTP: the shared one over widths
// 2..8 (seed included). Its cost seed is only a shape, a fixed step overhead
// plus a per-row cost, scaled to this device as widths get timed; acceptance
// is counted at reached depths, the right model for a chained MTP head whose
// acceptance can fall off a cliff at one depth. The backend keeps one
// controller across requests: SpecWidthCostMemory holds its costs per context
// range, and carry_acceptance() bounds what one request's text tells the next.
inline AdaptiveSpecWidth qwen4exp_mtp_width_controller() {
    AdaptiveSpecWidth width(QWEN4EXP_MTP_MAX_VERIFY);
    std::vector<float> shape(QWEN4EXP_MTP_MAX_VERIFY + 1, 0.0f);
    for (int w = 2; w <= QWEN4EXP_MTP_MAX_VERIFY; ++w) shape[(size_t) w] = 45.0f + 20.0f * (float) (w - 1);
    width.set_relative_costs(shape, AdaptiveSpecWidth::CostSeed::kShape);
    width.set_acceptance_model(AdaptiveSpecWidth::AcceptanceModel::kReachedDepths);
    return width;
}

// Evidence one request's text may pass to the next, per depth.
constexpr float QWEN4EXP_MTP_CARRIED_TRIALS = 32.0f;

// Dynamic 32K draft vocabulary (28K static base + 4K request-local ring):
// 52.5 MiB for Q6_K / n_embd=2048 stays inside R9700's 64 MiB Infinity Cache
// while saving ~294 MiB of VRAM and dynamically warming prompt/missed tokens
// from the entire target vocabulary during solo decode.
constexpr int QWEN4EXP_MTP_VOCAB = 32768;
constexpr int QWEN4EXP_MTP_DYNAMIC_RING = 4096;

// Low BPE IDs are a rank heuristic, not a corpus-frequency guarantee. Reserve
// every tokenizer control first, then fill with the lowest ordinary IDs. Sort
// so local subset IDs and their embedding rows have one deterministic mapping.
inline std::vector<int32_t> qwen4exp_mtp_vocab_ids(int n_vocab, int budget,
                                                  const std::vector<int32_t> & required) {
    if (n_vocab <= 0 || budget <= 0) return {};
    std::vector<bool> keep((size_t) n_vocab, false);
    int count = 0;
    for (int32_t id : required) if (id >= 0 && id < n_vocab && !keep[id]) {
        keep[id] = true;
        ++count;
    }
    for (int id = 0; id < n_vocab && count < budget; ++id) if (!keep[id]) {
        keep[id] = true;
        ++count;
    }
    std::vector<int32_t> ids;
    ids.reserve(count);
    for (int id = 0; id < n_vocab; ++id) if (keep[id]) ids.push_back(id);
    return ids;
}

// Pure host-side bijection & ring state for Qwen4Exp's request-local adaptive
// MTP draft shortlist. Keeps pinned/control tokens immutable, tracks dirty
// ring slots for two-pass canonical restoration (preventing cross-tenant
// leakage and ensuring multi-slot batched serving always runs against an
// immutable vocabulary), and supports zero-GPU unit testing.
struct Qwen4ExpMtpDynamicVocab {
    int n_vocab = 0;
    std::vector<int32_t> orig_ids;      // canonical global ID loaded at each local slot
    std::vector<int32_t> g2l;           // global -> local slot (-1 if absent)
    std::vector<int32_t> ring_slots;    // mutable local slots (excludes pinned control tokens)
    std::vector<int32_t> dirty_ring;    // indices into ring_slots mutated since canonical
    std::vector<uint8_t> dirty_mark;    // dedup bit per ring_slots entry
    size_t ring_head = 0;
    uint64_t owner_id = 0;              // 0 = canonical (immutable / shared)
    uint64_t next_owner_epoch = 1;      // per-weights-instance monotonic owner namespace
    bool write_failed = false;          // sticky guard if device row update fails

    uint64_t alloc_owner() {
        uint64_t id = next_owner_epoch++;
        if (id == 0) id = next_owner_epoch++;
        return id;
    }

    void clear() {
        n_vocab = 0;
        orig_ids.clear();
        g2l.clear();
        ring_slots.clear();
        dirty_ring.clear();
        dirty_mark.clear();
        ring_head = 0;
        owner_id = 0;
        next_owner_epoch = 1;
        write_failed = false;
    }

    bool enabled() const { return !ring_slots.empty() && n_vocab > 0 && !write_failed; }
    bool is_dirty() const { return !dirty_ring.empty(); }

    void init(const std::vector<int32_t> & vocab_ids, int total_vocab,
              const std::vector<int32_t> & pinned_ids, int max_ring = QWEN4EXP_MTP_DYNAMIC_RING) {
        clear();
        const int nv = (int) vocab_ids.size();
        if (total_vocab <= nv || nv < 2 * std::max(1, max_ring) || max_ring <= 0) return;
        n_vocab = total_vocab;
        orig_ids = vocab_ids;
        g2l.assign((size_t) total_vocab, -1);
        for (int s = 0; s < nv; ++s) {
            const int32_t g = vocab_ids[(size_t) s];
            if (g >= 0 && g < total_vocab) g2l[(size_t) g] = s;
        }
        std::vector<uint8_t> pinned((size_t) total_vocab, 0);
        for (int32_t p : pinned_ids) {
            if (p >= 0 && p < total_vocab) pinned[(size_t) p] = 1;
        }
        ring_slots.reserve((size_t) max_ring);
        for (int s = nv - 1; s >= 0 && (int) ring_slots.size() < max_ring; --s) {
            const int32_t g = vocab_ids[(size_t) s];
            if (g >= 0 && g < total_vocab && !pinned[(size_t) g]) {
                ring_slots.push_back(s);
            }
        }
        std::reverse(ring_slots.begin(), ring_slots.end());
        dirty_ring.reserve(ring_slots.size());
        dirty_mark.assign(ring_slots.size(), 0);
        ring_head = 0;
        owner_id = 0;
    }

    // Plan canonical restoration of every dirty ring slot WITHOUT mutating
    // host state yet; call commit_restore() ONLY after every device row write
    // succeeds so a failed restore can never silently leak prior tenant rows.
    void plan_restore(std::vector<std::pair<int32_t, int32_t>> & restored) const {
        restored.clear();
        if (ring_slots.empty() || n_vocab <= 0) return;
        restored.reserve(dirty_ring.size());
        for (int32_t ridx : dirty_ring) {
            const int32_t slot = ring_slots[(size_t) ridx];
            restored.push_back({slot, orig_ids[(size_t) slot]});
        }
    }

    // Two-pass bijection restoration commit after device writes succeed.
    void commit_restore(std::vector<int32_t> & l2g) {
        if (!dirty_ring.empty()) {
            for (int32_t ridx : dirty_ring) {
                const int32_t slot = ring_slots[(size_t) ridx];
                const int32_t cur = l2g[(size_t) slot];
                if (cur >= 0 && cur < n_vocab) g2l[(size_t) cur] = -1;
            }
            for (int32_t ridx : dirty_ring) {
                const int32_t slot = ring_slots[(size_t) ridx];
                const int32_t orig = orig_ids[(size_t) slot];
                l2g[(size_t) slot] = orig;
                if (orig >= 0 && orig < n_vocab) g2l[(size_t) orig] = slot;
                dirty_mark[(size_t) ridx] = 0;
            }
            dirty_ring.clear();
        }
        ring_head = 0;
        owner_id = 0;
    }

    // Plan prompt warming from canonical restored state: select up to
    // ring_slots.size()/2 most recent distinct non-static prompt tokens.
    // Tokens already resident in canonical ring slots are marked protected
    // (`protect_ring`) so inserting missing tokens (oldest-first) never evicts
    // a more recent prompt token.
    void plan_warm(const int32_t * prompt_tokens, int n_prompt,
                   std::vector<int32_t> & missing_oldest_first,
                   std::vector<uint8_t> & protect_ring) {
        missing_oldest_first.clear();
        protect_ring.assign(ring_slots.size(), 0);
        if (!enabled() || !prompt_tokens || n_prompt <= 0) return;

        constexpr int32_t kSelectedMissing = -2;
        const size_t max_warm = ring_slots.size() / 2;
        size_t selected = 0;
        for (int i = n_prompt - 1; i >= 0 && selected < max_warm; --i) {
            const int32_t tok = prompt_tokens[i];
            if (tok < 0 || tok >= n_vocab) continue;
            const int32_t slot = g2l[(size_t) tok];
            if (slot == kSelectedMissing) continue;
            if (slot >= 0) {
                auto it = std::lower_bound(ring_slots.begin(), ring_slots.end(), slot);
                if (it == ring_slots.end() || *it != slot) continue; // static base: always resident
                const size_t ridx = (size_t) (it - ring_slots.begin());
                if (protect_ring[ridx]) continue;
                protect_ring[ridx] = 1;
                ++selected;
            } else {
                g2l[(size_t) tok] = kSelectedMissing;
                missing_oldest_first.push_back(tok);
                ++selected;
            }
        }
        for (int32_t tok : missing_oldest_first) {
            g2l[(size_t) tok] = -1;
        }
        std::reverse(missing_oldest_first.begin(), missing_oldest_first.end());
    }

    // Plan admission of global token `tok` into the next dynamic ring slot
    // (optionally skipping protected canonical ring slots during prompt warming).
    // Returns true and sets `out_slot` iff `tok` was not already resident.
    bool admit(std::vector<int32_t> & l2g, int32_t tok, int32_t & out_slot,
               const std::vector<uint8_t> * protect_ring = nullptr) {
        if (!enabled() || tok < 0 || tok >= n_vocab) return false;
        if (g2l[(size_t) tok] >= 0) return false;
        size_t ridx = ring_head;
        if (protect_ring && protect_ring->size() == ring_slots.size()) {
            size_t tried = 0;
            while (tried < ring_slots.size() && (*protect_ring)[ridx]) {
                ridx = (ridx + 1) % ring_slots.size();
                ++tried;
            }
            if (tried >= ring_slots.size()) return false;
        }
        ring_head = (ridx + 1) % ring_slots.size();
        const int32_t slot = ring_slots[ridx];
        const int32_t old_tok = l2g[(size_t) slot];
        if (old_tok >= 0 && old_tok < n_vocab) g2l[(size_t) old_tok] = -1;
        l2g[(size_t) slot] = tok;
        g2l[(size_t) tok] = slot;
        if (!dirty_mark[ridx]) {
            dirty_mark[ridx] = 1;
            dirty_ring.push_back((int32_t) ridx);
        }
        out_slot = slot;
        return true;
    }
};

// The trunk pairs not yet in the draft layer's K/V: hidden row h[i] (the trunk's final HC residual at position
// pos + i) and the token tok[i] that followed it. The next draft catches them up first.
struct Qwen4ExpMtpPending {
    std::vector<int32_t> tok;
    std::vector<float> h;
    int pos = 0;
};

struct Qwen4ExpMtpAcceptance {
    int n_accepted = 0;
    int n_emitted = 0;
    std::array<int32_t, QWEN4EXP_MTP_MAX_VERIFY> emitted{};
};

// Samples are the trunk's own draws, in order, after any budget substitution.
// A partial sample prefix allows callers to stop at EOS without drawing future
// tokens or advancing RNG/history. Retain n_emitted verify input positions:
// the last emitted token is the next (as yet unprocessed) input, as in AR decode.
inline Qwen4ExpMtpAcceptance qwen4exp_mtp_accept(
        const int32_t * drafts, int k, const int32_t * samples, int n_samples) {
    assert(k >= 0 && k <= QWEN4EXP_MTP_MAX_DRAFT);
    assert(n_samples >= 0 && n_samples <= k + 1);
    Qwen4ExpMtpAcceptance result;
    for (int i = 0; i < n_samples; ++i) {
        result.emitted[result.n_emitted++] = samples[i];
        if (i == k || samples[i] != drafts[i]) break;
        ++result.n_accepted;
    }
    return result;
}

// A speculative forward can complete a pooled block whose suffix is rejected.
// Only wholly retained blocks remain authoritative; the next completion must
// recompute the invalidated row using replacement raw keys.
inline int qwen4exp_mtp_retained_blocks(int pooled, int retained_pos, int ratio) {
    return ratio > 1 ? std::min(pooled, retained_pos / ratio) : pooled;
}

// ne[] dimensions of the six MTP sidecar tensors that mtp_forward_batch() (qwen4exp_graph.cpp) feeds
// straight into matmuls/reshapes with no further validation: a mismatch here is a crash or silent garbage
// at inference time, not a load-time error, unless caught first.
struct Qwen4ExpMtpShapeDims {
    int64_t eh_proj_ne0 = 0, eh_proj_ne1 = 0;      // [2H, H]: mm(eh_proj, [2H, hc*T]) reshaped to [H, hc, T]
    int64_t enorm_ne0 = 0;                          // [H]: elementwise with rms_norm(inp_emb) which is [H, T]
    int64_t hnorm_ne0 = 0;                          // [H*hc]: elementwise with rms_norm(inp_h) which is [H*hc, T]
    int64_t head_norm_ne0 = 0;                      // [H*hc]: hc_mix's rms_norm gamma over the draft head
    int64_t head_down_ne0 = 0, head_down_ne1 = 0;   // [H*hc, hc_lr]: low-rank down-projection
    int64_t head_up_ne0 = 0, head_up_ne1 = 0;       // [hc_lr, H*hc]: low-rank up-projection
};

// Pure: true iff every MTP tensor shape the forward graph relies on is internally consistent with the
// trunk's embedding/hyper-connection config. Takes plain ne[] values (not ggml_tensor*) so it is
// unit-testable with synthetic good/bad shapes, without a GGUF file or a GPU.
inline bool qwen4exp_mtp_shapes_valid(const Qwen4ExpMtpShapeDims & t,
                                      int64_t n_embd, int64_t n_hc, int64_t hc_lowrank) {
    const int64_t hc_dim = n_hc * n_embd;
    return t.eh_proj_ne0 == 2 * n_embd && t.eh_proj_ne1 == n_embd &&
           t.enorm_ne0 == n_embd &&
           t.hnorm_ne0 == hc_dim &&
           t.head_norm_ne0 == hc_dim &&
           t.head_down_ne0 == hc_dim && t.head_down_ne1 == hc_lowrank &&
           t.head_up_ne0 == hc_lowrank && t.head_up_ne1 == hc_dim;
}

}  // namespace luce::common
