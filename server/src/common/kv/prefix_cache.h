// Prefix cache — LRU snapshot cache for system-prompt and full-prompt reuse.
//
// Ported from prefix_cache.py. The C++ version calls ModelBackend snapshot
// methods directly instead of stdin/stdout pipe commands.
//
// Two caching tiers:
//   1. Inline prefix cache: caches system-prompt KV state at turn boundaries.
//      On cache hit, restore_and_generate() diff-prefills only the new turns.
//   2. Full-compress cache: caches the entire compressed prompt's KV state,
//      keyed on the raw (pre-compression) prompt IDs. Skips both compression
//      and prefill on exact-match hits.

#pragma once

#include "common/kv/chat_boundaries.h"
#include "common/kv/cuts.h"
#include "common/kv/prefix_hash.h"
#include "server/tokenizer.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>

namespace luce::common {

// Prefix-aware inline eviction: given cached prefixes in LRU order (0 = oldest),
// return the index of the oldest "leaf" — an entry that is not a strict prefix
// of any other — so shared ancestors stay resident. A turn kept between a
// conversation's head and its newest snapshot (see
// PrefixCache::prune_superseded_ancestors) goes before any leaf: it only
// serves an edit of the last message. The ones behind skip_index, the
// conversation being served, are the exception: they wait until no leaf of
// another conversation is left, so the requests in between (subagents, other
// sessions) do not cost the live conversation its way back.
//
// protected_lru (optional, same size): entries marked true go last. When
// every other leaf is protected, the oldest protected leaf is the victim.
// skip_index (default -1): the in-flight restore source, never a victim; if it
// is the only unprotected leaf, evict the shallowest non-protected ancestor
// instead so the restore point can slide, before any protected leaf. A
// protected ancestor of the restore source is never evicted.
// held_lru (optional, same size): entries marked true (a capture in flight
// holds their slot) are never victims either.
//
// Returns the victim index [0, n-1]; -1 if skip_index or held_lru is set and
// only skipped or held entries and their ancestors remain; 0 if ids_lru is
// empty or, impossibly, no leaf exists.
int select_inline_evict_victim(const std::vector<const std::vector<int32_t> *> & ids_lru,
                               const std::vector<bool> * protected_lru = nullptr,
                               int skip_index = -1,
                               const std::vector<bool> * held_lru = nullptr,
                               const std::vector<bool> * background_lru = nullptr,
                               const std::vector<int> * grace_lru = nullptr);

// ─── Prefix cache entry ─────────────────────────────────────────────────

struct FullCacheEntry {
    int         slot = -1;
    std::string cur_bin_path;
    int         cur_ids_len = 0;
    int         raw_prompt_len = 0;
    int64_t     last_used_ns = 0;
    int         hits = 0;
    size_t      resident_bytes = 0;
};

// ─── PrefixCache ────────────────────────────────────────────────────────

class PrefixCache {
public:
    static constexpr int MAX_SLOTS = 64;
    // The HTTP server owns the final backend slot for disk-cache staging.
    static constexpr int MAX_CACHE_SLOTS = MAX_SLOTS - 1;

    // cap = number of prefix-cache slots (0 disables).
    PrefixCache(int cap, const Tokenizer & tokenizer,
                size_t max_resident_bytes = 0);

    bool disabled() const { return disabled_.load(std::memory_order_acquire); }
    bool full_disabled() const { return full_disabled_; }
    void disable() {
        cap_.store(0, std::memory_order_relaxed);
        disabled_.store(true, std::memory_order_release);
    }

    // Expose chat markers for cold prefix boundary detection.
    const ChatMarkers & chat_markers() const { return markers_; }

    // ── Inline prefix cache ─────────────────────────────────────────

    // Look up the longest cached prefix. Returns (slot, prefix_len) or (-1, 0).
    std::pair<int, int> lookup(const std::vector<int32_t> & prompt_ids);
    // Side-effect-free candidate for engines that must validate payloads.
    std::pair<int, int> lookup_candidate(
        const std::vector<int32_t> & prompt_ids,
        int max_prefix_tokens,
        const std::vector<int> * precomputed_boundaries = nullptr,
        const std::function<bool(int slot, int tokens)> & slot_usable = {});

    // Longest restorable entry that is a strict prefix of the prompt, without
    // a boundary scan, hashing or allocation. Used by prefix-aware queue
    // selection to batch warm-prefix requests without head-of-line delay.
    int fast_cached_prefix_len(const std::vector<int32_t> & prompt_ids) const;

    // Promote and count only after an engine restored this checkpoint.
    void record_inline_hit(
        int slot, int prefix_len, size_t prompt_len);


    class InlineReservation {
    public:
        InlineReservation() = default;
        ~InlineReservation();

        InlineReservation(const InlineReservation &) = delete;
        InlineReservation & operator=(const InlineReservation &) = delete;
        InlineReservation(InlineReservation && other) noexcept;
        InlineReservation & operator=(InlineReservation && other) noexcept;

        bool active() const;
        int slot() const { return slot_; }
        int target_cut() const { return target_cut_; }
        // Committed entries besides the slot's own victim that this capture
        // evicts when it commits (see reserve_inline_snap), in eviction
        // order. Only those still resident are listed. A caller that owns
        // their payloads (the single-sequence path) writes and frees them
        // just before the commit; the commit drops their metadata.
        std::vector<int> extra_victim_slots() const;

        // Commit after the engine saved the payload, cancel before the target
        // slot was touched, or abort after a failed write invalidated it.
        bool commit(const std::vector<int32_t> & prompt_ids,
                    size_t resident_bytes = 0, bool protect = false);
        bool commit_at(const std::vector<int32_t> & prompt_ids,
                       int committed_cut, size_t resident_bytes = 0,
                       bool protect = false);
        void cancel();
        void abort();

    private:
        friend class PrefixCache;
        InlineReservation(PrefixCache * cache, uint64_t id, int slot,
                          int target_cut, PrefixHash victim, bool has_victim,
                          bool protect, bool background = false);
        void clear();
        void take(InlineReservation && other);

        PrefixCache * cache_ = nullptr;
        uint64_t id_ = 0;
        int slot_ = -1;
        int target_cut_ = 0;
        PrefixHash victim_{};
        bool has_victim_ = false;
        bool protect_ = false;
        bool background_ = false;
    };

    using InlineSnapshotSize = std::function<size_t(int target_cut)>;

    // Resize the resident budget (the concurrent scheduler sizes it once the
    // batch engine can estimate a checkpoint). `bounded=true` with `bytes=0`
    // enforces a strict zero-byte cap instead of unlimited.
    void set_resident_budget(size_t bytes, bool bounded) {
        max_resident_bytes_ = bytes;
        resident_budget_bounded_ = bounded;
        max_resident_bytes_published_.store(bytes, std::memory_order_relaxed);
    }
    void set_max_resident_bytes(size_t bytes) {
        set_resident_budget(bytes, bytes > 0);
    }
    size_t max_resident_bytes() const { return max_resident_bytes_; }
    bool resident_budget_bounded() const { return resident_budget_bounded_; }
    size_t resident_bytes() const { return resident_bytes_; }
    void set_min_capture_tokens(int tokens) { min_capture_tokens_ = tokens > 0 ? tokens : 0; }
    int min_capture_tokens() const { return min_capture_tokens_; }

    // Select a boundary, destination, and optional budget victim as one owned
    // operation. Each prefilling request can hold one; a live reservation's
    // slot and bytes are out of reach of the others. Destroying it cancels
    // without changing committed metadata.
    // `restored_prefix_len` prevents reserving a slot for a boundary already
    // covered by the restored snapshot. `prefer_tools_boundary` pins the
    // system/tools head first (see select_inline_snapshot_boundary), as a
    // conversation's first turn saves it too. When
    // `forced_cut` > restored, that cut is used instead (PPP pin_end,
    // including mid-message LCP cuts). `restore_source_slot` (default -1) is
    // the slot this request restores from; it is never chosen as the
    // eviction or budget victim and the free-slot path skips it, so the new
    // snapshot lands in a different slot and the restore point can slide
    // forward past the deepest slot. A `forced_cut_learned` (the shared-prefix
    // cut) yields to the deep-first rule below like the head does; an
    // explicit one wins over it. `reachable_from` is forwarded to
    // select_inline_snapshot_boundary; a forced cut below it is not forced.
    // With a `restore_point_spacing` (ModelBackend::restore_point_spacing), a
    // cut other than the end of the last message moves down to the deepest
    // spaced restore point, and nothing is reserved when that adds no prefix.
    // Resident budget: when no single entry makes room for a capture that
    // fits the budget at all, the reservation plans several, least recently
    // used first (edit backups, then leaves); see the definition for what is
    // never planned. All or nothing: a plan exists only when the capture
    // fits once they are gone, else the capture is skipped and nothing is
    // touched. They are evicted when it commits, never when it fails or is
    // cancelled.
    InlineReservation reserve_inline_snap(
        const std::vector<int32_t> & prompt_ids,
        int restored_prefix_len = 0,
        bool prefer_tools_boundary = false,
        int forced_cut = 0,
        int restore_source_slot = -1,
        InlineSnapshotSize estimate_bytes = {},
        int reachable_from = 0,
        int restore_point_spacing = 0,
        bool forced_cut_learned = false,
        // The snapshot whose rows a state-only restore source takes
        // (kv_source_slot): never a victim either.
        int restore_kv_slot = -1,
        const std::vector<int> * precomputed_boundaries = nullptr,
        bool credit_superseded = true,
        bool background = false,
        bool first_point = false);

    // Commit an already-materialized snapshot without a reservation. Used by
    // cache import/bootstrap paths and tests.
    void confirm_inline_snap(int slot, int target_cut,
                             const std::vector<int32_t> & prompt_ids,
                             bool protect = false,
                             size_t resident_bytes = 0);

    // Pin/unpin a cache slot while a live request is using its snapshot.
    void hold_slot(int slot);
    void release_slot(int slot);

    // Remove committed metadata for an engine-invalidated checkpoint.
    void invalidate_inline_snap(int slot);
    // Remove committed metadata for an exact-prompt slot. Returns true if removed.
    bool invalidate_exact_slot(int slot);
    // True if any active reservation or current planning scope targets `slot`.
    bool slot_reserved(int slot) const;
    // All committed inline and exact-prompt slots.
    std::vector<int> all_slots() const;
    // Resident bytes tracked for `slot` (inline or exact); 0 if not present.
    size_t slot_bytes(int slot) const;

    // Drop the entries that the entry committed in `slot` supersedes: its
    // strict-prefix ancestors, except the shallowest one, protected pins and,
    // while the resident budget holds it, the deepest one: the previous turn,
    // where an edit of the last message resumes.
    // Returns the dropped slots (and, with `pruned_tokens`, each one's prefix
    // length); the caller frees their snapshot payloads.
    //
    // With state backups (set_state_backup_bytes) and a `keep_state` list,
    // the turns behind the newest snapshot are kept instead, as state-only
    // backups: each repeats the newest one's attention rows, so it holds only
    // what its position determines. They thin out with distance: the previous
    // turn stays, then one at least twice as far behind the newest as the
    // last one kept, and so on, so a conversation holds a number that grows
    // with the logarithm of its length and a prompt that departs from it
    // d tokens back resumes within about 2d of its end. The dense ones among
    // the kept are returned in `keep_state`: the caller drops their rows and
    // reports each with mark_state_only(), or frees and invalidates it.
    std::vector<int> prune_superseded_ancestors(
        int slot, std::vector<int> * pruned_tokens = nullptr,
        std::vector<int> * keep_state = nullptr);

    // ── State-only backups ──────────────────────────────────────────
    // Bytes one state-only snapshot holds (the backend's estimate at the
    // context limit); 0, the default, keeps none.
    void set_state_backup_bytes(size_t bytes) { state_backup_bytes_ = bytes; }
    bool state_backups() const { return state_backup_bytes_ > 0; }
    // The entry in `slot` now holds its state only, in `resident_bytes`.
    void mark_state_only(int slot, size_t resident_bytes);
    bool state_only(int slot) const;
    // The resident dense entry whose tokens extend the state-only entry in
    // `slot`, most recently used first: its rows restore it. -1 when `slot`
    // holds no state-only entry or none is resident.
    int kv_source_slot(int slot) const;
    // Prompt tokens the entry in `slot` covers; 0 when it holds none.
    int tokens(int slot) const;
    // Erase the state-only entries no resident dense entry extends any more
    // and return their slots (and, with `tokens`, each one's prefix length);
    // the caller frees the payloads.
    std::vector<int> take_orphaned_state_backups(std::vector<int> * tokens = nullptr);

    // Evicts committed entries, pins last and never `keep_slot` or a pinned
    // ancestor of it, until the resident bytes fit the budget again. Returns
    // the evicted entries, as they were before they were erased; the caller
    // writes those worth keeping to disk and frees their payloads.
    struct Evicted;
    std::vector<Evicted> enforce_resident_budget(int keep_slot);

    // ── Disk persistence of evicted entries ─────────────────────────
    // Whether the entry in `slot`, about to leave RAM, should be written to
    // disk: every conversation's newest snapshot and the shared heads are;
    // a previous turn kept only as an edit backup (see
    // prune_superseded_ancestors) is not while a deeper snapshot of its
    // conversation is resident. False when `slot` holds no entry.
    bool persist_on_evict(int slot) const;
    // Token ids an entry in `slot` covers (empty when none).
    std::vector<int32_t> entry_tokens(int slot) const;
    // An entry leaving the index, with what writing it to disk needs.
    struct Evicted {
        int slot = -1;
        std::vector<int32_t> ids;
        bool persist = false;               // persist_on_evict(), before it left
        std::vector<int32_t> disk_key;      // empty: never written to disk
        std::string aux;
    };
    // The entry in `slot` as an eviction record; slot -1 when there is none.
    Evicted entry(int slot) const;

    // ── State attached to an entry after its commit ────────────────
    // It lives and dies with the entry: a commit into the same slot, an
    // eviction, an invalidation or an abort drops it.
    // The entry is written to disk under its first `tokens` ids when it
    // leaves RAM (the backend may save a little before the entry's cut);
    // without a key (a compressed view, a non-`full` disk scope) it is not.
    void set_disk_key(int slot, int tokens);
    bool has_disk_key(int slot) const;
    // Written with that file: the session's tool-call replay text.
    void set_aux(int slot, std::string aux);
    // A generated agent turn (HttpServer::save_generated_turn), not a prompt
    // prefix: the next request continues it the same way.
    void mark_agent_turn(int slot);
    bool agent_turn(int slot) const;
    // Record whether `slot` holds dense attention rows (false for sparse KVFlash
    // chunk archives, which cannot act as dense KV sources for state-only backups).
    void set_dense_kv(int slot, bool dense);

    // ── Shared prefixes ─────────────────────────────────────────────
    // The protect kind: a request's system/tools head or its shared-prefix
    // cut. It remembers the conversation that captured it.
    bool shared_prefix(int slot) const;
    // `prompt` restores the shared prefix in `slot` from another
    // conversation: it does not extend the capturing request's prompt up to
    // that prompt's last message. A later turn of the same conversation
    // does; a new conversation, or an edit of an earlier message, does not.
    // Comparing the first tokens after the cut would not do: a harness
    // opens every first user message of a project alike (Claude Code's
    // CLAUDE.md reminder, Codex's environment context).
    bool restored_by_another_conversation(int slot,
                                          const std::vector<int32_t> & prompt) const;
    void set_pinned(int slot, bool pinned);
    bool pinned(int slot) const;
    // Resident bytes of the pinned entries.
    size_t pinned_bytes() const;
    // The slots of the pinned entries.
    std::vector<int> pinned_slots() const;
    // The entry keyed by exactly `ids`; -1 when none.
    int slot_of(const std::vector<int32_t> & ids) const;
    // Opt-in log of entries a commit replaced (its reservation's victim) or
    // the resident budget evicted, for callers whose payload outlives the
    // metadata (the concurrent scheduler writes them to disk).
    void set_record_evictions(bool on) { record_evictions_ = on; }
    std::vector<Evicted> take_evicted() {
        std::vector<Evicted> out;
        out.swap(evicted_log_);
        return out;
    }
    // Every committed entry, most recently used first, with its
    // persist_on_evict() flag: graceful shutdown evicts them all.
    std::vector<Evicted> entries_for_shutdown() const;

    // Declares that the caller prunes after every commit, so the budget check
    // counts the entries a capture supersedes as freed when it lands.
    void set_prunes_superseded(bool prunes) { prunes_superseded_ = prunes; }

    // Record synchronous scheduler stalls caused by copied checkpoints.
    void record_capture_attempt(uint64_t elapsed_us, bool success);
    void record_restore_attempt(uint64_t elapsed_us, bool restored);

    // Drop all entries (e.g., after OOM recovery).
    void mark_all_cleared();

    // ── Full-compress cache ─────────────────────────────────────────

    // Initialize the full-cache pool. full_cap slots start at cap.
    void init_full_cache(int full_cap);

    // Exact-match lookup. Returns (slot, cur_ids_len) or (-1, 0).
    std::pair<int, int> lookup_full(const std::vector<int32_t> & prompt_ids);

    // Reserve a slot. Returns slot or -1.
    int prepare_full_snap(const std::vector<int32_t> & prompt_ids,
                          size_t estimated_bytes = 0);

    // Reclaim inline and full-cache entries before capturing a full-prompt
    // snapshot into `target_slot` so peak resident bytes stay within budget.
    std::vector<Evicted> evict_for_full_snap(int target_slot,
                                             size_t estimated_bytes);

    // Confirm after successful snapshot save.
    void confirm_full_snap(int slot, const std::vector<int32_t> & prompt_ids,
                           int cur_ids_len, size_t resident_bytes = 0);

    // Abort reservation.
    void abort_full_snap(int slot);

    // ── Introspection (for /props) ──────────────────────────────────

    struct InlineStats {
        int capacity;
        int in_use;
        int64_t lifetime_hits;
        uint64_t max_resident_bytes;
        uint64_t resident_bytes;
        uint64_t budget_skips;
        uint64_t capture_attempts;
        uint64_t capture_failures;
        uint64_t capture_stall_us_total;
        uint64_t capture_stall_us_max;
        uint64_t restore_attempts;
        uint64_t restore_invalidations;
        uint64_t restore_stall_us_total;
        uint64_t restore_stall_us_max;
    };
    struct FullStats {
        bool enabled;
        int capacity;
        int in_use;
        int64_t disk_bytes;
        int64_t lifetime_hits;
    };

    // Lockless snapshot for /props. Every published field — hit
    // counters, disk-bytes, AND the two in-use counts — is mirrored to
    // an std::atomic that the daemon thread updates alongside the
    // backing vector. /props reads those atomics with
    // memory_order_relaxed, so the cross-thread read is well-defined
    // under the C++ memory model. Used for an ops dashboard; not safe
    // for control-flow decisions.
    InlineStats stats() const;
    FullStats full_stats() const;

private:
    std::atomic<bool> disabled_{true};
    std::atomic<int> cap_{0};
    ChatMarkers markers_;

    // LRU for inline prefix cache: ordered map of hash → slot.
    // We use a vector to maintain insertion order (front = oldest).
    struct LruEntry {
        PrefixHash           hash;
        int                  slot;
        std::vector<int32_t> ids;  // prefix tokens [0, target_cut) for prefix-aware eviction
        bool                 protect = false;  // sticky tools-boundary pin
        bool                 background = false;  // X-Lucebox-Background: 1 entry
        int                  evict_grace = 0;  // spares large foreground leaves briefly
        size_t               resident_bytes = 0;
        // Kept behind a deeper snapshot of its conversation only so an
        // edit of the last message can resume (prune_superseded_ancestors).
        bool                 edit_backup = false;
        // Its payload holds no attention rows (mark_state_only).
        bool                 state_only = false;
        // True when the entry holds dense attention rows that can supply a
        // state-only backup (false for sparse KVFlash chunk archives).
        bool                 dense_kv = true;
        // See set_disk_key, set_aux and mark_agent_turn.
        int                  disk_key_len = 0;
        std::string          aux;
        bool                 agent_turn = false;
        // A shared prefix (protect): the conversation that captured it, as
        // the length and hash of its prompt up to its last message (a later
        // turn of that conversation extends it), and whether it is pinned
        // (kv/prefix_pins.h). capture_len 0: not known (read from disk).
        int                  capture_len = 0;
        PrefixHash           capture_hash{};
        bool                 pinned = false;
        uint64_t             fp64 = 0;            // O(1) sampled fingerprint of ids
        uint64_t             rolling_hash64 = 0;  // full 64-bit rolling hash of ids
    };
    std::vector<LruEntry> entries_;
    struct LenIndexEntry {
        int      len = 0;
        int      idx = -1;
        uint64_t fp64 = 0;
        uint64_t rolling_hash64 = 0;
    };
    mutable std::vector<LenIndexEntry> len_index_;
    mutable bool len_index_dirty_ = true;
    int next_slot_ = 0;
    // Captures in flight, one per prefilling request. Each holds its slot (a
    // free one, or its budget victim's) and its estimated bytes until it
    // commits, aborts or cancels; no other capture selects that slot.
    struct ActiveReservation {
        uint64_t   id;
        int        slot;
        PrefixHash key;
        PrefixHash victim;
        bool       has_victim;
        size_t     bytes;
        // Further entries this capture evicts when it commits, in order.
        std::vector<PrefixHash> extra_victims;
        std::vector<int> extra_slots;
        // Slots of every entry it counts as freed (its superseded ancestors
        // and its victims): no other capture counts them again.
        std::vector<int> credited_slots;
    };
    std::vector<ActiveReservation> active_reservations_;
    uint64_t next_inline_reservation_ = 1;
    size_t max_resident_bytes_ = 0;
    bool resident_budget_bounded_ = false;
    int min_capture_tokens_ = 0;
    size_t state_backup_bytes_ = 0;
    // The reservation being planned restores with this slot's rows.
    int planning_kv_slot_ = -1;
    // Refcounts for cache slots held by active (prefilling/decoding) requests.
    std::vector<std::pair<int, int>> live_slot_holds_;
    bool slot_held_live(int slot) const;
    bool prunes_superseded_ = false;
    bool record_evictions_ = false;
    std::vector<Evicted> evicted_log_;
    // Log entries_[idx] into evicted_log_ (when recording) before an erase.
    void record_eviction(int idx);
    Evicted evicted_record(const LruEntry & entry) const;
    size_t resident_bytes_ = 0;

    // Full-cache state
    bool full_disabled_ = true;
    int  full_cap_ = 0;
    int  full_slot_base_ = 0;
    int  full_next_slot_ = 0;

    struct FullLruEntry {
        PrefixHash     hash;
        FullCacheEntry entry;
    };
    std::vector<FullLruEntry> full_entries_;
    int full_reserved_slot_ = -1;
    PrefixHash full_pending_evict_key_{};
    bool full_has_pending_evict_ = false;
    // Atomic so /props can read them from a client thread without
    // tearing across the daemon thread's increments. Relaxed ordering
    // is sufficient — no synchronization with other state required.
    std::atomic<int64_t> lifetime_hits_{0};       // inline cache hits
    std::atomic<uint64_t> resident_bytes_count_{0};
    std::atomic<uint64_t> max_resident_bytes_published_{0};   // /props mirror of max_resident_bytes_
    std::atomic<uint64_t> budget_skips_{0};
    std::atomic<uint64_t> capture_attempts_{0};
    std::atomic<uint64_t> capture_failures_{0};
    std::atomic<uint64_t> capture_stall_us_total_{0};
    std::atomic<uint64_t> capture_stall_us_max_{0};
    std::atomic<uint64_t> restore_attempts_{0};
    std::atomic<uint64_t> restore_invalidations_{0};
    std::atomic<uint64_t> restore_stall_us_total_{0};
    std::atomic<uint64_t> restore_stall_us_max_{0};
    std::atomic<int64_t> full_lifetime_hits_{0};  // full-compress cache hits
    std::atomic<int64_t> full_disk_bytes_{0};     // best-effort snapshot of disk usage
    // Atomic mirrors of `entries_.size()` and `full_entries_.size()`.
    // The vectors themselves are mutated only on the daemon thread
    // under the daemon's serialised request loop, but `/props` reads
    // happen from the client thread — calling `.size()` there is a
    // data race per the C++ memory model. Bump these alongside every
    // push_back / erase / clear so the public introspection counters
    // stay well-defined. (Codex r1 P2 follow-up.)
    std::atomic<int64_t> entries_size_count_{0};       // mirrors entries_.size()
    std::atomic<int64_t> full_entries_size_count_{0};  // mirrors full_entries_.size()

    // Helpers
    void ensure_len_index() const;
    bool is_strict_prefix_entry(int anc_idx, int desc_idx) const;
    int find_entry(const PrefixHash & h) const;
    int find_slot_entry(int slot) const;
    // Index of the dense entry that extends state-only entries_[idx]; -1 when none.
    int kv_source_index(int idx) const;
    // Bytes a commit over entries_[idx] frees: all of it, or what a state
    // backup of it gives back.
    size_t superseded_credit(int idx) const;
    // Indices of entries a new entry for ids[0, len) supersedes: its strict
    // prefixes except the shallowest and protected pins.
    std::vector<int> superseded_entries(const int32_t * ids, size_t len) const;
    // select_inline_evict_victim over the entries in LRU order.
    int pick_evict_victim(int skip_index) const;
    void erase_inline_entry(int idx);
    void move_to_end(int idx);
    std::pair<int, int> lookup_impl(
        const std::vector<int32_t> & prompt_ids,
        int max_prefix_tokens,
        bool record_hit,
        const std::vector<int> * precomputed_boundaries = nullptr,
        const std::function<bool(int slot, int tokens)> & slot_usable = {});
    bool inline_reservation_active(uint64_t id) const;
    void release_inline_reservation(uint64_t id);
    // A capture in flight writes this slot or evicts its entry
    // (capture_holds).
    bool capture_holds(int slot) const;
    // A capture in flight counts this slot's entry as freed.
    bool slot_credited(int slot) const;
    const ActiveReservation * find_active_reservation(uint64_t id) const;
    bool commit_inline_reservation(InlineReservation & reservation,
                                   const std::vector<int32_t> & prompt_ids,
                                   int committed_cut, size_t resident_bytes,
                                   bool protect);
    void abort_inline_reservation(InlineReservation & reservation);
    // Drops the further entries the reservation's resident-budget plan
    // evicts. Their payloads left RAM in KvCache::clear_for_capture.
    void erase_extra_victims(const InlineReservation & reservation);
    void replace_inline_entry(int slot, int target_cut,
                              const std::vector<int32_t> & prompt_ids,
                              bool protect, size_t resident_bytes,
                              bool background = false);

    int find_full_entry(const PrefixHash & h) const;
    void erase_full_entry(int idx);
    void move_full_to_end(int idx);
};

}  // namespace luce::common
