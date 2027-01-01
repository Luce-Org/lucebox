// Prefix cache implementation.

#include "common/kv/prefix_cache.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <chrono>

namespace luce::common {

// ─── Fast structural prefix hashing ───────────────────────────────────────

static inline uint64_t prefix_hash64_step(uint64_t h, int32_t tok) {
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9e3779b97f4a7c15ULL;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return h;
}

static uint64_t prefix_rolling_hash64(const int32_t * ids, int len) {
    uint64_t h = 0;
    for (int i = 0; i < len; ++i) {
        h = prefix_hash64_step(h, ids[i]);
    }
    return h;
}

// ─── Prefix-aware eviction ──────────────────────────────────────────────

// True iff `a` is a strict (shorter) prefix of b[0, b_len).
static bool is_strict_prefix(const std::vector<int32_t> & a,
                             const int32_t * b, size_t b_len) {
    return a.size() < b_len && std::equal(a.begin(), a.end(), b);
}

int select_inline_evict_victim(const std::vector<const std::vector<int32_t> *> & ids_lru,
                               const std::vector<bool> * protected_lru,
                               int skip_index,
                               const std::vector<bool> * held_lru,
                               const std::vector<bool> * background_lru,
                               const std::vector<int> * grace_lru) {
    const int n = (int)ids_lru.size();
    if (n <= 0) return 0;
    auto is_protected = [&](int i) {
        return protected_lru && i >= 0 && i < (int)protected_lru->size() &&
               (*protected_lru)[(size_t)i];
    };
    // Never a victim, like the restore source, but still an ancestor or a
    // descendant of the others.
    auto is_skipped = [&](int i) {
        return i == skip_index ||
               (held_lru && i < (int)held_lru->size() && (*held_lru)[(size_t)i]);
    };

    // Precompute prefix-tree relationships (is_ancestor, has_ancestor,
    // behind_served) without O(N^2 * L) full-vector std::equal() scans.
    std::vector<bool> is_ancestor((size_t)n, false);
    std::vector<bool> has_ancestor((size_t)n, false);
    std::vector<bool> behind_served((size_t)n, false);

    if (n > 1) {
        struct EntryMeta {
            size_t len;
            uint64_t hash64;
            int idx;
        };
        std::vector<EntryMeta> metas((size_t)n);
        std::vector<size_t> uniq_lens;
        uniq_lens.reserve((size_t)n);
        size_t max_len = 0;
        for (int i = 0; i < n; ++i) {
            const size_t l = ids_lru[(size_t)i]->size();
            metas[(size_t)i] = {l, 0, i};
            uniq_lens.push_back(l);
            if (l > max_len) max_len = l;
        }
        std::sort(uniq_lens.begin(), uniq_lens.end());
        uniq_lens.erase(std::unique(uniq_lens.begin(), uniq_lens.end()), uniq_lens.end());

        if (uniq_lens.size() > 1) {
            for (int i = 0; i < n; ++i) {
                const auto & vec = *ids_lru[(size_t)i];
                // Entries at max_len can never be strict prefixes of any other entry.
                if (vec.size() < max_len) {
                    metas[(size_t)i].hash64 =
                        prefix_rolling_hash64(vec.data(), (int)vec.size());
                }
            }
            std::vector<EntryMeta> buckets = metas;
            std::sort(buckets.begin(), buckets.end(),
                [](const EntryMeta & a, const EntryMeta & b) {
                    if (a.len != b.len) return a.len < b.len;
                    if (a.hash64 != b.hash64) return a.hash64 < b.hash64;
                    return a.idx < b.idx;
                });

            std::vector<int> desc_order((size_t)n);
            for (int i = 0; i < n; ++i) desc_order[(size_t)i] = i;
            std::sort(desc_order.begin(), desc_order.end(),
                [&](int a, int b) { return metas[(size_t)a].len > metas[(size_t)b].len; });

            std::vector<int> parent_of((size_t)n, -1);
            std::vector<uint64_t> prefix_hashes(uniq_lens.size(), 0);

            auto find_bucket = [&](size_t len, uint64_t h) -> std::pair<int, int> {
                auto it = std::lower_bound(buckets.begin(), buckets.end(),
                    EntryMeta{len, h, -1},
                    [](const EntryMeta & a, const EntryMeta & b) {
                        if (a.len != b.len) return a.len < b.len;
                        return a.hash64 < b.hash64;
                    });
                const int start = (int)(it - buckets.begin());
                int end = start;
                while (end < n && buckets[(size_t)end].len == len &&
                       buckets[(size_t)end].hash64 == h) {
                    ++end;
                }
                return {start, end};
            };

            // Process entries longest-to-shortest and link each entry to its
            // deepest strict-prefix ancestor (parent_of[j]). Because strict
            // prefix is transitive, walking parent_of covers all ancestor/
            // descendant relationships in O(N * L) hash steps and O(N)
            // std::equal() checks.
            for (int j : desc_order) {
                const size_t len_j = metas[(size_t)j].len;
                auto it_m = std::lower_bound(uniq_lens.begin(), uniq_lens.end(), len_j);
                const int m_count = (int)(it_m - uniq_lens.begin());
                if (m_count <= 0) continue;

                const auto & vec_j = *ids_lru[(size_t)j];
                const size_t max_prefix_len = uniq_lens[(size_t)(m_count - 1)];
                uint64_t h = 0;
                int m = 0;
                if (uniq_lens[0] == 0) {
                    prefix_hashes[0] = 0;
                    m = 1;
                }
                for (size_t p = 0; p < max_prefix_len; ++p) {
                    h = prefix_hash64_step(h, vec_j[p]);
                    if (m < m_count && p + 1 == uniq_lens[(size_t)m]) {
                        prefix_hashes[(size_t)m] = h;
                        ++m;
                    }
                }

                for (int k = m_count - 1; k >= 0; --k) {
                    const size_t cand_len = uniq_lens[(size_t)k];
                    const auto range = find_bucket(cand_len, prefix_hashes[(size_t)k]);
                    int matched_parent = -1;
                    for (int b = range.first; b < range.second; ++b) {
                        const int i = buckets[(size_t)b].idx;
                        const auto & vec_i = *ids_lru[(size_t)i];
                        if (std::equal(vec_i.begin(), vec_i.end(), vec_j.begin())) {
                            is_ancestor[(size_t)i] = true;
                            if (matched_parent < 0) matched_parent = i;
                        }
                    }
                    if (matched_parent >= 0) {
                        has_ancestor[(size_t)j] = true;
                        parent_of[(size_t)j] = matched_parent;
                        break;
                    }
                }
            }

            if (skip_index >= 0 && skip_index < n) {
                int p = parent_of[(size_t)skip_index];
                while (p >= 0) {
                    const size_t p_len = metas[(size_t)p].len;
                    const uint64_t p_hash = metas[(size_t)p].hash64;
                    const auto range = find_bucket(p_len, p_hash);
                    if (range.second - range.first == 1) {
                        behind_served[(size_t)p] = true;
                    } else {
                        const auto & vec_p = *ids_lru[(size_t)p];
                        for (int b = range.first; b < range.second; ++b) {
                            const int idx = buckets[(size_t)b].idx;
                            if (idx == p ||
                                std::equal(vec_p.begin(), vec_p.end(),
                                           ids_lru[(size_t)idx]->begin())) {
                                behind_served[(size_t)idx] = true;
                            }
                        }
                    }
                    p = parent_of[(size_t)p];
                }
            }
        }
    }

    // A turn kept between a conversation's head and its newest snapshot only
    // serves an edit of the last message: it goes first. Not the ones behind
    // skip_index: that conversation is being served, and its way back is
    // worth more than the leaf of one that is not (they go once no such
    // leaf is left, below).
    for (int i = 0; i < n; i++) {
        if (is_skipped(i) || is_protected(i) || behind_served[(size_t)i]) continue;
        if (is_ancestor[(size_t)i] && has_ancestor[(size_t)i]) return i;
    }
    // Oldest-first scan: prefer an unprotected background leaf first, then an
    // unprotected foreground leaf (sparing a large leaf with grace when a much
    // smaller leaf <= 1/4 its size exists), so sticky tools pins and active
    // foreground conversations survive short batch traffic.
    int oldest_bg_leaf = -1;
    int oldest_fg_leaf = -1;
    int oldest_protected_leaf = -1;
    for (int i = 0; i < n; i++) {
        if (is_skipped(i)) continue;
        if (is_ancestor[(size_t)i]) continue;
        if (!is_protected(i)) {
            const bool is_bg = background_lru && i < (int)background_lru->size() &&
                               (*background_lru)[(size_t)i];
            if (is_bg) {
                if (oldest_bg_leaf < 0) oldest_bg_leaf = i;
            } else if (oldest_fg_leaf < 0) {
                oldest_fg_leaf = i;
            }
        } else if (oldest_protected_leaf < 0) {
            oldest_protected_leaf = i;
        }
    }
    if (oldest_bg_leaf >= 0) return oldest_bg_leaf;
    if (oldest_fg_leaf >= 0) {
        const int grace = (grace_lru && oldest_fg_leaf < (int)grace_lru->size())
            ? (*grace_lru)[(size_t)oldest_fg_leaf] : 0;
        if (grace > 0) {
            const size_t large_len = ids_lru[(size_t)oldest_fg_leaf]->size();
            for (int j = 0; j < n; ++j) {
                if (j == oldest_fg_leaf || is_skipped(j) || is_protected(j) ||
                    is_ancestor[(size_t)j]) continue;
                if (ids_lru[(size_t)j]->size() * 4 <= large_len) {
                    return j;
                }
            }
        }
        return oldest_fg_leaf;
    }
    // No other conversation has a leaf to give: the served one's own turns.
    for (int i = 0; i < n; i++) {
        if (is_skipped(i) || is_protected(i) || !behind_served[(size_t)i]) continue;
        if (is_ancestor[(size_t)i] && has_ancestor[(size_t)i]) return i;
    }
    if (skip_index >= 0) {
        // No unprotected leaf outside the restore source — e.g. a linearly
        // growing conversation whose only leaf is the restore source itself.
        // Evict the shallowest non-protected ancestor (its KV is subsumed by
        // every deeper entry) so the new snapshot lands in a different slot
        // and the restore point can slide forward. Never the protected tools
        // pin, never the restore source.
        int shallowest_ancestor = -1;
        for (int i = 0; i < n; i++) {
            if (is_skipped(i) || is_protected(i)) continue;
            if (!is_ancestor[(size_t)i]) continue;
            if (shallowest_ancestor < 0 ||
                ids_lru[i]->size() < ids_lru[(size_t)shallowest_ancestor]->size()) {
                shallowest_ancestor = i;
            }
        }
        if (shallowest_ancestor >= 0) return shallowest_ancestor;
    }
    // Every other leaf is a pin. Give up the least recently used one: its
    // head costs one re-prefill, while refusing leaves the restored
    // conversation unable to save any later turn. A leaf is never an
    // ancestor of the restore source.
    if (oldest_protected_leaf >= 0) return oldest_protected_leaf;
    // Only the restore source, held entries and their ancestors remain.
    // Without either this is unreachable: the longest entry is always a leaf.
    return skip_index >= 0 || held_lru ? -1 : 0;
}

// ─── PrefixCache ────────────────────────────────────────────────────────

PrefixCache::PrefixCache(int cap, const Tokenizer & tokenizer,
                         size_t max_resident_bytes)
    : cap_(std::min(cap, MAX_CACHE_SLOTS))
    , max_resident_bytes_(max_resident_bytes)
    , resident_budget_bounded_(max_resident_bytes > 0)
{
    max_resident_bytes_published_.store(max_resident_bytes_, std::memory_order_relaxed);
    if (cap_ <= 0) {
        disabled_ = true;
        cap_ = 0;
        return;
    }
    if (!resolve_chat_markers(tokenizer, markers_)) {
        std::fprintf(stderr, "[pc] could not resolve chat markers; prefix cache disabled\n");
        disabled_ = true;
        cap_ = 0;
        return;
    }
    disabled_ = false;
    if (resident_budget_bounded_) {
        std::fprintf(stderr, "[pc] enabled: cap=%d family=%s resident_budget=%zu MiB\n",
                     cap_.load(std::memory_order_relaxed), markers_.family.c_str(), max_resident_bytes_ / (1024 * 1024));
    } else {
        std::fprintf(stderr, "[pc] enabled: cap=%d family=%s\n",
                     cap_.load(std::memory_order_relaxed), markers_.family.c_str());
    }
}

// ── LRU & structural index helpers ──────────────────────────────────────

void PrefixCache::ensure_len_index() const {
    if (!len_index_dirty_) return;
    len_index_.clear();
    len_index_.reserve(entries_.size());
    for (int i = 0; i < (int)entries_.size(); ++i) {
        const LruEntry & e = entries_[(size_t)i];
        len_index_.push_back({(int)e.ids.size(), i, e.fp64, e.rolling_hash64});
    }
    std::sort(len_index_.begin(), len_index_.end(),
        [](const LenIndexEntry & a, const LenIndexEntry & b) {
            if (a.len != b.len) return a.len < b.len;
            return a.idx < b.idx;
        });
    len_index_dirty_ = false;
}

bool PrefixCache::is_strict_prefix_entry(int anc_idx, int desc_idx) const {
    const LruEntry & anc = entries_[(size_t)anc_idx];
    const LruEntry & desc = entries_[(size_t)desc_idx];
    if (anc.ids.size() >= desc.ids.size()) return false;
    if (anc.fp64 != prefix_fp64(desc.ids.data(), (int)anc.ids.size())) return false;
    return std::equal(anc.ids.begin(), anc.ids.end(), desc.ids.begin());
}

int PrefixCache::find_entry(const PrefixHash & h) const {
    for (int i = 0; i < (int)entries_.size(); i++) {
        if (entries_[i].hash == h) return i;
    }
    return -1;
}

int PrefixCache::find_slot_entry(int slot) const {
    for (int i = 0; i < (int)entries_.size(); ++i) {
        if (entries_[(size_t)i].slot == slot) return i;
    }
    return -1;
}

int PrefixCache::kv_source_index(int idx) const {
    if (idx < 0 || idx >= (int)entries_.size() || !entries_[(size_t)idx].state_only) return -1;
    // Most recently used first: the live conversation's own snapshot when it
    // has one. A slot a capture in flight writes or evicts is not a source.
    for (int i = (int)entries_.size() - 1; i >= 0; --i) {
        const auto & other = entries_[(size_t)i];
        if (i == idx || other.state_only || !other.dense_kv || capture_holds(other.slot)) continue;
        if (is_strict_prefix_entry(idx, i)) return i;
    }
    return -1;
}

int PrefixCache::kv_source_slot(int slot) const {
    const int source = kv_source_index(find_slot_entry(slot));
    return source < 0 ? -1 : entries_[(size_t)source].slot;
}

int PrefixCache::fast_cached_prefix_len(
        const std::vector<int32_t> & prompt_ids) const {
    if (disabled() || entries_.empty() || prompt_ids.size() <= 1) return 0;
    const int limit = (int)prompt_ids.size() - 1;
    ensure_len_index();
    auto end_it = std::upper_bound(
        len_index_.begin(), len_index_.end(), limit,
        [](int val, const LenIndexEntry & e) { return val < e.len; });
    int cur_pos = static_cast<int>(end_it - len_index_.begin());
    int cached_fp_len = -1;
    uint64_t cached_fp = 0;
    while (cur_pos > 0) {
        const int group_len = len_index_[(size_t)(cur_pos - 1)].len;
        int group_start = cur_pos - 1;
        while (group_start > 0 && len_index_[(size_t)(group_start - 1)].len == group_len) {
            --group_start;
        }
        if (group_len <= 0) break;
        if (cached_fp_len != group_len) {
            cached_fp_len = group_len;
            cached_fp = prefix_fp64(prompt_ids.data(), group_len);
        }
        for (int k = group_start; k < cur_pos; ++k) {
            const LenIndexEntry & ie = len_index_[(size_t)k];
            if (ie.fp64 != cached_fp) continue;
            const LruEntry & e = entries_[(size_t)ie.idx];
            if (!std::equal(e.ids.begin(), e.ids.end(), prompt_ids.begin())) continue;
            if (e.state_only && kv_source_index(ie.idx) < 0) continue;
            return group_len;
        }
        cur_pos = group_start;
    }
    return 0;
}

int PrefixCache::tokens(int slot) const {
    const int idx = find_slot_entry(slot);
    return idx < 0 ? 0 : (int)entries_[(size_t)idx].ids.size();
}

bool PrefixCache::state_only(int slot) const {
    const int idx = find_slot_entry(slot);
    return idx >= 0 && entries_[(size_t)idx].state_only;
}

void PrefixCache::mark_state_only(int slot, size_t resident_bytes) {
    const int idx = find_slot_entry(slot);
    if (idx < 0) return;
    auto & entry = entries_[(size_t)idx];
    resident_bytes_ = entry.resident_bytes <= resident_bytes_
        ? resident_bytes_ - entry.resident_bytes : 0;
    entry.resident_bytes = resident_bytes;
    resident_bytes_ += resident_bytes;
    resident_bytes_count_.store((uint64_t)resident_bytes_, std::memory_order_relaxed);
    entry.state_only = true;
    entry.edit_backup = true;
    // Never written to disk: it is not a whole state.
    entry.disk_key_len = 0;
    entry.aux.clear();
}

std::vector<int> PrefixCache::take_orphaned_state_backups(std::vector<int> * tokens) {
    std::vector<int> slots;
    for (int i = (int)entries_.size() - 1; i >= 0; --i) {
        const auto & entry = entries_[(size_t)i];
        if (!entry.state_only) continue;
        if (slot_reserved(entry.slot) || slot_held_live(entry.slot)) continue;
        bool extended = false;
        for (int j = 0; j < (int)entries_.size(); ++j) {
            const auto & other = entries_[(size_t)j];
            if (!other.state_only && other.dense_kv && is_strict_prefix_entry(i, j)) {
                extended = true;
                break;
            }
        }
        if (extended) continue;
        slots.push_back(entry.slot);
        if (tokens) tokens->push_back((int)entry.ids.size());
        erase_inline_entry(i);
    }
    if (!slots.empty()) {
        std::fprintf(stderr,
            "[pc] dropped %zu state backup(s) whose deeper snapshot left\n", slots.size());
    }
    return slots;
}

size_t PrefixCache::superseded_credit(int idx) const {
    const auto & entry = entries_[(size_t)idx];
    if (state_backup_bytes_ == 0) return entry.resident_bytes;
    if (entry.state_only) return 0;
    return entry.resident_bytes > state_backup_bytes_
        ? entry.resident_bytes - state_backup_bytes_ : 0;
}

void PrefixCache::erase_inline_entry(int idx) {
    if (idx < 0 || idx >= (int)entries_.size()) return;
    const size_t bytes = entries_[(size_t)idx].resident_bytes;
    resident_bytes_ = bytes <= resident_bytes_ ? resident_bytes_ - bytes : 0;
    resident_bytes_count_.store(
        (uint64_t)resident_bytes_, std::memory_order_relaxed);
    entries_.erase(entries_.begin() + idx);
    len_index_dirty_ = true;
    entries_size_count_.fetch_sub(1, std::memory_order_relaxed);
}

void PrefixCache::move_to_end(int idx) {
    if (idx < 0 || idx >= (int)entries_.size()) return;
    auto e = std::move(entries_[idx]);
    entries_.erase(entries_.begin() + idx);
    entries_.push_back(std::move(e));
    len_index_dirty_ = true;
}

int PrefixCache::find_full_entry(const PrefixHash & h) const {
    for (int i = 0; i < (int)full_entries_.size(); i++) {
        if (full_entries_[i].hash == h) return i;
    }
    return -1;
}

void PrefixCache::move_full_to_end(int idx) {
    if (idx < 0 || idx >= (int)full_entries_.size()) return;
    auto e = std::move(full_entries_[idx]);
    full_entries_.erase(full_entries_.begin() + idx);
    full_entries_.push_back(std::move(e));
}

// ── Inline prefix cache ─────────────────────────────────────────────────

std::pair<int, int> PrefixCache::lookup(
        const std::vector<int32_t> & prompt_ids) {
    return lookup_impl(
        prompt_ids, (int)prompt_ids.size(), /*record_hit=*/true);
}

std::pair<int, int> PrefixCache::lookup_candidate(
        const std::vector<int32_t> & prompt_ids,
        int max_prefix_tokens,
        const std::vector<int> * precomputed_boundaries,
        const std::function<bool(int slot, int tokens)> & slot_usable) {
    return lookup_impl(
        prompt_ids, max_prefix_tokens, /*record_hit=*/false,
        precomputed_boundaries, slot_usable);
}

std::pair<int, int> PrefixCache::lookup_impl(
        const std::vector<int32_t> & prompt_ids,
        int max_prefix_tokens,
        bool record_hit,
        const std::vector<int> * precomputed_boundaries,
        const std::function<bool(int slot, int tokens)> & slot_usable) {
    (void)precomputed_boundaries;
    if (disabled_ || max_prefix_tokens <= 0 || entries_.empty()) return {-1, 0};

    const int limit = std::min<int>((int)prompt_ids.size(), max_prefix_tokens);
    if (limit <= 0) return {-1, 0};

    ensure_len_index();
    auto end_it = std::upper_bound(
        len_index_.begin(), len_index_.end(), limit,
        [](int val, const LenIndexEntry & e) { return val < e.len; });
    if (end_it == len_index_.begin()) return {-1, 0};

    int best_slot = -1, best_len = 0;
    int best_idx = -1;
    // A state-only entry restores with the rows of a deeper resident one.
    const auto usable = [&](int idx) {
        if (entries_[(size_t)idx].state_only) {
            const int src = kv_source_index(idx);
            if (src < 0) return false;
            if (slot_usable &&
                !slot_usable(entries_[(size_t)src].slot,
                             (int)entries_[(size_t)src].ids.size())) {
                return false;
            }
        }
        return !slot_usable ||
               slot_usable(entries_[(size_t)idx].slot,
                           (int)entries_[(size_t)idx].ids.size());
    };

    // Scan indexed lengths from longest (<= limit) down to shortest. Entries
    // within each length group are ordered by ascending `idx`, so iterating a
    // group forward picks the oldest usable match and stops immediately once
    // the longest matching prefix is found.
    int cur_pos = static_cast<int>(end_it - len_index_.begin());
    int cached_fp_len = -1;
    uint64_t cached_fp = 0;
    int fp_collisions = 0;
    std::vector<uint64_t> prompt_rolling;

    while (cur_pos > 0) {
        const int group_len = len_index_[(size_t)(cur_pos - 1)].len;
        int group_start = cur_pos - 1;
        while (group_start > 0 && len_index_[(size_t)(group_start - 1)].len == group_len) {
            --group_start;
        }
        if (group_len <= 0) break;

        if (cached_fp_len != group_len) {
            cached_fp_len = group_len;
            cached_fp = prefix_fp64(prompt_ids.data(), group_len);
        }

        for (int k = group_start; k < cur_pos; ++k) {
            const LenIndexEntry & ie = len_index_[(size_t)k];
            if (ie.fp64 != cached_fp) continue;
            if (!prompt_rolling.empty() &&
                ie.rolling_hash64 != prompt_rolling[(size_t)group_len - 1]) {
                continue;
            }
            const auto & e = entries_[(size_t)ie.idx];
            if (!std::equal(e.ids.begin(), e.ids.end(), prompt_ids.begin())) {
                if (++fp_collisions >= 2 && prompt_rolling.empty()) {
                    prompt_rolling.resize((size_t)group_len);
                    uint64_t h = 0;
                    for (int p = 0; p < group_len; ++p) {
                        h = prefix_hash64_step(h, prompt_ids[(size_t)p]);
                        prompt_rolling[(size_t)p] = h;
                    }
                }
                continue;
            }
            if (!usable(ie.idx)) continue;
            best_slot = e.slot;
            best_len = group_len;
            best_idx = ie.idx;
            break;
        }
        if (best_idx >= 0) break;
        cur_pos = group_start;
    }

    if (best_idx >= 0 && record_hit)
        record_inline_hit(best_slot, best_len, prompt_ids.size());
    return {best_slot, best_len};
}

void PrefixCache::record_inline_hit(
        int slot, int prefix_len, size_t prompt_len) {
    // The snapshot whose rows a state-only hit restores with is used too.
    if (const int source = find_slot_entry(kv_source_slot(slot)); source >= 0) {
        move_to_end(source);
    }
    for (int i = 0; i < (int)entries_.size(); ++i) {
        if (entries_[(size_t)i].slot != slot ||
            (int)entries_[(size_t)i].ids.size() != prefix_len) continue;
        move_to_end(i);
        lifetime_hits_.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr,
            "[pc] lookup hit slot=%d prefix_len=%d (of %zu total)\n",
            slot, prefix_len, prompt_len);
        return;
    }
}

PrefixCache::InlineReservation::InlineReservation(
        PrefixCache * cache, uint64_t id, int slot, int target_cut,
        PrefixHash victim, bool has_victim, bool protect, bool background)
    : cache_(cache), id_(id), slot_(slot), target_cut_(target_cut),
      victim_(victim), has_victim_(has_victim), protect_(protect),
      background_(background) {}

PrefixCache::InlineReservation::~InlineReservation() { cancel(); }

PrefixCache::InlineReservation::InlineReservation(
        InlineReservation && other) noexcept {
    take(std::move(other));
}

PrefixCache::InlineReservation &
PrefixCache::InlineReservation::operator=(
        InlineReservation && other) noexcept {
    if (this != &other) {
        cancel();
        take(std::move(other));
    }
    return *this;
}

bool PrefixCache::InlineReservation::active() const {
    return cache_ && cache_->inline_reservation_active(id_);
}

std::vector<int> PrefixCache::InlineReservation::extra_victim_slots() const {
    std::vector<int> out;
    const ActiveReservation * active =
        cache_ ? cache_->find_active_reservation(id_) : nullptr;
    if (!active) return out;
    for (size_t i = 0; i < active->extra_victims.size(); ++i) {
        const int idx = cache_->find_entry(active->extra_victims[i]);
        if (idx >= 0 && cache_->entries_[(size_t)idx].slot == active->extra_slots[i]) {
            out.push_back(active->extra_slots[i]);
        }
    }
    return out;
}

bool PrefixCache::InlineReservation::commit(
        const std::vector<int32_t> & prompt_ids,
        size_t resident_bytes, bool protect) {
    if (!active()) {
        clear();
        return false;
    }
    return cache_->commit_inline_reservation(
        *this, prompt_ids, target_cut_, resident_bytes, protect);
}

bool PrefixCache::InlineReservation::commit_at(
        const std::vector<int32_t> & prompt_ids, int committed_cut,
        size_t resident_bytes, bool protect) {
    if (!active()) {
        clear();
        return false;
    }
    return cache_->commit_inline_reservation(
        *this, prompt_ids, committed_cut, resident_bytes, protect);
}

void PrefixCache::InlineReservation::cancel() {
    if (cache_) cache_->release_inline_reservation(id_);
    clear();
}

void PrefixCache::InlineReservation::abort() {
    if (active()) {
        cache_->abort_inline_reservation(*this);
    } else {
        clear();
    }
}

void PrefixCache::InlineReservation::clear() {
    cache_ = nullptr;
    id_ = 0;
    slot_ = -1;
    target_cut_ = 0;
    victim_ = {};
    has_victim_ = false;
    protect_ = false;
    background_ = false;
}

void PrefixCache::InlineReservation::take(InlineReservation && other) {
    cache_ = other.cache_;
    id_ = other.id_;
    slot_ = other.slot_;
    target_cut_ = other.target_cut_;
    victim_ = other.victim_;
    has_victim_ = other.has_victim_;
    protect_ = other.protect_;
    background_ = other.background_;
    other.clear();
}

bool PrefixCache::inline_reservation_active(uint64_t id) const {
    return find_active_reservation(id) != nullptr;
}

const PrefixCache::ActiveReservation *
PrefixCache::find_active_reservation(uint64_t id) const {
    if (id == 0) return nullptr;
    for (const auto & active : active_reservations_) {
        if (active.id == id) return &active;
    }
    return nullptr;
}

void PrefixCache::release_inline_reservation(uint64_t id) {
    for (size_t i = 0; i < active_reservations_.size(); ++i) {
        if (active_reservations_[i].id == id) {
            active_reservations_.erase(active_reservations_.begin() + (std::ptrdiff_t)i);
            return;
        }
    }
}

bool PrefixCache::slot_reserved(int slot) const {
    return (slot >= 0 && (slot == planning_kv_slot_ || slot == full_reserved_slot_)) ||
           capture_holds(slot);
}

bool PrefixCache::capture_holds(int slot) const {
    for (const auto & active : active_reservations_) {
        if (active.slot == slot) return true;
        for (const int extra : active.extra_slots) {
            if (extra == slot) return true;
        }
    }
    return false;
}

bool PrefixCache::slot_credited(int slot) const {
    for (const auto & active : active_reservations_) {
        for (const int credited : active.credited_slots) {
            if (credited == slot) return true;
        }
    }
    return false;
}

namespace {
// The whole value as a non-negative int, else `fallback` (also when unset).
int env_nonneg_int(const char * name, int fallback) {
    const char * v = std::getenv(name);
    if (!v || !*v) return fallback;
    char * end = nullptr;
    errno = 0;
    const long n = std::strtol(v, &end, 10);
    if (errno != 0 || *end != '\0' || n < 0 || n > INT_MAX) {
        std::fprintf(stderr, "[pc] ignoring %s=%s (want a non-negative integer); using %d\n",
                     name, v, fallback);
        return fallback;
    }
    return (int) n;
}
}  // namespace

PrefixCache::InlineReservation PrefixCache::reserve_inline_snap(
        const std::vector<int32_t> & prompt_ids,
        int restored_prefix_len,
        bool prefer_tools_boundary,
        int forced_cut,
        int restore_source_slot,
        InlineSnapshotSize estimate_bytes,
        int reachable_from,
        int restore_point_spacing,
        bool forced_cut_learned,
        int restore_kv_slot,
        const std::vector<int> * precomputed_boundaries,
        bool credit_superseded,
        bool background,
        bool first_point) {
    if (disabled_ || (resident_budget_bounded_ && max_resident_bytes_ == 0)) return {};
    // The rows this request restores with stay where they are while it is
    // planned: slot_reserved() answers for them until the plan is made.
    struct PlanningScope {
        int & slot;
        ~PlanningScope() { slot = -1; }
    } planning_scope{planning_kv_slot_};
    planning_kv_slot_ = restore_kv_slot;

    std::vector<int> computed_candidates;
    const std::vector<int> & candidates = precomputed_boundaries
        ? *precomputed_boundaries
        : (computed_candidates = find_all_boundaries(prompt_ids, markers_));
    // A conversation's first turn (one message past a head it did not
    // restore) saves its system head, which every new conversation on that
    // head restores; each later turn saves its end. Tool requests keep their
    // system/tools head pinned until it is restored (prefer_tools_boundary).
    bool prefer_head = prefer_tools_boundary ||
        (candidates.size() == 2 && restored_prefix_len < candidates.front());
    // A long tail past a short head (a first turn, cold or with only the
    // shared head restored): snapshot at the last message boundary instead of
    // the head, or the first follow-up re-prefills the whole turn. Only a
    // short head gives up its own pin this way, so a new conversation that
    // shares it re-prefills at most LUCE_PC_DEEP_FIRST_MAX_HEAD tokens
    // (default 2048). LUCE_PC_DEEP_FIRST_MIN is the tail length that triggers
    // it (default 4096 tokens; 0 keeps the head pin). Values that are not a
    // whole non-negative integer keep the defaults.
    // An explicit forced pin still ahead of the restored prefix (pin_end)
    // wins and keeps its protection; a learned one (the shared-prefix cut)
    // yields like the head. A prompt the resident budget could never hold
    // keeps the head pin instead of saving nothing.
    static const int deep_first_min = env_nonneg_int("LUCE_PC_DEEP_FIRST_MIN", 4096);
    static const int deep_first_max_head = env_nonneg_int("LUCE_PC_DEEP_FIRST_MAX_HEAD", 2048);
    const auto deep_candidate_fits = [&]() {
        if (!resident_budget_bounded_) return true;
        const int deep_cut = !candidates.empty() ? candidates.back() : (int) prompt_ids.size();
        const size_t bytes = estimate_bytes ? estimate_bytes(deep_cut) : 0;
        return bytes != 0 && bytes <= max_resident_bytes_;
    };
    if (deep_first_min > 0 && prefer_head && !candidates.empty() &&
        restored_prefix_len <= candidates.front() &&
        (forced_cut <= restored_prefix_len || forced_cut_learned) &&
        candidates.front() <= deep_first_max_head &&
        (int) prompt_ids.size() - candidates.front() >= deep_first_min &&
        deep_candidate_fits()) {
        prefer_head = false;
        prefer_tools_boundary = false;
        if (forced_cut_learned) forced_cut = 0;
    }
    int target_cut = 0;
    bool forced = false;
    const int floor = std::max(reachable_from, min_capture_tokens_);
    const int force_floor = forced_cut_learned ? floor : reachable_from;
    if (should_force_inline_snapshot_boundary(
            candidates, (int)prompt_ids.size(), restored_prefix_len,
            prefer_tools_boundary, forced_cut, force_floor)) {
        target_cut = forced_cut;
        forced = true;
    } else {
        target_cut = select_inline_snapshot_boundary(
            candidates, restored_prefix_len, prefer_head, floor);
    }
    if (restore_point_spacing > 0 && target_cut > 0 &&
        ((first_point && !forced) || target_cut != candidates.back())) {
        int point = 0;
        if (first_point && !forced) {
            // Chain captures from the first spaced point past the restored
            // prefix (followups deepen to the last boundary), so a stop
            // mid-prefill keeps the deepest landed checkpoint. Skip points
            // below the capture floor, or the reservation is rejected and
            // nothing lands.
            for (int p : spaced_restore_points(candidates, restore_point_spacing))
                if (p > restored_prefix_len && p >= floor && p <= target_cut) {
                    point = p;
                    break;
                }
        } else {
            for (int p : spaced_restore_points(candidates, restore_point_spacing))
                if (p <= target_cut) point = p;
        }
        if (point != target_cut) forced = false;
        target_cut = point > restored_prefix_len && point >= reachable_from ? point : 0;
    }
    if (target_cut <= 0) {
        // An expected no-op when the restored prefix already covers the next
        // boundary (single-turn prompts, or a cache-primed conversation): log
        // once only, so the diagnostic — a truncated boundary list from stray
        // chatml in content — stays visible without flooding long runs. The
        // HTTP layer may retry within a request, so this can otherwise fire
        // twice per turn.
        static std::atomic<bool> s_snap_blocked_logged{false};
        if (!s_snap_blocked_logged.exchange(true)) {
            std::fprintf(stderr,
                "[pc] inline snap blocked: boundaries=%zu restored=%d target<=0 "
                "(deepen target not past restored prefix; logged once)\n",
                candidates.size(), restored_prefix_len);
        }
        return {};
    }
    if (min_capture_tokens_ > 0 && target_cut < min_capture_tokens_ &&
        (!forced || forced_cut_learned)) {
        return {};
    }

    auto already_present = [&](const PrefixHash & h) {
        if (find_entry(h) >= 0) return true;
        for (const auto & active : active_reservations_) {
            if (active.key == h) return true;
        }
        return false;
    };
    auto key = hash_prefix(prompt_ids.data(), target_cut);
    if (already_present(key)) {
        if (!prefer_tools_boundary) return {};
        // Another request already cached or is capturing the shared system+tools head:
        // fall back to this conversation's deeper boundary so its next turn hits.
        const int deep_cut = select_inline_snapshot_boundary(
            candidates, std::max(restored_prefix_len, target_cut),
            /*prefer_head=*/false, floor);
        if (deep_cut <= target_cut) return {};
        target_cut = deep_cut;
        forced = false;
        key = hash_prefix(prompt_ids.data(), target_cut);
        if (already_present(key)) return {};
    }

    const bool protect = prefer_tools_boundary &&
        (forced || (!candidates.empty() && target_cut == candidates.front()));
    PrefixHash victim_key{};
    bool has_victim = false;
    int slot = -1;
    // Captures in flight hold their slots and budget until they resolve.
    int reserved_free_slots = 0;
    size_t pending_bytes = 0;
    for (const auto & active : active_reservations_) {
        if (!active.has_victim) ++reserved_free_slots;
        pending_bytes += active.bytes;
    }
    const auto log_no_slot = [&](const char * reason) {
        int pins = 0;
        for (const auto & entry : entries_) pins += entry.protect ? 1 : 0;
        std::fprintf(stderr,
            "[pc] inline snap skipped, %s: entries=%zu protected=%d "
            "in_flight=%zu cap=%d restore_slot=%d cut=%d\n",
            reason, entries_.size(), pins, active_reservations_.size(),
            cap_.load(std::memory_order_relaxed),
            restore_source_slot, target_cut);
    };
    if ((int)entries_.size() + reserved_free_slots >= cap_) {
        // At capacity — reserve a slot without evicting yet. Prefix-aware: prefer
        // the oldest leaf so shared ancestor prefixes (reused by later branches)
        // stay resident. Skip protected tools pins when an unprotected leaf
        // exists. The in-flight restore source is never a victim, so the new
        // snapshot lands in a different slot and the restore point can slide
        // forward past the deepest slot.
        const int victim = pick_evict_victim(
            restore_source_slot >= 0 ? find_slot_entry(restore_source_slot) : -1);
        if (victim < 0) {
            // Only the restore source, entries captures in flight hold and
            // their pinned ancestors remain. Skip this snapshot; the restore
            // point stays put rather than being destroyed.
            log_no_slot("no evictable entry");
            return {};
        }
        victim_key = entries_[(size_t)victim].hash;
        has_victim = true;
        slot = entries_[(size_t)victim].slot;
        if (victim != 0 || entries_[(size_t)victim].protect) {
            std::fprintf(stderr,
                "[pc] prefix-aware evict: victim idx=%d protect=%d (len=%zu) "
                "kept oldest ancestor (len=%zu)\n",
                victim, (int)entries_[(size_t)victim].protect,
                entries_[(size_t)victim].ids.size(),
                entries_.front().ids.size());
        }
    } else {
        // Below capacity, take a slot no committed entry owns. Round-robin
        // alone wraps onto live snapshots once invalidation or pruning has
        // freed slots elsewhere, evicting by slot position instead of age.
        // Skip the in-flight restore source too, so the new snapshot lands
        // in a different slot (the http_server/agent-replay guards would
        // cancel an unlucky collision, leaving the restore point pinned).
        for (int step = 0; step < cap_; ++step) {
            const int candidate = (next_slot_ + step) % cap_;
            if (candidate == restore_source_slot && cap_ > 1) continue;
            if (find_slot_entry(candidate) >= 0 || slot_reserved(candidate) ||
                slot_held_live(candidate)) continue;
            slot = candidate;
            break;
        }
        if (slot < 0) {
            log_no_slot("no free slot");
            return {};
        }
        next_slot_ = (slot + 1) % cap_;
    }

    size_t estimated_bytes = 0;
    std::vector<PrefixHash> extra_victims;
    std::vector<int> extra_slots;
    std::vector<int> credited_slots;
    if (resident_budget_bounded_) {
        estimated_bytes = estimate_bytes ? estimate_bytes(target_cut) : 0;
        // When the caller prunes after every commit, the entries this
        // capture supersedes (including its restore source) are freed as it
        // lands, so they do not compete with it for the budget. A failed
        // capture prunes nothing and keeps the restore point. A capture that
        // commits shorter than it reserved can leave some credited entries
        // resident; enforce_resident_budget() evicts them after the commit.
        std::vector<bool> reclaimed(entries_.size(), false);
        size_t reclaimed_bytes = 0;
        if (prunes_superseded_ && credit_superseded) {
            for (const int i : superseded_entries(
                     prompt_ids.data(), (size_t)target_cut)) {
                if (slot_reserved(entries_[(size_t)i].slot) ||
                    slot_held_live(entries_[(size_t)i].slot)) continue;
                reclaimed[(size_t)i] = true;
                reclaimed_bytes += superseded_credit(i);
            }
        }
        const auto fits = [&](int victim_idx) {
            if (estimated_bytes == 0 ||
                estimated_bytes > max_resident_bytes_) return false;
            size_t freed = reclaimed_bytes;
            if (victim_idx >= 0 && !reclaimed[(size_t)victim_idx]) {
                freed += entries_[(size_t)victim_idx].resident_bytes;
            }
            const size_t held = resident_bytes_ + pending_bytes;
            const size_t after_free = freed <= held ? held - freed : 0;
            return after_free <= max_resident_bytes_ &&
                estimated_bytes <= max_resident_bytes_ - after_free;
        };

        const int planned_victim = has_victim
            ? find_entry(victim_key) : find_slot_entry(slot);
        if (!fits(planned_victim)) {
            const auto is_leaf = [&](int candidate) {
                for (int i = 0; i < (int)entries_.size(); ++i) {
                    if (i != candidate && is_strict_prefix_entry(candidate, i)) {
                        return false;
                    }
                }
                return true;
            };
            const auto is_middle = [&](int candidate) {
                if (is_leaf(candidate)) return false;
                for (int i = 0; i < (int)entries_.size(); ++i) {
                    if (i != candidate && is_strict_prefix_entry(i, candidate)) {
                        return true;
                    }
                }
                return false;
            };
            // A turn kept behind a conversation's newest snapshot first (see
            // select_inline_evict_victim), then leaves, then the rest;
            // unprotected entries before protected ones, background before foreground.
            const auto pick_single = [&](int first_pass, int last_pass) {
                for (int pass = first_pass; pass <= last_pass; ++pass) {
                    const bool require_middle = pass == 0;
                    const bool require_leaf = pass == 1 || pass == 2;
                    const bool allow_protected = pass == 2 || pass == 4;
                    for (int bg_phase = 0; bg_phase < 2; ++bg_phase) {
                        const bool want_bg = (bg_phase == 0);
                        for (int i = 0; i < (int)entries_.size(); ++i) {
                            const auto & entry = entries_[(size_t)i];
                            if (restore_source_slot >= 0 &&
                                entry.slot == restore_source_slot)
                                continue;
                            if (slot_reserved(entry.slot) ||
                                slot_held_live(entry.slot)) continue;
                            if (entry.background != want_bg) continue;
                            if (!fits(i)) continue;
                            if (require_middle && !is_middle(i)) continue;
                            if (require_leaf && !is_leaf(i)) continue;
                            if (!allow_protected && entry.protect)
                                continue;
                            return i;
                        }
                    }
                }
                return -1;
            };
            // No single unprotected turn or leaf makes room: plan several,
            // least recently used first, before falling back to a protected
            // pin or a head. Each one goes to disk as it leaves RAM, so a
            // long session that arrives after many short ones is still
            // captured. Upstream skipped this capture instead (one victim
            // per reservation) so a capture never disturbs the committed
            // cache until it lands; the plan keeps that: it is all or
            // nothing, decided before anything is evicted, and its entries
            // are evicted only when the capture commits. A capture that
            // fails or is cancelled evicts none of them, and one larger
            // than the whole budget plans none. What a plan never takes:
            // protected pins; heads (entries that other resident entries
            // extend, unless kept only as an edit backup); this capture's
            // own ancestors and restore source, which it builds on; and
            // entries a capture in flight writes, evicts or already counts
            // as freed, so two captures never count the same bytes.
            const auto plan_several = [&]() {
                std::vector<int> plan;
                if (estimated_bytes == 0 ||
                    estimated_bytes > max_resident_bytes_) return plan;
                size_t freed = reclaimed_bytes;
                if (planned_victim >= 0 && !reclaimed[(size_t)planned_victim]) {
                    freed += entries_[(size_t)planned_victim].resident_bytes;
                }
                const size_t held = resident_bytes_ + pending_bytes;
                const auto room = [&]() {
                    const size_t after_free = freed <= held ? held - freed : 0;
                    return after_free <= max_resident_bytes_ &&
                        estimated_bytes <= max_resident_bytes_ - after_free;
                };
                // Edit backups first (they are not written to disk while
                // their deeper snapshot is resident), then leaves; within each
                // tier evict background entries before foreground entries.
                for (int pass = 0; pass < 2; ++pass) {
                    for (int bg_phase = 0; bg_phase < 2; ++bg_phase) {
                        const bool want_bg = (bg_phase == 0);
                        for (int i = 0; i < (int)entries_.size(); ++i) {
                            const auto & entry = entries_[(size_t)i];
                            if (i == planned_victim || reclaimed[(size_t)i] ||
                                entry.protect) continue;
                            if (entry.background != want_bg) continue;
                            if (restore_source_slot >= 0 &&
                                entry.slot == restore_source_slot) continue;
                            if (slot_reserved(entry.slot) ||
                                slot_held_live(entry.slot) ||
                                slot_credited(entry.slot)) continue;
                            if (entry.ids.size() < (size_t)target_cut &&
                                entry.fp64 == prefix_fp64(prompt_ids.data(), (int)entry.ids.size()) &&
                                is_strict_prefix(entry.ids, prompt_ids.data(),
                                                 (size_t)target_cut)) continue;
                            const bool leaf = is_leaf(i);
                            if (pass == 0 ? !(entry.edit_backup && !leaf) : !leaf)
                                continue;
                            plan.push_back(i);
                            freed += entry.resident_bytes;
                            if (room()) return plan;
                        }
                    }
                }
                plan.clear();
                return plan;
            };
            int victim = pick_single(0, 1);
            std::vector<int> several;
            if (victim < 0) several = plan_several();
            if (victim < 0 && several.empty()) victim = pick_single(2, 4);
            if (!several.empty()) {
                size_t bytes = 0;
                for (const int i : several) {
                    extra_victims.push_back(entries_[(size_t)i].hash);
                    extra_slots.push_back(entries_[(size_t)i].slot);
                    bytes += entries_[(size_t)i].resident_bytes;
                }
                std::fprintf(stderr,
                    "[pc] resident budget plans %zu evictions (%zu bytes) for "
                    "capture slot=%d estimate=%zu resident=%zu budget=%zu\n",
                    several.size(), bytes, slot, estimated_bytes,
                    resident_bytes_, max_resident_bytes_);
            } else if (victim >= 0) {
                victim_key = entries_[(size_t)victim].hash;
                has_victim = true;
                const int redirected_slot = entries_[(size_t)victim].slot;
                std::fprintf(stderr,
                    "[pc] resident budget redirects capture slot=%d -> %d "
                    "estimate=%zu resident=%zu budget=%zu\n",
                    slot, redirected_slot, estimated_bytes, resident_bytes_,
                    max_resident_bytes_);
                slot = redirected_slot;
            } else {
                const uint64_t skipped =
                    budget_skips_.fetch_add(1, std::memory_order_relaxed) + 1;
                if (skipped == 1 || skipped % 64 == 0) {
                    std::fprintf(stderr,
                        "[pc] resident budget skips capture estimate=%zu "
                        "resident=%zu budget=%zu (skips=%llu)\n",
                        estimated_bytes, resident_bytes_, max_resident_bytes_,
                        (unsigned long long)skipped);
                }
                return {};
            }
        }
        for (size_t i = 0; i < reclaimed.size(); ++i) {
            if (reclaimed[i]) credited_slots.push_back(entries_[i].slot);
        }
    }

    uint64_t id = next_inline_reservation_++;
    if (id == 0) id = next_inline_reservation_++;
    if (has_victim) credited_slots.push_back(slot);
    credited_slots.insert(credited_slots.end(), extra_slots.begin(), extra_slots.end());
    active_reservations_.push_back(
        {id, slot, key, victim_key, has_victim, estimated_bytes,
         std::move(extra_victims), std::move(extra_slots),
         std::move(credited_slots)});
    return InlineReservation(
        this, id, slot, target_cut, victim_key, has_victim, protect, background);
}

void PrefixCache::replace_inline_entry(
        int slot, int target_cut,
        const std::vector<int32_t> & prompt_ids,
        bool protect, size_t resident_bytes,
        bool background) {
    for (int i = (int)entries_.size() - 1; i >= 0; --i) {
        if (entries_[(size_t)i].slot == slot) {
            std::fprintf(stderr,
                "[pc] dropping stale entry for reused slot=%d\n", slot);
            record_eviction(i);
            erase_inline_entry(i);
        }
    }

    const auto key = hash_prefix(prompt_ids.data(), target_cut);
    std::vector<int32_t> ids(
        prompt_ids.begin(), prompt_ids.begin() + target_cut);
    const uint64_t fp64 = prefix_fp64(ids.data(), target_cut);
    const uint64_t rolling_hash64 = prefix_rolling_hash64(ids.data(), target_cut);
    LruEntry new_entry;
    new_entry.hash = key;
    new_entry.slot = slot;
    new_entry.ids = std::move(ids);
    new_entry.protect = protect;
    new_entry.background = background;
    new_entry.evict_grace = background ? 0 : std::min(8, target_cut / 8192);
    new_entry.resident_bytes = resident_bytes;
    entries_.push_back(std::move(new_entry));
    entries_.back().fp64 = fp64;
    entries_.back().rolling_hash64 = rolling_hash64;
    len_index_dirty_ = true;
    if (protect) {
        const auto boundaries = find_all_boundaries(prompt_ids, markers_);
        int len = (int)prompt_ids.size();
        if (!boundaries.empty() && boundaries.back() > target_cut) len = boundaries.back();
        entries_.back().capture_len = len;
        entries_.back().capture_hash = hash_prefix(prompt_ids.data(), len);
    }
    entries_size_count_.fetch_add(1, std::memory_order_relaxed);
    resident_bytes_ += resident_bytes;
    resident_bytes_count_.store(
        (uint64_t)resident_bytes_, std::memory_order_relaxed);
    std::fprintf(stderr,
        "[pc] inline-snap committed slot=%d prefix_len=%d protect=%d "
        "bytes=%zu resident=%zu\n",
        slot, target_cut, (int)protect, resident_bytes, resident_bytes_);
}

bool PrefixCache::commit_inline_reservation(
        InlineReservation & reservation,
        const std::vector<int32_t> & prompt_ids,
        int committed_cut, size_t resident_bytes, bool protect) {
    if (!reservation.active() || committed_cut <= 0 ||
        committed_cut > reservation.target_cut_ ||
        committed_cut > (int)prompt_ids.size()) {
        reservation.abort();
        return false;
    }
    // The further entries its plan evicts, before the slot's own victim:
    // an edit backup leaves while its deeper snapshot is still resident, so
    // it is not written to disk (persist_on_evict).
    erase_extra_victims(reservation);
    if (reservation.has_victim_) {
        const int victim = find_entry(reservation.victim_);
        if (victim >= 0) {
            // Bounded aging on commit: decrement grace on earlier foreground
            // entries spared by this eviction so abandoned large entries
            // eventually age out, without mutating grace on cancelled reserves.
            for (int gi = 0; gi < victim; ++gi) {
                if (!entries_[(size_t)gi].protect &&
                    !entries_[(size_t)gi].background &&
                    entries_[(size_t)gi].evict_grace > 0) {
                    --entries_[(size_t)gi].evict_grace;
                }
            }
            record_eviction(victim);
            erase_inline_entry(victim);
        }
    }
    replace_inline_entry(
        reservation.slot_, committed_cut, prompt_ids,
        protect || reservation.protect_, resident_bytes,
        reservation.background_);
    release_inline_reservation(reservation.id_);
    reservation.clear();
    return true;
}

void PrefixCache::abort_inline_reservation(
        InlineReservation & reservation) {
    if (!reservation.active()) {
        reservation.clear();
        return;
    }
    erase_extra_victims(reservation);
    for (int i = (int)entries_.size() - 1; i >= 0; --i) {
        if (entries_[(size_t)i].slot == reservation.slot_) {
            erase_inline_entry(i);
        }
    }
    release_inline_reservation(reservation.id_);
    reservation.clear();
}

void PrefixCache::erase_extra_victims(const InlineReservation & reservation) {
    const ActiveReservation * active = find_active_reservation(reservation.id_);
    if (!active) return;
    size_t evicted = 0, freed = 0;
    for (size_t i = 0; i < active->extra_victims.size(); ++i) {
        const int idx = find_entry(active->extra_victims[i]);
        if (idx < 0 || entries_[(size_t)idx].slot != active->extra_slots[i]) continue;
        ++evicted;
        freed += entries_[(size_t)idx].resident_bytes;
        record_eviction(idx);
        erase_inline_entry(idx);
    }
    if (evicted > 0) {
        std::fprintf(stderr,
            "[pc] resident budget evicted %zu snapshot(s), %zu MiB, for "
            "capture slot=%d\n",
            evicted, freed / (1024 * 1024), reservation.slot_);
    }
}

void PrefixCache::confirm_inline_snap(
        int slot, int target_cut,
        const std::vector<int32_t> & prompt_ids,
        bool protect, size_t resident_bytes) {
    if (disabled_ || slot < 0 || target_cut <= 0 ||
        target_cut > (int)prompt_ids.size()) return;
    if (!active_reservations_.empty()) {
        std::fprintf(stderr,
            "[pc] direct commit refused while a reservation is active\n");
        return;
    }
    replace_inline_entry(
        slot, target_cut, prompt_ids, protect, resident_bytes);
}

void PrefixCache::invalidate_inline_snap(int slot) {
    if (disabled_) return;
    for (int i = (int)entries_.size() - 1; i >= 0; --i) {
        if (entries_[(size_t)i].slot == slot) erase_inline_entry(i);
    }
}

void PrefixCache::hold_slot(int slot) {
    if (slot < 0) return;
    for (auto & kv : live_slot_holds_) {
        if (kv.first == slot) {
            ++kv.second;
            return;
        }
    }
    live_slot_holds_.push_back({slot, 1});
}

void PrefixCache::release_slot(int slot) {
    if (slot < 0) return;
    for (auto it = live_slot_holds_.begin(); it != live_slot_holds_.end(); ++it) {
        if (it->first == slot) {
            if (--it->second <= 0) live_slot_holds_.erase(it);
            return;
        }
    }
}

bool PrefixCache::slot_held_live(int slot) const {
    for (const auto & kv : live_slot_holds_) {
        if (kv.first == slot && kv.second > 0) return true;
    }
    return false;
}

bool PrefixCache::invalidate_exact_slot(int slot) {
    if (full_disabled_) return false;
    if (slot == full_reserved_slot_) full_reserved_slot_ = -1;
    bool removed = false;
    for (int i = (int)full_entries_.size() - 1; i >= 0; --i) {
        if (full_entries_[(size_t)i].entry.slot == slot) {
            if (full_has_pending_evict_ &&
                full_entries_[(size_t)i].hash == full_pending_evict_key_) {
                full_has_pending_evict_ = false;
            }
            erase_full_entry(i);
            removed = true;
        }
    }
    return removed;
}

std::vector<int> PrefixCache::all_slots() const {
    std::vector<int> out;
    out.reserve(entries_.size() + full_entries_.size());
    for (const auto & e : entries_) {
        out.push_back(e.slot);
    }
    for (const auto & fe : full_entries_) {
        out.push_back(fe.entry.slot);
    }
    return out;
}

size_t PrefixCache::slot_bytes(int slot) const {
    const int idx = find_slot_entry(slot);
    if (idx >= 0) return entries_[(size_t)idx].resident_bytes;
    for (const auto & fe : full_entries_) {
        if (fe.entry.slot == slot) return fe.entry.resident_bytes;
    }
    return 0;
}

int PrefixCache::pick_evict_victim(int skip_index) const {
    // Every slot can be held by captures in flight, with nothing committed yet.
    if (entries_.empty()) return -1;
    std::vector<const std::vector<int32_t> *> ids_lru;
    std::vector<bool> protected_lru;
    std::vector<bool> held_lru;
    std::vector<bool> background_lru;
    std::vector<int> grace_lru;
    ids_lru.reserve(entries_.size());
    protected_lru.reserve(entries_.size());
    held_lru.reserve(entries_.size());
    background_lru.reserve(entries_.size());
    grace_lru.reserve(entries_.size());
    for (const auto & entry : entries_) {
        ids_lru.push_back(&entry.ids);
        protected_lru.push_back(entry.protect);
        // A capture in flight or live request holds its slot: never a victim.
        held_lru.push_back(slot_reserved(entry.slot) || slot_held_live(entry.slot));
        background_lru.push_back(entry.background);
        grace_lru.push_back(entry.evict_grace);
    }
    return select_inline_evict_victim(
        ids_lru, &protected_lru, skip_index, &held_lru,
        &background_lru, &grace_lru);
}

std::vector<int> PrefixCache::superseded_entries(
        const int32_t * ids, size_t len) const {
    // A conversation saves one snapshot per turn, each a strict prefix of the
    // next. Restores use the deepest one, or the one before it when a person
    // edits their last message; the turns before those are dead weight. Keep
    // the shallowest ancestor (the system/tools head that a compacted or
    // sibling conversation reuses) and any protected pin. The previous turn
    // is in the list: prune_superseded_ancestors keeps it while the budget
    // holds it, and a capture's budget counts it as freed.
    std::vector<int> out;
    int shallowest = -1;
    for (int i = 0; i < (int)entries_.size(); ++i) {
        const auto & entry = entries_[(size_t)i];
        if (entry.ids.size() >= len ||
            entry.fp64 != prefix_fp64(ids, (int)entry.ids.size()) ||
            !is_strict_prefix(entry.ids, ids, len)) {
            continue;
        }
        if (shallowest < 0 ||
            entry.ids.size() < entries_[(size_t)shallowest].ids.size()) {
            shallowest = i;
        }
        if (!entry.protect) out.push_back(i);
    }
    out.erase(std::remove(out.begin(), out.end(), shallowest), out.end());
    return out;
}

std::vector<int> PrefixCache::prune_superseded_ancestors(
        int slot, std::vector<int> * pruned_tokens,
        std::vector<int> * keep_state) {
    std::vector<int> pruned;
    if (disabled_) return pruned;
    const int newest = find_slot_entry(slot);
    if (newest < 0) return pruned;
    const auto & newest_ids = entries_[(size_t)newest].ids;
    const size_t newest_len = newest_ids.size();
    auto superseded = superseded_entries(newest_ids.data(), newest_len);
    if (keep_state && state_backup_bytes_ > 0 && entries_[(size_t)newest].dense_kv) {
        // Deepest first: the previous turn, then each one at least twice as
        // far behind the newest snapshot as the last one kept.
        std::sort(superseded.begin(), superseded.end(), [&](int a, int b) {
            return entries_[(size_t)a].ids.size() > entries_[(size_t)b].ids.size();
        });
        std::vector<int> dropped;
        size_t last_distance = 0;
        for (const int i : superseded) {
            auto & entry = entries_[(size_t)i];
            const size_t distance = newest_len - entry.ids.size();
            if (last_distance != 0 && distance < 2 * last_distance) {
                if (!slot_reserved(entry.slot) && !slot_held_live(entry.slot)) {
                    dropped.push_back(i);
                }
                continue;
            }
            last_distance = distance;
            entry.edit_backup = true;
            if (!entry.state_only &&
                !slot_reserved(entry.slot) && !slot_held_live(entry.slot)) {
                keep_state->push_back(entry.slot);
            }
        }
        // Erase from the back so earlier indices stay valid.
        std::sort(dropped.begin(), dropped.end());
        size_t freed = 0;
        for (auto it = dropped.rbegin(); it != dropped.rend(); ++it) {
            const auto & entry = entries_[(size_t)*it];
            freed += entry.resident_bytes;
            pruned.push_back(entry.slot);
            if (pruned_tokens) pruned_tokens->push_back((int)entry.ids.size());
            erase_inline_entry(*it);
        }
        if (!pruned.empty()) {
            std::fprintf(stderr,
                "[pc] thinned %zu backup(s), %zu MiB, behind slot=%d "
                "prefix_len=%zu\n",
                pruned.size(), freed / (1024 * 1024), slot, newest_len);
        }
        return pruned;
    }
    // Keep the previous turn, the deepest of them, if the budget holds it
    // once the others are gone.
    int previous = -1;
    size_t others = 0;
    for (const int i : superseded) {
        if (previous < 0 ||
            entries_[(size_t)i].ids.size() > entries_[(size_t)previous].ids.size()) {
            previous = i;
        }
        const int s = entries_[(size_t)i].slot;
        if (!slot_reserved(s) && !slot_held_live(s)) {
            others += entries_[(size_t)i].resident_bytes;
        }
    }
    if (previous >= 0) {
        const int ps = entries_[(size_t)previous].slot;
        if (!slot_reserved(ps) && !slot_held_live(ps)) {
            others -= entries_[(size_t)previous].resident_bytes;
        }
    }
    if (previous >= 0 &&
        (!resident_budget_bounded_ || resident_bytes_ - others <= max_resident_bytes_)) {
        superseded.erase(std::find(superseded.begin(), superseded.end(), previous));
        entries_[(size_t)previous].edit_backup = true;
    }
    size_t freed = 0;
    // Erase from the back so earlier indices stay valid.
    for (auto it = superseded.rbegin(); it != superseded.rend(); ++it) {
        const auto & entry = entries_[(size_t)*it];
        if (slot_reserved(entry.slot) || slot_held_live(entry.slot)) continue;
        freed += entry.resident_bytes;
        pruned.push_back(entry.slot);
        if (pruned_tokens) pruned_tokens->push_back((int)entry.ids.size());
        erase_inline_entry(*it);
    }
    if (!pruned.empty()) {
        std::fprintf(stderr,
            "[pc] pruned %zu superseded snapshot(s), %zu MiB, behind slot=%d "
            "prefix_len=%zu\n",
            pruned.size(), freed / (1024 * 1024), slot, newest_len);
    }
    return pruned;
}

std::vector<PrefixCache::Evicted> PrefixCache::enforce_resident_budget(
        int keep_slot) {
    std::vector<Evicted> evicted;
    if (!resident_budget_bounded_) return evicted;
    const size_t before = resident_bytes_;
    bool keep_is_full = false;
    if (keep_slot >= 0) {
        for (const auto & fe : full_entries_) {
            if (fe.entry.slot == keep_slot) {
                keep_is_full = true;
                break;
            }
        }
    }
    if (!disabled_) {
        while (resident_bytes_ > max_resident_bytes_ ||
               (max_resident_bytes_ == 0 && !entries_.empty())) {
            const int keep = keep_slot >= 0 ? find_slot_entry(keep_slot) : -1;
            if (keep_slot >= 0 && keep < 0 && !keep_is_full) break;
            // Oldest unprotected leaf first, then the shallowest unprotected
            // ancestor, then the oldest pin that is a leaf; never the new entry
            // or a pinned ancestor of it.
            const int victim = pick_evict_victim(keep);
            if (victim < 0) break;
            evicted.push_back(evicted_record(entries_[(size_t)victim]));
            record_eviction(victim);
            erase_inline_entry(victim);
        }
    }
    if (!full_disabled_) {
        while (!full_entries_.empty() &&
               (max_resident_bytes_ == 0 || resident_bytes_ > max_resident_bytes_)) {
            int victim = -1;
            for (int i = 0; i < (int)full_entries_.size(); ++i) {
                const int s = full_entries_[(size_t)i].entry.slot;
                if (s != keep_slot && !slot_held_live(s)) {
                    victim = i;
                    break;
                }
            }
            if (victim < 0) break;
            Evicted rec;
            rec.slot = full_entries_[(size_t)victim].entry.slot;
            rec.persist = false;
            evicted.push_back(std::move(rec));
            erase_full_entry(victim);
        }
    }
    if (!evicted.empty()) {
        std::fprintf(stderr,
            "[pc] resident budget evicted %zu snapshot(s) after commit "
            "resident=%zu->%zu budget=%zu\n",
            evicted.size(), before, resident_bytes_, max_resident_bytes_);
    }
    return evicted;
}

bool PrefixCache::persist_on_evict(int slot) const {
    const int idx = find_slot_entry(slot);
    if (idx < 0) return false;
    const auto & entry = entries_[(size_t)idx];
    if (entry.state_only) return false;  // not a whole state
    if (!entry.edit_backup || entry.protect) return true;
    for (int i = 0; i < (int)entries_.size(); ++i) {
        if (i != idx && is_strict_prefix_entry(idx, i)) {
            return false;  // its conversation's deeper snapshot is resident
        }
    }
    return true;
}

std::vector<int32_t> PrefixCache::entry_tokens(int slot) const {
    const int idx = find_slot_entry(slot);
    return idx < 0 ? std::vector<int32_t>{} : entries_[(size_t)idx].ids;
}

PrefixCache::Evicted PrefixCache::evicted_record(const LruEntry & entry) const {
    Evicted out;
    out.slot = entry.slot;
    out.ids = entry.ids;
    out.persist = persist_on_evict(entry.slot);
    out.disk_key.assign(entry.ids.begin(), entry.ids.begin() + entry.disk_key_len);
    out.aux = entry.aux;
    return out;
}

PrefixCache::Evicted PrefixCache::entry(int slot) const {
    const int idx = find_slot_entry(slot);
    return idx < 0 ? Evicted{} : evicted_record(entries_[(size_t)idx]);
}

void PrefixCache::set_disk_key(int slot, int tokens) {
    const int idx = find_slot_entry(slot);
    if (idx < 0) return;
    auto & entry = entries_[(size_t)idx];
    entry.disk_key_len = std::clamp(tokens, 0, (int)entry.ids.size());
}

bool PrefixCache::has_disk_key(int slot) const {
    const int idx = find_slot_entry(slot);
    return idx >= 0 && entries_[(size_t)idx].disk_key_len > 0;
}

void PrefixCache::set_aux(int slot, std::string aux) {
    const int idx = find_slot_entry(slot);
    if (idx >= 0) entries_[(size_t)idx].aux = std::move(aux);
}

void PrefixCache::mark_agent_turn(int slot) {
    const int idx = find_slot_entry(slot);
    if (idx >= 0) entries_[(size_t)idx].agent_turn = true;
}

void PrefixCache::set_dense_kv(int slot, bool dense) {
    const int idx = find_slot_entry(slot);
    if (idx >= 0) entries_[(size_t)idx].dense_kv = dense;
}

bool PrefixCache::agent_turn(int slot) const {
    const int idx = find_slot_entry(slot);
    return idx >= 0 && entries_[(size_t)idx].agent_turn;
}

bool PrefixCache::shared_prefix(int slot) const {
    const int idx = find_slot_entry(slot);
    return idx >= 0 && entries_[(size_t)idx].protect;
}

bool PrefixCache::restored_by_another_conversation(
        int slot, const std::vector<int32_t> & prompt) const {
    const int idx = find_slot_entry(slot);
    if (idx < 0 || !entries_[(size_t)idx].protect) return false;
    const LruEntry & e = entries_[(size_t)idx];
    if (e.capture_len <= (int)e.ids.size()) return false;  // no capturing request known
    if ((int)prompt.size() < e.capture_len) return true;
    return hash_prefix(prompt.data(), e.capture_len) != e.capture_hash;
}

void PrefixCache::set_pinned(int slot, bool pinned) {
    const int idx = find_slot_entry(slot);
    if (idx >= 0) entries_[(size_t)idx].pinned = pinned;
}

bool PrefixCache::pinned(int slot) const {
    const int idx = find_slot_entry(slot);
    return idx >= 0 && entries_[(size_t)idx].pinned;
}

size_t PrefixCache::pinned_bytes() const {
    size_t bytes = 0;
    for (const auto & e : entries_) {
        if (e.pinned) bytes += e.resident_bytes;
    }
    return bytes;
}

std::vector<int> PrefixCache::pinned_slots() const {
    std::vector<int> out;
    for (const auto & e : entries_) {
        if (e.pinned) out.push_back(e.slot);
    }
    return out;
}

int PrefixCache::slot_of(const std::vector<int32_t> & ids) const {
    const int idx = find_entry(hash_prefix(ids.data(), (int)ids.size()));
    return idx >= 0 ? entries_[(size_t)idx].slot : -1;
}

void PrefixCache::record_eviction(int idx) {
    if (!record_evictions_ || idx < 0 || idx >= (int)entries_.size()) return;
    evicted_log_.push_back(evicted_record(entries_[(size_t)idx]));
}

std::vector<PrefixCache::Evicted> PrefixCache::entries_for_shutdown() const {
    std::vector<Evicted> out;
    for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
        out.push_back(evicted_record(*it));
    }
    return out;
}

static void update_atomic_max(std::atomic<uint64_t> & value,
                              uint64_t candidate) {
    uint64_t current = value.load(std::memory_order_relaxed);
    while (current < candidate &&
           !value.compare_exchange_weak(
               current, candidate, std::memory_order_relaxed)) {
    }
}

void PrefixCache::record_capture_attempt(uint64_t elapsed_us, bool success) {
    capture_attempts_.fetch_add(1, std::memory_order_relaxed);
    if (!success) {
        capture_failures_.fetch_add(1, std::memory_order_relaxed);
    }
    capture_stall_us_total_.fetch_add(elapsed_us, std::memory_order_relaxed);
    update_atomic_max(capture_stall_us_max_, elapsed_us);
}

void PrefixCache::record_restore_attempt(uint64_t elapsed_us, bool restored) {
    restore_attempts_.fetch_add(1, std::memory_order_relaxed);
    if (!restored) {
        restore_invalidations_.fetch_add(1, std::memory_order_relaxed);
    }
    restore_stall_us_total_.fetch_add(elapsed_us, std::memory_order_relaxed);
    update_atomic_max(restore_stall_us_max_, elapsed_us);
}

void PrefixCache::mark_all_cleared() {
    if (disabled_) return;
    int n = (int)entries_.size();
    entries_.clear();
    len_index_.clear();
    len_index_dirty_ = true;
    entries_size_count_.store(0, std::memory_order_relaxed);
    size_t full_bytes = 0;
    for (const auto & fe : full_entries_) full_bytes += fe.entry.resident_bytes;
    resident_bytes_ = full_bytes;
    resident_bytes_count_.store((uint64_t)resident_bytes_, std::memory_order_relaxed);
    next_slot_ = 0;
    active_reservations_.clear();
    std::fprintf(stderr, "[pc] all-cleared — dropped %d LRU entries\n", n);
}

// ── Full-compress cache ─────────────────────────────────────────────────

void PrefixCache::init_full_cache(int full_cap) {
    if (full_cap <= 0) {
        full_disabled_ = true;
        full_cap_ = 0;
        return;
    }
    // Reserve the last slot (MAX_SLOTS-1) for the disk-prefix-cache staging
    // slot (http_server DISK_STAGING_SLOT = kMaxSlots-1). Without this the full
    // cache can claim slot 63 and disk-cache traffic silently clobbers a
    // committed full-cache snapshot -> empty/corrupt responses on a later hit.
    int remaining = MAX_CACHE_SLOTS - cap_;
    if (full_cap > remaining) full_cap = remaining;
    if (full_cap <= 0) {
        full_disabled_ = true;
        return;
    }
    full_cap_ = full_cap;
    full_slot_base_ = cap_;
    full_next_slot_ = 0;
    full_disabled_ = false;
    std::fprintf(stderr, "[pc] full-cache enabled: cap=%d slots=[%d,%d)\n",
                 full_cap_, full_slot_base_, full_slot_base_ + full_cap_);
}

std::pair<int, int> PrefixCache::lookup_full(const std::vector<int32_t> & prompt_ids) {
    if (full_disabled_) return {-1, 0};

    auto key = hash_prefix(prompt_ids.data(), (int)prompt_ids.size());
    int idx = find_full_entry(key);
    if (idx < 0) return {-1, 0};

    auto & e = full_entries_[idx].entry;
    e.hits++;
    e.last_used_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    int slot = e.slot;
    int cur_ids_len = e.cur_ids_len;
    move_full_to_end(idx);
    full_lifetime_hits_.fetch_add(1, std::memory_order_relaxed);

    std::fprintf(stderr, "[pc] full-cache hit slot=%d cur_ids_len=%d\n",
                 slot, cur_ids_len);
    return {slot, cur_ids_len};
}

void PrefixCache::erase_full_entry(int idx) {
    if (idx < 0 || idx >= (int)full_entries_.size()) return;
    const size_t bytes = full_entries_[(size_t)idx].entry.resident_bytes;
    resident_bytes_ = bytes <= resident_bytes_ ? resident_bytes_ - bytes : 0;
    resident_bytes_count_.store((uint64_t)resident_bytes_, std::memory_order_relaxed);
    full_entries_.erase(full_entries_.begin() + idx);
    full_entries_size_count_.fetch_sub(1, std::memory_order_relaxed);
}

int PrefixCache::prepare_full_snap(const std::vector<int32_t> & prompt_ids,
                                   size_t estimated_bytes) {
    if (full_disabled_) return -1;
    if (resident_budget_bounded_ &&
        (max_resident_bytes_ == 0 ||
         (estimated_bytes > 0 && estimated_bytes > max_resident_bytes_))) {
        return -1;
    }

    auto key = hash_prefix(prompt_ids.data(), (int)prompt_ids.size());
    if (find_full_entry(key) >= 0) return -1;  // already cached

    const bool budget_evict =
        resident_budget_bounded_ && estimated_bytes > 0 &&
        !full_entries_.empty() &&
        (resident_bytes_ > max_resident_bytes_ ||
         estimated_bytes > max_resident_bytes_ - resident_bytes_);
    int abs_slot;
    if ((int)full_entries_.size() >= full_cap_ || budget_evict) {
        // Evict LRU
        full_pending_evict_key_ = full_entries_.front().hash;
        full_has_pending_evict_ = true;
        abs_slot = full_entries_.front().entry.slot;
    } else {
        abs_slot = -1;
        for (int off = 0; off < full_cap_; ++off) {
            const int idx = (full_next_slot_ + off) % full_cap_;
            const int cand = full_slot_base_ + idx;
            const bool occupied = std::any_of(
                full_entries_.begin(), full_entries_.end(),
                [cand](const FullLruEntry & e) { return e.entry.slot == cand; });
            if (!occupied) {
                abs_slot = cand;
                full_next_slot_ = (idx + 1) % full_cap_;
                break;
            }
        }
        if (abs_slot < 0) return -1;
        full_has_pending_evict_ = false;
    }

    full_reserved_slot_ = abs_slot;
    return abs_slot;
}

std::vector<PrefixCache::Evicted> PrefixCache::evict_for_full_snap(
        int target_slot, size_t estimated_bytes) {
    std::vector<Evicted> evicted;
    if (full_disabled_) return evicted;
    for (int i = (int)full_entries_.size() - 1; i >= 0; --i) {
        if (full_entries_[(size_t)i].entry.slot == target_slot) {
            erase_full_entry(i);
        }
    }
    full_has_pending_evict_ = false;
    if (!resident_budget_bounded_ || estimated_bytes == 0 ||
        estimated_bytes > max_resident_bytes_) {
        return evicted;
    }
    const size_t limit = max_resident_bytes_ - estimated_bytes;
    if (!disabled_) {
        while (resident_bytes_ > limit) {
            const int victim = pick_evict_victim(-1);
            if (victim < 0) break;
            evicted.push_back(evicted_record(entries_[(size_t)victim]));
            record_eviction(victim);
            erase_inline_entry(victim);
        }
    }
    while (!full_entries_.empty() && resident_bytes_ > limit) {
        Evicted rec;
        rec.slot = full_entries_.front().entry.slot;
        rec.persist = false;
        evicted.push_back(std::move(rec));
        erase_full_entry(0);
    }
    return evicted;
}

void PrefixCache::confirm_full_snap(int slot,
                                    const std::vector<int32_t> & prompt_ids,
                                    int cur_ids_len,
                                    size_t resident_bytes) {
    if (full_disabled_) return;

    if (slot == full_reserved_slot_) full_reserved_slot_ = -1;
    if (full_has_pending_evict_) {
        int idx = find_full_entry(full_pending_evict_key_);
        if (idx >= 0) {
            erase_full_entry(idx);
        }
        full_has_pending_evict_ = false;
    }

    for (int i = (int)full_entries_.size() - 1; i >= 0; --i) {
        if (full_entries_[(size_t)i].entry.slot == slot) {
            std::fprintf(stderr,
                "[pc] dropping stale full-cache entry for reused slot=%d\n", slot);
            erase_full_entry(i);
        }
    }

    auto key = hash_prefix(prompt_ids.data(), (int)prompt_ids.size());
    FullCacheEntry entry;
    entry.slot = slot;
    entry.cur_ids_len = cur_ids_len;
    entry.raw_prompt_len = (int)prompt_ids.size();
    entry.last_used_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    entry.hits = 0;
    entry.resident_bytes = resident_bytes;
    full_entries_.push_back({key, std::move(entry)});
    full_entries_size_count_.fetch_add(1, std::memory_order_relaxed);
    resident_bytes_ += resident_bytes;
    resident_bytes_count_.store((uint64_t)resident_bytes_, std::memory_order_relaxed);

    std::fprintf(stderr, "[pc] full-cache committed slot=%d cur_ids_len=%d\n",
                 slot, cur_ids_len);
}

void PrefixCache::abort_full_snap(int slot) {
    if (full_disabled_) return;
    if (slot == full_reserved_slot_) full_reserved_slot_ = -1;
    // The reserved backend slot was cleared before generation. Purge every
    // stale key that still names it, including round-robin reuse through a
    // sparse pool where no LRU eviction key was recorded.
    for (int i = (int)full_entries_.size() - 1; i >= 0; --i) {
        if (full_entries_[(size_t)i].entry.slot == slot) {
            erase_full_entry(i);
        }
    }
    full_has_pending_evict_ = false;
}

PrefixCache::InlineStats PrefixCache::stats() const {
    InlineStats out{};
    if (disabled_.load(std::memory_order_acquire)) return out;
    out.capacity = cap_.load(std::memory_order_relaxed);
    out.in_use =
        (int)entries_size_count_.load(std::memory_order_relaxed);
    out.lifetime_hits = lifetime_hits_.load(std::memory_order_relaxed);
    out.max_resident_bytes = max_resident_bytes_published_.load(std::memory_order_relaxed);
    out.resident_bytes =
        resident_bytes_count_.load(std::memory_order_relaxed);
    out.budget_skips = budget_skips_.load(std::memory_order_relaxed);
    out.capture_attempts = capture_attempts_.load(std::memory_order_relaxed);
    out.capture_failures = capture_failures_.load(std::memory_order_relaxed);
    out.capture_stall_us_total =
        capture_stall_us_total_.load(std::memory_order_relaxed);
    out.capture_stall_us_max =
        capture_stall_us_max_.load(std::memory_order_relaxed);
    out.restore_attempts = restore_attempts_.load(std::memory_order_relaxed);
    out.restore_invalidations =
        restore_invalidations_.load(std::memory_order_relaxed);
    out.restore_stall_us_total =
        restore_stall_us_total_.load(std::memory_order_relaxed);
    out.restore_stall_us_max =
        restore_stall_us_max_.load(std::memory_order_relaxed);
    return out;
}

PrefixCache::FullStats PrefixCache::full_stats() const {
    if (full_disabled_) return {false, 0, 0, 0, 0};
    return {true, full_cap_,
            (int)full_entries_size_count_.load(std::memory_order_relaxed),
            full_disk_bytes_.load(std::memory_order_relaxed),
            full_lifetime_hits_.load(std::memory_order_relaxed)};
}

}  // namespace luce::common
