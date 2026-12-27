#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace luce::common {

// Lightweight incremental n-gram suffix matcher over prompt + generated tokens.
// Stores the 2 most recent end-positions for each 3-gram and 5-gram hash so
// exact context continuations can be grafted into DDTree at zero target cost.
class SuffixMatchIndex {
public:
    static constexpr size_t kTableSize = 1u << 18;
    static constexpr size_t kTableMask = kTableSize - 1u;

    struct Entry {
        uint32_t gen = 0;
        int32_t  pos0 = -1;
        int32_t  pos1 = -1;
    };

    void reset() {
        indexed_len_ = 0;
        fp_len_ = 0;
        fp_[0] = fp_[1] = fp_[2] = fp_[3] = 0;
        gen_++;
        if (gen_ == 0) {
            gen_ = 1;
            if (!tab3_.empty()) std::memset(tab3_.data(), 0, tab3_.size() * sizeof(Entry));
            if (!tab5_.empty()) std::memset(tab5_.data(), 0, tab5_.size() * sizeof(Entry));
        }
    }

    void sync(const std::vector<int32_t> & tokens) {
        if (tab3_.empty()) {
            tab3_.resize(kTableSize);
            tab5_.resize(kTableSize);
            gen_ = 1;
        }
        const size_t n = tokens.size();
        if (n < indexed_len_ || (fp_len_ > 0 && !matches_fp(tokens))) {
            reset();
        }
        if (indexed_len_ == n) {
            return;
        }
        for (size_t p = indexed_len_; p < n; ++p) {
            if (p >= 2) {
                insert(tab3_, hash3(tokens[p - 2], tokens[p - 1], tokens[p]), (int32_t)p);
            }
            if (p >= 4) {
                insert(tab5_, hash5(tokens[p - 4], tokens[p - 3], tokens[p - 2], tokens[p - 1], tokens[p]), (int32_t)p);
            }
        }
        indexed_len_ = n;
        update_fp(tokens);
    }

    // Looks up the best verified continuation after virtual sequence [ctx..., last_tok].
    // Returns exact matched suffix length (>= 3) or 0 if no match qualifies.
    int lookup(const std::vector<int32_t> & ctx,
               int32_t last_tok,
               int max_len,
               std::vector<int32_t> & out_chain) const {
        out_chain.clear();
        if (tab3_.empty() || max_len <= 0) return 0;
        const size_t n = ctx.size();
        if (n < 3) return 0;

        int32_t best_pos = -1;
        int best_ml = 0;

        auto check_candidate = [&](int32_t p) {
            if (p < 2 || (size_t)p + 1 >= n) return;
            if (ctx[(size_t)p] != last_tok) return;
            int ml = 1;
            const int max_back = (int)std::min<size_t>(32, std::min<size_t>((size_t)p, n));
            for (int d = 1; d <= max_back; ++d) {
                if (ctx[(size_t)p - (size_t)d] != ctx[n - (size_t)d]) break;
                ++ml;
            }
            if (ml > best_ml || (ml == best_ml && p > best_pos)) {
                best_ml = ml;
                best_pos = p;
            }
        };

        auto probe = [&](const std::vector<Entry> & tab, uint32_t h) {
            const Entry & e = tab[h & kTableMask];
            if (e.gen != gen_) return;
            if (e.pos0 >= 0) check_candidate(e.pos0);
            if (e.pos1 >= 0) check_candidate(e.pos1);
        };

        if (n >= 4) {
            probe(tab5_, hash5(ctx[n - 4], ctx[n - 3], ctx[n - 2], ctx[n - 1], last_tok));
        }
        probe(tab3_, hash3(ctx[n - 2], ctx[n - 1], last_tok));

        if (best_ml < 3 || best_pos < 0) return 0;

        const size_t start = (size_t)best_pos + 1;
        const size_t end = std::min(n, start + (size_t)max_len);
        if (start >= end) return 0;
        out_chain.reserve(end - start);
        for (size_t i = start; i < end; ++i) {
            if (ctx[i] < 0) break;  // never draft synthetic negative image-key ids
            out_chain.push_back(ctx[i]);
        }
        if (out_chain.empty()) return 0;
        return best_ml;
    }

private:
    static inline uint32_t mix32(uint32_t x) {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) {
        uint32_t h = (uint32_t)a * 0x9e3779b1u;
        h = mix32(h ^ ((uint32_t)b * 0x85ebca77u));
        h = mix32(h ^ ((uint32_t)c * 0xc2b2ae3du));
        return h;
    }

    static inline uint32_t hash5(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e) {
        uint32_t h = hash3(a, b, c);
        h = mix32(h ^ ((uint32_t)d * 0x27d4eb2fu));
        h = mix32(h ^ ((uint32_t)e * 0x165667b1u));
        return h;
    }

    inline void insert(std::vector<Entry> & tab, uint32_t h, int32_t pos) {
        Entry & e = tab[h & kTableMask];
        if (e.gen != gen_) {
            e.gen = gen_;
            e.pos0 = pos;
            e.pos1 = -1;
        } else if (e.pos0 != pos) {
            e.pos1 = e.pos0;
            e.pos0 = pos;
        }
    }

    bool matches_fp(const std::vector<int32_t> & tokens) const {
        if (tokens.size() < fp_len_) return false;
        return tokens[0] == fp_[0] &&
               tokens[fp_len_ / 3] == fp_[1] &&
               tokens[(fp_len_ * 2) / 3] == fp_[2] &&
               tokens[fp_len_ - 1] == fp_[3];
    }

    void update_fp(const std::vector<int32_t> & tokens) {
        fp_len_ = tokens.size();
        if (fp_len_ == 0) {
            fp_[0] = fp_[1] = fp_[2] = fp_[3] = 0;
            return;
        }
        fp_[0] = tokens[0];
        fp_[1] = tokens[fp_len_ / 3];
        fp_[2] = tokens[(fp_len_ * 2) / 3];
        fp_[3] = tokens[fp_len_ - 1];
    }

    std::vector<Entry> tab3_;
    std::vector<Entry> tab5_;
    uint32_t gen_ = 1;
    size_t indexed_len_ = 0;
    size_t fp_len_ = 0;
    int32_t fp_[4] = {0, 0, 0, 0};
};

}  // namespace luce::common
