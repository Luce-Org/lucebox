// DeepSeek V4.1 Engram: addressing and the table read. The ggml apply and the
// init from loaded weights live in deepseek4_engram_apply.cpp so this file
// builds without ggml (the standalone test compiles it directly).
#include "deepseek4_engram.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>

namespace luce::common {

// ── 1. addressing ─────────────────────────────────────────────────────────

bool DeepSeek4EngramHasher::init_raw(const std::vector<int> & layer_ids, int n_heads, int max_ngram,
                                     int32_t pad_id, std::vector<int32_t> token_map,
                                     std::vector<uint64_t> multipliers, std::vector<uint64_t> primes,
                                     std::vector<uint64_t> offsets, std::vector<uint64_t> rows,
                                     std::string * err) {
    n_layers_ = 0;
    const int n_layers = (int) layer_ids.size();
    if (n_layers == 0) return true;
    if (n_heads <= 0 || max_ngram < 2 || max_ngram > DeepSeek4EngramHistory::kMaxTail + 1) {
        if (err) *err = "engram geometry out of range";
        return false;
    }
    const int cols = (max_ngram - 1) * n_heads;
    if (multipliers.size() != (size_t) n_layers * max_ngram ||
        primes.size() != (size_t) n_layers * cols ||
        offsets.size() != (size_t) n_layers * cols ||
        rows.size() != (size_t) n_layers || token_map.empty() || pad_id < 0) {
        if (err) *err = "engram hash constants do not match the geometry";
        return false;
    }
    for (uint64_t m : multipliers) {
        if ((m & 1) == 0) { if (err) *err = "engram multiplier is even"; return false; }
    }
    for (size_t l = 0; l < (size_t) n_layers; ++l) {
        uint64_t sum = 0;
        for (int c = 0; c < cols; ++c) {
            const uint64_t p = primes[l * cols + c];
            if (p < 2 || offsets[l * cols + c] != sum) {
                if (err) *err = "engram primes/offsets are not a running sum";
                return false;
            }
            sum += p;
        }
        if (sum != rows[l]) { if (err) *err = "engram rows != sum of primes"; return false; }
    }
    n_layers_ = n_layers;
    n_heads_ = n_heads;
    max_ngram_ = max_ngram;
    cols_ = cols;
    pad_id_ = pad_id;
    layer_ids_ = layer_ids;
    rows_ = std::move(rows);
    token_map_ = std::move(token_map);
    multipliers_ = std::move(multipliers);
    primes_ = std::move(primes);
    offsets_ = std::move(offsets);
    return true;
}

int DeepSeek4EngramHasher::layer_index(int il) const {
    for (int i = 0; i < n_layers_; ++i) if (layer_ids_[(size_t) i] == il) return i;
    return -1;
}

void DeepSeek4EngramHasher::hash(DeepSeek4EngramHistory & history,
                                 const int32_t * tokens, const uint8_t * dead, size_t count,
                                 uint32_t * out) const {
    const int n = max_ngram_;
    uint32_t ids[DeepSeek4EngramHistory::kMaxTail + 1];
    for (size_t i = 0; i < count; ++i) {
        // A position marked dead, or one that carries no text token (the
        // engine's image-span ids), takes no part in any n-gram.
        const int32_t current = ((dead && dead[i]) || !is_text(tokens[i]))
            ? DeepSeek4EngramHistory::kDead : compress(tokens[i]);
        // A dead slot blocks every longer n-gram that would cross it.
        bool blocked = false;
        for (int j = 0; j < n; ++j) {
            const int32_t id = j == 0 ? current : history.tail[j - 1];
            blocked = blocked || id == DeepSeek4EngramHistory::kDead;
            ids[j] = blocked ? (uint32_t) pad_id_ : (uint32_t) id;
        }
        for (int l = 0; l < n_layers_; ++l) {
            const uint64_t * mult = &multipliers_[(size_t) l * n];
            const uint64_t * prime = &primes_[(size_t) l * cols_];
            const uint64_t * off = &offsets_[(size_t) l * cols_];
            uint64_t h = (uint64_t) ids[0] * mult[0];
            for (int j = 1; j < n; ++j) {
                h ^= (uint64_t) ids[j] * mult[j];
                for (int head = 0; head < n_heads_; ++head) {
                    const int col = (j - 1) * n_heads_ + head;
                    *out++ = (uint32_t) (h % prime[col] + off[col]);
                }
            }
        }
        for (int j = n - 2; j > 0; --j) history.tail[j] = history.tail[j - 1];
        history.tail[0] = current;
    }
}

// ── 2. the table read ─────────────────────────────────────────────────────

static inline float e4m3_to_float(uint8_t b) {
    const int exponent = (b >> 3) & 15, mantissa = b & 7;
    const float v = exponent ? std::ldexp((float) (8 + mantissa), exponent - 10)
                             : std::ldexp((float) mantissa, -9);
    return (b & 0x80) ? -v : v;
}

float deepseek4_engram_decode_value(uint8_t e4m3, uint8_t e8m0) {
    float v = std::ldexp(e4m3_to_float(e4m3), (int) e8m0 - 127);
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;   // RNE to bf16
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

bool DeepSeek4EngramTable::open(const std::string & path, uint64_t offset, uint64_t rows,
                                std::string * err) {
    close();
    if (!file_.open(path, /*direct=*/false, err)) {
        if (err) *err = "engram table: " + *err;
        return false;
    }
    if (offset > file_.size() || rows > (file_.size() - offset) / (uint64_t) kRowBytes) {
        file_.close();
        if (err) *err = "engram table: offset/rows exceed the file";
        return false;
    }
    offset_ = offset; rows_ = rows;
    return true;
}

void DeepSeek4EngramTable::close() {
    file_.close();
    offset_ = 0; rows_ = 0;
}

namespace {
struct RowRequest { uint32_t row, slot; };

// Precomputed BF16 decode LUT [scale][code] generated directly from
// deepseek4_engram_decode_value (100% bit-identical, zero runtime std::ldexp).
const uint16_t (&engram_decode_lut())[256][256] {
    static uint16_t lut[256][256];
    static const bool init = [] {
        for (int scale = 0; scale < 255; ++scale) {
            for (int code = 0; code < 256; ++code) {
                if ((code & 127) == 127) {
                    lut[scale][code] = 0;
                    continue;
                }
                const float v = deepseek4_engram_decode_value((uint8_t) code, (uint8_t) scale);
                uint32_t bits = 0;
                std::memcpy(&bits, &v, sizeof(bits));
                lut[scale][code] = (uint16_t) (bits >> 16);
            }
        }
        return true;
    }();
    (void) init;
    return lut;
}

bool decode_row(const uint8_t * raw, float * out) {
    const auto & lut = engram_decode_lut();
    uint32_t * out_u32 = reinterpret_cast<uint32_t *>(out);
    for (int g = 0; g < DeepSeek4EngramTable::kDim / 32; ++g) {
        const uint8_t scale = raw[DeepSeek4EngramTable::kDim + g];
        if (scale == 255) { errno = EDOM; return false; }   // NaN scale
        const uint16_t * row_lut = lut[scale];
        const uint8_t * src = raw + g * 32;
        uint32_t * dst = out_u32 + g * 32;
        for (int j = 0; j < 32; ++j) {
            const uint8_t code = src[j];
            if ((code & 127) == 127) { errno = EDOM; return false; }   // NaN code
            dst[j] = (uint32_t) row_lut[code] << 16;
        }
    }
    return true;
}
class EngramReadPool {
public:
    ~EngramReadPool() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto & t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    template <typename Fn>
    void run(int n_workers, Fn && fn) {
        if (n_workers <= 1) {
            fn(0);
            return;
        }
        std::unique_lock<std::mutex> run_lock(run_mtx_, std::try_to_lock);
        if (!run_lock.owns_lock()) {
            std::vector<std::thread> fallback;
            fallback.reserve((size_t) (n_workers - 1));
            std::mutex ex_mtx;
            std::exception_ptr first_ex;
            auto record = [&](std::exception_ptr ep) {
                std::lock_guard<std::mutex> g(ex_mtx);
                if (!first_ex) first_ex = ep;
            };
            try {
                for (int p = 1; p < n_workers; ++p) {
                    fallback.emplace_back([&, p] {
                        try { fn(p); } catch (...) { record(std::current_exception()); }
                    });
                }
                fn(0);
            } catch (...) {
                record(std::current_exception());
            }
            for (auto & t : fallback) {
                if (t.joinable()) t.join();
            }
            if (first_ex) std::rethrow_exception(first_ex);
            return;
        }
        const int needed = n_workers - 1;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            while ((int) workers_.size() < needed) {
                const int wid = (int) workers_.size() + 1;
                workers_.emplace_back([this, wid] { worker_loop(wid); });
            }
            task_fn_ = [&](int p) { fn(p); };
            active_workers_ = needed;
            remaining_ = needed;
            ++gen_;
        }
        cv_.notify_all();
        fn(0);
        std::unique_lock<std::mutex> lock(mtx_);
        done_cv_.wait(lock, [this] { return remaining_ == 0; });
        task_fn_ = nullptr;
    }

private:
    void worker_loop(int wid) {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mtx_);
        for (;;) {
            cv_.wait(lock, [this, seen] { return stop_ || gen_ != seen; });
            if (stop_) return;
            seen = gen_;
            if (wid > active_workers_) continue;
            auto fn = task_fn_;
            lock.unlock();
            fn(wid);
            lock.lock();
            if (--remaining_ == 0) done_cv_.notify_one();
        }
    }

    std::mutex run_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> workers_;
    std::function<void(int)> task_fn_;
    int active_workers_ = 0;
    int remaining_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

EngramReadPool & engram_read_pool() {
    static EngramReadPool pool;
    return pool;
}
}  // namespace

bool DeepSeek4EngramTable::read(const uint32_t * row_ids, size_t count, float * out, int threads) const {
    if (!file_.is_open()) { errno = EBADF; return false; }
    for (size_t i = 0; i < count; ++i) {
        if (row_ids[i] >= rows_) { errno = EINVAL; return false; }
    }
    if (count == 0) return true;
    std::vector<RowRequest> req(count);
    for (size_t i = 0; i < count; ++i) req[i] = { row_ids[i], (uint32_t) i };
    std::sort(req.begin(), req.end(), [](const RowRequest & a, const RowRequest & b) { return a.row < b.row; });

    const int n_workers = count >= 48 ? std::min<int>(std::max(1, threads), (int) (count / 16)) : 1;
    std::vector<int> errs((size_t) n_workers, 0);
    auto part = [&](int p) {
        const size_t begin = count * (size_t) p / (size_t) n_workers;
        const size_t end = count * (size_t) (p + 1) / (size_t) n_workers;
        uint8_t raw[kRowBytes];
        const float * previous = nullptr;
        for (size_t i = begin; i < end; ++i) {
            float * dst = out + (size_t) req[i].slot * kDim;
            if (i > begin && req[i].row == req[i - 1].row) {
                std::memcpy(dst, previous, kDim * sizeof(float));
            } else {
                if (!file_.read_at(offset_ + (uint64_t) req[i].row * kRowBytes, raw, kRowBytes) ||
                    !decode_row(raw, dst)) {
                    errs[(size_t) p] = errno ? errno : EIO;
                    return;
                }
                previous = dst;
            }
        }
    };
    engram_read_pool().run(n_workers, part);
    for (int e : errs) if (e) { errno = e; return false; }
    return true;
}


void DeepSeek4EngramTable::prefetch(const uint32_t * row_ids, size_t count) const {
    if (!file_.is_open()) return;
    for (size_t i = 0; i < count; ++i) {
        if (row_ids[i] < rows_) file_.advise_willneed(offset_ + (uint64_t) row_ids[i] * kRowBytes, kRowBytes);
    }
}

// ── host-side runtime ─────────────────────────────────────────────────────

// Row ids of `count` tokens at first_pos.., [count][n_layers][cols], hashed in
// the context `ctx` holds before first_pos.
bool DeepSeek4EngramRuntime::row_ids(const DeepSeek4EngramTokens & ctx, const int32_t * tokens,
                                     int first_pos, size_t count, std::vector<uint32_t> & ids,
                                     std::string * err) const {
    if (first_pos < 0) { if (err) *err = "engram: negative position"; return false; }
    // The tokens before first_pos, most recent first; a position before the
    // start of the sequence carries no token.
    DeepSeek4EngramHistory history;
    for (int j = 0; j < hasher_.max_ngram() - 1; ++j) {
        const int p = first_pos - 1 - j;
        if (p < 0) break;
        const int32_t t = ctx.at(p);
        if (t < 0) {
            if (err) *err = "engram: the n-gram context before position " + std::to_string(first_pos) +
                            " is not known";
            return false;
        }
        history.tail[j] = hasher_.is_text(t) ? hasher_.compress(t) : DeepSeek4EngramHistory::kDead;
    }
    // Image positions are dead (the hasher's rule for ids outside the text
    // vocabulary): their own rows are never applied, and the text after an
    // image hashes as if the sequence started there.
    ids.resize(count * (size_t) hasher_.n_layers() * (size_t) hasher_.cols());
    hasher_.hash(history, tokens, nullptr, count, ids.data());
    return true;
}

void DeepSeek4EngramRuntime::prefetch(const DeepSeek4EngramTokens & ctx, const int32_t * tokens,
                                      int first_pos, size_t count) const {
    std::vector<uint32_t> ids;
    if (!row_ids(ctx, tokens, first_pos, count, ids, nullptr)) return;
    const size_t cols = (size_t) hasher_.cols();
    for (size_t t = 0; t < count; ++t) {
        for (int l = 0; l < hasher_.n_layers(); ++l) {
            tables_[(size_t) l].prefetch(&ids[(t * (size_t) hasher_.n_layers() + (size_t) l) * cols], cols);
        }
    }
}

bool DeepSeek4EngramRuntime::prepare(DeepSeek4EngramTokens & ctx, const int32_t * tokens, int first_pos,
                                     size_t count, float * keys, std::string * err,
                                     void (*on_layer_ready)(void *, int), void * on_layer_user) const {
    const int n_layers = hasher_.n_layers();
    const size_t cols = (size_t) hasher_.cols();
    std::vector<uint32_t> ids;
    if (!row_ids(ctx, tokens, first_pos, count, ids, err)) return false;
    for (size_t t = 0; t < count; ++t) ctx.put(first_pos + (int) t, tokens[t]);

    // Split the rows per layer and start every read before waiting on any.
    std::vector<std::vector<uint32_t>> layer_ids((size_t) n_layers);
    for (int l = 0; l < n_layers; ++l) {
        split_layer_ids(ids, count, l, layer_ids[(size_t) l]);
        tables_[(size_t) l].prefetch(layer_ids[(size_t) l].data(), count * cols);
    }
    for (int l = 0; l < n_layers; ++l) {
        if (!read_layer_rows(l, layer_ids[(size_t) l], keys + (size_t) l * count * key_floats(), err)) {
            return false;
        }
        if (on_layer_ready) on_layer_ready(on_layer_user, l);
    }
    return true;
}

bool DeepSeek4EngramRuntime::prepare_paged(std::vector<DeepSeek4EngramTokens> & slot_ctxs,
                                           const int32_t * slots, const int64_t * positions,
                                           const int32_t * tokens, size_t lanes,
                                           float * keys, std::string * err,
                                           void (*on_layer_ready)(void *, int), void * on_layer_user) const {
    const int n_layers = hasher_.n_layers();
    const size_t cols = (size_t) hasher_.cols();
    const size_t width = key_floats();
    if (n_layers == 0 || lanes == 0) return true;
    if (!slots || !positions || !tokens || !keys) {
        if (err) *err = "engram: null paged prepare arguments";
        return false;
    }

    std::vector<size_t> active_lanes;
    active_lanes.reserve(lanes);
    std::vector<std::vector<uint32_t>> layer_ids((size_t) n_layers);
    for (int l = 0; l < n_layers; ++l) layer_ids[(size_t) l].reserve(lanes * cols);
    std::vector<uint32_t> lane_ids;

    for (size_t lane = 0; lane < lanes; ++lane) {
        const int32_t s = slots[lane];
        if (s >= 0 && (size_t) s >= slot_ctxs.size()) {
            if (err) *err = "engram: paged slot index out of range";
            return false;
        }
    }

    std::vector<std::pair<int32_t, DeepSeek4EngramTokens>> saved_ctxs;
    auto rollback_ctxs = [&] {
        for (const auto & kv : saved_ctxs) slot_ctxs[(size_t) kv.first] = kv.second;
    };

    for (size_t lane = 0; lane < lanes; ++lane) {
        const int32_t s = slots[lane];
        if (s < 0) continue;
        DeepSeek4EngramTokens & ctx = slot_ctxs[(size_t) s];
        const int pos = (int) positions[lane];
        if (!row_ids(ctx, tokens + lane, pos, 1, lane_ids, err)) {
            rollback_ctxs();
            return false;
        }
        bool seen = false;
        for (const auto & kv : saved_ctxs) {
            if (kv.first == s) { seen = true; break; }
        }
        if (!seen) saved_ctxs.emplace_back(s, ctx);
        ctx.put(pos, tokens[lane]);
        active_lanes.push_back(lane);
        for (int l = 0; l < n_layers; ++l) {
            const uint32_t * src = lane_ids.data() + (size_t) l * cols;
            layer_ids[(size_t) l].insert(layer_ids[(size_t) l].end(), src, src + cols);
        }
    }

    const size_t n_active = active_lanes.size();
    if (n_active == 0) {
        std::fill_n(keys, (size_t) n_layers * lanes * width, 0.0f);
        if (on_layer_ready) {
            for (int l = 0; l < n_layers; ++l) on_layer_ready(on_layer_user, l);
        }
        return true;
    }

    // Prefetch every layer's rows across all lanes before waiting on any read.
    for (int l = 0; l < n_layers; ++l) {
        tables_[(size_t) l].prefetch(layer_ids[(size_t) l].data(), layer_ids[(size_t) l].size());
    }

    const bool full = (n_active == lanes);
    std::vector<float> tmp;
    if (!full) {
        std::fill_n(keys, (size_t) n_layers * lanes * width, 0.0f);
        tmp.resize(n_active * width);
    }
    for (int l = 0; l < n_layers; ++l) {
        float * layer_dst = keys + (size_t) l * lanes * width;
        if (!read_layer_rows(l, layer_ids[(size_t) l], full ? layer_dst : tmp.data(), err)) {
            return false;
        }
        if (!full) {
            for (size_t i = 0; i < n_active; ++i) {
                std::memcpy(layer_dst + active_lanes[i] * width,
                            tmp.data() + i * width, width * sizeof(float));
            }
        }
        if (on_layer_ready) on_layer_ready(on_layer_user, l);
    }
    return true;
}

bool DeepSeek4EngramRuntime::read_layer(const DeepSeek4EngramTokens & ctx, const int32_t * tokens,
                                        int first_pos, size_t count, int layer, float * keys,
                                        std::string * err) const {
    if (layer < 0 || layer >= hasher_.n_layers()) {
        if (err) *err = "engram: no such Engram layer";
        return false;
    }
    std::vector<uint32_t> ids, layer_ids;
    if (!row_ids(ctx, tokens, first_pos, count, ids, err)) return false;
    split_layer_ids(ids, count, layer, layer_ids);
    tables_[(size_t) layer].prefetch(layer_ids.data(), layer_ids.size());
    return read_layer_rows(layer, layer_ids, keys, err);
}

// The row ids of Engram layer index `layer` out of row_ids()' [count][n_layers][cols].
void DeepSeek4EngramRuntime::split_layer_ids(const std::vector<uint32_t> & ids, size_t count, int layer,
                                             std::vector<uint32_t> & out) const {
    const size_t cols = (size_t) hasher_.cols();
    const size_t n_layers = (size_t) hasher_.n_layers();
    out.resize(count * cols);
    for (size_t t = 0; t < count; ++t) {
        std::memcpy(&out[t * cols], &ids[(t * n_layers + (size_t) layer) * cols], cols * sizeof(uint32_t));
    }
}

bool DeepSeek4EngramRuntime::read_layer_rows(int layer, const std::vector<uint32_t> & layer_ids,
                                             float * dst, std::string * err) const {
    if (!tables_[(size_t) layer].read(layer_ids.data(), layer_ids.size(), dst, threads_)) {
        if (err) *err = std::string("engram: table read failed for layer ") +
                        std::to_string(hasher_.layer_id(layer)) + ": " + std::strerror(errno);
        return false;
    }
    rows_read_.fetch_add(layer_ids.size(), std::memory_order_relaxed);
    return true;
}

}  // namespace luce::common
