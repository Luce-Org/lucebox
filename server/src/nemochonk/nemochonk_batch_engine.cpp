#include "nemochonk_batch_engine.h"

#include "nemochonk_backend.h"

#include "common/sampler.h"
#include "nemochonk_graph.h"

#include "ggml-cuda.h"
#include "ggml-cuda-gdn-chain.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace luce::common {

namespace {

bool is_gpu_greedy_sampler(const SamplerCfg & cfg) {
    return gpu_argmax_enabled() &&
           (!cfg.needs_logit_processing() ||
            (cfg.top_k == 1 && cfg.rep_pen <= 1.0f &&
             cfg.freq_pen == 0.0f && cfg.pres_pen == 0.0f &&
             cfg.constraint == nullptr));
}

// Build a sparse probability distribution directly from GPU top-k candidates.
// When `require_exact_min_p` is true (target verify), returns false unless
// top_k/top_p truncation are inactive, every candidate is finite and in-range
// without duplicates, and max_logit + log(min_p) > floor (proving every omitted
// token is pruned by min_p and keeping exact double-precision parity with
// sampler_distribution). When false (draft distribution q), any valid finite
// candidate distribution is exact under Leviathan/Chen rejection sampling.
bool build_dist_from_topk(const float * vals, const int32_t * ids,
                          int n_cand, int k_per_split, bool has_expert,
                          int vocab, const SamplerCfg & cfg,
                          bool require_exact_min_p,
                          std::vector<std::pair<float, int>> & out) {
    if (n_cand <= 0 || vocab <= 0) return false;
    if (require_exact_min_p) {
        const bool has_top_k = cfg.top_k > 0 && cfg.top_k < vocab;
        const bool has_top_p = cfg.top_p > 0.0f && cfg.top_p < 1.0f;
        if (cfg.min_p <= 0.0f || has_top_k || has_top_p) return false;
    }
    float max_l = -INFINITY;
    float floor_t = INFINITY, floor_e = INFINITY;
    for (int i = 0; i < n_cand; ++i) {
        const float v = vals[i];
        const int32_t id = ids[i];
        if (!std::isfinite(v) || id < 0 || id >= vocab) return false;
        if (v > max_l) max_l = v;
        if (has_expert && i >= k_per_split) {
            if (v < floor_e) floor_e = v;
        } else {
            if (v < floor_t) floor_t = v;
        }
    }
    const float floor_all = has_expert ? std::max(floor_t, floor_e) : floor_t;
    const float min_p_thr = (cfg.min_p > 0.0f)
        ? (max_l + std::log(std::min(cfg.min_p, 1.0f))) : -INFINITY;
    if (require_exact_min_p && !(min_p_thr > floor_all)) return false;

    out.clear();
    out.reserve((size_t) n_cand);
    for (int i = 0; i < n_cand; ++i) {
        if (vals[i] >= min_p_thr) out.push_back({vals[i], ids[i]});
    }
    if (out.empty()) return false;
    // Reject duplicate candidate IDs (O(n log n) over <= 128 items).
    std::sort(out.begin(), out.end(),
        [](const auto & a, const auto & b) {
            return a.second != b.second ? a.second < b.second : a.first > b.first;
        });
    for (size_t i = 1; i < out.size(); ++i) {
        if (out[i].second == out[i - 1].second) return false;
    }

    if (!require_exact_min_p) {
        if (cfg.top_k > 0 && (int) out.size() > cfg.top_k) {
            std::partial_sort(out.begin(), out.begin() + cfg.top_k, out.end(),
                [](const auto & a, const auto & b) {
                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                });
            out.resize((size_t) cfg.top_k);
        } else if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
            std::sort(out.begin(), out.end(),
                [](const auto & a, const auto & b) {
                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                });
        }
    }

    const float inv_t = 1.0f / std::max(1e-3f, cfg.temp);
    const float maxv = max_l * inv_t;
    thread_local std::vector<double> wd;
    wd.resize(out.size());
    double Z = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        const double w = std::exp((double) out[i].first * inv_t - maxv);
        wd[i] = w;
        Z += w;
    }
    if (!std::isfinite(Z) || !(Z > 0.0)) return false;

    if (!require_exact_min_p && cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        const double target = (double) cfg.top_p * Z;
        double cum = 0.0;
        size_t cut = out.size();
        for (size_t i = 0; i < out.size(); ++i) {
            cum += wd[i];
            if (cum >= target) { cut = i + 1; break; }
        }
        out.resize(cut);
        wd.resize(cut);
        double Zc = 0.0;
        for (double w : wd) Zc += w;
        if (!std::isfinite(Zc) || !(Zc > 0.0)) return false;
        Z = Zc;
    }
    for (size_t i = 0; i < out.size(); ++i) {
        out[i].first = (float) (wd[i] / Z);
    }
    return true;
}

struct QLutGuard {
    std::vector<float> & lut;
    const std::vector<std::pair<float, int>> & dist;
    int vocab;
    ~QLutGuard() {
        for (const auto & e : dist) {
            if (e.second >= 0 && e.second < vocab) lut[(size_t) e.second] = 0.0f;
        }
    }
};

}  // namespace

NemochonkBatchEngine::NemochonkBatchEngine(NemochonkBackend & backend)
    : owner_(backend) {}

NemochonkBatchEngine::~NemochonkBatchEngine() {
    clear_nemochonk_stable_graphs(owner_.cache_, owner_.backend_, owner_.expert_backend_);
    for (Checkpoint & checkpoint : checkpoints_) free_checkpoint(checkpoint);
    if (cache1_ready_) {
        free_nemochonk_cache(cache1_, owner_.expert_backend_);
        cache1_ready_ = false;
    }
}

void NemochonkBatchEngine::clear_stable_graphs() {
    if (cache1_ready_) {
        clear_nemochonk_stable_graphs(cache1_, owner_.backend_, owner_.expert_backend_);
    }
}

uint64_t NemochonkBatchEngine::host_state_bytes() const {
    uint64_t total = 0;
    for (const Slot & s : slots_) {
        total += static_cast<uint64_t>(s.pending_h.capacity() * sizeof(float));
    }
    return total;
}

void NemochonkBatchEngine::append_checkpoint_memory(
        std::vector<ModelBackend::MemoryReport::Snapshot> & out) const {
    const auto sum_vec_vec = [](const std::vector<std::vector<uint8_t>> & vv) {
        uint64_t total = 0;
        for (const auto & v : vv) total += static_cast<uint64_t>(v.capacity());
        return total;
    };
    for (int i = 0; i < kPrefixCheckpoints; ++i) {
        const Checkpoint & cp = checkpoints_[static_cast<size_t>(i)];
        if (cp.cur_pos <= 0) continue;
        ModelBackend::MemoryReport::Snapshot s;
        s.slot = i;
        s.tokens = cp.cur_pos;
        s.host = true;
        s.bytes = sum_vec_vec(cp.k) + sum_vec_vec(cp.v) +
                  sum_vec_vec(cp.indexer_k) + sum_vec_vec(cp.state) +
                  sum_vec_vec(cp.conv) +
                  static_cast<uint64_t>(cp.mtp_k.capacity()) +
                  static_cast<uint64_t>(cp.mtp_v.capacity()) +
                  static_cast<uint64_t>(cp.mtp_indexer_k.capacity());
        s.host_copy_bytes =
            static_cast<uint64_t>(cp.pending_h.capacity() * sizeof(float) +
                                  cp.tokens.capacity() * sizeof(int32_t));
        out.push_back(s);
    }
}

bool NemochonkBatchEngine::init() {
    const int max_ctx = owner_.cache_.max_ctx;
    if (!create_nemochonk_cache(owner_.backend_, owner_.w_, max_ctx, cache1_)) {
        std::fprintf(stderr, "[nemochonk] second slot cache allocation failed (max_ctx=%d)\n", max_ctx);
        return false;
    }
    cache1_ready_ = true;
    return true;
}

NemochonkCache & NemochonkBatchEngine::cache_of(int slot) {
    return slot == 0 ? owner_.cache_ : cache1_;
}

const NemochonkCache & NemochonkBatchEngine::cache_of(int slot) const {
    return slot == 0 ? owner_.cache_ : cache1_;
}

int NemochonkBatchEngine::checkpoint_index(PrefixStoreRef checkpoint) const {
    if (!checkpoint.valid() || checkpoint.id > (uint64_t) kPrefixCheckpoints) return -1;
    return (int) checkpoint.id - 1;
}

void NemochonkBatchEngine::free_checkpoint(Checkpoint & checkpoint) {
    checkpoint = Checkpoint{};
}

bool NemochonkBatchEngine::supports_prefix_store() const {
    return owner_.snap_backend_ != nullptr;
}

size_t NemochonkBatchEngine::estimate_prefix_store_bytes(int tokens) const {
    if (!supports_prefix_store() || tokens <= 0) return 0;
    const NemochonkCache & cache = cache_of(0);
    if (cache.n_layer <= 0 || tokens > cache.max_ctx) return 0;
    const size_t rows = (size_t) tokens;
    size_t bytes = 0;
    for (int il = 0; il < cache.n_layer; ++il) {
        if (cache.k[il]) {
            bytes += rows * (size_t) cache.k[il]->nb[1];
            bytes += rows * (size_t) cache.v[il]->nb[1];
            bytes += rows * (size_t) cache.indexer_k[il]->nb[1];
        } else if (cache.state[il]) {
            bytes += ggml_nbytes(cache.state[il]);
            bytes += ggml_nbytes(cache.conv[il]);
        }
    }
    if (cache.mtp_k && cache.mtp_v && cache.mtp_indexer_k && cache.mtp_max_ctx > 0) {
        const size_t mtp_rows = std::min(rows, (size_t) cache.mtp_max_ctx);
        bytes += mtp_rows * (size_t) cache.mtp_k->nb[1];
        bytes += mtp_rows * (size_t) cache.mtp_v->nb[1];
        bytes += mtp_rows * (size_t) cache.mtp_indexer_k->nb[1];
    }
    bytes += (size_t) owner_.w_.n_embd * sizeof(float);
    bytes += rows * sizeof(int32_t);
    bytes += (size_t) cache.n_layer * 32;
    return bytes;
}

bool NemochonkBatchEngine::prefix_checkpoint_restorable(PrefixStoreRef checkpoint) const {
    const int index = checkpoint_index(checkpoint);
    if (index < 0) return false;
    const Checkpoint & c = checkpoints_[(size_t) index];
    return c.cur_pos == checkpoint.tokens && c.cur_pos > 0 &&
           c.tokens.size() == (size_t) checkpoint.tokens && !c.k.empty();
}

void NemochonkBatchEngine::discard_prefix_store(PrefixStoreRef checkpoint) {
    const int index = checkpoint_index(checkpoint);
    if (index < 0) return;
    Checkpoint & c = checkpoints_[(size_t) index];
    if (c.cur_pos == checkpoint.tokens && !c.k.empty()) free_checkpoint(c);
}

bool NemochonkBatchEngine::save_checkpoint(int slot, Checkpoint & destination,
                                           int tokens, int32_t last_tok,
                                           const std::vector<float> & logits) {
    (void) last_tok;
    (void) logits;
    NemochonkCache & cache = cache_of(slot);
    const Slot & s = slots_[slot];
    if (!owner_.snap_backend_ || tokens < 0 || tokens != cache.cur_pos ||
        tokens > cache.max_ctx) return false;
    Checkpoint tmp;
    tmp.cur_pos = tokens;
    const int n_layer = cache.n_layer;
    tmp.k.resize((size_t) n_layer);
    tmp.v.resize((size_t) n_layer);
    tmp.indexer_k.resize((size_t) n_layer);
    tmp.state.resize((size_t) n_layer);
    tmp.conv.resize((size_t) n_layer);
    const auto get_rows = [](const ggml_tensor * t, size_t rows,
                             std::vector<uint8_t> & out) -> bool {
        if (!t) return true;
        if (rows > (size_t) t->ne[1]) return false;
        const size_t bytes = rows * (size_t) t->nb[1];
        out.resize(bytes);
        if (bytes) ggml_backend_tensor_get(t, out.data(), 0, bytes);
        return true;
    };
    const auto get_all = [](const ggml_tensor * t,
                            std::vector<uint8_t> & out) -> bool {
        if (!t) return true;
        out.resize(ggml_nbytes(t));
        if (!out.empty()) ggml_backend_tensor_get(t, out.data(), 0, out.size());
        return true;
    };
    if (cache.backend) ggml_backend_synchronize(cache.backend);
    for (int il = 0; il < n_layer; ++il) {
        if (cache.k[il]) {
            if (!get_rows(cache.k[il], (size_t) tokens, tmp.k[(size_t) il]) ||
                !get_rows(cache.v[il], (size_t) tokens, tmp.v[(size_t) il]) ||
                !get_rows(cache.indexer_k[il], (size_t) tokens, tmp.indexer_k[(size_t) il])) {
                return false;
            }
        } else if (cache.state[il]) {
            if (!get_all(cache.state[il], tmp.state[(size_t) il]) ||
                !get_all(cache.conv[il], tmp.conv[(size_t) il])) {
                return false;
            }
        } else {
            return false;
        }
    }
    if (s.mtp_ok && cache.mtp_k && cache.mtp_v && cache.mtp_indexer_k &&
        tokens <= cache.mtp_max_ctx &&
        s.pending_h.size() == (size_t) owner_.w_.n_embd) {
        if (!get_rows(cache.mtp_k, (size_t) tokens, tmp.mtp_k) ||
            !get_rows(cache.mtp_v, (size_t) tokens, tmp.mtp_v) ||
            !get_rows(cache.mtp_indexer_k, (size_t) tokens, tmp.mtp_indexer_k)) {
            return false;
        }
        tmp.mtp_tokens = tokens;
        tmp.has_mtp = true;
        tmp.pending_h = s.pending_h;
    }
    free_checkpoint(destination);
    destination = std::move(tmp);
    return true;
}

bool NemochonkBatchEngine::restore_checkpoint(int slot, const Checkpoint & checkpoint) {
    NemochonkCache & cache = cache_of(slot);
    Slot & s = slots_[slot];
    if (checkpoint.cur_pos < 0 || checkpoint.cur_pos > cache.max_ctx ||
        checkpoint.cur_pos <= 0 || checkpoint.tokens.size() != (size_t) checkpoint.cur_pos ||
        (int) checkpoint.k.size() != cache.n_layer) return false;
    const size_t rows = (size_t) checkpoint.cur_pos;
    const auto set_rows = [](ggml_tensor * t, const std::vector<uint8_t> & data,
                             size_t rows) -> bool {
        if (!t) return data.empty();
        if (rows > (size_t) t->ne[1]) return false;
        const size_t bytes = rows * (size_t) t->nb[1];
        if (data.size() != bytes) return false;
        if (bytes) ggml_backend_tensor_set(t, data.data(), 0, bytes);
        return true;
    };
    const auto set_all = [](ggml_tensor * t, const std::vector<uint8_t> & data) -> bool {
        if (!t) return data.empty();
        if (data.size() != ggml_nbytes(t)) return false;
        if (!data.empty()) ggml_backend_tensor_set(t, data.data(), 0, data.size());
        return true;
    };
    if (cache.backend) ggml_backend_synchronize(cache.backend);
    for (int il = 0; il < cache.n_layer; ++il) {
        if (cache.k[il]) {
            if (!set_rows(cache.k[il], checkpoint.k[(size_t) il], rows) ||
                !set_rows(cache.v[il], checkpoint.v[(size_t) il], rows) ||
                !set_rows(cache.indexer_k[il], checkpoint.indexer_k[(size_t) il], rows)) {
                return false;
            }
        } else if (cache.state[il]) {
            if (!set_all(cache.state[il], checkpoint.state[(size_t) il]) ||
                !set_all(cache.conv[il], checkpoint.conv[(size_t) il])) {
                return false;
            }
        } else {
            return false;
        }
    }
    bool mtp_ok = false;
    if (checkpoint.has_mtp && owner_.mtp_depth_ > 0 &&
        checkpoint.mtp_tokens == checkpoint.cur_pos &&
        checkpoint.cur_pos <= cache.mtp_max_ctx &&
        checkpoint.pending_h.size() == (size_t) owner_.w_.n_embd &&
        cache.mtp_k && cache.mtp_v && cache.mtp_indexer_k) {
        if (set_rows(cache.mtp_k, checkpoint.mtp_k, rows) &&
            set_rows(cache.mtp_v, checkpoint.mtp_v, rows) &&
            set_rows(cache.mtp_indexer_k, checkpoint.mtp_indexer_k, rows)) {
            mtp_ok = true;
        }
    }
    if (cache.backend) ggml_backend_synchronize(cache.backend);
    cache.cur_pos = checkpoint.cur_pos;
    s.mtp_ok = mtp_ok;
    if (mtp_ok) s.pending_h = checkpoint.pending_h;
    else s.pending_h.clear();
    return true;
}

PrefixStoreEvent NemochonkBatchEngine::capture_inline_prefix(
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
    if (!ticket.valid() || index < 0 || slot < 0 || slot >= kSlots ||
        !slots_[slot].occupied) {
        event.error = "invalid prefix capture boundary";
        event.elapsed_us = elapsed_us();
        return event;
    }
    Slot & s = slots_[slot];
    if (s.has_images && (s.first_image_begin <= 0 ||
                         ticket.checkpoint.tokens > s.first_image_begin)) {
        event.error = "prefix capture crosses an image token";
        event.elapsed_us = elapsed_us();
        return event;
    }
    NemochonkCache & cache = cache_of(slot);
    if (cache.cur_pos != ticket.checkpoint.tokens ||
        s.prefill_pos != ticket.checkpoint.tokens ||
        ticket.checkpoint.tokens <= 0 ||
        ticket.checkpoint.tokens > (int) s.prompt.size()) {
        event.error = "prefix capture is not at a prefill boundary";
        event.elapsed_us = elapsed_us();
        return event;
    }
    std::vector<int32_t> tokens(s.prompt.begin(), s.prompt.begin() + ticket.checkpoint.tokens);
    Checkpoint & destination = checkpoints_[(size_t) index];
    if (!save_checkpoint(slot, destination, ticket.checkpoint.tokens, tokens.back(), logits)) {
        event.error = "nemochonk prefix capture failed";
        event.elapsed_us = elapsed_us();
        return event;
    }
    destination.tokens = std::move(tokens);
    event.status = PrefixStoreEvent::Status::saved;
    event.bytes = estimate_prefix_store_bytes(ticket.checkpoint.tokens);
    event.elapsed_us = elapsed_us();
    std::fprintf(stderr,
        "[nemochonk-pc] saved checkpoint=%llu slot=%d tokens=%d bytes=%zu time_ms=%.1f\n",
        (unsigned long long) ticket.checkpoint.id, slot, ticket.checkpoint.tokens,
        event.bytes, (double) event.elapsed_us / 1000.0);
    return event;
}

bool NemochonkBatchEngine::arm_followup_capture(
        int slot, PrefixCaptureTicket ticket, int restored_tokens) {
    if (slot < 0 || slot >= kSlots || !slots_[slot].occupied) return false;
    if (!ticket.valid() || checkpoint_index(ticket.checkpoint) < 0) return false;
    Slot & s = slots_[slot];
    if (s.has_images && (s.first_image_begin <= 0 ||
                         ticket.checkpoint.tokens > s.first_image_begin)) {
        return false;
    }
    if (ticket.checkpoint.tokens <= restored_tokens ||
        ticket.checkpoint.tokens <= s.prefill_pos ||
        ticket.checkpoint.tokens > (int) s.prompt.size()) return false;
    s.pending_capture = ticket;
    return true;
}

BatchEngine::AdmitResult NemochonkBatchEngine::admit_with_prefix(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, const PrefixStorePlan & plan) {
    AdmitResult result = admit_impl(request_id, prompt, sampler);
    if (result.status != AdmitResult::Status::admitted) return result;
    auto apply_plan = [&](int slot) {
        Slot & s = slots_[slot];
        s.prefill_cuts = plan.restore_points;
        std::sort(s.prefill_cuts.begin(), s.prefill_cuts.end());
        s.prefill_cuts.erase(std::unique(s.prefill_cuts.begin(), s.prefill_cuts.end()),
                             s.prefill_cuts.end());
        s.pending_capture = {};
    };
    int slot = result.slot;
    apply_plan(slot);
    if (plan.restore.valid()) {
        const auto started = std::chrono::steady_clock::now();
        const int index = checkpoint_index(plan.restore);
        const bool prefix_ok = index >= 0 && plan.restore.tokens > 0 &&
            plan.restore.tokens < (int) prompt.size() &&
            prefix_checkpoint_restorable(plan.restore) &&
            std::equal(checkpoints_[(size_t) index].tokens.begin(),
                       checkpoints_[(size_t) index].tokens.end(), prompt.begin());
        const bool restored = prefix_ok && restore_checkpoint(slot, checkpoints_[(size_t) index]);
        const uint64_t elapsed_us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count();
        if (restored) {
            slots_[slot].prefill_pos = plan.restore.tokens;
            result.prefix_store.restored = plan.restore;
            std::fprintf(stderr,
                "[nemochonk-pc] restored checkpoint=%llu slot=%d tokens=%d time_ms=%.1f\n",
                (unsigned long long) plan.restore.id, slot, plan.restore.tokens,
                (double) elapsed_us / 1000.0);
        } else {
            if (index >= 0) discard_prefix_store(plan.restore);
            reset_slot_state(slot);
            slots_[slot].occupied = false;
            result = admit_impl(request_id, prompt, sampler);
            if (result.status != AdmitResult::Status::admitted) return result;
            slot = result.slot;
            apply_plan(slot);
            result.prefix_store.invalidated = plan.restore;
        }
        result.prefix_store.restore_attempted = true;
        result.prefix_store.restore_elapsed_us = elapsed_us;
    }
    if (!result.prefix_store.invalidated.valid() &&
        arm_followup_capture(slot, plan.capture, result.prefix_store.restored.tokens)) {
        result.prefix_store.capture = plan.capture;
    }
    return result;
}

bool NemochonkBatchEngine::slot_committed_history(
        int slot, std::vector<int32_t> & out) const {
    if (slot < 0 || slot >= kSlots || !slots_[slot].occupied) return false;
    const Slot & s = slots_[slot];
    if (s.has_images) return false;
    const size_t committed_gen = s.history.empty() ? 0 : s.history.size() - 1;
    const int pos = cache_of(slot).cur_pos;
    if (pos != (int) s.prompt.size() + (int) committed_gen) return false;
    out.clear();
    out.reserve((size_t) pos);
    out.insert(out.end(), s.prompt.begin(), s.prompt.end());
    out.insert(out.end(), s.history.begin(), s.history.begin() + (ptrdiff_t) committed_gen);
    return (int) out.size() == pos;
}

PrefixStoreEvent NemochonkBatchEngine::capture_slot_prefix(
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
    if (!ticket.valid() || index < 0 || slot < 0 || slot >= kSlots ||
        !slots_[slot].occupied) {
        event.error = "invalid prefix capture";
        event.elapsed_us = elapsed_us();
        return event;
    }
    std::vector<int32_t> tokens;
    if (!slot_committed_history(slot, tokens) ||
        cache_of(slot).cur_pos != ticket.checkpoint.tokens ||
        tokens.size() != (size_t) ticket.checkpoint.tokens || tokens.empty()) {
        event.error = "prefix capture does not match the committed history";
        event.elapsed_us = elapsed_us();
        return event;
    }
    Checkpoint & destination = checkpoints_[(size_t) index];
    if (!save_checkpoint(slot, destination, ticket.checkpoint.tokens, tokens.back(), {})) {
        event.error = "nemochonk prefix capture failed";
        event.elapsed_us = elapsed_us();
        return event;
    }
    destination.tokens = std::move(tokens);
    event.status = PrefixStoreEvent::Status::saved;
    event.bytes = estimate_prefix_store_bytes(ticket.checkpoint.tokens);
    event.elapsed_us = elapsed_us();
    std::fprintf(stderr,
        "[nemochonk-pc] saved checkpoint=%llu slot=%d tokens=%d bytes=%zu time_ms=%.1f\n",
        (unsigned long long) ticket.checkpoint.id, slot, ticket.checkpoint.tokens,
        event.bytes, (double) event.elapsed_us / 1000.0);
    return event;
}

int NemochonkBatchEngine::max_context() const {
    return owner_.cache_.max_ctx;
}

bool NemochonkBatchEngine::supports_images() const {
    return owner_.image_input_ && owner_.vision_ != nullptr;
}

bool NemochonkBatchEngine::token_is_eos(int32_t token) const {
    return (owner_.w_.eos_id >= 0 && token == owner_.w_.eos_id) ||
           (owner_.w_.eos_chat_id >= 0 && token == owner_.w_.eos_chat_id);
}

int NemochonkBatchEngine::max_decode_tokens() const {
    return owner_.mtp_depth_ > 0 ? owner_.mtp_depth_ + 1 : 1;
}

void NemochonkBatchEngine::reset_slot_state(int slot) {
    Slot & s = slots_[slot];
    s.request_id = 0;
    s.prompt.clear();
    s.prefill_pos = 0;
    s.history.clear();
    s.pending = -1;
    s.pending_h.clear();
    s.mtp_ok = false;
    s.image_handle.reset();
    s.image_rows = NemochonkImageRows{};
    s.has_images = false;
    s.first_image_begin = -1;
    s.prefill_cuts.clear();
    s.pending_capture = {};

    NemochonkCache & cache = cache_of(slot);
    if (cache.backend) {
        ggml_backend_synchronize(cache.backend);
    }
    ggml_backend_buffer_clear(cache.buf, 0);
    if (cache.spec_slot0) {
        const int32_t slab = 0;
        ggml_backend_tensor_set(cache.spec_slot0, &slab, 0, sizeof slab);
    }
    cache.cur_pos = 0;
}

BatchEngine::AdmitResult NemochonkBatchEngine::admit(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler) {
    return admit_impl(request_id, prompt, sampler);
}

BatchEngine::AdmitResult NemochonkBatchEngine::admit_bounded(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, int max_new_tokens, const AdmitMeta & meta) {
    (void) max_new_tokens;
    (void) meta;
    return admit_impl(request_id, prompt, sampler);
}

BatchEngine::AdmitResult NemochonkBatchEngine::admit_images(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, const ImagePromptHandle & images,
        const PrefixStorePlan * prefix) {
    AdmitResult refused;
    refused.status = AdmitResult::Status::failed;
    if (!supports_images()) {
        refused.error = "this model was started without --mmproj";
        return refused;
    }
    const auto * payload = dynamic_cast<const NemochonkImagePrompt *>(images.get());
    if (!payload || payload->owner != &owner_ || !payload->matches(prompt)) {
        refused.error = "image binding does not match this prompt";
        return refused;
    }
    const int first_img = payload->first_image_begin();
    const bool use_prefix = prefix && first_img > 0 &&
        (prefix->restore.valid() || prefix->capture.valid()) &&
        (!prefix->restore.valid() || prefix->restore.tokens <= first_img) &&
        (!prefix->capture.valid() || prefix->capture.checkpoint.tokens <= first_img);
    AdmitResult result = use_prefix
        ? admit_with_prefix(request_id, prompt, sampler, *prefix)
        : admit_impl(request_id, prompt, sampler);
    if (result.status != AdmitResult::Status::admitted) return result;

    std::string error;
    NemochonkImageRows rows;
    if (!owner_.encode_images(*payload, rows, error)) {
        retire(result.slot);
        refused.error = error.empty() ? "image encoding failed" : error;
        return refused;
    }
    Slot & s = slots_[result.slot];
    s.image_handle = images;
    s.image_rows = std::move(rows);
    s.image_rows.prompt = payload;
    s.has_images = true;
    s.first_image_begin = first_img;
    return result;
}

BatchEngine::AdmitResult NemochonkBatchEngine::admit_impl(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler) {
    AdmitResult result;
    int slot = -1;
    for (int i = 0; i < kSlots; ++i) {
        if (!slots_[i].occupied) { slot = i; break; }
    }
    if (slot < 0) {
        result.status = AdmitResult::Status::busy;
        result.error = "both NemoChonk slots are busy";
        return result;
    }
    if (prompt.empty()) {
        result.status = AdmitResult::Status::failed;
        result.error = "empty prompt";
        return result;
    }
    if ((int) prompt.size() > max_context()) {
        result.status = AdmitResult::Status::capacity_exceeded;
        result.error = "prompt exceeds the NemoChonk context";
        return result;
    }

    reset_slot_state(slot);
    Slot & s = slots_[slot];
    s.occupied = true;
    s.request_id = request_id;
    s.sampler = sampler;
    s.rng.seed(request_rng_seed(sampler));
    s.prompt = prompt;
    s.prefill_pos = 0;
    s.mtp_ok = owner_.w_.mtp.present && cache_of(slot).mtp_k &&
               cache_of(slot).verify_rollback_ok && owner_.mtp_depth_ > 0;

    result.status = AdmitResult::Status::admitted;
    result.slot = slot;
    return result;
}

void NemochonkBatchEngine::retire(int slot) {
    if (slot < 0 || slot >= kSlots) return;
    slots_[slot].occupied = false;
    slots_[slot].image_handle.reset();
    slots_[slot].image_rows = NemochonkImageRows{};
    slots_[slot].has_images = false;
    slots_[slot].first_image_begin = -1;
    slots_[slot].prefill_cuts.clear();
    slots_[slot].pending_capture = {};
}

StepPlanLimits NemochonkBatchEngine::step_plan_limits(int decode_rows) const {
    const int granule = std::max(1, owner_.chunk_);
    const int prefill_slots = kSlots - std::clamp(decode_rows, 0, kSlots);
    if (decode_rows > 0) {
        const int sequences = std::min(prefill_slots, 1);
        return {sequences, granule, sequences * granule, granule, 0.5, 2048};
    }
    return {prefill_slots, granule, prefill_slots * granule, granule};
}

bool NemochonkBatchEngine::embed_tokens(const int32_t * tokens, int n,
                                        std::vector<float> & out) {
    if (n <= 0) return false;
    out.resize((size_t) owner_.w_.n_embd * (size_t) n);
    return owner_.w_.embedder.embed(tokens, n, out.data());
}

bool NemochonkBatchEngine::rollback_slot(int slot, int total_rows, int retained_rows) {
    NemochonkCache & cache = cache_of(slot);
    if (!cache.verify_rollback_ok || retained_rows < 1 || retained_rows > total_rows) {
        return false;
    }
    const int r = owner_.w_.ssm_householder;
    std::vector<ggml_cuda_gdn_chain_commit_layer> layers;
    layers.reserve((size_t) owner_.w_.n_layer);
    for (int il = 0; il < owner_.w_.n_layer; ++il) {
        if (il < (int) cache.spec_log.size() && cache.spec_log[il] && cache.state[il]) {
            layers.push_back({(const float *) cache.spec_log[il]->data,
                              (const float *) cache.state[il]->data,
                              (float *) cache.state[il]->data});
        }
    }
    if (layers.empty()) return false;
    if (!ggml_backend_cuda_gdn_chain_commit(owner_.backend_, layers.data(),
                                            (int) layers.size(),
                                            owner_.w_.ssm_d_state, owner_.w_.ssm_n_group,
                                            (int64_t) total_rows * r, retained_rows * r)) {
        return false;
    }
    if (ggml_backend_is_cuda(owner_.backend_)) {
        std::vector<ggml_cuda_copy_desc> copies;
        copies.reserve((size_t) owner_.w_.n_layer);
        for (int il = 0; il < owner_.w_.n_layer; ++il) {
            if (il < (int) cache.spec_conv_rows.size() &&
                retained_rows - 1 < (int) cache.spec_conv_rows[il].size() &&
                cache.spec_conv_rows[il][retained_rows - 1] && cache.conv[il]) {
                ggml_tensor * src = cache.spec_conv_rows[il][retained_rows - 1];
                copies.push_back({src->data, cache.conv[il]->data, ggml_nbytes(src)});
            }
        }
        if (!copies.empty()) {
            ggml_backend_cuda_copy_batch_async(owner_.backend_, copies.data(), (int) copies.size());
        }
    } else {
        for (int il = 0; il < owner_.w_.n_layer; ++il) {
            if (il < (int) cache.spec_conv_rows.size() &&
                retained_rows - 1 < (int) cache.spec_conv_rows[il].size() &&
                cache.spec_conv_rows[il][retained_rows - 1] && cache.conv[il]) {
                ggml_backend_tensor_copy_async(owner_.backend_, owner_.backend_,
                    cache.spec_conv_rows[il][retained_rows - 1], cache.conv[il]);
            }
        }
    }
    return true;
}

BatchEngine::PrefillOutput NemochonkBatchEngine::prefill_slot(int slot, int max_tokens) {
    PrefillOutput out;
    out.slot = slot;
    if (slot < 0 || slot >= kSlots || !slots_[slot].occupied) {
        out.status = PrefillOutput::Status::failed;
        out.error = "invalid prefill slot";
        return out;
    }
    Slot & s = slots_[slot];
    NemochonkCache & cache = cache_of(slot);
    const int total = (int) s.prompt.size();
    const int pos = s.prefill_pos;
    const int adaptive = nemochonk_prefill_chunk_for_pos(
        pos, owner_.chunk_, cache.max_ctx, cache.max_ctx_pad);
    int n = std::min({max_tokens, adaptive, total - pos});
    for (int cut : s.prefill_cuts) {
        if (cut > pos) {
            n = std::min(n, cut - pos);
            break;
        }
    }
    if (s.pending_capture.valid() && pos < s.pending_capture.checkpoint.tokens) {
        n = std::min(n, s.pending_capture.checkpoint.tokens - pos);
    }
    if (n <= 0) {
        out.status = PrefillOutput::Status::failed;
        out.error = "empty prefill slice";
        return out;
    }
    if (pos + n > cache.max_ctx) {
        out.status = PrefillOutput::Status::failed;
        out.error = "prompt exceeds context";
        return out;
    }

    std::vector<float> embed;
    if (!embed_tokens(s.prompt.data() + pos, n, embed)) {
        out.status = PrefillOutput::Status::failed;
        out.error = "embedding failed";
        return out;
    }
    if (s.has_images && s.image_rows.prompt) {
        s.image_rows.overwrite(embed.data(), pos, n, owner_.w_.n_embd);
    }

    const bool want_hidden = s.mtp_ok;
    std::vector<float> logits;
    std::vector<float> hidden;
    if (!nemochonk_graph_forward_ex(owner_.backend_, owner_.expert_backend_,
                                    owner_.sched_, owner_.w_, cache,
                                    pos, n, embed.data(), false, want_hidden, false,
                                    logits, hidden)) {
        out.status = PrefillOutput::Status::failed;
        out.error = luce_last_error();
        return out;
    }

    if (s.mtp_ok) {
        if (pos + n > cache.mtp_max_ctx) {
            s.mtp_ok = false;
            s.pending_h.clear();
        } else {
            const int n_embd = owner_.w_.n_embd;
            std::vector<float> hidden_in((size_t) n_embd * (size_t) n, 0.0f);
            if ((int) s.pending_h.size() == n_embd) {
                std::memcpy(hidden_in.data(), s.pending_h.data(), sizeof(float) * (size_t) n_embd);
            }
            for (int j = 1; j < n; ++j) {
                std::memcpy(hidden_in.data() + (size_t) j * n_embd,
                            hidden.data() + (size_t) (j - 1) * n_embd,
                            sizeof(float) * (size_t) n_embd);
            }
            if (!nemochonk_mtp_kv_update(owner_.backend_, owner_.expert_backend_,
                                         owner_.kv_sched_, owner_.w_, cache,
                                         pos, n, embed.data(), hidden_in.data())) {
                s.mtp_ok = false;
                s.pending_h.clear();
            } else {
                s.pending_h.assign(hidden.end() - n_embd, hidden.end());
            }
        }
    }

    cache.cur_pos = pos + n;
    s.prefill_pos = pos + n;

    if (s.pending_capture.valid() &&
        s.prefill_pos == s.pending_capture.checkpoint.tokens) {
        const PrefixCaptureTicket ticket = s.pending_capture;
        s.pending_capture = {};
        out.prefix_store = capture_inline_prefix(slot, ticket, logits);
    }

    if (s.prefill_pos >= total) {
        if (logits.size() != (size_t) owner_.w_.n_vocab) {
            out.status = PrefillOutput::Status::failed;
            out.error = "missing prefill logits";
            return out;
        }
        const int32_t tok = sample_logits(logits.data(), owner_.w_.n_vocab,
                                          s.sampler, s.history, s.rng);
        s.history.push_back(tok);
        s.pending = tok;
        out.status = PrefillOutput::Status::completed;
        out.token = tok;
    } else {
        out.status = PrefillOutput::Status::advanced;
    }
    return out;
}

BatchEngine::DecodeOutput NemochonkBatchEngine::decode_ar(int slot, int32_t input_token) {
    DecodeOutput out;
    out.slot = slot;
    Slot & s = slots_[slot];
    NemochonkCache & cache = cache_of(slot);
    const int pos = cache.cur_pos;
    if (pos + 1 > cache.max_ctx) {
        out.failed = true;
        out.error = "context overflow";
        return out;
    }
    std::vector<float> embed;
    if (!embed_tokens(&input_token, 1, embed)) {
        out.failed = true;
        out.error = "embedding failed";
        return out;
    }
    std::vector<float> logits, hidden;
    const bool want_hidden = s.mtp_ok;
    const bool use_gpu_greedy = is_gpu_greedy_sampler(s.sampler);
    int32_t greedy_tok = -1;
    if (!nemochonk_graph_forward_ex(owner_.backend_, owner_.expert_backend_,
                                    owner_.sched_, owner_.w_, cache,
                                    pos, 1, embed.data(), false, want_hidden, false,
                                    logits, hidden, false, nullptr,
                                    use_gpu_greedy ? &greedy_tok : nullptr)) {
        out.failed = true;
        out.error = luce_last_error();
        return out;
    }
    if (s.mtp_ok) {
        const int n_embd = owner_.w_.n_embd;
        std::vector<float> old_hidden((size_t) n_embd, 0.0f);
        if ((int) s.pending_h.size() == n_embd) {
            std::memcpy(old_hidden.data(), s.pending_h.data(), sizeof(float) * (size_t) n_embd);
        }
        if (pos + 1 > cache.mtp_max_ctx ||
            !nemochonk_mtp_kv_update(owner_.backend_, owner_.expert_backend_,
                                     owner_.kv_sched_, owner_.w_, cache,
                                     pos, 1, embed.data(), old_hidden.data())) {
            s.mtp_ok = false;
            s.pending_h.clear();
        } else {
            s.pending_h.assign(hidden.begin(), hidden.end());
        }
    }
    cache.cur_pos = pos + 1;
    int32_t tok = greedy_tok;
    if (!use_gpu_greedy) {
        if (logits.size() != (size_t) owner_.w_.n_vocab) {
            out.failed = true;
            out.error = "missing decode logits";
            return out;
        }
        tok = sample_logits(logits.data(), owner_.w_.n_vocab,
                            s.sampler, s.history, s.rng);
    }
    s.history.push_back(tok);
    s.pending = tok;
    out.token = tok;
    return out;
}

BatchEngine::DecodeOutput NemochonkBatchEngine::decode_mtp(
        int slot, int32_t input_token, int k) {
    DecodeOutput out;
    out.slot = slot;
    Slot & s = slots_[slot];
    NemochonkCache & cache = cache_of(slot);
    const int pos = cache.cur_pos;
    const int n_embd = owner_.w_.n_embd;
    const int vocab = owner_.w_.n_vocab;

    if (pos + k + 1 > cache.max_ctx || pos + k + 1 > cache.mtp_max_ctx) {
        return decode_ar(slot, input_token);
    }

    const bool use_gpu_greedy = is_gpu_greedy_sampler(s.sampler);
    const bool use_stochastic_spec =
        !use_gpu_greedy && !s.sampler.seeded() && s.sampler.temp > 0.0f && s.sampler.constraint == nullptr;

    constexpr int kSpecTopK = 64;
    const bool no_penalties = (s.sampler.rep_pen <= 1.0f && s.sampler.freq_pen == 0.0f && s.sampler.pres_pen == 0.0f);
    const bool gpu_cand_ok = gpu_argmax_enabled();
    const bool draft_use_topk =
        use_stochastic_spec && no_penalties && gpu_cand_ok && vocab > kSpecTopK &&
        owner_.w_.mtp.layer.expert_on_target;
    const bool target_use_topk =
        use_stochastic_spec && no_penalties && gpu_cand_ok &&
        s.sampler.min_p > 0.0f && s.sampler.top_k <= 0 &&
        (s.sampler.top_p <= 0.0f || s.sampler.top_p >= 1.0f) &&
        vocab > kSpecTopK &&
        (!owner_.w_.output_expert ||
         (owner_.w_.vocab_target > kSpecTopK && owner_.w_.vocab_expert > kSpecTopK));

    const std::mt19937_64 rng_before_draft = s.rng;
    std::vector<int32_t> dr((size_t) k);
    std::vector<std::vector<std::pair<float, int>>> draft_dists;
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    if (use_gpu_greedy && owner_.w_.tok_embd_gpu && owner_.w_.mtp.layer.expert_on_target) {
        std::vector<float> embed_buf;
        if (!embed_tokens(&input_token, 1, embed_buf)) {
            out.failed = true;
            out.error = "embedding failed";
            return out;
        }
        if (!nemochonk_mtp_draft_chain(owner_.backend_, owner_.expert_backend_,
                                       owner_.w_, cache, pos, k,
                                       embed_buf.data(), s.pending_h.data(),
                                       dr.data())) {
            std::fprintf(stderr, "[nemochonk-mtp] chained draft failed on slot %d; falling back to AR: %s\n",
                         slot, luce_last_error());
            s.rng = rng_before_draft;
            s.mtp_ok = false;
            s.pending_h.clear();
            return decode_ar(slot, input_token);
        }
    } else {
        std::vector<float> cur_hidden = s.pending_h;
        std::vector<float> d_hidden;
        std::vector<float> embed_buf;
        std::vector<float> draft_logits;
        std::vector<int32_t> draft_top_ids;
        std::vector<float> draft_top_vals;
        std::vector<int32_t> draft_hist;
        if (use_stochastic_spec) {
            draft_dists.resize((size_t) k);
            if (!no_penalties) {
                const size_t keep = (size_t) std::max(0, s.sampler.rep_window);
                const size_t from = s.history.size() > keep ? s.history.size() - keep : 0;
                draft_hist.assign(s.history.begin() + (std::ptrdiff_t) from, s.history.end());
            }
        }
        int32_t feed = input_token;
        for (int i = 0; i < k; ++i) {
            if (!embed_tokens(&feed, 1, embed_buf)) {
                out.failed = true;
                out.error = "embedding failed";
                return out;
            }
            int32_t best = 0;
            d_hidden.clear();
            if (!nemochonk_mtp_draft(owner_.backend_, owner_.expert_backend_,
                                     owner_.draft_sched_, owner_.w_, cache,
                                     pos + i, embed_buf.data(), cur_hidden.data(),
                                     best, d_hidden,
                                     (use_stochastic_spec && !draft_use_topk) ? &draft_logits : nullptr,
                                     draft_use_topk ? kSpecTopK : 0,
                                     draft_use_topk ? &draft_top_ids : nullptr,
                                     draft_use_topk ? &draft_top_vals : nullptr)) {
                std::fprintf(stderr, "[nemochonk-mtp] draft failed on slot %d; falling back to AR: %s\n",
                             slot, luce_last_error());
                s.rng = rng_before_draft;
                s.mtp_ok = false;
                s.pending_h.clear();
                return decode_ar(slot, input_token);
            }
            if (use_stochastic_spec) {
                auto & q_dist = draft_dists[(size_t) i];
                bool ok_q = false;
                if (draft_use_topk && !draft_top_ids.empty()) {
                    ok_q = build_dist_from_topk(draft_top_vals.data(), draft_top_ids.data(),
                                                (int) draft_top_ids.size(), kSpecTopK, false,
                                                vocab, s.sampler, /*require_exact_min_p=*/false, q_dist);
                } else if ((int) draft_logits.size() == vocab) {
                    sampler_distribution(draft_logits.data(), vocab, s.sampler, draft_hist, q_dist);
                    ok_q = !q_dist.empty();
                }
                int32_t chosen = ok_q ? sampler_draw(q_dist, unif(s.rng)) : best;
                if (!ok_q) { q_dist.clear(); q_dist.push_back({1.0f, chosen}); }
                dr[(size_t) i] = chosen;
                feed = chosen;
                if (!no_penalties) draft_hist.push_back(chosen);
            } else {
                dr[(size_t) i] = best;
                feed = best;
            }
            cur_hidden.swap(d_hidden);
        }
    }

    const int T = k + 1;
    std::vector<int32_t> vt((size_t) T);
    vt[0] = input_token;
    for (int i = 0; i < k; ++i) vt[(size_t) (i + 1)] = dr[(size_t) i];
    std::vector<float> v_embed;
    if (!embed_tokens(vt.data(), T, v_embed)) {
        out.failed = true;
        out.error = "embedding failed";
        return out;
    }
    std::vector<float> v_logits, v_hidden;
    std::vector<int32_t> greedy_toks((size_t) T, -1);
    std::vector<int32_t> target_top_ids;
    std::vector<float> target_top_vals;
    ggml_tensor * logits_t = nullptr;
    ggml_tensor * logits_e_t = nullptr;
    if (!nemochonk_graph_forward_ex(owner_.backend_, owner_.expert_backend_,
                                    owner_.sched_, owner_.w_, cache,
                                    pos, T, v_embed.data(), true, true, true,
                                    v_logits, v_hidden,
                                    !use_gpu_greedy && !target_use_topk,
                                    use_gpu_greedy ? nullptr : &logits_t,
                                    use_gpu_greedy ? greedy_toks.data() : nullptr,
                                    use_gpu_greedy ? nullptr : &logits_e_t,
                                    target_use_topk ? kSpecTopK : 0,
                                    target_use_topk ? &target_top_ids : nullptr,
                                    target_use_topk ? &target_top_vals : nullptr)) {
        out.failed = true;
        out.error = luce_last_error();
        return out;
    }

    std::vector<float> lazy_row;
    auto fetch_row = [&](int r) -> const float * {
        if (logits_t) {
            lazy_row.resize((size_t) vocab);
            if (logits_e_t) {
                const size_t vt_n = (size_t) owner_.w_.vocab_target;
                const size_t ve_n = (size_t) owner_.w_.vocab_expert;
                ggml_backend_tensor_get(logits_t, lazy_row.data(),
                    (size_t) r * vt_n * sizeof(float), vt_n * sizeof(float));
                ggml_backend_tensor_get(logits_e_t, lazy_row.data() + vt_n,
                    (size_t) r * ve_n * sizeof(float), ve_n * sizeof(float));
            } else {
                ggml_backend_tensor_get(logits_t, lazy_row.data(),
                    (size_t) r * (size_t) vocab * sizeof(float),
                    (size_t) vocab * sizeof(float));
            }
            return lazy_row.data();
        }
        return v_logits.data() + (size_t) r * (size_t) vocab;
    };

    const bool has_target_top = target_use_topk && !target_top_ids.empty();
    const bool has_exp_top = has_target_top && (logits_e_t != nullptr);
    const int target_top_stride = has_exp_top ? 2 * kSpecTopK : kSpecTopK;
    auto build_target_dist = [&](int r, std::vector<std::pair<float, int>> & dist) {
        if (has_target_top &&
            build_dist_from_topk(target_top_vals.data() + (size_t) r * (size_t) target_top_stride,
                                 target_top_ids.data() + (size_t) r * (size_t) target_top_stride,
                                 target_top_stride, kSpecTopK, has_exp_top,
                                 vocab, s.sampler, /*require_exact_min_p=*/true, dist)) {
            return;
        }
        sampler_distribution(fetch_row(r), vocab, s.sampler, s.history, dist);
    };

    std::vector<int32_t> new_tokens;
    new_tokens.reserve((size_t) T);
    int accepted = 0;
    int j = 0;
    bool broke = false;
    int32_t final_tok = -1;
    if (use_stochastic_spec) {
        thread_local std::vector<float> q_lut;
        if ((int) q_lut.size() < vocab) q_lut.assign((size_t) vocab, 0.0f);
        std::vector<std::pair<float, int>> p_dist;
        std::vector<std::pair<float, int>> res_dist;
        for (int i = 0; i < k; ++i) {
            build_target_dist(i, p_dist);
            if (p_dist.empty()) {
                out.failed = true;
                out.error = "empty target sampling distribution";
                return out;
            }
            const auto & q_dist = draft_dists[(size_t) i];
            QLutGuard q_guard{q_lut, q_dist, vocab};
            for (const auto & qe : q_dist) {
                if (qe.second >= 0 && qe.second < vocab && std::isfinite(qe.first) && qe.first > 0.0f) {
                    q_lut[(size_t) qe.second] = qe.first;
                }
            }
            const int32_t cand = dr[(size_t) i];
            const float q_d = (cand >= 0 && cand < vocab) ? q_lut[(size_t) cand] : 0.0f;
            float p_d = 0.0f;
            for (const auto & pe : p_dist) {
                if (pe.second == cand) {
                    p_d = std::isfinite(pe.first) ? pe.first : 0.0f;
                    break;
                }
            }
            const bool keep = (q_d > 0.0f && p_d > 0.0f) && (unif(s.rng) * (double) q_d < (double) p_d);
            if (keep) {
                s.history.push_back(cand);
                new_tokens.push_back(cand);
                final_tok = cand;
                j = i;
                ++accepted;
                if (token_is_eos(cand)) {
                    broke = true;
                    break;
                }
                continue;
            }
            // Lossless speculative residual draw: norm(max(0, p - q)).
            res_dist.clear();
            double rsum = 0.0;
            for (const auto & pe : p_dist) {
                if (pe.second < 0 || pe.second >= vocab || !std::isfinite(pe.first)) continue;
                const float diff = pe.first - q_lut[(size_t) pe.second];
                if (diff > 0.0f) {
                    res_dist.push_back({diff, pe.second});
                    rsum += (double) diff;
                }
            }
            const int32_t sampled = (rsum > 0.0)
                ? sampler_draw(res_dist, unif(s.rng))
                : sampler_draw(p_dist, unif(s.rng));
            s.history.push_back(sampled);
            new_tokens.push_back(sampled);
            final_tok = sampled;
            j = i;
            broke = true;
            break;
        }
        if (!broke) {
            build_target_dist(k, p_dist);
            const int32_t sampled = !p_dist.empty()
                ? sampler_draw(p_dist, unif(s.rng))
                : sample_logits(fetch_row(k), vocab, s.sampler, s.history, s.rng);
            s.history.push_back(sampled);
            new_tokens.push_back(sampled);
            final_tok = sampled;
            j = k;
        }
    } else {
        for (int i = 0; i < k; ++i) {
            int32_t sampled = use_gpu_greedy
                ? greedy_toks[(size_t) i]
                : sample_logits(fetch_row(i), vocab, s.sampler, s.history, s.rng);
            s.history.push_back(sampled);
            new_tokens.push_back(sampled);
            final_tok = sampled;
            j = i;
            if (sampled == dr[(size_t) i]) {
                ++accepted;
                if (token_is_eos(sampled)) {
                    broke = true;
                    break;
                }
                continue;
            }
            broke = true;
            break;
        }
        if (!broke) {
            int32_t sampled = use_gpu_greedy
                ? greedy_toks[(size_t) k]
                : sample_logits(fetch_row(k), vocab, s.sampler, s.history, s.rng);
            s.history.push_back(sampled);
            new_tokens.push_back(sampled);
            final_tok = sampled;
            j = k;
        }
    }

    const int retained = j + 1;
    if (!rollback_slot(slot, T, retained)) {
        out.failed = true;
        out.error = "MTP verify rollback failed";
        return out;
    }

    // MTP cache catch-up: position `pos` (r=0) was already written by
    // nemochonk_mtp_draft(i=0) using the exact same (input_token, s.pending_h),
    // so only refresh positions [pos + 1, pos + retained) with trunk hidden.
    bool catch_ok = true;
    if (retained > 1) {
        const int n_up = retained - 1;
        catch_ok = nemochonk_mtp_kv_update(owner_.backend_, owner_.expert_backend_,
                                           owner_.kv_sched_, owner_.w_, cache,
                                           pos + 1, n_up,
                                           v_embed.data() + (size_t) n_embd,
                                           v_hidden.data());
    }
    if (!catch_ok) {
        s.mtp_ok = false;
        s.pending_h.clear();
    } else {
        s.pending_h.assign(v_hidden.begin() + (size_t) j * n_embd,
                           v_hidden.begin() + (size_t) (j + 1) * n_embd);
    }
    cache.cur_pos = pos + retained;
    s.pending = final_tok;

    out.token = new_tokens.back();
    if (new_tokens.size() > 1) {
        out.committed_tokens.assign(new_tokens.begin(), new_tokens.end() - 1);
    }
    out.spec_offered = k;
    out.spec_accepted = accepted;
    return out;
}

BatchEngine::DecodeOutput NemochonkBatchEngine::decode_slot(
        int slot, int32_t input_token, bool allow_spec) {
    DecodeOutput out;
    out.slot = slot;
    if (slot < 0 || slot >= kSlots || !slots_[slot].occupied) {
        out.failed = true;
        out.error = "invalid decode slot";
        return out;
    }
    Slot & s = slots_[slot];
    if (s.history.empty()) {
        out.failed = true;
        out.error = "decode before prefill";
        return out;
    }
    // Scheduler-side hooks (thinking budget / grammar) may override the token
    // before feeding it back; keep sampler history aligned with the token that
    // is actually processed.
    if (s.history.back() != input_token) {
        s.history.back() = input_token;
    }
    int k = allow_spec ? std::min(owner_.mtp_depth_, NEMOCHONK_MTP_MAX_DEPTH) : 0;
    if (k > 0 && s.mtp_ok && cache_of(slot).mtp_k &&
        s.pending_h.size() == (size_t) owner_.w_.n_embd) {
        return decode_mtp(slot, input_token, k);
    }
    return decode_ar(slot, input_token);
}

NemochonkBatchEngine::PairStatus NemochonkBatchEngine::decode_mtp_pair(
        const StepInput & in0, const StepInput & in1,
        DecodeOutput & out0, DecodeOutput & out1,
        std::string & fatal_error) {
    if (!cache1_ready_) return PairStatus::Ineligible;
    if (owner_.w_.expert_mode == NemoChonkExpertMode::DynamicHotEP) return PairStatus::Ineligible;
    const int k = std::min(owner_.mtp_depth_, NEMOCHONK_MTP_MAX_DEPTH);
    const int R = k + 1;
    // Keep batched 2-slot verify within the 8-column batch-invariant ceiling (T = 2*R <= 8).
    if (k <= 0 || R > 4 || !in0.allow_speculation || !in1.allow_speculation) return PairStatus::Ineligible;
    if (in0.slot == in1.slot || in0.slot < 0 || in0.slot >= kSlots ||
        in1.slot < 0 || in1.slot >= kSlots) return PairStatus::Ineligible;
    for (const NemoChonkLayer & L : owner_.w_.layers) {
        if (L.attn_kind == NemoChonkAttnKind::Recr && !L.fused_gdn) return PairStatus::Ineligible;
    }

    // Canonicalize order so slot 0 always maps to cache0 (owner_.cache_) and
    // slot 1 always maps to cache1 (cache1_), preserving stable GPU graph addresses.
    const bool swapped = (in0.slot == 1);
    const StepInput & a_in = swapped ? in1 : in0;
    const StepInput & b_in = swapped ? in0 : in1;
    Slot & s0 = slots_[0];
    Slot & s1 = slots_[1];
    if (!s0.occupied || !s1.occupied || s0.history.empty() || s1.history.empty()) return PairStatus::Ineligible;
    if (!s0.mtp_ok || !s1.mtp_ok) return PairStatus::Ineligible;
    const int n_embd = owner_.w_.n_embd;
    if ((int) s0.pending_h.size() != n_embd || (int) s1.pending_h.size() != n_embd) return PairStatus::Ineligible;
    NemochonkCache & c0 = owner_.cache_;
    NemochonkCache & c1 = cache1_;
    if (!c0.mtp_k || !c1.mtp_k || !c0.verify_rollback_ok || !c1.verify_rollback_ok) return PairStatus::Ineligible;
    const int pos0 = c0.cur_pos;
    const int pos1 = c1.cur_pos;
    if (pos0 + R > c0.max_ctx || pos0 + R > c0.mtp_max_ctx ||
        pos1 + R > c1.max_ctx || pos1 + R > c1.mtp_max_ctx) return PairStatus::Ineligible;
    if (!is_gpu_greedy_sampler(s0.sampler) || !is_gpu_greedy_sampler(s1.sampler)) return PairStatus::Ineligible;

    if (s0.history.back() != a_in.token) s0.history.back() = a_in.token;
    if (s1.history.back() != b_in.token) s1.history.back() = b_in.token;

    // Draft both slots (chained on GPU when tok_embd_gpu is resident).
    std::vector<int32_t> dr0((size_t) k), dr1((size_t) k);
    auto run_draft = [&](NemochonkCache & ca, Slot & s, int pos, int32_t tok,
                         std::vector<int32_t> & dr) -> bool {
        if (owner_.w_.tok_embd_gpu && owner_.w_.mtp.layer.expert_on_target) {
            std::vector<float> eb;
            if (!embed_tokens(&tok, 1, eb)) return false;
            return nemochonk_mtp_draft_chain(owner_.backend_, owner_.expert_backend_,
                                             owner_.w_, ca, pos, k,
                                             eb.data(), s.pending_h.data(), dr.data());
        }
        std::vector<float> cur_h = s.pending_h, d_h, eb;
        int32_t feed = tok;
        for (int i = 0; i < k; ++i) {
            if (!embed_tokens(&feed, 1, eb)) return false;
            int32_t best = 0;
            d_h.clear();
            if (!nemochonk_mtp_draft(owner_.backend_, owner_.expert_backend_,
                                     owner_.draft_sched_, owner_.w_, ca,
                                     pos + i, eb.data(), cur_h.data(), best, d_h)) return false;
            dr[(size_t) i] = best;
            feed = best;
            cur_h.swap(d_h);
        }
        return true;
    };
    if (!run_draft(c0, s0, pos0, a_in.token, dr0) || !run_draft(c1, s1, pos1, b_in.token, dr1)) {
        // Pre-commit draft failure: committed cache/positions are untouched;
        // let solo decode_slot handle per-slot fallback to AR cleanly.
        return PairStatus::Ineligible;
    }

    std::vector<int32_t> vt((size_t) (2 * R));
    vt[0] = a_in.token;
    for (int i = 0; i < k; ++i) vt[(size_t) (1 + i)] = dr0[(size_t) i];
    vt[(size_t) R] = b_in.token;
    for (int i = 0; i < k; ++i) vt[(size_t) (R + 1 + i)] = dr1[(size_t) i];
    std::vector<float> v_embed;
    if (!embed_tokens(vt.data(), 2 * R, v_embed)) {
        fatal_error = "embedding failed";
        return PairStatus::Fatal;
    }

    std::vector<float> v_logits, v_hidden;
    std::vector<int32_t> greedy_toks((size_t) (2 * R), -1);
    if (!nemochonk_graph_verify_batch2(owner_.backend_, owner_.expert_backend_,
                                       owner_.sched_, owner_.w_, c0, c1,
                                       pos0, pos1, R, v_embed.data(),
                                       v_logits, v_hidden, greedy_toks.data())) {
        fatal_error = luce_last_error();
        if (fatal_error.empty()) fatal_error = "nemochonk: batch2 verify failed";
        return PairStatus::Fatal;
    }

    auto finish_slot = [&](int sl, NemochonkCache & ca, Slot & s, int pos,
                           const std::vector<int32_t> & dr, int row_off,
                           DecodeOutput & dout) -> bool {
        dout = DecodeOutput{};
        dout.slot = sl;
        std::vector<int32_t> new_tokens;
        new_tokens.reserve((size_t) R);
        int accepted = 0, j = 0;
        bool broke = false;
        int32_t final_tok = -1;
        for (int i = 0; i < k; ++i) {
            const int32_t sampled = greedy_toks[(size_t) (row_off + i)];
            new_tokens.push_back(sampled);
            final_tok = sampled;
            j = i;
            if (sampled == dr[(size_t) i]) {
                ++accepted;
                if (token_is_eos(sampled)) { broke = true; break; }
                continue;
            }
            broke = true;
            break;
        }
        if (!broke) {
            const int32_t sampled = greedy_toks[(size_t) (row_off + k)];
            new_tokens.push_back(sampled);
            final_tok = sampled;
            j = k;
        }
        const int retained = j + 1;
        if (!rollback_slot(sl, R, retained)) {
            fatal_error = "MTP batch2 verify rollback failed";
            return false;
        }
        for (int32_t tok : new_tokens) s.history.push_back(tok);
        bool catch_ok = true;
        if (retained > 1) {
            catch_ok = nemochonk_mtp_kv_update(owner_.backend_, owner_.expert_backend_,
                                               owner_.kv_sched_, owner_.w_, ca,
                                               pos + 1, retained - 1,
                                               v_embed.data() + (size_t) (row_off + 1) * (size_t) n_embd,
                                               v_hidden.data() + (size_t) row_off * (size_t) n_embd);
        }
        if (!catch_ok) {
            s.mtp_ok = false;
            s.pending_h.clear();
        } else {
            s.pending_h.assign(v_hidden.begin() + (size_t) (row_off + j) * (size_t) n_embd,
                               v_hidden.begin() + (size_t) (row_off + j + 1) * (size_t) n_embd);
        }
        ca.cur_pos = pos + retained;
        s.pending = final_tok;
        dout.token = new_tokens.back();
        if (new_tokens.size() > 1) {
            dout.committed_tokens.assign(new_tokens.begin(), new_tokens.end() - 1);
        }
        dout.spec_offered = k;
        dout.spec_accepted = accepted;
        return true;
    };

    DecodeOutput r0, r1;
    if (!finish_slot(0, c0, s0, pos0, dr0, 0, r0) ||
        !finish_slot(1, c1, s1, pos1, dr1, R, r1)) {
        return PairStatus::Fatal;
    }
    out0 = swapped ? std::move(r1) : std::move(r0);
    out1 = swapped ? std::move(r0) : std::move(r1);
    return PairStatus::Ok;
}

BatchEngine::StepResult NemochonkBatchEngine::step(const StepPlan & plan) {
    StepResult result;
    for (const PrefillSlice & slice : plan.prefills) {
        result.prefills.push_back(prefill_slot(slice.slot, slice.max_tokens));
        if (result.prefills.back().status == PrefillOutput::Status::failed) {
            result.error = result.prefills.back().error;
            result.state_clean = false;
            return result;
        }
    }
    if (plan.decode.size() == 2) {
        DecodeOutput d0, d1;
        std::string fatal_err;
        const PairStatus pst = decode_mtp_pair(plan.decode[0], plan.decode[1], d0, d1, fatal_err);
        if (pst == PairStatus::Ok) {
            result.decode.push_back(std::move(d0));
            result.decode.push_back(std::move(d1));
            return result;
        }
        if (pst == PairStatus::Fatal) {
            result.prefills.clear();
            result.decode.clear();
            result.error = std::move(fatal_err);
            result.state_clean = false;
            return result;
        }
    }
    for (const StepInput & input : plan.decode) {
        result.decode.push_back(decode_slot(input.slot, input.token, input.allow_speculation));
        if (result.decode.back().failed) {
            result.error = result.decode.back().error;
            result.state_clean = false;
            return result;
        }
    }
    return result;
}

}  // namespace luce::common
