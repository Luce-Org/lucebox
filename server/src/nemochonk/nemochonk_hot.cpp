#include "nemochonk_hot.h"
#include "nemochonk_internal.h"

#include "common/parallel_upload.h"
#include "common/platform_env.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace luce::common {

namespace {

constexpr int   kTickGraphs      = 16;
constexpr float kDecay           = 0.95f;
constexpr float kSwapRatio       = 1.5f;
constexpr float kSwapMargin      = 4.0f;
constexpr int   kMaxCopies       = 48;
constexpr float kPromptPicks     = 2000.0f;
constexpr int   kMaxPromptCopies = 192;

bool hot_profile_enabled() {
    static const bool enabled = env_flag_enabled("NEMOCHONK_PROFILE");
    return enabled;
}

bool is_ep_split_layer(const NemoChonkWeights & w, int il) {
    if (il < 0 || il >= w.n_layer) return false;
    const NemoChonkLayer & L = w.layers[(size_t) il];
    return L.ffn_kind == NemoChonkFfnKind::Moe && !L.expert_on_target &&
           L.ffn_up_exps != nullptr && L.ffn_down_exps != nullptr;
}

}  // namespace

NemochonkHotSet::~NemochonkHotSet() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    for (Batch & b : todo_) {
        if (b.ready) ggml_backend_event_free(b.ready);
    }
    if (lut_pending_ && lut_written_) ggml_backend_event_synchronize(lut_written_);
    if (lut_written_) ggml_backend_event_free(lut_written_);
    if (staging_buf_) ggml_backend_buffer_free(staging_buf_);
    if (buf_) ggml_backend_buffer_free(buf_);
    if (ctx_) ggml_free(ctx_);
}

size_t NemochonkHotSet::device_bytes() const {
    return buf_ ? ggml_backend_buffer_get_size(buf_) : 0;
}

bool NemochonkHotSet::init(ggml_backend_t target, const NemoChonkWeights & w, uint64_t budget,
                           int fixed_slots) {
    n_layer_ = w.n_layer;
    n_expert_ = w.n_expert;
    n_expert_used_ = w.n_expert_used;
    n_split_layers_ = 0;

    uint64_t per_slot = 0;
    size_t largest = 0;
    for (int il = 0; il < w.n_layer; ++il) {
        if (!is_ep_split_layer(w, il)) continue;
        ++n_split_layers_;
        const NemoChonkLayer & L = w.layers[(size_t) il];
        per_slot += (uint64_t) L.ffn_up_exps->nb[2] + (uint64_t) L.ffn_down_exps->nb[2];
        largest = std::max({largest, (size_t) L.ffn_up_exps->nb[2], (size_t) L.ffn_down_exps->nb[2]});
    }
    if (per_slot == 0 || n_split_layers_ == 0) return false;
    // Leave small overhead for lut_all_ / hist_all_ and tensor alignment.
    const uint64_t meta_bytes = (uint64_t) n_layer_ * (uint64_t) n_expert_ * 2 * sizeof(int32_t) +
                                (uint64_t) n_split_layers_ * 4096;
    if (fixed_slots > 0) {
        slots = std::min(fixed_slots, w.n_expert);
    } else {
        if (budget <= meta_bytes) return false;
        slots = (int) std::min<uint64_t>((budget - meta_bytes) / per_slot, (uint64_t) w.n_expert);
        if (const char * env_slots = std::getenv("NEMOCHONK_EP_SLOTS")) {
            if (env_slots[0]) {
                char * end = nullptr;
                const long v = std::strtol(env_slots, &end, 10);
                if (end != env_slots && *end == '\0' && v > 0) {
                    slots = std::min(slots, (int) v);
                }
            }
        }
    }
    if (slots < 1) return false;

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (4 * (size_t) w.n_layer + 4) + 4096;
    ip.no_alloc = true;
    ctx_ = ggml_init(ip);
    if (!ctx_) return false;

    up.assign((size_t) w.n_layer, nullptr);
    down.assign((size_t) w.n_layer, nullptr);
    lut.assign((size_t) w.n_layer, nullptr);
    hist.assign((size_t) w.n_layer, nullptr);

    lut_all_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_I32, w.n_expert, w.n_layer);
    hist_all_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_I32, w.n_expert, w.n_layer);
    for (int il = 0; il < w.n_layer; ++il) {
        if (!is_ep_split_layer(w, il)) continue;
        const NemoChonkLayer & L = w.layers[(size_t) il];
        up[(size_t) il] = ggml_new_tensor_3d(ctx_, L.ffn_up_exps->type,
                                             L.ffn_up_exps->ne[0], L.ffn_up_exps->ne[1], slots);
        down[(size_t) il] = ggml_new_tensor_3d(ctx_, L.ffn_down_exps->type,
                                               L.ffn_down_exps->ne[0], L.ffn_down_exps->ne[1], slots);
        lut[(size_t) il] = ggml_view_1d(ctx_, lut_all_, w.n_expert, (size_t) il * lut_all_->nb[1]);
        hist[(size_t) il] = ggml_view_1d(ctx_, hist_all_, w.n_expert, (size_t) il * hist_all_->nb[1]);
    }

    buf_ = alloc_ctx_tensors_with_kfd_retry(ctx_, target);
    if (!buf_) return false;
    ggml_backend_buffer_clear(buf_, 0);

    host_lut_.assign((size_t) w.n_layer * (size_t) w.n_expert, -1);
    slot_expert_.assign((size_t) w.n_layer * (size_t) slots, -1);
    filling_.assign((size_t) w.n_layer * (size_t) slots, 0);
    incoming_.assign((size_t) w.n_layer * (size_t) w.n_expert, 0);
    seen_.assign((size_t) w.n_layer * (size_t) w.n_expert, 0);
    read_.assign(seen_.size(), 0);
    score_.assign(seen_.size(), 0.0f);

    staging_buf_ = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), largest);
    if (!staging_buf_) return false;
    lut_written_ = ggml_backend_event_new(ggml_backend_get_device(target));
    if (!lut_written_ || !lut_stage_.reserve(target, 2 * (size_t) w.n_layer * (size_t) slots * 64)) {
        return false;
    }

    w_ = &w;

    // Balance target hot lanes against GDN (heavier target dense work) vs MQA
    // (lighter target dense work). Override with NEMOCHONK_EP_LANES=N.
    const double slot_frac = (double) slots / (double) std::max(1, w.n_expert);
    lanes_gdn = std::clamp((int) std::round(1.1 * slot_frac * w.n_expert_used), 2, std::max(2, w.n_expert_used / 2));
    lanes_mqa = std::clamp((int) std::ceil(1.5 * slot_frac * w.n_expert_used), lanes_gdn, w.n_expert_used);
    if (const char * env_lanes = std::getenv("NEMOCHONK_EP_LANES")) {
        if (env_lanes[0]) {
            char * end = nullptr;
            const long v = std::strtol(env_lanes, &end, 10);
            if (end != env_lanes && *end == '\0' && v >= 1) {
                const int cl = std::clamp((int) v, 1, w.n_expert_used);
                lanes_gdn = cl;
                lanes_mqa = cl;
            }
        }
    }

    std::fprintf(stderr,
        "[nemochonk] hot-expert EP: %d/%d slots per layer across %d MoE layers (%.2f GiB on target), "
        "lanes GDN=%d MQA=%d\n",
        slots, w.n_expert, n_split_layers_,
        (double) per_slot * (double) slots / 1073741824.0,
        lanes_gdn, lanes_mqa);
    return true;
}

void NemochonkHotSet::seed_slot(int layer, int slot, int expert) {
    if (layer < 0 || layer >= n_layer_ || slot < 0 || slot >= slots ||
        expert < 0 || expert >= n_expert_) {
        return;
    }
    slot_expert_[(size_t) layer * (size_t) slots + (size_t) slot] = expert;
    host_lut_[(size_t) layer * (size_t) n_expert_ + (size_t) expert] = slot;
}

void NemochonkHotSet::start(ggml_backend_t target) {
    if (started_) return;
    (void) target;
    ggml_backend_tensor_set(lut_all_, host_lut_.data(), 0, host_lut_.size() * sizeof(int32_t));
    started_ = true;
    thread_ = std::thread([this] { copier(); });
}

int NemochonkHotSet::lanes_for_layer(const NemoChonkLayer & L) const {
    return L.attn_kind == NemoChonkAttnKind::Attn ? lanes_mqa : lanes_gdn;
}

void NemochonkHotSet::copy_expert(const NemoChonkWeights & w, const Job & j, uint8_t * staging) {
    const NemoChonkLayer & L = w.layers[(size_t) j.layer];
    const ggml_tensor * src[2] = {L.ffn_up_exps, L.ffn_down_exps};
    ggml_tensor * dst[2] = {up[(size_t) j.layer], down[(size_t) j.layer]};
    for (int i = 0; i < 2; ++i) {
        const size_t bytes = (size_t) src[i]->nb[2];
        ggml_backend_tensor_get(src[i], staging, (size_t) j.expert * bytes, bytes);
        ggml_backend_tensor_set(dst[i], staging, (size_t) j.slot * (size_t) dst[i]->nb[2], bytes);
    }
}

void NemochonkHotSet::copier() {
    uint8_t * staging = static_cast<uint8_t *>(ggml_backend_buffer_get_base(staging_buf_));
    for (;;) {
        Batch b;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [this] { return stop_ || !todo_.empty(); });
            if (stop_) return;
            b = std::move(todo_.front());
            todo_.pop_front();
        }
        ggml_backend_event_synchronize(b.ready);
        ggml_backend_event_free(b.ready);
        for (const Job & j : b.jobs) {
            {
                std::lock_guard<std::mutex> lock(mu_);
                if (stop_) return;
            }
            copy_expert(*w_, j, staging);
            std::lock_guard<std::mutex> lock(mu_);
            done_.push_back(j);
        }
    }
}

void NemochonkHotSet::write_lut(ggml_backend_t target, size_t e) {
    lut_stage_.set(target, lut_all_, &host_lut_[e], e * sizeof(int32_t), sizeof(int32_t));
    lut_writes_ = true;
}

void NemochonkHotSet::lut_queued(ggml_backend_t target) {
    if (!lut_writes_) return;
    ggml_backend_event_record(lut_written_, target);
    lut_writes_ = false;
    lut_pending_ = true;
}

void NemochonkHotSet::tick(ggml_backend_t target, const NemoChonkWeights & w, int prompt_rows) {
    if (!started_) return;
    if (lut_pending_) {
        ggml_backend_event_synchronize(lut_written_);
        lut_pending_ = false;
    }
    lut_stage_.reset();

    std::vector<Job> done;
    {
        std::lock_guard<std::mutex> lock(mu_);
        done.swap(done_);
    }
    for (const Job & j : done) {
        const size_t e = (size_t) j.layer * (size_t) n_expert_ + (size_t) j.expert;
        host_lut_[e] = j.slot;
        slot_expert_[(size_t) j.layer * (size_t) slots + (size_t) j.slot] = j.expert;
        filling_[(size_t) j.layer * (size_t) slots + (size_t) j.slot] = 0;
        incoming_[e] = 0;
        write_lut(target, e);
    }
    lut_queued(target);

    const int counted_rows = rows_;
    rows_ = prompt_rows;
    if (counted_rows == 0 && (prompt_rows > 0 || ++graphs_ % kTickGraphs != 0)) return;

    const float scale = counted_rows > 0
        ? std::min(1.0f, kPromptPicks / ((float) counted_rows * (float) std::max(1, w.n_expert_used)))
        : 1.0f;
    const int max_copies = counted_rows > 0 ? kMaxPromptCopies : kMaxCopies;

    int copying = 0;
    for (uint8_t f : filling_) copying += f;

    ggml_backend_tensor_get(hist_all_, read_.data(), 0, read_.size() * sizeof(uint32_t));

    struct Swap {
        float gain;
        int layer, expert, slot;
    };
    std::vector<Swap> swaps;
    std::vector<int> order((size_t) n_expert_);
    uint64_t total_delta = 0;
    uint64_t hot_delta = 0;

    for (int il = 0; il < n_layer_; ++il) {
        if (!up[(size_t) il]) continue;
        float * sc = &score_[(size_t) il * (size_t) n_expert_];
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * (size_t) n_expert_ + (size_t) e;
            const uint32_t d = read_[i] - seen_[i];
            seen_[i] = read_[i];
            total_delta += d;
            if (host_lut_[i] >= 0) hot_delta += d;
            sc[e] = sc[e] * kDecay + scale * (float) d;
        }
        if (copying >= max_copies) continue;

        for (int e = 0; e < n_expert_; ++e) order[(size_t) e] = e;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return sc[a] > sc[b] || (sc[a] == sc[b] && a < b);
        });
        std::vector<std::pair<float, int>> victims;
        victims.reserve((size_t) slots);
        for (int s = 0; s < slots; ++s) {
            if (filling_[(size_t) il * (size_t) slots + (size_t) s]) continue;
            const int held = slot_expert_[(size_t) il * (size_t) slots + (size_t) s];
            victims.emplace_back(held < 0 ? -1.0f : sc[held], s);
        }
        std::sort(victims.begin(), victims.end());
        size_t v = 0;
        for (int e : order) {
            if (v == victims.size()) break;
            const size_t idx = (size_t) il * (size_t) n_expert_ + (size_t) e;
            if (host_lut_[idx] >= 0 || incoming_[idx]) continue;
            const float vs = victims[v].first;
            // Unpicked placeholder slots (vs <= 0) can be replaced as soon as
            // an expert has real picks (>= 1.0); active slots require ratio + margin.
            const float thresh = vs <= 0.0f ? 1.0f : (kSwapRatio * vs + kSwapMargin);
            if (sc[e] <= thresh) break;
            swaps.push_back({sc[e] - std::max(vs, 0.0f), il, e, victims[v].second});
            ++v;
        }
    }

    if (hot_profile_enabled() && total_delta > 0) {
        std::fprintf(stderr,
            "[nemochonk-ep] tick graphs=%lld prompt_rows=%d hit_rate=%.1f%% (%llu/%llu) "
            "swaps=%zu done=%zu copying=%d\n",
            graphs_, counted_rows, 100.0 * (double) hot_delta / (double) total_delta,
            (unsigned long long) hot_delta, (unsigned long long) total_delta,
            swaps.size(), done.size(), copying);
    }

    if (swaps.empty() || copying >= max_copies) return;
    std::sort(swaps.begin(), swaps.end(), [](const Swap & a, const Swap & b) { return a.gain > b.gain; });
    swaps.resize(std::min<size_t>(swaps.size(), (size_t) (max_copies - copying)));

    Batch b;
    for (const Swap & s : swaps) {
        const size_t slot = (size_t) s.layer * (size_t) slots + (size_t) s.slot;
        const int held = slot_expert_[slot];
        if (held >= 0) {
            const size_t e = (size_t) s.layer * (size_t) n_expert_ + (size_t) held;
            host_lut_[e] = -1;
            write_lut(target, e);
        }
        slot_expert_[slot] = -1;
        filling_[slot] = 1;
        incoming_[(size_t) s.layer * (size_t) n_expert_ + (size_t) s.expert] = 1;
        b.jobs.push_back({s.layer, s.slot, s.expert});
    }
    lut_queued(target);
    b.ready = ggml_backend_event_new(ggml_backend_get_device(target));
    if (!b.ready) {
        for (const Job & j : b.jobs) {
            filling_[(size_t) j.layer * (size_t) slots + (size_t) j.slot] = 0;
            incoming_[(size_t) j.layer * (size_t) n_expert_ + (size_t) j.expert] = 0;
        }
        return;
    }
    ggml_backend_event_record(b.ready, target);
    {
        std::lock_guard<std::mutex> lock(mu_);
        todo_.push_back(std::move(b));
    }
    cv_.notify_one();
}

}  // namespace luce::common
