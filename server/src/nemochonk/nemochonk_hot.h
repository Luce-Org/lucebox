// Dynamic hot-expert cache for NemoChonk split mode (EP).
//
// All 512 routed experts per MoE layer stay resident on the expert device, while
// `slots` hot slots per MoE layer live on the target device (two tensors per
// layer: ffn_up_exps and ffn_down_exps). Every step records expert picks in
// per-layer GPU histograms (ggml_moe_hot_routes), and tick() promotes the
// hottest experts into target slots on a background copier thread so the target
// computes hot lanes in parallel with the expert device's cold picks and
// bit-exact route-order combine (ggml_moe_combine_lanes).

#pragma once

#include "common/pinned_stage.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace luce::common {

struct NemoChonkLayer;
struct NemoChonkWeights;

class NemochonkHotSet {
public:
    ~NemochonkHotSet();

    // Allocate `slots` hot-expert slots per split MoE layer within `budget`
    // bytes on `target` (or exactly `fixed_slots` when > 0, for frozen
    // reinstate), plus per-layer LUT and pick-histogram tables.
    // Call seed_slot() during weight upload if pre-filling initial slots from
    // mmap, then call start(target) once uploads complete.
    bool init(ggml_backend_t target, const NemoChonkWeights & w, uint64_t budget,
              int fixed_slots = 0);

    size_t device_bytes() const;

    // Record that initial `slot` of `layer` was pre-loaded with `expert`
    // (before start()).
    void seed_slot(int layer, int slot, int expert);

    // Upload the initial LUT table and start the background copier thread.
    void start(ggml_backend_t target);

    // Publish finished copies to device LUTs and periodically read histograms
    // to schedule new swaps. prompt_rows > 0 indicates a prompt chunk.
    void tick(ggml_backend_t target, const NemoChonkWeights & w, int prompt_rows = 0);

    // Number of target hot lanes to use for layer `L` (balances GDN vs MQA
    // dense workload on target against cold experts on expert device).
    int lanes_for_layer(const NemoChonkLayer & L) const;

    // Per trunk layer (null if layer is not EP-split):
    // up:   [768, 4096, slots]
    // down: [4096, 768, slots]
    // lut:  [n_expert] I32 (-1 = cold)
    // hist: [n_expert] I32 pick counter
    std::vector<ggml_tensor *> up, down, lut, hist;
    int lanes_gdn = 0;
    int lanes_mqa = 0;
    int slots = 0;

private:
    struct Job {
        int layer, slot, expert;
    };
    struct Batch {
        ggml_backend_event_t ready = nullptr;
        std::vector<Job> jobs;
    };

    void copier();
    void copy_expert(const NemoChonkWeights & w, const Job & j, uint8_t * staging);
    void write_lut(ggml_backend_t target, size_t e);
    void lut_queued(ggml_backend_t target);

    ggml_context * ctx_ = nullptr;
    ggml_backend_buffer_t buf_ = nullptr;
    ggml_tensor * lut_all_ = nullptr;    // [n_expert, n_layer]
    ggml_tensor * hist_all_ = nullptr;   // [n_expert, n_layer]
    int n_layer_ = 0;
    int n_expert_ = 0;
    int n_expert_used_ = 0;
    int n_split_layers_ = 0;

    std::vector<int32_t> host_lut_;      // [n_layer][n_expert]
    PinnedStage lut_stage_;
    ggml_backend_event_t lut_written_ = nullptr;
    bool lut_writes_ = false;
    bool lut_pending_ = false;

    std::vector<int32_t> slot_expert_;   // [n_layer][slots]
    std::vector<uint8_t> filling_;       // [n_layer][slots]
    std::vector<uint8_t> incoming_;      // [n_layer][n_expert]
    std::vector<uint32_t> seen_;         // [n_layer][n_expert]
    std::vector<uint32_t> read_;
    std::vector<float> score_;           // [n_layer][n_expert]
    long long graphs_ = 0;
    int rows_ = 0;

    const NemoChonkWeights * w_ = nullptr;
    ggml_backend_buffer_t staging_buf_ = nullptr;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Batch> todo_;
    std::vector<Job> done_;
    bool stop_ = false;
    bool started_ = false;
};

}  // namespace luce::common
