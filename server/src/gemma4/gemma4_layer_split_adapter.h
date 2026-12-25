// Gemma4 layer-split adapter.

#pragma once

#include "common/layer_split_backend.h"
#include "common/layer_split_kvflash.h"
#include "common/layer_split_utils.h"
#include "common/lora_spec.h"
#include "common/kvflash_pager.h"
#include "common/kvflash_scorer.h"
#include "common/target_shard_ipc.h"
#include "gemma4_internal.h"
#include "placement/placement_config.h"
#include "placement/remote_target_shard_config.h"
#include "pflash/pflash_drafter.h"

#include "ggml-backend.h"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace luce::common {

struct Gemma4LayerSplitAdapterConfig {
    std::string target_path;
    std::vector<LoraAdapterSpec> loras;
    DevicePlacement device;
    RemoteTargetShardConfig remote_target_shard;
    int chunk = 512;
    int fa_window = 0;
};

struct Gemma4LayerSplitShard : LayerSplitShardMeta {
    Gemma4Weights weights;
    Gemma4Cache cache;
    Gemma4LayerStepGraph layer_graph;
};

struct Gemma4LayerSplitSnapshot {
    int cur_pos = 0;
    int32_t last_tok = -1;
    std::vector<Gemma4Snapshot> shards;
    std::vector<float> prefill_last_logits;
};

class Gemma4LayerSplitAdapter : public LayerSplitAdapter {
public:
    explicit Gemma4LayerSplitAdapter(Gemma4LayerSplitAdapterConfig cfg);
    ~Gemma4LayerSplitAdapter() noexcept override;

    Gemma4LayerSplitAdapter(const Gemma4LayerSplitAdapter &) = delete;
    Gemma4LayerSplitAdapter & operator=(const Gemma4LayerSplitAdapter &) = delete;

    const char * name() const override { return "gemma4"; }
    bool init() override;
    int max_context() const override { return cfg_.device.max_ctx; }

    void begin_request(const GenerateRequest & req) override;
    void reset_request_state() override;
    int prefill_chunk_tokens() const override { return cfg_.chunk > 0 ? cfg_.chunk : 0; }
    bool prefill(const std::vector<int32_t> & prompt,
                 int base_pos, int & last_tok) override;
    bool decode_ar(int last_tok, int committed, ThinkingBudget & budget,
                   const std::vector<int32_t> & history_prefix,
                   std::vector<int32_t> & out_tokens,
                   const DaemonIO & io) override;
    bool supports_cpu_sampling() const override { return true; }

    bool snapshot_save(int slot) override;
    void snapshot_free(int slot) override;
    bool snapshot_used(int slot) const override;
    int snapshot_cur_pos(int slot) const override;
    bool snapshot_restore(int slot) override;
    ModelBackend::MemoryReport memory_report() const override;
    int current_last_token() const override;

    void free_drafter() override {}
    std::vector<std::array<uint8_t, 20>> lora_content_digests() const override {
        return lora_digests_;
    }
    void shutdown() override;

private:
    bool run_forward(const std::vector<int32_t> & tokens,
                     int base_pos,
                     int & last_tok,
                     std::vector<float> * logits_out = nullptr);
    bool init_mixed_target_split();
    bool run_mixed_forward(const std::vector<int32_t> & tokens,
                           int base_pos,
                           int & last_tok,
                           std::vector<float> * logits_out);
    void kvflash_read_config();
    bool kvflash_attach();
    bool kvflash_active() const { return kvflash_tokens_ > 0; }
    bool kvflash_sync_identity(int committed);
    void kvflash_sync_history(const std::vector<int32_t> & tokens, int base_pos);
    void kvflash_maybe_reselect(int generated);
    bool use_mixed_target_split() const {
        return remote_target_shard_.active() && !shards_.empty();
    }

    Gemma4LayerSplitAdapterConfig cfg_;
    std::vector<Gemma4LayerSplitShard> shards_;
    TargetShardIpcSession remote_target_shard_;
    std::vector<ggml_backend_t> snapshot_backends_;
    std::vector<Gemma4LayerSplitSnapshot> snapshots_;
    ggml_type activation_type_ = GGML_TYPE_F32;
    KvFlashPager kvflash_pager_;
    std::unique_ptr<KvFlashScorer> kvflash_scorer_;
    DrafterContext kvflash_drafter_;
    std::vector<int32_t> kvflash_history_;
    std::vector<std::vector<int32_t>> kvflash_history_snapshots_;
    std::vector<float> kvflash_scores_;
    std::string kvflash_drafter_path_;
    int kvflash_tokens_ = 0;
    int kvflash_tau_ = 64;
    bool kvflash_drafter_loaded_ = false;
    bool kvflash_drafter_failed_ = false;
    static constexpr int PREFIX_SLOTS = ModelBackend::kMaxSlots;
    SamplerCfg sampler_;
    std::mt19937_64 sampler_rng_{std::random_device{}()};
    std::vector<float> prefill_last_logits_;
    std::vector<std::array<uint8_t, 20>> lora_digests_;
};

void free_gemma4_layer_split_shards(std::vector<Gemma4LayerSplitShard> & shards);

int run_gemma4_target_shard_ipc_daemon(const char * target_path,
                                       const std::vector<int> & gpus,
                                       const std::vector<int> & layer_begins,
                                       const std::vector<int> & layer_ends,
                                       int max_ctx,
                                       int fa_window,
                                       int stream_fd,
                                       int payload_fd = -1,
                                       int shared_payload_fd = -1,
                                       size_t shared_payload_bytes = 0,
                                       int kvflash_pool_tokens = 0);

}  // namespace luce::common
