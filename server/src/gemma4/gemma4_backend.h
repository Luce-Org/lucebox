// Gemma4Backend — ModelBackend for Gemma4 iSWA+MoE models.
//
// Architecture: iSWA hybrid attention, MoE with shared+routed experts,
// per-layer embeddings, KV sharing, logit softcapping.

#pragma once

#include "common/model_backend.h"
#include "common/lora_spec.h"
#include "common/thinking_budget.h"
#include "placement/placement_config.h"
#include "common/dflash/dflash_feature_ring.h"
#include "common/dflash/dflash_draft_graph.h"
#include "gemma4_internal.h"
#include "gemma4_dflash_target.h"
#include "common/sampler.h"
#include "../common/kvflash_pager.h"
#include "../common/kvflash_scorer.h"
#include "pflash/pflash_drafter.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <optional>
#include <random>
#include <string>
#include <vector>

namespace luce::common {

struct Gemma4BackendConfig {
    std::string     model_path;
    std::optional<std::string> draft_path;
    std::vector<LoraAdapterSpec> loras;
    int             draft_gpu  = -1;       // GPU for draft model (-1 = same as target)
    int             draft_ctx_max = 2048;  // max context for draft feature mirror
    DevicePlacement device;
    int             stream_fd  = -1;
    int             chunk      = 512;
    int             fa_window  = 0;     // 0 = full attention; >0 = sparse decode window
};

class Gemma4Backend : public ModelBackend {
public:
    explicit Gemma4Backend(Gemma4BackendConfig cfg);
    ~Gemma4Backend() override;

    Gemma4Backend(const Gemma4Backend &) = delete;
    Gemma4Backend & operator=(const Gemma4Backend &) = delete;

    bool init();

    // ModelBackend interface
    void print_ready_banner() const override;
    std::vector<std::array<uint8_t, 20>> lora_content_digests() const override {
        return lora_digests_;
    }

    bool park(ParkTarget target) override;
    bool unpark(ParkTarget target) override;
    bool is_target_parked() const override { return parked_; }

    GenerateResult generate_impl(const GenerateRequest & req,
                                 const DaemonIO & io) override;

    bool snapshot_save(int slot) override;
    bool snapshot_save_deferred(int slot) override;
    void snapshot_flush_deferred() override;
    void snapshot_free(int slot) override;
    bool snapshot_used(int slot) const override;
    int  snapshot_cur_pos(int slot) const override;
    size_t snapshot_bytes_estimate(int tokens) const override;
    SnapshotRef snapshot_ref(int slot) const override;
    OwnedSnapshot snapshot_detach(int slot) override;
    bool snapshot_adopt(int slot, ggml_context * ctx,
                        ggml_backend_buffer_t buf, int cur_pos,
                        int32_t last_tok = -1) override;
    MemoryReport memory_report() const override;

    GenerateResult restore_and_generate_impl(int slot,
                                             const GenerateRequest & req,
                                             const DaemonIO & io) override;

    bool handle_compress(const std::string & line,
                         const DaemonIO & io) override;
    void free_drafter() override;

    bool try_handle_command(const std::string & line,
                            const DaemonIO & io) override;

    void shutdown() override;

private:
    Gemma4BackendConfig   cfg_;
    ggml_backend_t        backend_ = nullptr;
    ggml_backend_t        snap_backend_ = nullptr;
    Gemma4Weights         w_;
    Gemma4Cache           cache_;
    bool                  parked_ = false;

    // Sampler
    SamplerCfg            sampler_;
    std::mt19937_64       sampler_rng_{std::random_device{}()};

    // DFlash speculative decode
    ggml_backend_t        draft_backend_ = nullptr;
    DraftWeights          dw_{};
    DraftFeatureMirror    feature_mirror_{};
    Gemma4DFlashTarget *  dflash_target_ = nullptr;
    bool                  draft_parked_ = false;

    // PFlash drafter (compress)
    DrafterContext        drafter_ctx_;
    bool                  drafter_loaded_ = false;

    // Snapshots
    // Keep backend-local metadata alongside Gemma4Snapshot without touching
    // shared gemma4_internal.h / gemma4_loader.cpp structs.
    struct BackendSnapshot : Gemma4Snapshot {
        ggml_tensor *        meta_snap = nullptr;  // I32 [4]: {version, cur_pos, feat_len, last_tok}
        std::vector<int32_t> tokens;
        bool                 has_tokens = false;
    };
    static void free_backend_snapshot(BackendSnapshot & s);

    static constexpr int PREFIX_SLOTS = 64;
    BackendSnapshot       snapshots_[PREFIX_SLOTS];
    int                   live_slot_ = -1;
    std::vector<int32_t>  live_kv_tokens_;
    bool                  live_kv_valid_ = false;

    // ── kvflash (bounded KV residency; see common/kvflash_pager.h) ──
    // Pools the FULL-attention layers only (SWA layers already ring-buffer).
    // Drafter-scored residency by default via the cross-tokenizer bridge
    // (KvFlashCrossTokScorer: gemma ids are detokenized and re-scored by
    // the Qwen3.5-0.8B drafter); LRU is the fallback when no drafter is
    // found or --kvflash-policy lru.
    KvFlashPager                   kvflash_pager_;
    std::unique_ptr<KvFlashScorer> kvflash_scorer_;
    std::vector<float>             kvflash_scores_;
    std::vector<int32_t>           kvflash_history_;   // prompt + generated ids
    std::string                    kvflash_drafter_path_;
    int          kvflash_tokens_ = 0;     // 0 = off
    int          kvflash_tau_    = 64;
    bool         kvflash_drafter_failed_ = false;
    bool kvflash_active() const { return kvflash_tokens_ > 0; }
    void kvflash_read_config();
    bool kvflash_attach();
    bool kvflash_alloc_span(int kv_start, int n_tok);
    // Drafter rescore + repage every effective-tau generated tokens.
    void kvflash_maybe_reselect(int generated);

    // Prefill prompt tokens in chunks, return absolute committed position.
    // kv_offset: starting KV cache position (0 for fresh prefill, snap_pos for restore).
    int do_prefill(const std::vector<int32_t> & tokens, const DaemonIO & io,
                   int kv_offset = 0);

    // Emit next_tok (not yet committed to KV), then continue autoregressively.
    // The request's controller covers the seed and any speculative prefix.
    bool do_decode(int committed, int32_t next_tok,
                   std::vector<int32_t> & out_tokens,
                   const DaemonIO & io, ThinkingBudget & budget);

    // DFlash hands the uncommitted next token and the same controller to AR
    // before a verified block could reach the force-close boundary.
    bool do_spec_decode(int committed,
                        std::vector<int32_t> & out_tokens,
                        const DaemonIO & io, ThinkingBudget & budget,
                        float * accept_rate_out = nullptr);

    bool load_decode_draft();
    void free_decode_draft();
    bool load_loras(Gemma4Weights & w);

    std::vector<std::array<uint8_t, 20>> lora_digests_;
};

}  // namespace luce::common
