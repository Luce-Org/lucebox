// Generic server-facing backend for target layer split.
//
// Model-specific layer-split details live behind LayerSplitAdapter. This keeps
// server placement, request flow, and compatibility policy in one place while
// allowing each architecture to provide only its partial-load/forward/cache
// implementation.

#pragma once

#include "model_backend.h"

#include <memory>
#include <string>
#include <vector>

namespace luce::common {

class LayerSplitAdapter {
public:
    virtual ~LayerSplitAdapter() = default;

    virtual const char * name() const = 0;
    virtual bool init() = 0;
    virtual int max_context() const = 0;

    virtual void begin_request(const GenerateRequest & req) { (void)req; }
    virtual void reset_request_state() = 0;
    virtual int prefill_chunk_tokens() const { return 0; }
    virtual bool prefill(const std::vector<int32_t> & prompt,
                         int base_pos, int & last_tok) = 0;
    // history_prefix seeds sampler penalties. The request-owned controller is
    // mandatory: apply it to every output candidate before history/KV/emission.
    // New adapters should reuse run_layer_split_ar_decode for this contract.
    virtual bool decode_ar(int last_tok, int committed, ThinkingBudget & budget,
                           const std::vector<int32_t> & history_prefix,
                           std::vector<int32_t> & out_tokens,
                           const DaemonIO & io) = 0;
    virtual bool supports_cpu_sampling() const { return false; }

    virtual bool can_dflash_decode() const { return false; }
    virtual bool decode_dflash(const std::vector<int32_t> & prompt,
                               int base_pos, int last_tok, ThinkingBudget & budget,
                               std::vector<int32_t> & out_tokens,
                               const DaemonIO & io, float & accept_rate_out) {
        (void)prompt; (void)base_pos; (void)last_tok; (void)budget;
        (void)out_tokens; (void)io;
        accept_rate_out = 0.0f;
        return false;
    }

    virtual bool supports_dflash_spec_decode() const { return false; }
    virtual DFlashTarget * dflash_target() { return nullptr; }
    virtual bool supports_remote_draft() const { return false; }
    virtual bool pflash_gives_candidate_scores() const { return false; }
    virtual std::vector<std::array<uint8_t, 20>> lora_content_digests() const { return {}; }

    virtual const char * default_compress_drafter_path() const { return ""; }
    virtual ModelBackend::CompressResult
    compress(const ModelBackend::CompressRequest & req) {
        (void)req;
        return {};
    }
    virtual void free_drafter() = 0;

    virtual bool snapshot_save(int slot) { (void)slot; return false; }
    virtual void snapshot_free(int slot) { (void)slot; }
    virtual bool snapshot_used(int slot) const { (void)slot; return false; }
    virtual int snapshot_cur_pos(int slot) const { (void)slot; return 0; }
    // See ModelBackend::snapshot_bytes_estimate; 0 when the adapter cannot
    // size its snapshots.
    virtual size_t snapshot_bytes_estimate(int tokens) const {
        (void)tokens;
        return 0;
    }
    virtual bool snapshot_restore(int slot) { (void)slot; return false; }
    virtual ModelBackend::SnapshotRef snapshot_ref(int slot) const {
        (void)slot;
        return {};
    }
    virtual bool snapshot_adopt(int slot, ggml_context * ctx,
                                ggml_backend_buffer_t buf, int cur_pos,
                                int32_t last_tok) {
        (void)slot; (void)ctx; (void)buf; (void)cur_pos; (void)last_tok;
        return false;
    }
    virtual int current_last_token() const { return -1; }
    virtual ModelBackend::MemoryReport memory_report() const { return {}; }

    virtual void shutdown() = 0;
};

class LayerSplitBackend : public ModelBackend {
public:
    explicit LayerSplitBackend(std::unique_ptr<LayerSplitAdapter> adapter);
    ~LayerSplitBackend() override;

    LayerSplitBackend(const LayerSplitBackend &) = delete;
    LayerSplitBackend & operator=(const LayerSplitBackend &) = delete;

    bool init();

    void print_ready_banner() const override;
    bool park(ParkTarget target) override;
    bool unpark(ParkTarget target) override;
    bool is_target_parked() const override { return false; }

    GenerateResult generate_impl(const GenerateRequest & req,
                                 const DaemonIO & io) override;

    bool snapshot_save(int slot) override;
    void snapshot_free(int slot) override;
    bool snapshot_used(int slot) const override;
    int  snapshot_cur_pos(int slot) const override;
    size_t snapshot_bytes_estimate(int tokens) const override;
    SnapshotRef snapshot_ref(int slot) const override;
    bool snapshot_adopt(int slot, ggml_context * ctx,
                        ggml_backend_buffer_t buf, int cur_pos,
                        int32_t last_tok = -1) override;
    MemoryReport memory_report() const override;
    GenerateResult restore_and_generate_impl(int slot,
                                             const GenerateRequest & req,
                                             const DaemonIO & io) override;

    CompressResult compress(const CompressRequest & req) override;
    bool handle_compress(const std::string & line,
                         const DaemonIO & io) override;
    void free_drafter() override;

    bool supports_dflash_spec_decode() const override;
    DFlashTarget * dflash_target() override;
    bool supports_remote_draft() const override;
    bool pflash_gives_candidate_scores() const override {
        return adapter_ && adapter_->pflash_gives_candidate_scores();
    }
    std::vector<std::array<uint8_t, 20>> lora_content_digests() const override {
        return adapter_ ? adapter_->lora_content_digests()
                        : std::vector<std::array<uint8_t, 20>>{};
    }

    void shutdown() override;

private:
    GenerateResult run_from_state(const GenerateRequest & req,
                                  const DaemonIO & io,
                                  int base_pos,
                                  bool reset_state,
                                  const std::vector<int32_t> & history_prefix);

    std::unique_ptr<LayerSplitAdapter> adapter_;
    bool shutdown_done_ = false;
};

}  // namespace luce::common
