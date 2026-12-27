// MuseGlimmerDFlashTarget — DFlashTarget adapter for Muse Glimmer 1.5.

#pragma once

#include "common/dflash/dflash_target.h"
#include "muse_glimmer_backend.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <vector>

namespace luce::common {

class MuseGlimmerDFlashTarget : public DFlashTarget {
public:
    // Non-owning references — caller must ensure lifetime.
    MuseGlimmerDFlashTarget(MuseGlimmerBackend & owner,
                            ggml_backend_t backend);

    ~MuseGlimmerDFlashTarget() override;

    bool verify_batch(const std::vector<int32_t> & tokens,
                      int base_pos,
                      int & last_tok,
                      std::vector<int32_t> * all_argmax = nullptr,
                      bool capture_ssm_intermediates = false) override;

    bool snapshot_kv() override;
    bool restore_kv() override;

    bool is_eos(int token) const override;

    bool embed_tokens(const int32_t * tokens, int n,
                      float * out) const override;

    bool project_hidden_to_tokens(const float * hidden,
                                  int n_tokens,
                                  std::vector<int32_t> & tokens_out) override;

    ggml_tensor * lm_head_tensor() override { return w_.output; }

    bool project_hidden_to_topk(const float * hidden,
                                int n_tokens,
                                int K,
                                float temperature,
                                std::vector<float> & top_log_probs,
                                std::vector<int32_t> & top_token_ids) override;

    int hidden_size() const override { return w_.n_embd; }
    int mask_token_id() const override { return mask_token_; }
    const std::vector<int> & capture_layer_ids() const override { return capture_ids_; }

private:
    MuseGlimmerBackend & owner_;
    ggml_backend_t backend_;
    MuseGlimmerWeights & w_;
    MuseGlimmerCache & cache_;
    int mask_token_ = 0;
    std::vector<int> capture_ids_;

    MuseGlimmerSnapshot verify_snap_;

    // Copy the first `rows` position-major rows of src into dst (whole
    // tensor when rows covers it). Views are built in verify_snap_.ctx.
    void copy_kv_prefix(const ggml_tensor * src, ggml_tensor * dst, int rows);
};

}  // namespace luce::common