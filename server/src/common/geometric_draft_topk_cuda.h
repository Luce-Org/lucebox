// GPU top-K + log-prob extraction for DDTree draft distributions.
//
// Drop-in device-side replacement for extract_draft_topk (ddtree.cpp): instead
// of D2H-ing the full [vocab × n_positions] draft logits and running an OpenMP
// heap top-K + online-logsumexp on the CPU, this runs the whole thing on the
// GPU directly on the logits tensor's device buffer and copies back only the
// [n_positions × K] results.
//
// Semantics match extract_draft_topk exactly:
//   scaled        = logit * (1 / max(1e-3, temperature))
//   log_z         = logsumexp_j(scaled_j)                       (per position)
//   out_log_probs = top-K scaled logits (desc), minus log_z
//   out_token_ids = matching vocab ids; ties broken toward the lower id
//
// Returns false (caller must fall back to the CPU path) when the GPU runtime is
// unavailable, the pointer is not device memory, K is out of range, or any
// device call fails. Compiled on both CUDA and HIP/ROCm builds — this same .cu
// is compiled directly with LANGUAGE HIP on ROCm, the cuda_runtime.h spellings
// mapped by the hip_compat shim; guarded by LUCE_HAVE_DRAFT_TOPK. See
// CMakeLists.txt.

#pragma once

#include <cstdint>

namespace luce::common {

inline constexpr bool geometric_draft_topk_cuda_supports_k(int K) noexcept {
    return (K >= 1 && K <= 8) || K == 12 || K == 16;
}

// d_logits: device pointer to row-major [n_positions][vocab] f32 logits (the
//           position stride is `vocab` floats — pass an offset pointer to skip
//           leading positions). out_* are HOST buffers of size n_positions*K.
bool geometric_extract_draft_topk_cuda(const void * d_logits,
                             int n_positions, int vocab, int K,
                             float * out_log_probs,
                             int32_t * out_token_ids,
                             float temperature = 1.0f,
                             void * stream = nullptr);

enum class DFlash2CodebookDtype : int {
    F32  = 0,
    F16  = 1,
    BF16 = 2,
};

// Fused device-side DFlash2 top-K + greedy chain path selector.
// Consumes on-device d_logits [n_lanes * (q_len - 1), vocab] F32,
// d_hproj [n_lanes * (q_len - 1), rank] F32, d_pred_cb [codebook_vocab, rank],
// d_succ_cb [codebook_vocab, rank], and host last_tokens [n_lanes] on `stream`,
// writing [n_lanes, q_len] selected tokens to `out_draft_tokens` (host buffer)
// with a single stream synchronization and single tiny D2H copy.
// Returns false if inputs/types/dimensions are unsupported or any device call
// fails, allowing the caller to fall back to the CPU path.
bool geometric_select_dflash2_chains_cuda(
    const void * d_logits,
    const void * d_hproj,
    const void * d_pred_cb,
    const void * d_succ_cb,
    DFlash2CodebookDtype pred_dtype,
    DFlash2CodebookDtype succ_dtype,
    int n_lanes,
    int q_len,
    int vocab,
    int codebook_vocab,
    int rank,
    int K,
    const int32_t * last_tokens,
    int32_t * out_draft_tokens,
    void * stream = nullptr);


// Device-side DFlash2 conditional tree-score extraction for DDTree (1 lane).
// Runs top-K on d_logits [n_cand, vocab] F32, then computes normalized log-probs:
//   out_root_lp[K]                   for pos=0 conditioned on last_tok
//   out_cond_lp[(n_cand-1)*K*K]      for pos=1..n_cand-1 conditioned on d_ids[pos-1, p]
// Copies back only ~16 KB in one async D2H + sync.
bool geometric_extract_dflash2_tree_scores_cuda(
    const void * d_logits,
    const void * d_hproj,
    const void * d_pred_cb,
    const void * d_succ_cb,
    DFlash2CodebookDtype pred_dtype,
    DFlash2CodebookDtype succ_dtype,
    int q_len,
    int vocab,
    int codebook_vocab,
    int rank,
    int K,
    int32_t last_tok,
    float logit_temp,
    float score_temp,
    int32_t * out_ids,
    float * out_root_lp,
    float * out_cond_lp,
    void * stream = nullptr);

// Free calling thread's device scratch if allocated on `device`.
void geometric_draft_topk_release_device(int device);

}  // namespace luce::common
