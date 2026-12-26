// GGUF LoRA adapter inspection, loading, and graph-side application.
//
// Supports standard llama.cpp GGUF LoRA adapters:
//   - Metadata:
//       general.type = "adapter"
//       adapter.type = "lora" (also accepts general.adapter.type = "lora")
//       general.architecture = <base model architecture>
//       adapter.lora.alpha = <float> (optional; when present and > 0, effective
//           scale is adapter_scale * alpha / rank; when absent or 0, adapter_scale,
//           matching llama.cpp)
//   - Tensors:
//       <base_tensor_name>.lora_a  shape [n_in, rank] (or [n_in, rank, n_expert] for 3D MoE)
//       <base_tensor_name>.lora_b  shape [rank, n_out] (or [rank, n_out, n_expert] for 3D MoE)
//
// Applied in the compute graph as:
//   2D: y = base_out + sum_i ((B_i @ (A_i @ x)) * effective_scale_i)
//   3D: y = base_out + sum_i (mul_mat_id(B_i, mul_mat_id(A_i, x, ids), ids) * effective_scale_i)
//
// When no LoRA adapter is loaded, lora_apply() is a single null/empty pointer
// check with zero extra graph nodes or runtime overhead.

#pragma once

#include "common/lora_spec.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace luce::common {

struct LoraTensorPairInfo {
    std::string base_name;
    int64_t     in_dim   = 0;
    int64_t     out_dim  = 0;
    int64_t     rank     = 0;
    int64_t     n_expert = 1;  // 1 for 2D projections, >1 for 3D MoE *_exps
    ggml_type   type_a   = GGML_TYPE_COUNT;
    ggml_type   type_b   = GGML_TYPE_COUNT;
};

struct LoraGgufInfo {
    std::string                     arch;
    bool                            has_alpha = false;
    double                          alpha     = 0.0;
    std::vector<LoraTensorPairInfo> pairs;
};

struct LoraWeightEntry {
    ggml_tensor * a     = nullptr;  // [n_in, rank] or [n_in, rank, n_expert]
    ggml_tensor * b     = nullptr;  // [rank, n_out] or [rank, n_out, n_expert]
    float         scale = 1.0f;     // adapter_scale * (has_alpha ? alpha / rank : 1.0f)
};

struct LoraWeights {
    std::vector<ggml_context *>        ctxs;
    std::vector<ggml_backend_buffer_t> bufs;
    // Full-file SHA-1 digest for each loaded LoraAdapterSpec (in spec order),
    // used to reject mutated adapter files across park/unpark or swap-group
    // reinstatement when prefix snapshots or disk-cache identities are retained.
    std::vector<std::array<uint8_t, 20>> content_digests;
    // Keyed by base ggml_tensor* in the owning model weights struct.
    // Multiple stacked --lora adapters targeting the same tensor append here.
    // Entries with effective scale == 0 are omitted so zero-scale adapters
    // neither allocate VRAM nor disable fused/stacked base projections.
    std::unordered_map<const ggml_tensor *, std::vector<LoraWeightEntry>> by_tensor;

    LoraWeights() = default;
    ~LoraWeights();

    LoraWeights(const LoraWeights &) = delete;
    LoraWeights & operator=(const LoraWeights &) = delete;

    void free();

    bool empty() const { return by_tensor.empty(); }

    bool has(const ggml_tensor * base_weight) const {
        return base_weight && by_tensor.find(base_weight) != by_tensor.end();
    }

    size_t count_for(const ggml_tensor * base_weight) const {
        if (!base_weight) return 0;
        auto it = by_tensor.find(base_weight);
        return it == by_tensor.end() ? 0 : it->second.size();
    }

    size_t total_pairs() const;
    size_t buffer_bytes() const;
};

// Graph capacity helpers: each active LoRA entry adds up to 4 ops
// (mul_mat A, mul_mat B, optional scale, add) plus at most 1 optional F32 cast
// when the projection input is half-precision.
inline int lora_extra_graph_nodes(const LoraWeights * lora) {
    return lora ? static_cast<int>(lora->total_pairs() * 5) : 0;
}

inline int lora_extra_graph_nodes_for(const LoraWeights * lora,
                                      const ggml_tensor * base_weight) {
    return lora ? static_cast<int>(lora->count_for(base_weight) * 5) : 0;
}

inline size_t lora_extra_meta_bytes(const LoraWeights * lora) {
    return lora ? lora->total_pairs() * 5 * ggml_tensor_overhead() : 0;
}

inline size_t lora_extra_meta_bytes_for(const LoraWeights * lora,
                                        const ggml_tensor * base_weight) {
    return lora ? lora->count_for(base_weight) * 5 * ggml_tensor_overhead() : 0;
}

// Compute the full-file SHA-1 digest of a LoRA adapter file.
bool compute_lora_file_sha1(const std::string & path,
                            uint8_t out_digest[20],
                            std::string & err);

// Estimate total device bytes required for a set of LoRA adapters (skipping
// zero-scale specs and accounting for device dtype conversion). Returns 0 if
// `specs` is empty or any file cannot be inspected.
uint64_t estimate_lora_adapters_bytes(
    const std::vector<LoraAdapterSpec> & specs,
    ggml_backend_t backend = nullptr);

// Inspect and validate a GGUF LoRA adapter file header and tensor descriptors
// without allocating backend memory. Returns false and populates `err` on any
// format, metadata, pairing, shape, or file-bounds error.
bool inspect_lora_gguf(const std::string & path,
                       LoraGgufInfo & out,
                       std::string & err);

// Validate a single LoraAdapterSpec against the base model's architecture
// before loading base model weights.
bool validate_lora_adapter_for_arch(const LoraAdapterSpec & spec,
                                    const std::string & expected_arch,
                                    std::string & err);

// Load and validate one or more GGUF LoRA adapters onto `backend`, binding
// every adapter pair to its matching base weight in `target_weights`
// (canonical GGUF tensor name -> base ggml_tensor*).
//
// If `expected_digests` is non-null, verifies each adapter file's full-file
// SHA-1 digest matches the previously loaded digest (rejecting on-disk weight
// changes during unpark/reinstatement).
//
// Fails fast if any adapter tensor has no matching entry in `target_weights`
// or fails shape validation. Transactional: on failure `out` is left empty.
bool load_lora_adapters(
    const std::vector<LoraAdapterSpec> & specs,
    const std::string & expected_arch,
    const std::unordered_map<std::string, const ggml_tensor *> & target_weights,
    ggml_backend_t backend,
    LoraWeights & out,
    std::string & err,
    const std::vector<std::array<uint8_t, 20>> * expected_digests = nullptr);

// Load or reload LoRA adapters into `out`, recording full-file SHA-1 digests
// into `pinned_digests` on first load and enforcing digest stability on
// subsequent reloads (park/unpark/reinstate).
bool load_or_reload_lora_adapters(
    const std::vector<LoraAdapterSpec> & specs,
    const std::string & expected_arch,
    const std::unordered_map<std::string, const ggml_tensor *> & target_weights,
    ggml_backend_t backend,
    std::shared_ptr<LoraWeights> & out,
    std::vector<std::array<uint8_t, 20>> & pinned_digests,
    std::string & err);

// Target descriptor for one shard of a layer-split model.
struct LoraShardTarget {
    std::unordered_map<std::string, const ggml_tensor *> target_weights;
    ggml_backend_t                                       backend = nullptr;
    std::shared_ptr<LoraWeights> *                       out     = nullptr;
};

// Target binding for either a full tensor (expert_ids == nullptr) or an
// owner-local slice of a 3D MoE expert stack (expert_ids lists the global
// expert IDs packed into base_weight along ne[2], while full_experts is the
// unsplit expert count expected in the adapter GGUF).
struct LoraTargetBinding {
    const ggml_tensor *          base_weight  = nullptr;
    const std::vector<int32_t> * expert_ids   = nullptr;
    int64_t                      full_experts = 0;
};

struct LoraBoundShardTarget {
    std::unordered_map<std::string, LoraTargetBinding> target_bindings;
    ggml_backend_t                                     backend = nullptr;
    std::shared_ptr<LoraWeights> *                     out     = nullptr;
};

// Load and validate one or more GGUF LoRA adapters across a layer-split model's
// shards in a single pass per file. Every tensor pair in each adapter must
// match at least one shard (replicated globals such as Gemma4's
// per_layer_model_proj.weight upload to every shard that registers them), and
// unadapted shards allocate no device memory. Transactional across all shards.
bool load_lora_adapters_sharded(
    const std::vector<LoraAdapterSpec> & specs,
    const std::string & expected_arch,
    const std::vector<LoraShardTarget> & shards,
    std::vector<std::array<uint8_t, 20>> & out_digests,
    std::string & err,
    const std::vector<std::array<uint8_t, 20>> * expected_digests = nullptr);

// Generalized multi-shard loader supporting both full-tensor bindings and
// owner-local 3D expert slices (e.g. MoE-hybrid hot/cold GPU stacks).
bool load_lora_adapters_bound(
    const std::vector<LoraAdapterSpec> & specs,
    const std::string & expected_arch,
    const std::vector<LoraBoundShardTarget> & shards,
    std::vector<std::array<uint8_t, 20>> & out_digests,
    std::string & err,
    const std::vector<std::array<uint8_t, 20>> * expected_digests = nullptr);

// Apply all LoRA adapters bound to `base_weight` onto `base_out = W @ input`.
// Zero-overhead fast path when `lora` is null or empty. When `prec != GGML_PREC_DEFAULT`,
// propagates the precision requirement onto both adapter matmuls.
ggml_tensor * lora_apply(ggml_context * ctx,
                         const LoraWeights * lora,
                         const ggml_tensor * base_weight,
                         ggml_tensor * input,
                         ggml_tensor * base_out,
                         ggml_prec prec = GGML_PREC_DEFAULT,
                         std::vector<ggml_tensor *> * track_nodes = nullptr);

// Shorthand for base projection + LoRA delta when no post-matmul scale wraps base_out.
inline ggml_tensor * lora_mul_mat(ggml_context * ctx,
                                  const LoraWeights * lora,
                                  ggml_tensor * weight,
                                  ggml_tensor * input,
                                  ggml_prec prec = GGML_PREC_DEFAULT) {
    ggml_tensor * base_out = ggml_mul_mat(ctx, weight, input);
    if (prec != GGML_PREC_DEFAULT) {
        ggml_mul_mat_set_prec(base_out, prec);
    }
    return lora_apply(ctx, lora, weight, input, base_out, prec);
}

// Apply all 3D MoE LoRA adapters bound to `base_weight` onto
// `base_out = ggml_mul_mat_id(ctx, base_weight, input, ids)` using the same
// router `ids`. Zero-overhead fast path when `lora` is null or empty.
ggml_tensor * lora_apply_id(ggml_context * ctx,
                            const LoraWeights * lora,
                            const ggml_tensor * base_weight,
                            ggml_tensor * input,
                            ggml_tensor * ids,
                            ggml_tensor * base_out,
                            std::vector<ggml_tensor *> * track_nodes = nullptr);

// Apply a single expert slice (`expert_idx` along ne[2]) of all 3D MoE LoRA
// adapters bound to `base_weight` onto `base_out = W_e @ input`.
ggml_tensor * lora_apply_expert_slice(ggml_context * ctx,
                                      const LoraWeights * lora,
                                      const ggml_tensor * base_weight,
                                      int expert_idx,
                                      ggml_tensor * input,
                                      ggml_tensor * base_out);

inline ggml_tensor * lora_mul_mat_id(ggml_context * ctx,
                                     const LoraWeights * lora,
                                     ggml_tensor * weight,
                                     ggml_tensor * input,
                                     ggml_tensor * ids) {
    return lora_apply_id(ctx, lora, weight, input, ids,
                         ggml_mul_mat_id(ctx, weight, input, ids));
}

}  // namespace luce::common
