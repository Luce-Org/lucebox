// Common MoE hybrid mode types and descriptors.
//
// Model-agnostic abstractions used by MoE backends to implement heterogeneous
// expert execution. The hot and cold owners may be two GPUs or a GPU and CPU;
// model integrations only describe architecture and tensor layout.

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace luce::common {

struct LoraWeights;

// LUCE_EXPERT_BUDGET_MB: the operator's budget, in bytes, for the hot experts
// on the target GPU; `fallback` when unset or not positive. Backends that size
// their tier from free memory take it as a cap (fallback 0: no cap).
inline uint64_t expert_budget_bytes_from_env(uint64_t fallback = 0) {
    const char * mb = std::getenv("LUCE_EXPERT_BUDGET_MB");
    const uint64_t bytes = mb ? (uint64_t) std::max(0, std::atoi(mb)) * 1024ULL * 1024ULL : 0;
    return bytes > 0 ? bytes : fallback;
}

// ─── GPU SM version query ───────────────────────────────────────────────
// Returns the compute capability as major*10+minor (e.g. 86 for sm_86).
// Returns 0 if CUDA/HIP runtime is unavailable.
int query_gpu_compute_sm();

enum class MoeHybridColdBackend {
    Cpu,
    Gpu,
    // No cold owner: non-resident routes contribute zero and are never
    // materialized; the caller reduces the owners' partials outside this
    // process (e.g. with ggml_cluster_allreduce). Storage allocates no cold
    // buffers, evaluators build no cold graph, never fall back to CPU or
    // streamed evaluation for non-resident routes and never swap experts.
    // The routed partial never carries the shared expert, which is replicated
    // on every owner: pass a MoeLayerDesc without shexp tensors and add
    // eval_moe_shared_expert_batched() once, after the reduction.
    None,
};

// ─── MoE architecture config (model-agnostic) ──────────────────────────

struct MoeHybridConfig {
    ggml_mixed_mmq_policy mixed_mmq_policy = GGML_MIXED_MMQ_DEFAULT;
    int n_embd        = 0;   // hidden dimension
    int n_expert      = 0;   // total experts per layer
    int n_expert_used = 0;   // top-k selected per token
    int n_ff_exp      = 0;   // routed expert intermediate dimension
    int n_ff_shexp    = 0;   // shared expert intermediate dimension (0 = no shared)
    int n_layer       = 0;   // number of MoE layers
    int first_moe_layer = 0; // index of first MoE layer (e.g., 0 for qwen35moe, 1 for laguna)
    float swiglu_clamp = 0.0f; // 0 = regular SwiGLU; >0 clamps gate upper/up symmetric (DS4)
    MoeHybridColdBackend cold_expert_backend = MoeHybridColdBackend::Cpu;
    bool materialize_hot_experts = true;
    bool materialize_cold_experts = true;
    // Explicit secondary (cold stack) owners per layer. Empty keeps the
    // default, the complement of the hot set. Otherwise every layer lists its
    // cold-stack experts, and the experts in neither stack are streamed from
    // the model file on demand.
    std::vector<std::vector<int32_t>> cold_expert_ids;
    // Experts another process evaluates (an expert-parallel cluster rank's
    // foreign shard, server/src/cluster): never resident here, never
    // streamed; their routes arrive masked to id -1 and contribute zero.
    std::vector<std::vector<int32_t>> foreign_expert_ids;

    // Cold owner None has no cold experts, so nothing to materialize whatever
    // materialize_cold_experts says.
    bool materializes_cold_experts() const {
        return materialize_cold_experts &&
               cold_expert_backend != MoeHybridColdBackend::None;
    }

    // When true, MMQ mul_mat_id works correctly with reduced hot stacks
    // (n_hot < n_expert). Safe on sm_80+ (Ampere/Ada/Hopper/Blackwell).
    // On sm_75 (Turing) and gfx1151, the kernel has illegal memory accesses
    // with reduced stacks, requiring the <=4-token sub-batch workaround.
    bool mmq_safe_full_batch = false;
};

// ─── Per-layer expert tensor descriptor ─────────────────────────────────
//
// Provides a uniform view over model-specific layer structures. All pointers
// refer to the FULL expert tensor stacks on GPU (used for placement validation
// and metadata queries). In hybrid mode, the actual hot/cold split tensors
// live in MoeHybridLayerStorage.

struct MoeLayerDesc {
    // Routed expert weight tensors (stacked: [dim_in, dim_out, n_expert])
    ggml_tensor * ffn_gate_exps    = nullptr;
    ggml_tensor * ffn_up_exps      = nullptr;
    ggml_tensor * ffn_down_exps    = nullptr;
    ggml_tensor * ffn_gate_up_exps = nullptr;  // optional fused gate+up

    // Shared expert tensors (nullptr if no shared expert)
    ggml_tensor * ffn_gate_shexp     = nullptr;
    ggml_tensor * ffn_up_shexp       = nullptr;
    ggml_tensor * ffn_down_shexp     = nullptr;
    ggml_tensor * ffn_gate_inp_shexp = nullptr;  // optional shared-expert gating

    // Per-tensor quantization scale factors (1.0f = no scaling)
    float ffn_gate_exps_s      = 1.0f;
    float ffn_up_exps_s        = 1.0f;
    float ffn_down_exps_s      = 1.0f;
    float ffn_gate_up_exps_s   = 1.0f;
    float ffn_gate_shexp_s     = 1.0f;
    float ffn_up_shexp_s       = 1.0f;
    float ffn_down_shexp_s     = 1.0f;
    float ffn_gate_inp_shexp_s = 1.0f;

    // Optional LoRA adapter weights bound to dense/shared-expert tensors on the primary backend.
    const LoraWeights * lora = nullptr;

    bool has_fused_gate_up() const { return ffn_gate_up_exps != nullptr; }
    bool has_shared_expert() const { return ffn_up_shexp != nullptr; }
};

}  // namespace luce::common
