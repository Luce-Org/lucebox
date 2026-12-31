// GGUF loader for NemoChonk (multi-shard, target + optional expert device).
#pragma once

#include "nemochonk_internal.h"

#include <string>

namespace luce::common {

// Loads all shards of the model at `path` (shard 1 path; sibling shards are
// discovered from the -NNNNN-of-NNNNN suffix). Dense/attention/recurrent
// weights are placed on `backend`; routed expert stacks (ffn_up_exps /
// ffn_down_exps) are placed on `expert_backend` when non-null, with as many
// full MoE layers as fit moved to `backend` (auto-sized from device memory and
// `max_ctx`, or overridden by env NEMOCHONK_TARGET_EXPERT_LAYERS). The token
// embedding table is not uploaded; a host copy is kept in `out.embedder`.
bool load_nemochonk_model(const std::string & path,
                          ggml_backend_t backend,
                          ggml_backend_t expert_backend,
                          int max_ctx,
                          NemoChonkWeights & out,
                          bool caches_already_allocated = false,
                          int n_slots = 1,
                          size_t target_pflash_reserve_bytes = 0,
                          size_t expert_pflash_reserve_bytes = 0,
                          NemoChonkPlacementPlan * plan = nullptr);

// Locate an optional MTP draft-layer sidecar GGUF for the NemoChonk model at
// `model_path` (checking NEMOCHONK_MTP_PATH and standard sibling/MTP paths).
// Returns false only on explicit NEMOCHONK_MTP_PATH errors (with `err` set).
bool find_nemochonk_mtp_sidecar(const std::string & model_path,
                                std::string & out_path,
                                std::string & err);

void free_nemochonk_weights(NemoChonkWeights & w, bool keep_experts = false);

}  // namespace luce::common
