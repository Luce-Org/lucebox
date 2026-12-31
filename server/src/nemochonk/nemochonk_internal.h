// NemoChonk (Mistral 5 Nano 95B-A7B) model structures for lucebox-engine.
//
// Architecture summary:
//   40 blocks, two attention kinds:
//     - recr: gated delta net (GDP) with ssm.conv_kernel=4, state_size=128,
//             group_count=24, inner_size=1536, 3 Householder steps
//     - attn: GQA 16 q heads / 1 kv head, head_dim 256, DSA sparse attention
//             with a 4-head lightning indexer (top_k=2048)
//   Every block has 3 hyper-connection streams (hc_attn_*, hc_ffn_*).
//   FFN per block: dense relu^2 (12288), MoE (512 experts top-10 on a 768
//   latent, scale 3.16, sigmoid gate, shared relu^2 expert), or none.
//
// Routed expert stacks (ffn_up_exps / ffn_down_exps) may live on a second
// device (--expert-device); everything else stays on the target.

#pragma once

#include "ggml.h"
#include "internal.h"
#include "common/platform_io.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct ggml_context;
struct ggml_backend;
typedef struct ggml_backend * ggml_backend_t;
struct ggml_backend_buffer;
typedef struct ggml_backend_buffer * ggml_backend_buffer_t;

namespace luce::common {

class NemochonkHotSet;

enum class NemoChonkExpertMode {
    LayerSplit,
    AsymmetricTP,
    DynamicHotEP,
};

enum class NemoChonkAttnKind {
    Recr,
    Attn,
};

enum class NemoChonkFfnKind {
    None,
    Dense,
    Moe,
};

struct NemoChonkLayer {
    NemoChonkAttnKind attn_kind = NemoChonkAttnKind::Recr;
    NemoChonkFfnKind  ffn_kind  = NemoChonkFfnKind::None;

    // Common per-layer tensors.
    ggml_tensor * attn_norm     = nullptr;  // [n_embd]
    ggml_tensor * hc_attn_read  = nullptr;  // [3]
    ggml_tensor * hc_attn_write = nullptr;  // [3]
    ggml_tensor * hc_attn_mix   = nullptr;  // [3,3] F16

    // Attention / linear-attention projections.
    ggml_tensor * wq = nullptr;
    ggml_tensor * wk = nullptr;
    ggml_tensor * wv = nullptr;
    ggml_tensor * wo = nullptr;

    // recr only.
    ggml_tensor * wg         = nullptr;     // [n_embd, 1536] gate
    ggml_tensor * ssm_conv1d = nullptr;     // [4, 16896] F32
    ggml_tensor * ssm_alpha  = nullptr;     // [n_embd, 24]
    ggml_tensor * ssm_beta   = nullptr;     // [n_embd, 72]
    ggml_tensor * ssm_a      = nullptr;     // [24] F32
    ggml_tensor * ssm_dt     = nullptr;     // [24] F32 bias
    ggml_tensor * ssm_norm   = nullptr;     // [1536] F32

    // attn only: lightning indexer.
    ggml_tensor * indexer_attn_k   = nullptr;  // [n_embd, 128]
    ggml_tensor * indexer_attn_q_b = nullptr;  // [n_embd, 512]
    ggml_tensor * indexer_proj     = nullptr;  // [n_embd, 4]
    ggml_tensor * indexer_k_norm   = nullptr;  // [128]
    ggml_tensor * indexer_k_norm_b = nullptr;  // [128]
    ggml_tensor * indexer_q_norm   = nullptr;  // [3072]
    ggml_tensor * indexer_q_norm_b = nullptr;  // [3072]

    // Fused GDN projection weight (q,k,v,wg,alpha,beta row-stacked Q4_K, or
    // q,k,wg,alpha,beta when wv is Q6_K and fused_gdn_has_v == false).
    ggml_tensor * fused_gdn = nullptr;
    bool fused_gdn_has_v = true;
    int gdn_rows[6] = {0, 0, 0, 0, 0, 0};

    // Fused MQA projection weight (wq,wk,wv,indexer_attn_k row-stacked Q4_K,
    // or wq,wk,indexer_attn_k when wv is Q6_K and fused_mqa_has_v == false).
    ggml_tensor * fused_mqa = nullptr;
    bool fused_mqa_has_v = true;
    int mqa_rows[4] = {0, 0, 0, 0};

    // FFN common (present when ffn_kind != None).
    ggml_tensor * ffn_norm     = nullptr;
    ggml_tensor * hc_ffn_read  = nullptr;
    ggml_tensor * hc_ffn_write = nullptr;
    ggml_tensor * hc_ffn_mix   = nullptr;

    // Dense FFN (optionally TP-split across target and expert devices).
    ggml_tensor * ffn_up          = nullptr;  // [n_embd, 12288]
    ggml_tensor * ffn_down        = nullptr;  // [12288, n_embd]
    ggml_tensor * ffn_up_target   = nullptr;  // [n_embd, ff_dense_target]
    ggml_tensor * ffn_down_target = nullptr;  // [ff_dense_target, n_embd]
    ggml_tensor * ffn_up_expert   = nullptr;  // [n_embd, ff_dense_expert]
    ggml_tensor * ffn_down_expert = nullptr;  // [ff_dense_expert, n_embd]

    // MoE FFN.
    ggml_tensor * hc_moe_read      = nullptr;  // [3]
    ggml_tensor * ffn_pre_exp_norm = nullptr;  // [n_embd]
    ggml_tensor * ffn_gate_inp     = nullptr;  // [n_embd, 512] F32
    ggml_tensor * exp_probs_b      = nullptr;  // [512] F32 bias
    ggml_tensor * ffn_latent_down  = nullptr;  // [n_embd, 768]
    ggml_tensor * ffn_latent_up    = nullptr;  // [768, n_embd]
    ggml_tensor * ffn_routed_norm  = nullptr;  // [768] F32
    ggml_tensor * ffn_up_exps      = nullptr;  // [768, 4096, 512] (target or expert device)
    ggml_tensor * ffn_down_exps    = nullptr;  // [4096, 768, 512] (target or expert device)
    bool expert_on_target = false;             // routed expert stacks live on the target device
    bool post_moe_on_expert = false;           // ffn_routed_norm + ffn_latent_up live on expert device
    bool router_on_expert = false;             // ffn_gate_inp + exp_probs_b + ffn_latent_down live on expert device
    // Asymmetric Expert TP: split ff_exp (QK_K=256 aligned) across target and expert.
    ggml_tensor * ffn_up_exps_target   = nullptr;  // [768, ff_exp_target, 512] on target
    ggml_tensor * ffn_down_exps_target = nullptr;  // [ff_exp_target, 768, 512] on target
    ggml_tensor * ffn_up_exps_expert   = nullptr;  // [768, ff_exp_expert, 512] on expert
    ggml_tensor * ffn_down_exps_expert = nullptr;  // [ff_exp_expert, 768, 512] on expert
    int ff_exp_target = 0;
    int ff_exp_expert = 0;
    // Dual-Mode Prefill TP: on pure-expert decode layers (ff_exp_target == 0),
    // mirror a balanced TP split for prompt chunks (T > NEMOCHONK_MTP_MAX_VERIFY)
    // so both GPUs share prefill FLOPs without slowing decode.
    ggml_tensor * ffn_up_exps_prefill_target   = nullptr;
    ggml_tensor * ffn_down_exps_prefill_target = nullptr;
    ggml_tensor * ffn_up_exps_prefill_expert   = nullptr;
    ggml_tensor * ffn_down_exps_prefill_expert = nullptr;
    int ff_exp_prefill_target = 0;
    ggml_tensor * ffn_up_shexp     = nullptr;  // [n_embd, 4096]
    ggml_tensor * ffn_down_shexp   = nullptr;  // [4096, n_embd]
};

// Cap for the MTP draft layer's own attention/indexer caches. Drafts are only
// proposals verified by the target, so a request past this position simply
// stops speculating; keeping the cache small keeps it off the placement budget.
constexpr int NEMOCHONK_MTP_CACHE_TOKENS = 65536;
constexpr int NEMOCHONK_MTP_MAX_DEPTH = 4;
constexpr int NEMOCHONK_MTP_MAX_VERIFY = NEMOCHONK_MTP_MAX_DEPTH + 1;

struct NemoChonkMtpWeights {
    bool present = false;
    ggml_tensor * eh_proj          = nullptr;  // [2*n_embd, n_embd]
    ggml_tensor * enorm            = nullptr;  // [n_embd]
    ggml_tensor * hnorm            = nullptr;  // [n_embd]
    ggml_tensor * shared_head_norm = nullptr;  // [n_embd]
    ggml_tensor * draft_output     = nullptr;  // optional low-precision output copy for MTP drafts

    // MTP layer weights: dense attention + MoE, without hyper-connections.
    NemoChonkLayer layer;
};

struct NemoChonkPlacementPlan {
    bool valid = false;
    NemoChonkExpertMode expert_mode = NemoChonkExpertMode::LayerSplit;
    int n_layer = 0;
    bool mtp_present = false;
    std::vector<uint8_t> layer_on_target;       // size n_blocks_total (includes mtp at [n_layer])
    std::vector<int>     tp_ff_target;          // size n_blocks_total
    std::vector<int>     tp_ff_expert;          // size n_blocks_total
    std::vector<int>     ff_exp_prefill_target; // size n_blocks_total (0 = not prefill-TP)
    bool synth_draft_q4 = false;
    int  vocab_target = 0;
    int  vocab_expert = 0;
    int  dense_tp_ff_e = 0;
    bool opt_post_moe = false;
    bool opt_router_exp = false;
    bool tok_embd_gpu = false;
    int  ep_slots = 0;
    int  n_mtp_slots = 0;
    std::vector<std::string>  shard_paths;
    std::vector<FileIdentity> shard_identities;
};

struct NemoChonkKeptTargetTensor {
    ggml_tensor * tensor = nullptr;
    size_t shard = 0;
    size_t data_offset = 0;
    size_t tensor_offset = 0;
    size_t file_size = 0;
    size_t buffer_offset = 0;
};

struct NemoChonkKeptFusedSrc {
    ggml_tensor * fused = nullptr;
    size_t fused_offset = 0;
    size_t shard = 0;
    size_t data_offset = 0;
    size_t tensor_offset = 0;
    size_t file_size = 0;
};

struct NemoChonkKeptTpTarget {
    bool is_up = false;
    ggml_tensor * src_meta = nullptr;
    ggml_tensor * dst_target = nullptr;
    ggml_tensor * dst_expert = nullptr;
    size_t target_offset = 0;
    size_t shard = 0;
    size_t data_offset = 0;
    size_t tensor_offset = 0;
    size_t file_size = 0;
};

struct NemoChonkKeptHotSeed {
    int layer = -1;
    bool is_up = false;
    size_t shard = 0;
    size_t data_offset = 0;
    size_t tensor_offset = 0;
    size_t file_size = 0;
};

struct NemoChonkKeptTargetPlan {
    bool valid = false;
    std::vector<std::string>  shard_paths;
    std::vector<FileIdentity> shard_identities;
    size_t target_alloc_size = 0;
    std::vector<NemoChonkKeptTargetTensor> target_tensors;
    std::vector<std::pair<ggml_tensor *, size_t>> fused_allocs;
    std::vector<NemoChonkKeptFusedSrc> fused_srcs;
    std::vector<NemoChonkKeptTpTarget> tp_targets;
    bool has_synth_draft_q4 = false;
    NemoChonkKeptTargetTensor output_src_info;
    bool has_tok_embd_gpu = false;
    int  ep_slots = 0;
    std::vector<NemoChonkKeptHotSeed> hot_seeds;
    size_t expert_size = 0;
};

struct NemoChonkWeights {
    // ggml metadata contexts owning the tensor descriptors: [0] is ctx, the
    // rest are the other shards.
    ggml_context *           ctx = nullptr;
    std::vector<ggml_context *> extra_meta_ctxs;

    ggml_backend_t        backend        = nullptr;  // target (dense)
    ggml_backend_t        expert_backend = nullptr;  // optional routed experts
    ggml_backend_buffer_t buf            = nullptr;
    ggml_backend_buffer_t expert_buf     = nullptr;
    ggml_backend_buffer_t kept_expert_buf = nullptr;  // retained during target-only release

    CpuEmbedder embedder;  // host token_embd rows (CPU dequant)

    // Tensor descriptors (not owned; allocated in ggml metadata contexts).
    ggml_tensor * tok_embd      = nullptr;  // metadata only; data stays on host
    ggml_tensor * tok_embd_gpu  = nullptr;  // optional GPU copy on target for chained MTP draft
    ggml_tensor * output_norm   = nullptr;
    ggml_tensor * hc_head_read  = nullptr;
    ggml_tensor * output        = nullptr;
    // Vocab-parallel LM head TP (zero cross-GPU logit transfer):
    ggml_tensor * output_target = nullptr;  // [n_embd, vocab_target] on target
    ggml_tensor * output_expert = nullptr;  // [n_embd, vocab_expert] on expert
    int vocab_target = 0;
    int vocab_expert = 0;

    std::vector<NemoChonkLayer> layers;

    // Hparams.
    int n_layer = 0;
    int n_embd  = 0;
    int n_vocab = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int n_embd_head_k = 0;
    int n_embd_head_v = 0;
    int n_ff = 0;  // nominal dense ffn length (per-layer tables below)
    std::vector<int> n_ff_layer;
    std::vector<int> n_ff_exp_layer;
    std::vector<int> head_count_kv_layer;

    int moe_latent_size = 0;
    int n_expert = 0;
    int n_expert_used = 0;
    int n_expert_shared = 0;

    int ssm_d_conv = 0;
    int ssm_d_state = 0;
    int ssm_d_inner = 0;
    int ssm_dt_rank = 0;
    int ssm_n_group = 0;
    int ssm_householder = 3;

    int indexer_n_head = 0;
    int indexer_head_size = 0;
    int indexer_top_k = 0;

    int hc_streams = 3;

    float rms_eps = 1e-5f;         // attention.layer_norm_rms_epsilon
    float norm_eps = 1e-6f;        // attention.layer_norm_epsilon (LayerNorm)
    float ssm_decay_min = 0.0f;    // < 0 enables decay clamp
    float expert_weights_scale = 3.16f;
    bool  expert_weights_norm = true;
    bool  router_bias_on_logits = false;  // router_bias_space == "logit"
    float relu_clamp = 16.0f;
    float rope_theta = 10000.0f;

    int32_t eos_id = -1;
    int32_t eos_chat_id = -1;
    int32_t img_id = -1;        // [IMG] (10)
    int32_t img_break_id = -1;  // [IMG_BREAK] (12)
    int32_t img_end_id = -1;    // [IMG_END] (13)

    bool expert_split = false;
    NemoChonkExpertMode expert_mode = NemoChonkExpertMode::LayerSplit;
    ggml_context * fused_ctx = nullptr;
    ggml_context * tp_ctx = nullptr;
    std::shared_ptr<NemochonkHotSet> hot;
    NemoChonkKeptTargetPlan kept_target_plan;

    int n_mtp_slots = 0;
    NemoChonkMtpWeights mtp;
};

}  // namespace luce::common
