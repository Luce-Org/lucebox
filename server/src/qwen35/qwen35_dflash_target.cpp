// Qwen35DFlashTarget — DFlashTarget adapter for qwen35 hybrid models.

#include "qwen35_dflash_target.h"
#include "delta_net_specla.h"
#include "graph_builders.h"
#include "step_graph.h"
#include "attn_masks.h"
#include "prefill_helpers.h"
#include "common/cuda_graph_overrides.h"
#include "common/geometric_draft_topk_cuda.h"
#include "common/specla_commit_cuda.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"            // ggml_backend_cuda_get_device_id
#include "ggml-cuda-gdn-chain.h"  // SINGLE_REPLAY commit
#include "ggml-impl.h"
// gpu_runtime_compat.h maps the raw cudaStream_t / cudaMemcpy* symbols used
// below (rollback_to / rollback_to_tree) onto their HIP equivalents. Without
// it the file only compiles on CUDA via a transitive <cuda_runtime.h>; HIP
// builds (e.g. gfx1151) fail with "cudaStream_t undeclared".
#include "common/gpu_runtime_compat.h"

#include <atomic>
#include <cstdlib>
#include <cstring>

// ggml_get_to_fp32_cuda is not in any public header — it lives in
// ggml-cuda/convert.cuh. Declare here so we can link against it.
using to_fp32_cuda_t = void (*)(const void *, float *, int64_t, cudaStream_t);
extern "C++" to_fp32_cuda_t ggml_get_to_fp32_cuda(ggml_type type);

namespace luce::common {
namespace {

bool is_meta_tensor(const ggml_tensor * tensor) {
    GGML_ASSERT(tensor != nullptr);
    GGML_ASSERT(tensor->buffer != nullptr);
    return ggml_backend_buft_is_meta(
        ggml_backend_buffer_get_type(tensor->buffer));
}

bool set_device_for_tensor(const ggml_tensor * tensor) {
    GGML_ASSERT(tensor != nullptr);
    GGML_ASSERT(tensor->data != nullptr);
    cudaPointerAttributes attributes{};
    cudaError_t error = cudaPointerGetAttributes(&attributes, tensor->data);
    if (error != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return cudaSetDevice(attributes.device) == cudaSuccess;
}

bool restore_meta_ssm_state_device(const ggml_tensor * captured,
                                   int capture_index,
                                   ggml_tensor * destination,
                                   ggml_backend_t meta_backend) {
    GGML_ASSERT(captured != nullptr);
    GGML_ASSERT(destination != nullptr);
    GGML_ASSERT(meta_backend != nullptr);
    GGML_ASSERT(capture_index >= 0 && capture_index < captured->ne[3]);

    const size_t n_backends = ggml_backend_meta_n_backends(meta_backend);
    for (size_t rank = 0; rank < n_backends; ++rank) {
        const ggml_tensor * src = ggml_backend_meta_simple_tensor(captured, rank);
        ggml_tensor * dst = ggml_backend_meta_simple_tensor(destination, rank);
        GGML_ASSERT(src != nullptr);
        GGML_ASSERT(dst != nullptr);
        GGML_ASSERT(dst->type == GGML_TYPE_F32);
        GGML_ASSERT(capture_index < src->ne[3]);
        GGML_ASSERT(src->ne[0] * src->ne[1] * src->ne[2] ==
                    ggml_nelements(dst));
        if (!set_device_for_tensor(dst)) {
            return false;
        }
        const size_t n_elements = (size_t) ggml_nelements(dst);
        const char * source =
            (const char *) src->data + (size_t) capture_index * src->nb[3];
        if (src->type == GGML_TYPE_F32) {
            if (cudaMemcpyAsync(dst->data, source, n_elements * sizeof(float),
                                cudaMemcpyDeviceToDevice, nullptr) != cudaSuccess) {
                return false;
            }
        } else {
            const auto to_fp32 = ggml_get_to_fp32_cuda(src->type);
            if (!to_fp32) return false;
            to_fp32(source, (float *) dst->data, (int64_t) n_elements, nullptr);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
    }
    return true;
}

bool restore_meta_conv_state_device(const ggml_tensor * captured,
                                    const std::vector<int> & source_slots,
                                    ggml_tensor * destination,
                                    ggml_backend_t meta_backend) {
    GGML_ASSERT(captured != nullptr);
    GGML_ASSERT(destination != nullptr);
    GGML_ASSERT(meta_backend != nullptr);
    GGML_ASSERT(!source_slots.empty());
    GGML_ASSERT((int64_t) source_slots.size() == destination->ne[0]);

    bool contiguous = true;
    for (size_t i = 0; i < source_slots.size(); ++i) {
        GGML_ASSERT(source_slots[i] >= 0 &&
                    source_slots[i] < captured->ne[0]);
        if (i > 0 && source_slots[i] != source_slots[0] + (int) i) {
            contiguous = false;
        }
    }

    const size_t n_backends = ggml_backend_meta_n_backends(meta_backend);
    for (size_t rank = 0; rank < n_backends; ++rank) {
        const ggml_tensor * src = ggml_backend_meta_simple_tensor(captured, rank);
        ggml_tensor * dst = ggml_backend_meta_simple_tensor(destination, rank);
        GGML_ASSERT(src != nullptr);
        GGML_ASSERT(dst != nullptr);
        GGML_ASSERT(src->type == dst->type);
        GGML_ASSERT(ggml_blck_size(src->type) == 1);
        GGML_ASSERT(src->nb[0] == ggml_type_size(src->type));
        GGML_ASSERT(dst->nb[0] == src->nb[0]);
        GGML_ASSERT((int64_t) source_slots.size() == dst->ne[0]);
        if (!set_device_for_tensor(dst)) {
            return false;
        }
        const size_t element_size = src->nb[0];
        const int64_t rows = dst->ne[1] * dst->ne[2] * dst->ne[3];
        if (contiguous) {
            const void * source = (const char *) src->data +
                (size_t) source_slots[0] * element_size;
            if (cudaMemcpy2DAsync(dst->data, dst->nb[1], source, src->nb[1],
                                  source_slots.size() * element_size, rows,
                                  cudaMemcpyDeviceToDevice, nullptr) != cudaSuccess) {
                return false;
            }
        } else {
            for (size_t column = 0; column < source_slots.size(); ++column) {
                const void * source = (const char *) src->data +
                    (size_t) source_slots[column] * element_size;
                void * target = (char *) dst->data + column * element_size;
                if (cudaMemcpy2DAsync(target, dst->nb[1], source, src->nb[1],
                                      element_size, rows,
                                      cudaMemcpyDeviceToDevice, nullptr) != cudaSuccess) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool synchronize_meta_tensor_devices(const ggml_tensor * tensor,
                                     ggml_backend_t meta_backend) {
    const size_t n_backends = ggml_backend_meta_n_backends(meta_backend);
    for (size_t rank = 0; rank < n_backends; ++rank) {
        const ggml_tensor * local = ggml_backend_meta_simple_tensor(tensor, rank);
        if (!local || !set_device_for_tensor(local) ||
            cudaDeviceSynchronize() != cudaSuccess) {
            return false;
        }
    }
    return true;
}

bool copy_meta_tensor_range(ggml_tensor * tensor,
                            size_t destination_offset,
                            size_t source_offset,
                            size_t bytes) {
    if (!tensor || bytes == 0) return tensor != nullptr;
    std::vector<uint8_t> staging(bytes);
    ggml_backend_tensor_get(tensor, staging.data(), source_offset, bytes);
    ggml_backend_tensor_set(tensor, staging.data(), destination_offset, bytes);
    return true;
}

bool copy_meta_tensor_shards(const ggml_tensor * source,
                             ggml_tensor * destination,
                             ggml_backend_t meta_backend) {
    if (!source || !destination || !meta_backend ||
        !is_meta_tensor(source) || !is_meta_tensor(destination) ||
        source->type != destination->type ||
        !ggml_are_same_shape(source, destination)) {
        return false;
    }
    const size_t n_backends = ggml_backend_meta_n_backends(meta_backend);
    for (size_t rank = 0; rank < n_backends; ++rank) {
        const ggml_tensor * src = ggml_backend_meta_simple_tensor(source, rank);
        ggml_tensor * dst = ggml_backend_meta_simple_tensor(destination, rank);
        if (!src || !dst || src->type != dst->type ||
            !ggml_are_same_shape(src, dst)) {
            return false;
        }
        ggml_backend_tensor_copy(src, dst);
    }
    return true;
}

bool copy_meta_recurrent_state(const std::vector<ggml_tensor *> & ssm_source,
                               const std::vector<ggml_tensor *> & conv_source,
                               const std::vector<ggml_tensor *> & ssm_destination,
                               const std::vector<ggml_tensor *> & conv_destination,
                               ggml_backend_t meta_backend) {
    if (ssm_source.size() != ssm_destination.size() ||
        conv_source.size() != conv_destination.size()) {
        return false;
    }
    for (size_t i = 0; i < ssm_source.size(); ++i) {
        if (ssm_source[i] && ssm_destination[i] &&
            !copy_meta_tensor_shards(ssm_source[i], ssm_destination[i], meta_backend)) {
            return false;
        }
    }
    for (size_t i = 0; i < conv_source.size(); ++i) {
        if (conv_source[i] && conv_destination[i] &&
            !copy_meta_tensor_shards(conv_source[i], conv_destination[i], meta_backend)) {
            return false;
        }
    }
    return true;
}

}  // namespace

gdn_commit::PathFacts Qwen35DFlashTarget::gdn_path_facts() const {
    gdn_commit::PathFacts f;
    f.fast_rollback = fast_rollback_;
    f.kvflash = pager_ != nullptr;
    f.specla = specla_active();
    f.n_seq_slots = cache_.n_seq_slots;
    f.bailingmoe3 = w_.is_bailingmoe3;
    f.moe = w_.is_moe;
    f.ddtree = ddtree_mode_;
    const size_t n = cache_.ssm_state.size();
    f.have_state = n > 0 && cache_.ssm_intermediate.size() == n;
    f.intermediates_f32 = true;
    for (size_t i = 0; f.have_state && i < n; ++i) {
        const ggml_tensor * state = cache_.ssm_state[i];
        const ggml_tensor * inter = cache_.ssm_intermediate[i];
        if (!state || !state->buffer || !inter) {
            f.have_state = false;
            break;
        }
        if (state->type != GGML_TYPE_F32 || inter->type != GGML_TYPE_F32) {
            f.intermediates_f32 = false;
        }
    }
    f.tensor_parallel = f.have_state && is_meta_tensor(cache_.ssm_state.front());
    return f;
}

bool Qwen35DFlashTarget::gdn_keep_base_verify(bool capture_requested,
                                                bool do_capture,
                                                int n_tokens) const {
    if (!gdn_commit::parts().keep_base || !capture_requested) return false;
    if (gdn_commit::keep_base_block_reason(gdn_path_facts())) return false;
    return gdn_commit::keep_base_verify(true, do_capture, n_tokens);
}

void Qwen35DFlashTarget::gdn_drop_uncommitted(const char * where) {
    if (!gdn_book_.commit_pending) return;
    gdn_commit::drop_pending(gdn_book_);
    static std::atomic<bool> once{false};
    if (!once.exchange(true)) {
        std::fprintf(stderr,
            "[qwen35] warning: a keep-base chain verify (GDN single commit) "
            "reached %s without rollback_to or restore_kv; its state is "
            "dropped\n",
            where);
        std::fflush(stderr);
    }
}

// The pairs (ssm_state[i], ssm_state_snap[i]) can trade storage: plain,
// same-layout tensors in buffers of one type (the snapshot copies' layout
// check, plus no views), and conv pairs the snapshot still copies.
bool Qwen35DFlashTarget::gdn_pairs_exchangeable() const {
    const size_t n = cache_.ssm_state.size();
    if (n == 0 || cache_.ssm_state_snap.size() != n ||
        cache_.conv_state.size() != n || cache_.conv_state_snap.size() != n) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        const ggml_tensor * s = cache_.ssm_state[i];
        const ggml_tensor * p = cache_.ssm_state_snap[i];
        const ggml_tensor * c = cache_.conv_state[i];
        const ggml_tensor * cp = cache_.conv_state_snap[i];
        if (!s || !p || !c || !cp) return false;
        if (s->view_src || p->view_src || !s->buffer || !p->buffer ||
            !s->data || !p->data ||
            s->type != p->type || !ggml_are_same_shape(s, p) ||
            !ggml_are_same_stride(s, p) ||
            ggml_backend_buffer_get_type(s->buffer) !=
                ggml_backend_buffer_get_type(p->buffer) ||
            c->type != cp->type || !ggml_are_same_shape(c, cp) ||
            !ggml_are_same_stride(c, cp)) {
            return false;
        }
    }
    return true;
}

bool Qwen35DFlashTarget::gdn_swap_snapshot() const {
    if (!gdn_commit::parts().swap_snapshot) return false;
    const bool keep_base_on = gdn_commit::parts().keep_base;
    const gdn_commit::PathFacts facts = gdn_path_facts();
    return gdn_commit::swap_snapshot_block_reason(
               keep_base_on, facts,
               keep_base_on && !gdn_commit::keep_base_block_reason(facts) &&
                   gdn_pairs_exchangeable()) == nullptr;
}

static void copy_tensor_vec_async(
        ggml_backend_t backend,
        const std::vector<ggml_tensor *> & src,
        const std::vector<ggml_tensor *> & dst,
        std::vector<ggml_cuda_copy_desc> & descs) {
    const size_t n = std::min(src.size(), dst.size());
    if (ggml_backend_is_cuda(backend)) {
        descs.clear();
        for (size_t i = 0; i < n; ++i) {
            if (!src[i] || !dst[i]) continue;
            descs.push_back({src[i]->data, dst[i]->data, ggml_nbytes(src[i])});
        }
        if (!descs.empty()) {
            ggml_backend_cuda_copy_batch_async(backend, descs.data(), (int)descs.size());
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            if (!src[i] || !dst[i]) continue;
            ggml_backend_tensor_copy_async(backend, backend, src[i], dst[i]);
        }
    }
}

void Qwen35DFlashTarget::gdn_materialize_snapshot() {
    if (!gdn_book_.snapshot_deferred) return;
    copy_tensor_vec_async(backend_, cache_.ssm_state, cache_.ssm_state_snap,
                          copy_descs_scratch_);
    ggml_backend_synchronize(backend_);
    gdn_commit::materialized(gdn_book_);
}

ggml_tensor * Qwen35DFlashTarget::gdn_replay_slot_map() {
    if (gdn_slot_ids_) return gdn_slot_ids_;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead();
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return nullptr;
    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_name(ids, "gdn_single_replay_slot");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend_);
    if (!buf) {
        ggml_free(ctx);
        return nullptr;
    }
    const int32_t slab = 0;
    ggml_backend_tensor_set(ids, &slab, 0, sizeof(slab));
    gdn_slot_ctx_ = ctx;
    gdn_slot_buf_ = buf;
    gdn_slot_ids_ = ids;
    return ids;
}

ggml_tensor * Qwen35DFlashTarget::gdn_single_replay_ids(int n_tokens) {
    if (!gdn_commit::parts().single_replay) return nullptr;
    gdn_commit::ReplayFacts r;
    r.n_tokens = n_tokens;
    const int64_t head_v_dim = w_.ssm_dt_rank > 0 ? w_.ssm_d_inner / w_.ssm_dt_rank : 0;
    r.grouped_cols = ggml_backend_cuda_gdn_chain_uses_grouped_cols(
        ggml_backend_cuda_get_device_id(backend_), head_v_dim);
    r.slot_map = r.grouped_cols && n_tokens <= gdn_commit::kSingleReplayMaxTokens &&
                 gdn_replay_slot_map() != nullptr;
    if (gdn_commit::single_replay_block_reason(r)) return nullptr;
    return gdn_slot_ids_;
}

bool Qwen35DFlashTarget::gdn_prepare_replay_commit(
        const gdn_commit::RollbackPlan & plan, int q_len,
        int64_t & S_v, int64_t & H) {
    const StepGraph & cur_sg = active_sg_ ? *active_sg_ : sg_;
    const size_t n = cur_sg.delta_captures.size();
    if (n == 0 || cache_.ssm_state.size() != n ||
        (plan.into_spare && cache_.ssm_state_snap.size() != n)) {
        return false;
    }
    gdn_replay_layers_.resize(n);
    for (size_t il = 0; il < n; ++il) {
        const DeltaNetCapture & cap = cur_sg.delta_captures[il];
        const ggml_tensor * log = cap.replay_log;
        const ggml_tensor * live = cache_.ssm_state[il];
        ggml_tensor * dst = plan.into_spare ? cache_.ssm_state_snap[il]
                                            : cache_.ssm_state[il];
        if (!log || !log->data || !live || !live->data || !dst || !dst->data ||
            !cap.conv_input) {
            return false;
        }
        const int64_t s = live->ne[0];
        const int64_t h = live->ne[2];
        if (il == 0) { S_v = s; H = h; }
        if (s != S_v || h != H ||
            live->type != GGML_TYPE_F32 || live->ne[1] != s || live->ne[3] != 1 ||
            !ggml_is_contiguous(live) ||
            dst->type != GGML_TYPE_F32 || !ggml_are_same_shape(dst, live) ||
            !ggml_is_contiguous(dst) ||
            log->type != GGML_TYPE_F32 || !ggml_is_contiguous(log) ||
            log->ne[0] != 2 * s + 1 || log->ne[1] != h || log->ne[2] != q_len ||
            log->ne[3] != 1) {
            return false;
        }
        gdn_replay_layers_[il] = {
            (const float *) log->data, (const float *) live->data, (float *) dst->data,
        };
    }
    return true;
}

Qwen35DFlashTarget::~Qwen35DFlashTarget() {
    release_scratch();
    if (gdn_slot_buf_) ggml_backend_buffer_free(gdn_slot_buf_);
    if (gdn_slot_ctx_) ggml_free(gdn_slot_ctx_);
}

void Qwen35DFlashTarget::release_scratch() {
    step_graph_destroy(sg_swapped_, backend_);
    step_graph_destroy(replay_sg_, backend_);
    step_graph_destroy(proj_sg_, backend_);
    verify_stage_.release();
    active_sg_ = &sg_;
}

Qwen35DFlashTarget::Qwen35DFlashTarget(
        TargetWeights & w,
        TargetCache & cache,
        ggml_backend_t backend,
        StepGraph & sg,
        int kq_stride_pad,
        int fa_window)
    : w_(w), cache_(cache), backend_(backend), sg_(sg),
      kq_stride_pad_(kq_stride_pad), fa_window_(fa_window),
      active_sg_(&sg) {
    capture_ids_.assign(w.capture_layer_ids.begin(),
                        w.capture_layer_ids.begin() + w.n_capture_layers);
}

bool Qwen35DFlashTarget::verify_batch(
        const std::vector<int32_t> & tokens,
        int base_pos,
        int & last_tok,
        std::vector<int32_t> * all_argmax,
        bool capture_ssm_intermediates) {
    const int n_tokens = (int)tokens.size();
    if (n_tokens <= 0) return false;

    const int hidden = w_.n_embd;
    const bool pool = pager_ != nullptr;
    const bool maskless_causal =
        !pool && n_tokens >= 2 &&
        qwen35_supports_maskless_causal(
            backend_, w_, cache_, fa_window_,
            /*kvf_paged=*/false, /*paged_attention=*/false, ddtree_mode_);
    const bool need_mask =
        pool || (!maskless_causal && ((kq_stride_pad_ > KQ_MASK_PAD) || (n_tokens > 1)));

    // kvflash: allocate slots for the verify block up front (may evict at
    // a chunk boundary; protections keep sinks + the tail window safe).
    std::vector<int> slots;
    if (pool) {
        slots.resize(n_tokens);
        for (int i = 0; i < n_tokens; i++) {
            slots[i] = pager_->slot_for(base_pos + i);
            if (slots[i] < 0) {
                std::fprintf(stderr, "verify_batch: pool slot alloc failed @%d\n", base_pos + i);
                return false;
            }
        }
    }

    // kvflash's set_rows KV-write is mutually exclusive with delta-intermediate
    // capture (graph_builders gates use_kv_write_rows on !capture_delta_intermediate);
    // skip capture under the pager so --ddtree + --kvflash doesn't fail verify.
    const bool do_capture = fast_rollback_ && capture_ssm_intermediates && pager_ == nullptr;

    // KEEP_BASE (gdn_single_commit.h): this verify leaves ssm_state
    // at its pre-verify value; rollback_to commits the intermediate.
    const bool keep_base =
        gdn_keep_base_verify(capture_ssm_intermediates, do_capture, n_tokens);
    // SINGLE_REPLAY: that verify records the GDN replay log instead of the
    // F32 checkpoints; rollback_to commits it.
    ggml_tensor * replay_slot_ids =
        keep_base ? gdn_single_replay_ids(n_tokens) : nullptr;
    gdn_drop_uncommitted("verify_batch");
    // SWAP_SNAPSHOT: any other verify writes the live state, which still
    // holds the deferred pre-step snapshot; copy it out first.
    if (gdn_commit::must_materialize(gdn_book_, keep_base)) {
        gdn_materialize_snapshot();
    }

    StepGraph & target_sg = (n_tokens >= 2 && capture_ssm_intermediates)
        ? (cache_.ssm_state_swapped ? sg_swapped_ : sg_)
        : replay_sg_;
    active_sg_ = &target_sg;

    if (!build_target_step(target_sg, w_, cache_, backend_,
                           /*kv_start=*/base_pos, n_tokens,
                           need_mask, /*capture=*/true,
                           /*capture_delta_intermediate=*/do_capture,
                           pool ? 0 : fa_window_,
                           /*logits_tail_rows=*/0,
                           kq_stride_pad_,
                           /*capture_moe_router=*/false,
                           /*kvflash_mask=*/pool,
                           /*capture_qk=*/false, /*paged_attention=*/false,
                           /*n_seqs=*/1, /*seq_slot=*/0, /*paged_max_kv_len=*/0,
                           /*n_prefill_tokens=*/0, /*prefill_segments=*/nullptr,
                           /*n_prefill_segments=*/0, /*n_logits_rows=*/0,
                           /*compact_slots=*/false, verify_top_n_,
                           /*keep_base_ssm_state=*/keep_base,
                           replay_slot_ids,
                           /*capture_q_all=*/false,
                           /*capture_q_all_start=*/-1,
                           /*capture_q_all_count=*/0,
                           maskless_causal)) {
        std::fprintf(stderr, "verify_batch: build_target_step failed (base=%d n=%d)\n", base_pos, n_tokens);
        return false;
    }
    if (pool && !target_sg.kv_write_rows) {
        std::fprintf(stderr, "verify_batch: kvflash requires set_rows path\n");
        return false;
    }

    const size_t stage_need =
        (size_t)n_tokens * (size_t)hidden * sizeof(float) +
        (size_t)n_tokens * (size_t)w_.n_head_kv * sizeof(int64_t) +
        65536;
    verify_stage_.reserve(backend_, stage_need);
    verify_stage_.reset();

    if (target_sg.kv_write_rows && target_sg.kv_write_rows->buffer) {
        // kv_write_rows is [n_tokens, n_head_kv] ne0-major: element
        // (token i, head h) lives at i + h*n_tokens (set_rows asserts
        // b->ne[1] == c->ne[0]). Getting this transposed scrambles
        // per-head row targets for every multi-token write.
        kv_rows_scratch_.resize((size_t)n_tokens * w_.n_head_kv);
        for (int h = 0; h < w_.n_head_kv; h++) {
            for (int i = 0; i < n_tokens; i++) {
                kv_rows_scratch_[(size_t)h * n_tokens + i] =
                    pool ? (int64_t)slots[i] : (int64_t)(base_pos + i);
            }
        }
        verify_stage_.set(backend_, target_sg.kv_write_rows,
                          kv_rows_scratch_.data(), 0,
                          sizeof(int64_t) * kv_rows_scratch_.size());
    }
    if (target_sg.target_feat_rows && target_sg.target_feat_rows->buffer) {
        feat_rows_scratch_.resize((size_t)n_tokens);
        const int cap = std::max(1, cache_.target_feat_cap);
        for (int i = 0; i < n_tokens; i++) {
            feat_rows_scratch_[(size_t)i] = (base_pos + i) % cap;
        }
        verify_stage_.set(backend_, target_sg.target_feat_rows,
                          feat_rows_scratch_.data(), 0,
                          sizeof(int32_t) * feat_rows_scratch_.size());
    }
    if (target_sg.causal_kv_start && target_sg.causal_kv_start->buffer) {
        const int32_t causal_start = base_pos;
        verify_stage_.set(backend_, target_sg.causal_kv_start,
                          &causal_start, 0, sizeof(causal_start));
    }

    // Embed input tokens and fill positions.
    embed_scratch_.resize((size_t)n_tokens * hidden);
    if (!w_.embedder.embed(tokens.data(), n_tokens, embed_scratch_.data())) {
        std::fprintf(stderr, "verify_batch: embed failed (n=%d)\n", n_tokens);
        return false;
    }
    verify_stage_.set(backend_, target_sg.inp_embed, embed_scratch_.data(), 0,
                      sizeof(float) * embed_scratch_.size());

    // GGML M-RoPE positions are axis-major.
    pos_scratch_.resize((size_t)4 * n_tokens);
    fill_qwen35_mrope_positions(pos_scratch_.data(), base_pos + rope_offset(), n_tokens);
    verify_stage_.set(backend_, target_sg.positions, pos_scratch_.data(), 0,
                      sizeof(int32_t) * pos_scratch_.size());

    // Fill the attention mask.
    if (target_sg.attn_mask && pool) {
        // Slot-space mask: row q attends (a) slots of committed positions
        // (pos < base_pos) of resident chunks — this exactly excludes
        // slots holding rejected drafts from earlier rounds — and (b) the
        // verify tokens' own slots, causally.
        const size_t kvd = (size_t)target_sg.attn_mask->ne[0];
        const int q_pad = (int)target_sg.attn_mask->ne[1];
        std::vector<uint16_t> mask_buf((size_t)kvd * q_pad, F16_NEG_INF);
        const int ct = pager_->chunk_tokens();
        for (int c = 0; c < pager_->n_chunks(); c++) {
            const int blk = pager_->block_of(c);
            if (blk < 0) continue;
            for (int i = 0; i < ct; i++) {
                if ((int64_t)c * ct + i >= base_pos) break;
                mask_buf[(size_t)blk * ct + i] = F16_ZERO;
            }
        }
        for (int q = 1; q < n_tokens; q++) {
            std::memcpy(mask_buf.data() + (size_t)q * kvd, mask_buf.data(), kvd * 2);
        }
        for (int q = 0; q < n_tokens; q++) {
            for (int i = 0; i <= q; i++) {
                mask_buf[(size_t)q * kvd + slots[i]] = F16_ZERO;
            }
        }
        ggml_backend_tensor_set(target_sg.attn_mask, mask_buf.data(), 0,
                                sizeof(uint16_t) * mask_buf.size());
    } else if (target_sg.attn_mask) {
        const int win_start = (fa_window_ > 0 && base_pos > fa_window_)
                                  ? (base_pos - fa_window_) : 0;
        const int kv_len = base_pos + n_tokens - win_start;
        upload_qwen35_causal_mask_window(target_sg.attn_mask, kv_len, n_tokens,
                                         base_pos, kq_stride_pad_, win_start);
    }

    ggml_status st;
    {
        const bool skip_props = target_sg.gf && target_sg.gf->uid != 0;
        ScopedCudaGraphOverrides graph_scope(
            /*disable_graphs=*/false, /*mmvq_max_ncols=*/0,
            /*skip_property_check=*/skip_props);
        st = ggml_backend_graph_compute(backend_, target_sg.gf);
    }
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "verify_batch: compute failed (status=%d)\n", (int)st);
        return false;
    }
    if (keep_base) {
        gdn_commit::on_keep_base_verify(gdn_book_, n_tokens, replay_slot_ids != nullptr);
    }

    // Read argmax results from GPU (pinned readback on CUDA/HIP avoids pageable staging).
    argmax_scratch_.resize((size_t)n_tokens);
    const size_t argmax_bytes = sizeof(int32_t) * (size_t)n_tokens;
    const void * argmax_pinned = verify_stage_.get(
        backend_, target_sg.argmax_tokens, 0, argmax_bytes);
    if (argmax_pinned) {
        ggml_backend_synchronize(backend_);
        std::memcpy(argmax_scratch_.data(), argmax_pinned, argmax_bytes);
    } else {
        ggml_backend_tensor_get(target_sg.argmax_tokens, argmax_scratch_.data(), 0,
                                argmax_bytes);
    }
    last_tok = argmax_scratch_[(size_t)n_tokens - 1];

    if (all_argmax) {
        *all_argmax = argmax_scratch_;
    }

    cache_.cur_pos = base_pos + n_tokens;
    return true;
}

bool Qwen35DFlashTarget::read_verify_logits(int n_tokens, std::vector<float> & out) {
    const StepGraph & cur_sg = active_sg_ ? *active_sg_ : sg_;
    if (!cur_sg.logits || n_tokens <= 0) return false;
    const int64_t vocab = cur_sg.logits->ne[0];
    if (n_tokens > (int)cur_sg.logits->ne[1]) return false;
    out.resize((size_t)n_tokens * (size_t)vocab);
    ggml_backend_tensor_get(cur_sg.logits, out.data(), 0,
                            sizeof(float) * out.size());
    return true;
}

bool Qwen35DFlashTarget::read_verify_row(int row, std::vector<float> & out) {
    const StepGraph & cur_sg = active_sg_ ? *active_sg_ : sg_;
    if (!cur_sg.logits || row < 0 || row >= (int)cur_sg.logits->ne[1]) return false;
    const int64_t vocab = cur_sg.logits->ne[0];
    out.resize((size_t)vocab);
    ggml_backend_tensor_get(cur_sg.logits, out.data(), (size_t)row * cur_sg.logits->nb[1],
                            sizeof(float) * out.size());
    return true;
}

bool Qwen35DFlashTarget::read_verify_top(int n_rows, std::vector<float> & vals,
                                         std::vector<int32_t> & ids, int & top_n,
                                         int & vocab) {
    const StepGraph & cur_sg = active_sg_ ? *active_sg_ : sg_;
    if (!cur_sg.top_ids || !cur_sg.top_vals || n_rows <= 0 || n_rows > (int)cur_sg.top_ids->ne[1]) return false;
    top_n = (int)cur_sg.top_ids->ne[0];
    vocab = (int)cur_sg.logits->ne[0];
    vals.resize((size_t)n_rows * top_n);
    ids.resize((size_t)n_rows * top_n);
    ggml_backend_tensor_get(cur_sg.top_vals, vals.data(), 0, sizeof(float) * vals.size());
    ggml_backend_tensor_get(cur_sg.top_ids, ids.data(), 0, sizeof(int32_t) * ids.size());
    return true;
}

bool Qwen35DFlashTarget::supports_tree_verify() const {
    // Tree verify reuses the fast-rollback SSM-intermediate capture and builds a
    // non-paged, contiguous tree graph. Pure capability here; the kvflash
    // identity/pool precondition is enforced at the call site in do_spec_decode
    // and re-checked defensively in verify_tree() below.
    return fast_rollback_;
}

bool Qwen35DFlashTarget::verify_tree_compute(
        int committed,
        const DDTree & tree,
        const std::vector<int32_t> & flat_tokens,
        int n_alloc) {
    if (!fast_rollback_) return false;
    gdn_drop_uncommitted("verify_tree");
    gdn_materialize_snapshot();   // the tree graph writes the live state
    const int N        = n_alloc;                 // fixed alloc width (budget+1)
    const int N_actual = 1 + tree.n_nodes;        // real tree size incl. root
    if (N_actual <= 0 || N_actual > N || (int)flat_tokens.size() < N) return false;
    // kvflash: the tree graph reads the prefix [0, committed) contiguously and
    // writes rows [committed, committed+N). Only valid while that prefix is
    // identity-resident and the write span fits the pool. do_spec_decode gates
    // on this; reaching here otherwise is a bug — fail cleanly, never read past
    // the pool.
    if (pager_ &&
        (committed + N > pager_->pool_tokens() ||
         !pager_->identity_prefix_covers(committed))) {
        std::fprintf(stderr,
            "verify_tree: kvflash layout not identity-contiguous "
            "(committed=%d N=%d pool=%d)\n",
            committed, N, pager_->pool_tokens());
        return false;
    }
    const int hidden = w_.n_embd;

    // Root-inclusive topology. Padding nodes are independent root children;
    // their outputs are masked, but scheduling them keeps every downstream
    // activation initialized without contaminating a real branch.
    std::vector<int32_t> parent_ids(N, 0);
    parent_ids[0] = -1;
    for (int i = 1; i < N_actual; i++) parent_ids[i] = (int32_t)tree.parents[i];
    SpecLAHLDSchedule hld;
    const SpecLAHLDSchedule * hld_ptr = nullptr;
    if (specla_active()) {
        hld = make_specla_hld_schedule(
            parent_ids.data(), N, cache_.specla_pending_count);
        if (hld.packed.empty()) return false;
        hld_ptr = &hld;
    }

    // Tree-verify graph: ancestor-masked batched forward over DFS-ordered nodes.
    // Capture per-node SSM intermediates so rollback_to_tree() can restore.
    active_sg_ = &sg_;
    if (!build_target_step_tree(sg_, w_, cache_, backend_,
                                /*kv_start=*/committed, /*n_tokens=*/N,
                                fa_window_, kq_stride_pad_, hld_ptr)) {
        std::fprintf(stderr, "verify_tree: build_target_step_tree failed\n");
        return false;
    }

    // Embeddings: [root, tree nodes, padding(token 0)]. Pad slots are masked.
    std::vector<float> embed((size_t)hidden * N, 0.0f);
    if (!w_.embedder.embed(flat_tokens.data(), N_actual, embed.data())) {
        std::fprintf(stderr, "verify_tree: embed failed\n");
        return false;
    }
    ggml_backend_tensor_set(sg_.inp_embed, embed.data(), 0,
                            sizeof(float) * (size_t)hidden * N);

    // M-RoPE axis-major positions: each node sits at committed + its depth.
    std::vector<int32_t> pos4(4 * N, 0);
    for (int i = 0; i < N_actual; i++) {
        const int p = committed + rope_offset() + (i == 0 ? 0 : tree.depths[i - 1]);
        pos4[0 * N + i] = p;
        pos4[1 * N + i] = p;
        pos4[2 * N + i] = p;
        pos4[3 * N + i] = 0;
    }
    ggml_backend_tensor_set(sg_.positions, pos4.data(), 0, sizeof(int32_t) * 4 * N);

    // Ancestor-only attention mask (f16). Rows 0..N_actual-1 use tree
    // visibility; padding rows stay -inf (see nothing).
    if (sg_.attn_mask) {
        const int tree_win_start = (fa_window_ > 0 && committed > fa_window_)
                                       ? (committed - fa_window_) : 0;
        const int kv_pad_m = (int)sg_.attn_mask->ne[0];
        const int q_pad_m  = (int)sg_.attn_mask->ne[1];
        std::vector<uint16_t> mask_buf((size_t)kv_pad_m * q_pad_m, F16_NEG_INF);
        for (int q = 0; q < N_actual; q++) {
            for (int k = std::max(0, tree_win_start); k < committed; k++) {
                mask_buf[(size_t)q * kv_pad_m + (k - tree_win_start)] = F16_ZERO;
            }
            for (int j = 0; j < N_actual; j++) {
                if (tree.visibility[(size_t)q * N_actual + j]) {
                    mask_buf[(size_t)q * kv_pad_m + (committed + j - tree_win_start)] = F16_ZERO;
                }
            }
        }
        ggml_backend_tensor_set(sg_.attn_mask, mask_buf.data(), 0,
                                sizeof(uint16_t) * mask_buf.size());
    }

    // parent_ids: real nodes point to their tree parent; root = -1; pad = 0.
    if (!sg_.parent_ids) {
        std::fprintf(stderr, "verify_tree: step graph has no parent_ids tensor\n");
        return false;
    }
    // HLD carries the topology for both DeltaNet and convolution, so the
    // legacy parent tensor is intentionally disconnected and unallocated.
    if (sg_.parent_ids->buffer) {
        ggml_backend_tensor_set(sg_.parent_ids, parent_ids.data(), 0,
                                sizeof(int32_t) * N);
    } else if (!sg_.specla_hld) {
        std::fprintf(stderr, "verify_tree: parent_ids tensor is unallocated\n");
        return false;
    }

    // SpecLA tree verify: ancestor masks over the same root-inclusive flat
    // node order. Padding nodes hang off the root; their outputs/factors are
    // never read.
    if (sg_.specla_m_strict) {
        std::vector<float> ms((size_t)N * N);
        std::vector<float> mi((size_t)N * N);
        std::vector<float> me((size_t)N * N);
        fill_specla_masks(parent_ids.data(), N, ms.data(), mi.data(), me.data());
        ggml_backend_tensor_set(sg_.specla_m_strict, ms.data(), 0, sizeof(float) * ms.size());
        ggml_backend_tensor_set(sg_.specla_m_incl,   mi.data(), 0, sizeof(float) * mi.size());
        ggml_backend_tensor_set(sg_.specla_m_eye,    me.data(), 0, sizeof(float) * me.size());
    }

    auto st = ggml_backend_graph_compute(backend_, sg_.gf);
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "verify_tree: compute failed (status=%d)\n", (int)st);
        return false;
    }
    return true;
}

bool Qwen35DFlashTarget::verify_tree_device_logits(
        int committed,
        const DDTree & tree,
        const std::vector<int32_t> & flat_tokens,
        int n_alloc,
        ggml_tensor *& logits_dev_out,
        ggml_backend *& backend_out) {
    logits_dev_out = nullptr;
    backend_out = nullptr;
    if (!backend_ || !ggml_backend_is_cuda(backend_)) return false;
    if (!verify_tree_compute(committed, tree, flat_tokens, n_alloc)) return false;
    if (!sg_.logits || !sg_.logits->data || sg_.logits->type != GGML_TYPE_F32) return false;
    logits_dev_out = sg_.logits;
    backend_out = backend_;
    return true;
}

bool Qwen35DFlashTarget::verify_tree(
        int committed,
        const DDTree & tree,
        const std::vector<int32_t> & flat_tokens,
        int n_alloc,
        std::vector<int32_t> & posterior_out,
        std::vector<float> * logits_out) {
    if (!verify_tree_compute(committed, tree, flat_tokens, n_alloc)) return false;
    const int N_actual = 1 + tree.n_nodes;

    // Posterior = per-node target argmax.
    //
    // The verify graph already computes a batched per-node GPU argmax
    // (sg_.argmax_tokens, built by build_target_step_tree). When the caller does
    // not need the full logits (greedy decode, logits_out == nullptr) we read
    // those N_actual int32s directly and skip the vocab×N_actual D2H + CPU
    // argmax entirely — eliminates the verify-logits transfer hotspot.
    //
    // Historically the GPU argmax shortcut has returned -1 for tree-shaped
    // verify graphs on some builds; guard against that by validating every row
    // and falling back to the CPU path for the step if any index is bad.
    // Escape hatch: LUCE_GPU_VERIFY_ARGMAX=0 forces the legacy CPU path.
    static const bool kGpuVerifyArgmax = []() {
        const char * v = std::getenv("LUCE_GPU_VERIFY_ARGMAX");
        return v == nullptr || v[0] != '0';
    }();
    const int vocab = (int)sg_.logits->ne[0];
    posterior_out.resize(N_actual);

    if (kGpuVerifyArgmax && !logits_out && sg_.argmax_tokens) {
        ggml_backend_tensor_get(sg_.argmax_tokens, posterior_out.data(), 0,
                                sizeof(int32_t) * N_actual);
        bool ok = true;
        for (int i = 0; i < N_actual; i++) {
            if (posterior_out[i] < 0 || posterior_out[i] >= vocab) { ok = false; break; }
        }
        if (ok) return true;  // fast path; otherwise fall through to CPU argmax
    }

    std::vector<float> logits((size_t)vocab * N_actual);
    ggml_backend_tensor_get(sg_.logits, logits.data(), 0,
                            sizeof(float) * (size_t)vocab * N_actual);
    for (int i = 0; i < N_actual; i++) {
        const float * row = logits.data() + (size_t)i * vocab;
        int am = 0; float best = row[0];
        for (int v = 1; v < vocab; v++) if (row[v] > best) { best = row[v]; am = v; }
        posterior_out[i] = am;
    }
    if (logits_out) *logits_out = std::move(logits);
    return true;
}

bool Qwen35DFlashTarget::rollback_to_tree(
        int committed,
        const DDTree & tree,
        const std::vector<int> & accepted_dfs) {
    if (!fast_rollback_) return false;
    gdn_materialize_snapshot();   // the tree commit writes the live state
    const int commit_n = (int)accepted_dfs.size();
    if (commit_n <= 0) return false;

    const int rollback_dfs = accepted_dfs[commit_n - 1];  // deepest committed node
    if (rollback_dfs < 0) return false;

    // Pure-chain walk has accepted_dfs[i] == i; a sibling branch breaks that and
    // forces the conv-ancestry / KV-compaction gather.
    bool walked_sibling = false;
    for (int i = 0; i < commit_n; i++) {
        if (accepted_dfs[i] != i) { walked_sibling = true; break; }
    }

    const int n_delta = (int)sg_.delta_captures.size();
    GGML_ASSERT(!cache_.ssm_state.empty());
    const bool meta_backend = is_meta_tensor(cache_.ssm_state.front());
    const bool specla = specla_active();
    if (specla && meta_backend) return false;  // TP meta is outside SpecLA scope
    if (specla && !sg_.specla_hld) {
        // The fully factorized tree fallback would need per-ancestry conv
        // commit from the accepted DFS path; production tree verify always
        // builds an HLD schedule, so fail closed instead of committing a
        // chain-window conv state.
        std::fprintf(stderr,
            "rollback_to_tree: factorized SpecLA tree fallback is unsupported\n");
        return false;
    }

    if (specla) {
        if (!cache_.factor_k_all || !cache_.factor_v_new_all ||
            !cache_.factor_g_ps_all || !cache_.conv_factor_all ||
            !cache_.factor_k_all_alt || !cache_.factor_v_new_all_alt ||
            !cache_.factor_g_ps_all_alt || !cache_.conv_factor_all_alt) {
            return false;
        }
        for (int il = 0; il < n_delta; il++) {
            const DeltaNetCapture & cap = sg_.delta_captures[il];
            if (!cap.factor_k || !cap.factor_v_new || !cap.factor_g_ps ||
                !cap.conv_input || rollback_dfs >= cap.factor_k->ne[2]) return false;
        }

        SpeclaFactorBanks banks;
        banks.k[0]    = (float *)cache_.factor_k_all->data;
        banks.v[0]    = (float *)cache_.factor_v_new_all->data;
        banks.g[0]    = (float *)cache_.factor_g_ps_all->data;
        banks.conv[0] = (float *)cache_.conv_factor_all->data;
        banks.k[1]    = (float *)cache_.factor_k_all_alt->data;
        banks.v[1]    = (float *)cache_.factor_v_new_all_alt->data;
        banks.g[1]    = (float *)cache_.factor_g_ps_all_alt->data;
        banks.conv[1] = (float *)cache_.conv_factor_all_alt->data;

        const int old_pending_bank = cache_.specla_pending_bank;
        if (walked_sibling) {
            if (!cache_.specla_idx || !cache_.specla_idx->data) return false;
            std::vector<int32_t> idx(accepted_dfs.begin(), accepted_dfs.end());
            ggml_backend_tensor_set(cache_.specla_idx, idx.data(), 0,
                                    idx.size()*sizeof(int32_t));
        }
        int new_pending_bank = old_pending_bank;
        if (!specla_rotate_pending_factors(
                banks,
                walked_sibling ? (const int32_t *)cache_.specla_idx->data : nullptr,
                old_pending_bank, walked_sibling, commit_n,
                (int)cache_.factor_k_all->ne[0],
                (int)cache_.factor_v_new_all->ne[0],
                (int)cache_.factor_k_all->ne[1],
                n_delta, (int)cache_.conv_factor_all->ne[0],
                /*stream=*/nullptr, &new_pending_bank)) {
            std::fprintf(stderr, "rollback_to_tree: SpecLA factor rotation failed\n");
            return false;
        }
        cache_.specla_pending_bank = new_pending_bank;
        cache_.specla_pending_count = commit_n;
    }

    cudaStream_t stream = nullptr;
    for (int il = 0; il < n_delta; il++) {
        const DeltaNetCapture & cap = sg_.delta_captures[il];
        if ((!specla && !cap.ssm_intermediate_states) || !cap.conv_input) {
            std::fprintf(stderr, "rollback_to_tree: missing capture at layer %d\n", il);
            return false;
        }
        if (specla) {
            continue;
        }
        if (rollback_dfs >= (int)cap.ssm_intermediate_states->ne[3]) {
            std::fprintf(stderr, "rollback_to_tree: rollback_dfs %d >= captured slots %d (layer %d)\n",
                         rollback_dfs, (int)cap.ssm_intermediate_states->ne[3], il);
            return false;
        }
        // SSM state ← intermediate[rollback_dfs] (dequantize Q8_0/F16 → f32).
        {
        const size_t ssm_elems =
            (size_t)cache_.ssm_state[il]->ne[0] *
            (size_t)cache_.ssm_state[il]->ne[1] *
            (size_t)cache_.ssm_state[il]->ne[2];
        if (meta_backend) {
            if (!restore_meta_ssm_state_device(cap.ssm_intermediate_states,
                                               rollback_dfs,
                                               cache_.ssm_state[il], backend_)) {
                std::fprintf(stderr,
                    "rollback_to_tree: meta SSM restore failed (layer %d)\n", il);
                return false;
            }
        } else {
            const size_t ssm_src_offset =
                (size_t)rollback_dfs * cap.ssm_intermediate_states->nb[3];
            const void * ssm_src =
                (const char *)cap.ssm_intermediate_states->data + ssm_src_offset;
            if (cap.ssm_intermediate_states->type == GGML_TYPE_F32) {
                const cudaError_t ce = cudaMemcpyAsync(
                    cache_.ssm_state[il]->data, ssm_src,
                    ssm_elems * sizeof(float), cudaMemcpyDeviceToDevice,
                    stream);
                if (ce != cudaSuccess) {
                    std::fprintf(stderr,
                        "rollback_to_tree: F32 SSM copy failed at layer %d: %s\n",
                        il, cudaGetErrorString(ce));
                    return false;
                }
            } else {
                const auto to_fp32 =
                    ggml_get_to_fp32_cuda(cap.ssm_intermediate_states->type);
                if (!to_fp32) {
                    std::fprintf(stderr,
                        "rollback_to_tree: no fp32 converter for type %d (layer %d)\n",
                        (int)cap.ssm_intermediate_states->type, il);
                    return false;
                }
                to_fp32(ssm_src, (float *)cache_.ssm_state[il]->data,
                         (int64_t)ssm_elems, stream);
            }
        }
        }  // end non-SpecLA SSM restore

        // Conv state ← the K-1 most recent inputs along rollback_dfs's ancestry.
        const int K_conv = 4;
        const int row_cnt = (int)cap.conv_input->ne[1];
        const size_t elt = ggml_element_size(cap.conv_input);
        const size_t dpitch = (K_conv - 1) * elt;
        const size_t spitch = cap.conv_input->nb[1];
        if (meta_backend) {
            std::vector<int> source_slots((size_t) K_conv - 1);
            if (!walked_sibling) {
                for (int k = 0; k < K_conv - 1; ++k) {
                    source_slots[(size_t) k] = rollback_dfs + 1 + k;
                }
            } else {
                int virt[K_conv - 1];
                virt[K_conv - 2] = rollback_dfs;
                for (int k = K_conv - 3; k >= 0; --k) {
                    const int prev = virt[k + 1];
                    virt[k] = prev >= 0 ? (int) tree.parents[prev] : prev - 1;
                }
                for (int k = 0; k < K_conv - 1; ++k) {
                    source_slots[(size_t) k] = (K_conv - 1) + virt[k];
                }
            }
            if (!restore_meta_conv_state_device(cap.conv_input, source_slots,
                                                cache_.conv_state[il], backend_)) {
                std::fprintf(stderr,
                    "rollback_to_tree: meta conv restore failed (layer %d)\n", il);
                return false;
            }
        } else if (!walked_sibling) {
            // Fast path: K-1 contiguous slots ending at rollback_dfs.
            const int conv_off = rollback_dfs + 1;
            const void * conv_src =
                (const char *)cap.conv_input->data + (size_t)conv_off * elt;
            cudaError_t ce = cudaMemcpy2DAsync(cache_.conv_state[il]->data, dpitch,
                                               conv_src, spitch,
                                               (K_conv - 1) * elt, row_cnt,
                                               cudaMemcpyDeviceToDevice, stream);
            if (ce != cudaSuccess) {
                std::fprintf(stderr, "rollback_to_tree: conv fast il=%d: %s\n",
                             il, cudaGetErrorString(ce));
                return false;
            }
        } else {
            // Sibling path: gather K-1 columns along the parent chain.
            int virt[K_conv - 1];
            virt[K_conv - 2] = rollback_dfs;
            for (int k = K_conv - 3; k >= 0; k--) {
                const int prev = virt[k + 1];
                virt[k] = (prev >= 0) ? (int)tree.parents[prev] : (prev - 1);
            }
            for (int k = 0; k < K_conv - 1; k++) {
                const int sx_slot = (K_conv - 1) + virt[k];
                const void * src_col =
                    (const char *)cap.conv_input->data + (size_t)sx_slot * elt;
                char * dst_col =
                    (char *)cache_.conv_state[il]->data + (size_t)k * elt;
                cudaError_t ce = cudaMemcpy2DAsync(dst_col, dpitch, src_col, spitch,
                                                   elt, row_cnt,
                                                   cudaMemcpyDeviceToDevice, stream);
                if (ce != cudaSuccess) {
                    std::fprintf(stderr, "rollback_to_tree: conv col il=%d k=%d: %s\n",
                                 il, k, cudaGetErrorString(ce));
                    return false;
                }
            }
        }
    }

    // target_feat compaction: verify wrote features in DFS order at slots
    // committed+i. Copy each accepted DFS slot's features to its spine slot d.
    if (cache_.target_feat) {
        const size_t elt = ggml_element_size(cache_.target_feat);
        const int    fc_in = (int)cache_.target_feat->ne[0];
        const size_t col_stride = cache_.target_feat->nb[1];
        const int    tcap = cache_.target_feat_cap;
        for (int d = 1; d < commit_n; d++) {
            const int src_dfs = accepted_dfs[d];
            if (src_dfs == d) continue;
            const size_t src_off = (size_t)((committed + src_dfs) % tcap) * col_stride;
            const size_t dst_off = (size_t)((committed + d)       % tcap) * col_stride;
            if (meta_backend) {
                if (!copy_meta_tensor_range(cache_.target_feat, dst_off, src_off,
                                            (size_t) fc_in * elt)) {
                    return false;
                }
            } else {
                cudaMemcpyAsync((char *)cache_.target_feat->data + dst_off,
                                (const char *)cache_.target_feat->data + src_off,
                                (size_t)fc_in * elt, cudaMemcpyDeviceToDevice, stream);
            }
        }
    }

    // Full-attention KV compaction: move accepted DFS slots onto the spine
    // [committed..committed+commit_n-1] so the next round sees a contiguous prefix.
    const int n_full_attn = (int)cache_.attn_k.size();
    for (int d = 0; d < commit_n; d++) {
        const int src_dfs = accepted_dfs[d];
        if (src_dfs == d) continue;
        for (int l = 0; l < n_full_attn; l++) {
            ggml_tensor * ck = cache_.attn_k[l];
            ggml_tensor * cv = cache_.attn_v[l];
            const size_t slot_bytes = ck->nb[1];
            const size_t src_off = (size_t)(committed + src_dfs) * slot_bytes;
            const size_t dst_off = (size_t)(committed + d)       * slot_bytes;
            const int n_kv = (int)ck->ne[2];
            for (int h = 0; h < n_kv; h++) {
                const size_t head_src = src_off + (size_t)h * ck->nb[2];
                const size_t head_dst = dst_off + (size_t)h * ck->nb[2];
                if (meta_backend) {
                    if (!copy_meta_tensor_range(ck, head_dst, head_src, slot_bytes) ||
                        !copy_meta_tensor_range(cv, head_dst, head_src, slot_bytes)) {
                        return false;
                    }
                } else {
                    cudaMemcpyAsync((char *)ck->data + head_dst,
                                    (const char *)ck->data + head_src,
                                    slot_bytes, cudaMemcpyDeviceToDevice, stream);
                    cudaMemcpyAsync((char *)cv->data + head_dst,
                                    (const char *)cv->data + head_src,
                                    slot_bytes, cudaMemcpyDeviceToDevice, stream);
                }
            }
        }
    }

    if (meta_backend) {
        if (cache_.ssm_state.empty() ||
            !synchronize_meta_tensor_devices(cache_.ssm_state.front(), backend_)) {
            return false;
        }
    } else {
        cudaStreamSynchronize(stream);
    }
    // kvflash: the tree graph writes KV directly (not slot-mapped), so this is
    // the single owning point that advances the pager for tree-committed
    // positions. Covers both the greedy and sampled tree fast paths; chain
    // paths self-register through verify_batch()'s slot_for(). The call-site
    // guard bounds the span to the resident identity pool so this never evicts,
    // but a failed alloc must abort: returning true with unmapped slots would
    // make the next step read stale/unmapped KV (silent corruption).
    if (pager_ && !pager_->alloc_span(committed, commit_n)) {
        std::fprintf(stderr,
            "rollback_to_tree: kvflash alloc_span failed (committed=%d commit_n=%d)\n",
            committed, commit_n);
        return false;
    }
    cache_.cur_pos = committed + commit_n;
    return true;
}

bool Qwen35DFlashTarget::snapshot_kv() {
    // SWAP_SNAPSHOT (gdn_single_commit.h): read on every call.
    const bool swap = gdn_swap_snapshot();
    // SpecLA applies only the already-committed pending path to durable state
    // during verify; current candidates remain in the factor bank. There is
    // therefore no speculative durable mutation to snapshot or undo.
    if (specla_active()) return true;
    if (!cache_.ssm_state.empty() && is_meta_tensor(cache_.ssm_state.front())) {
        return copy_meta_recurrent_state(
            cache_.ssm_state, cache_.conv_state,
            cache_.ssm_state_snap, cache_.conv_state_snap, backend_);
    }
    gdn_drop_uncommitted("snapshot_kv");
    gdn_commit::on_snapshot(gdn_book_, swap);
    if (swap) {
        // The conv history is still copied; the SSM snapshot is deferred, P
        // stays in the live tensors. Batch all conv copies into one launch on
        // CUDA/HIP instead of 36 individual D2D blits. No host sync: every
        // reader and writer runs on this stream or after a later synchronize.
        copy_tensor_vec_async(backend_, cache_.conv_state, cache_.conv_state_snap,
                              copy_descs_scratch_);
        return true;
    }
    return snapshot_ssm_state(cache_, backend_);
}

bool Qwen35DFlashTarget::restore_kv() {
    // Restoring discards the last verify, keep-base or not.
    const gdn_commit::RestoreSsm restore_ssm = gdn_commit::plan_restore(gdn_book_);
    if (specla_active()) {
        // A successful SpecLA verify has already folded the *previous*
        // accepted factors into the durable state, while the factors produced
        // by that verify are still only candidates.  Restoring therefore means
        // dropping the pending candidate selection, not copying a full state
        // snapshot.  Leaving the old count live would apply it a second time
        // when a replay graph starts.
        cache_.specla_pending_count = 0;
        return true;
    }
    if (!cache_.ssm_state.empty() && is_meta_tensor(cache_.ssm_state.front())) {
        return copy_meta_recurrent_state(
            cache_.ssm_state_snap, cache_.conv_state_snap,
            cache_.ssm_state, cache_.conv_state, backend_);
    }
    if (restore_ssm == gdn_commit::RestoreSsm::kKeepLive) {
        // SWAP_SNAPSHOT: no verify wrote the live SSM state since the
        // deferred snapshot, so it is P. Restore conv only; the snapshot stays
        // deferred and the replay that may follow copies it out first.
        copy_tensor_vec_async(backend_, cache_.conv_state_snap, cache_.conv_state,
                              copy_descs_scratch_);
        ggml_backend_synchronize(backend_);
        return true;
    }
    return restore_ssm_state(cache_, backend_);
}

bool Qwen35DFlashTarget::supports_fast_rollback() const {
    // KVFlash requires the set-rows write path, which is mutually exclusive
    // with recurrent capture. Report the runtime capability, not just the
    // requested mode, so callers snapshot and replay instead of attempting a
    // rollback from missing/stale captures.
    return fast_rollback_ && pager_ == nullptr;
}

bool Qwen35DFlashTarget::rollback_to(int base_pos, int commit_n) {
    static const bool kFastRollbackDiag = []() {
        const char * e = std::getenv("FAST_ROLLBACK_DIAG");
        return e != nullptr && std::strcmp(e, "0") != 0;
    }();

    if (!fast_rollback_) {
        if (kFastRollbackDiag) {
            std::fprintf(stderr, "rollback_to: fast_rollback disabled\n");
        }
        return false;
    }

    // commit_n must be a positive count. `commit_n - 1` below indexes the
    // per-step intermediates; a non-positive value underflows to a huge
    // size_t byte offset and triggers an out-of-bounds GPU read. A zero/neg
    // commit means "nothing to keep" — signal failure so the caller falls
    // back to the full restore_kv path.
    if (commit_n <= 0) {
        if (kFastRollbackDiag) {
            std::fprintf(stderr, "rollback_to: commit_n <= 0 commit_n=%d\n",
                         commit_n);
        }
        return false;
    }

    const StepGraph & cur_sg = active_sg_ ? *active_sg_ : sg_;
    const int n_delta = (int)cur_sg.delta_captures.size();
    if (n_delta == 0) {
        if (kFastRollbackDiag) {
            std::fprintf(stderr, "rollback_to: no delta_captures\n");
        }
        return false;
    }

    // SpecLA kept the current candidates out of durable state, so acceptance
    // must rotate their factor bank even when the whole window matched.
    if (specla_active()) {
        return rollback_to_specla(base_pos, commit_n);
    }

    // If all tokens accepted, the SSM state after processing all q_len tokens
    // is exactly what we want — no rollback needed, just fix cur_pos.
    // KEEP_BASE: that verify left the SSM state unwritten, so the
    // plan commits intermediate[commit_n-1] in every case (gdn_single_commit.h).
    const int q_len = cache_.cur_pos - base_pos;
    const gdn_commit::RollbackPlan plan =
        gdn_commit::plan_rollback(gdn_book_, commit_n, q_len);
    if (!plan.valid) {
        if (kFastRollbackDiag) {
            std::fprintf(stderr,
                "rollback_to: refused (keep-base pending=%d over %d tokens, "
                "snapshot deferred=%d) q_len=%d\n",
                (int)gdn_book_.commit_pending, gdn_book_.pending_q_len,
                (int)gdn_book_.snapshot_deferred, q_len);
        }
        return false;
    }
    if (plan.shortcut) {
        cache_.cur_pos = base_pos + commit_n;
        return true;
    }
    const int rollback_idx = plan.ssm_index;  // index into per-step intermediates
    GGML_ASSERT(!cache_.ssm_state.empty());
    const bool meta_backend = is_meta_tensor(cache_.ssm_state.front());
    void * raw_be_stream = !meta_backend ? ggml_backend_cuda_enter_stream(backend_) : nullptr;
    cudaStream_t stream = raw_be_stream ? static_cast<cudaStream_t>(raw_be_stream) : nullptr;

    // SINGLE_REPLAY (gdn_single_commit.h): the verify wrote no
    // checkpoints. Check every replay log and state before anything is
    // written; the commit is launched after the conv copies below.
    int64_t replay_S_v = 0;
    int64_t replay_H = 0;
    if (plan.from_replay &&
        !gdn_prepare_replay_commit(plan, q_len, replay_S_v, replay_H)) {
        if (kFastRollbackDiag) {
            std::fprintf(stderr,
                "rollback_to: replay log capture does not match the state "
                "(q_len=%d)\n", q_len);
        }
        return false;
    }

    struct ErrorSyncGuard {
        bool active = true;
        bool meta_backend;
        ggml_backend_t backend;
        const std::vector<ggml_tensor *> & ssm_state;
        void * raw_be_stream;
        cudaStream_t stream;
        ~ErrorSyncGuard() {
            if (!active) return;
            if (meta_backend) {
                if (!ssm_state.empty()) {
                    (void)synchronize_meta_tensor_devices(ssm_state.front(), backend);
                }
            } else if (raw_be_stream) {
                ggml_backend_synchronize(backend);
            } else if (stream) {
                cudaStreamSynchronize(stream);
            }
        }
    } error_sync_guard{true, meta_backend, backend_, cache_.ssm_state, raw_be_stream, stream};

    for (int il = 0; il < n_delta; il++) {
        const DeltaNetCapture & cap = cur_sg.delta_captures[il];
        if (!plan.from_replay && !cap.ssm_intermediate_states) {
            if (kFastRollbackDiag) {
                std::fprintf(stderr, "rollback_to: null ssm_intermediate_states layer=%d\n",
                             il);
            }
            return false;
        }
        if (!cap.conv_input) {
            if (kFastRollbackDiag) {
                std::fprintf(stderr, "rollback_to: null conv_input layer=%d\n",
                             il);
            }
            return false;
        }
        if (!plan.from_replay &&
            rollback_idx >= (int)cap.ssm_intermediate_states->ne[3]) {
            if (kFastRollbackDiag) {
                std::fprintf(stderr,
                             "rollback_to: rollback_idx OOB rollback_idx=%d slots=%d layer=%d\n",
                             rollback_idx, (int)cap.ssm_intermediate_states->ne[3], il);
            }
            return false;
        }

        // SSM rollback: copy intermediate[rollback_idx] → cache.ssm_state[il]
        // (SWAP_SNAPSHOT: into ssm_state_snap[il], exchanged below).
        ggml_tensor * ssm_dst = plan.into_spare
            ? cache_.ssm_state_snap[il] : cache_.ssm_state[il];
        const size_t ssm_elems =
            (size_t)cache_.ssm_state[il]->ne[0] *
            (size_t)cache_.ssm_state[il]->ne[1] *
            (size_t)cache_.ssm_state[il]->ne[2];
        if (plan.from_replay) {
            // SINGLE_REPLAY: committed from the replay log after this loop.
        } else if (meta_backend) {
            if (!restore_meta_ssm_state_device(cap.ssm_intermediate_states,
                                               rollback_idx,
                                               cache_.ssm_state[il], backend_)) {
                if (kFastRollbackDiag) {
                    std::fprintf(stderr,
                        "rollback_to: meta SSM restore failed layer=%d\n", il);
                }
                return false;
            }
        } else {
            const size_t ssm_src_offset =
                (size_t)rollback_idx * cap.ssm_intermediate_states->nb[3];
            const void * ssm_src =
                (const char *)cap.ssm_intermediate_states->data + ssm_src_offset;
            if (cap.ssm_intermediate_states->type == GGML_TYPE_F32) {
                const size_t ssm_bytes = ssm_elems * sizeof(float);
                const cudaError_t ce = cudaMemcpyAsync(
                    ssm_dst->data, ssm_src, ssm_bytes,
                    cudaMemcpyDeviceToDevice, stream);
                if (ce != cudaSuccess) {
                    if (kFastRollbackDiag) {
                        std::fprintf(stderr,
                            "rollback_to: F32 SSM copy failed layer=%d: %s\n",
                            il, cudaGetErrorString(ce));
                    }
                    return false;
                }
            } else {
                const auto to_fp32 =
                    ggml_get_to_fp32_cuda(cap.ssm_intermediate_states->type);
                if (!to_fp32) {
                    if (kFastRollbackDiag) {
                        std::fprintf(stderr,
                            "rollback_to: no fp32 converter type=%d layer=%d\n",
                            (int)cap.ssm_intermediate_states->type, il);
                    }
                    return false;
                }
                to_fp32(ssm_src, (float *)ssm_dst->data,
                         (int64_t)ssm_elems, stream);
            }
        }

        // KEEP_BASE all-accepted: conv_state already holds the last window.
        if (!plan.copy_conv) continue;

        // Conv rollback: copy conv_input[commit_n..commit_n+K-2, :, :]
        // into cache.conv_state[il].
        const int K_conv = 4;
        if (commit_n + K_conv - 1 > (int)cap.conv_input->ne[0]) {
            if (kFastRollbackDiag) {
                std::fprintf(stderr,
                             "rollback_to: conv_input OOB commit_n=%d needed=%d slots=%d layer=%d\n",
                             commit_n, commit_n + K_conv - 1,
                             (int)cap.conv_input->ne[0], il);
            }
            return false;
        }
        if (meta_backend) {
            std::vector<int> source_slots((size_t) K_conv - 1);
            for (int k = 0; k < K_conv - 1; ++k) {
                source_slots[(size_t) k] = commit_n + k;
            }
            if (!restore_meta_conv_state_device(cap.conv_input, source_slots,
                                                cache_.conv_state[il], backend_)) {
                if (kFastRollbackDiag) {
                    std::fprintf(stderr,
                        "rollback_to: meta conv restore failed layer=%d\n", il);
                }
                return false;
            }
        } else {
            const int row_cnt = (int)cap.conv_input->ne[1];
            const size_t elt = ggml_element_size(cap.conv_input);
            const size_t dpitch = (K_conv - 1) * elt;
            const size_t spitch = cap.conv_input->nb[1];
            const size_t width  = (K_conv - 1) * elt;
            const void * conv_src =
                (const char *)cap.conv_input->data + commit_n * elt;
            cudaError_t ce = cudaMemcpy2DAsync(cache_.conv_state[il]->data, dpitch,
                                               conv_src, spitch,
                                               width, row_cnt,
                                               cudaMemcpyDeviceToDevice, stream);
            if (ce != cudaSuccess) {
                if (kFastRollbackDiag) {
                    std::fprintf(stderr, "rollback_to: cudaMemcpy2D conv layer=%d: %s\n",
                                 il, cudaGetErrorString(ce));
                }
                return false;
            }
        }
    }
    // SINGLE_REPLAY: the first rollback_idx + 1 transitions of every layer's
    // replay log, from the live state (still the verify's base) into the
    // spare or in place, in one launch on the backend stream. It reads only
    // the live SSM state and the logs, so it does not race the conv copies.
    if (plan.from_replay &&
        !ggml_backend_cuda_gdn_chain_commit(backend_, gdn_replay_layers_.data(),
                                            n_delta, replay_S_v, replay_H, q_len,
                                            rollback_idx + 1)) {
        if (kFastRollbackDiag) {
            std::fprintf(stderr, "rollback_to: replay commit launch failed\n");
        }
        return false;
    }
    error_sync_guard.active = false;
    if (meta_backend) {
        if (cache_.ssm_state.empty() ||
            !synchronize_meta_tensor_devices(cache_.ssm_state.front(), backend_)) {
            return false;
        }
    } else if (raw_be_stream) {
        if (!async_rollback_on_stream_) {
            ggml_backend_synchronize(backend_);
        }
    } else {
        cudaStreamSynchronize(stream);
        if (plan.from_replay) ggml_backend_synchronize(backend_);
    }
    if (plan.into_spare) {
        // The spares now hold the committed state and the live tensors P:
        // trade their storage, which leaves the parent's contents.
        gdn_commit::exchange_pairs(cache_.ssm_state, cache_.ssm_state_snap,
                                  cache_.ssm_state_swapped);
    }
    gdn_commit::finish_rollback(gdn_book_, plan);

    cache_.cur_pos = base_pos + commit_n;
    return true;
}

bool Qwen35DFlashTarget::rollback_to_specla(int base_pos, int commit_n) {
    const StepGraph & cur_sg = active_sg_ ? *active_sg_ : sg_;
    const int n_delta = (int)cur_sg.delta_captures.size();
    const int q_len = cache_.cur_pos - base_pos;
    if (n_delta == 0 || commit_n <= 0 || commit_n > q_len) return false;
    if (!cache_.ssm_state.empty() && is_meta_tensor(cache_.ssm_state.front())) {
        // Tensor-parallel meta backends are outside SpecLA's scope; fail so
        // the caller degrades to restore+replay (which stays correct: the
        // capture verify did not mutate state and replay runs writeback-on).
        return false;
    }

    // The just-computed verify wrote the bank opposite the one it consumed.
    // A chain acceptance is already compact and in path order, so rollback is
    // only a host-side bank rotation. The next verify applies these factors
    // inside its state-resident kernels.
    if (!cache_.factor_k_all || !cache_.factor_v_new_all ||
        !cache_.factor_g_ps_all || !cache_.conv_factor_all ||
        !cache_.factor_k_all_alt || !cache_.factor_v_new_all_alt ||
        !cache_.factor_g_ps_all_alt || !cache_.conv_factor_all_alt) {
        return false;
    }
    for (int il = 0; il < n_delta; il++) {
        const DeltaNetCapture & cap = cur_sg.delta_captures[il];
        if (!cap.factor_k || !cap.factor_v_new || !cap.factor_g_ps ||
            !cap.conv_input || commit_n > cap.factor_k->ne[2] ||
            commit_n > cap.conv_input->ne[1]) {
            std::fprintf(stderr, "rollback_to_specla: factor capture bad layer=%d\n", il);
            return false;
        }
    }

    if (!cur_sg.specla_hld) {
        // Fully factorized fallback: no next HLD kernel will consume the
        // pending factors, so commit the just-verified bank to durable state
        // (and its accepted conv window) immediately.
        std::vector<int32_t> idx((size_t)commit_n);
        for (int i = 0; i < commit_n; i++) idx[(size_t)i] = i;
        if (!specla_commit_accepted(cache_, backend_, idx.data(), commit_n)) {
            std::fprintf(stderr, "rollback_to_specla: factorized commit failed\n");
            return false;
        }
        cache_.cur_pos = base_pos + commit_n;
        return true;
    }

    SpeclaFactorBanks banks;
    banks.k[0]    = (float *)cache_.factor_k_all->data;
    banks.v[0]    = (float *)cache_.factor_v_new_all->data;
    banks.g[0]    = (float *)cache_.factor_g_ps_all->data;
    banks.conv[0] = (float *)cache_.conv_factor_all->data;
    banks.k[1]    = (float *)cache_.factor_k_all_alt->data;
    banks.v[1]    = (float *)cache_.factor_v_new_all_alt->data;
    banks.g[1]    = (float *)cache_.factor_g_ps_all_alt->data;
    banks.conv[1] = (float *)cache_.conv_factor_all_alt->data;

    int new_pending_bank = cache_.specla_pending_bank;
    if (!specla_rotate_pending_factors(
            banks, /*idx_dev=*/nullptr, cache_.specla_pending_bank,
            /*walked_sibling=*/false, commit_n,
            (int)cache_.factor_k_all->ne[0],
            (int)cache_.factor_v_new_all->ne[0],
            (int)cache_.factor_k_all->ne[1],
            n_delta, (int)cache_.conv_factor_all->ne[0],
            /*stream=*/nullptr, &new_pending_bank)) {
        std::fprintf(stderr, "rollback_to_specla: factor bank rotation failed\n");
        return false;
    }
    cache_.specla_pending_bank = new_pending_bank;
    cache_.specla_pending_count = commit_n;
    cache_.cur_pos = base_pos + commit_n;
    return true;
}

bool Qwen35DFlashTarget::finish_speculative_state() {
    gdn_drop_uncommitted("finish_speculative_state");
    gdn_commit::on_finish(gdn_book_);
    if (!specla_active() || cache_.specla_pending_count == 0) return true;
    if (!cache_.factor_k_all || !cache_.factor_v_new_all ||
        !cache_.factor_g_ps_all || !cache_.conv_factor_all ||
        !cache_.factor_k_all_alt || !cache_.factor_v_new_all_alt ||
        !cache_.factor_g_ps_all_alt || !cache_.conv_factor_all_alt ||
        !cache_.specla_state_ptrs || !cache_.specla_conv_state_ptrs) {
        return false;
    }

    SpeclaFactorBanks banks;
    banks.k[0]    = (float *)cache_.factor_k_all->data;
    banks.v[0]    = (float *)cache_.factor_v_new_all->data;
    banks.g[0]    = (float *)cache_.factor_g_ps_all->data;
    banks.conv[0] = (float *)cache_.conv_factor_all->data;
    banks.k[1]    = (float *)cache_.factor_k_all_alt->data;
    banks.v[1]    = (float *)cache_.factor_v_new_all_alt->data;
    banks.g[1]    = (float *)cache_.factor_g_ps_all_alt->data;
    banks.conv[1] = (float *)cache_.conv_factor_all_alt->data;

    const int n_delta = (int)cache_.ssm_state.size();
    const int conv_channels = (int)cache_.conv_factor_all->ne[0];
    if (!specla_flush_pending_factors(
            banks,
            (float * const *)cache_.specla_state_ptrs->data,
            (float * const *)cache_.specla_conv_state_ptrs->data,
            cache_.specla_pending_bank, cache_.specla_pending_count,
            (int)cache_.factor_k_all->ne[0],
            (int)cache_.factor_v_new_all->ne[0],
            (int)cache_.factor_k_all->ne[1],
            n_delta, conv_channels, w_.ssm_d_conv,
            /*stream=*/nullptr)) {
        return false;
    }
    cache_.specla_pending_count = 0;
    return true;
}

bool Qwen35DFlashTarget::is_eos(int token) const {
    return is_eos_tok(token, w_);
}

bool Qwen35DFlashTarget::embed_tokens(const int32_t * tokens, int n,
                                       float * out) const {
    return w_.embedder.embed(tokens, n, out);
}

bool Qwen35DFlashTarget::project_hidden_to_tokens(
        const float * hidden,
        int n_tokens,
        std::vector<int32_t> & tokens_out) {
    if (n_tokens <= 0) return false;

    if (!build_lm_head_projection_step(proj_sg_, w_, backend_, n_tokens)) {
        return false;
    }

    ggml_backend_tensor_set(proj_sg_.hidden_input, hidden, 0,
                            sizeof(float) * (size_t)n_tokens * w_.n_embd);

    auto st = ggml_backend_graph_compute(backend_, proj_sg_.gf);
    if (st != GGML_STATUS_SUCCESS) return false;

    // Read argmax results from GPU.
    tokens_out.resize(n_tokens);
    ggml_backend_tensor_get(proj_sg_.argmax_tokens, tokens_out.data(), 0,
                            sizeof(int32_t) * n_tokens);
    return true;
}

bool Qwen35DFlashTarget::project_hidden_to_logits(
        const float * hidden,
        int n_tokens,
        std::vector<float> & logits_out) {
    if (n_tokens <= 0 || !hidden) return false;

    if (!build_lm_head_projection_step(proj_sg_, w_, backend_, n_tokens,
                                       /*apply_out_norm=*/false,
                                       /*with_argmax=*/false)) {
        return false;
    }

    ggml_backend_tensor_set(proj_sg_.hidden_input, hidden, 0,
                            sizeof(float) * (size_t)n_tokens * (size_t)w_.n_embd);

    auto st = ggml_backend_graph_compute(backend_, proj_sg_.gf);
    if (st != GGML_STATUS_SUCCESS) return false;

    const size_t vocab = static_cast<size_t>(proj_sg_.logits->ne[0]);
    logits_out.resize(vocab * static_cast<size_t>(n_tokens));
    ggml_backend_tensor_get(proj_sg_.logits, logits_out.data(), 0,
                            sizeof(float) * logits_out.size());
    return true;
}

bool Qwen35DFlashTarget::project_hidden_to_topk(
        const float * hidden,
        int n_tokens,
        int K,
        float temperature,
        std::vector<float> & top_log_probs,
        std::vector<int32_t> & top_token_ids) {
    if (n_tokens <= 0 || K <= 0) return false;

    // Same projection graph as project_hidden_to_tokens — proj_sg_.logits is a
    // graph output (argmax depends on it), so it is computed and readable here.
    if (!build_lm_head_projection_step(proj_sg_, w_, backend_, n_tokens)) {
        return false;
    }
    ggml_backend_tensor_set(proj_sg_.hidden_input, hidden, 0,
                            sizeof(float) * (size_t)n_tokens * w_.n_embd);
    auto st = ggml_backend_graph_compute(backend_, proj_sg_.gf);
    if (st != GGML_STATUS_SUCCESS) return false;

    const int vocab = (int)proj_sg_.logits->ne[0];
    top_log_probs.assign((size_t)n_tokens * K, 0.0f);
    top_token_ids.assign((size_t)n_tokens * K, 0);

#ifdef LUCE_HAVE_DRAFT_TOPK
    // GPU path: top-K + logsumexp directly on the logits device buffer, skipping
    // the vocab×n_tokens D2H and the CPU heap extract. Falls back to the CPU path
    // on any failure. Escape hatch: LUCE_GPU_DRAFT_TOPK=0.
    static const bool kGpuDraftTopk = []() {
        const char * v = std::getenv("LUCE_GPU_DRAFT_TOPK");
        return v == nullptr || v[0] != '0';
    }();
    ggml_tensor * local_logits = proj_sg_.logits;
    if (is_meta_tensor(local_logits)) {
        local_logits = ggml_backend_meta_simple_tensor(local_logits, 0);
    }
    if (kGpuDraftTopk && local_logits) {
        void * stream = ggml_backend_cuda_enter_stream(backend_);
        if (!stream) ggml_backend_synchronize(backend_);
        if (geometric_extract_draft_topk_cuda(local_logits->data, n_tokens, vocab, K,
                                              top_log_probs.data(), top_token_ids.data(),
                                              temperature, stream)) {
            return true;
        }
    }
#endif

    std::vector<float> logits((size_t)vocab * n_tokens);
    ggml_backend_tensor_get(proj_sg_.logits, logits.data(), 0,
                            sizeof(float) * (size_t)vocab * n_tokens);
    extract_draft_topk(logits.data(), n_tokens, vocab, K,
                       top_log_probs.data(), top_token_ids.data(), temperature);
    return true;
}

int Qwen35DFlashTarget::mask_token_id() const {
    return w_.mask_token_id;
}

const std::vector<int> & Qwen35DFlashTarget::capture_layer_ids() const {
    return capture_ids_;
}

}  // namespace luce::common
