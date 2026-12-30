// MuseGlimmerDFlashTarget — DFlashTarget adapter for Muse Glimmer 1.5.

#include "muse_glimmer_dflash_target.h"
#include "common/cuda_graph_overrides.h"
#include "luce.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace luce::common {

MuseGlimmerDFlashTarget::MuseGlimmerDFlashTarget(
        MuseGlimmerBackend & owner,
        ggml_backend_t backend)
    : owner_(owner), backend_(backend),
      w_(owner.weights()), cache_(owner.cache_ref()),
      mask_token_(owner.draft_mask_token()) {
    const std::vector<int> & dw_ids = owner.draft_capture_ids();
    if (!cache_.capture_layer_ids.empty()) {
        capture_ids_ = cache_.capture_layer_ids;
    } else if (!dw_ids.empty()) {
        capture_ids_ = dw_ids;
    } else {
        // Fallback: evenly spaced (legacy path).
        const int N = std::max(1, owner.draft_n_target_layers());
        capture_ids_.resize(N);
        const int step = std::max(1, (w_.n_layer - 2) / std::max(1, N - 1));
        for (int k = 0; k < N; k++) capture_ids_[k] = 1 + k * step;
    }
}

MuseGlimmerDFlashTarget::~MuseGlimmerDFlashTarget() {
    free_muse_glimmer_snapshot(verify_snap_);
}

bool MuseGlimmerDFlashTarget::verify_batch(
        const std::vector<int32_t> & tokens,
        int base_pos,
        int & last_tok,
        std::vector<int32_t> * all_argmax,
        bool capture_ssm_intermediates) {
    (void)capture_ssm_intermediates; // pure attention, no SSM state
    const int n_tokens = (int)tokens.size();
    if (n_tokens <= 0) return false;

    const int hidden = w_.n_embd;
    std::vector<float> embed((size_t)n_tokens * hidden);
    if (!embed_tokens(tokens.data(), n_tokens, embed.data())) {
        std::fprintf(stderr, "[muse-glimmer] verify embed failed\n");
        return false;
    }

    std::vector<float> last_dummy;
    std::vector<int32_t> argmax;
    if (!owner_.do_step(embed.data(), n_tokens, base_pos, last_dummy,
                        base_pos, nullptr, &argmax)) {
        return false;
    }

    const int vocab = w_.n_vocab; (void)vocab;
    last_tok = argmax[n_tokens - 1];
    if (all_argmax) *all_argmax = std::move(argmax);
    return true;
}

void MuseGlimmerDFlashTarget::copy_kv_prefix(const ggml_tensor * src,
                                             ggml_tensor * dst, int rows) {
    if (rows <= 0) return;
    if (rows >= (int)src->ne[1] || !verify_snap_.ctx) {
        ggml_backend_tensor_copy(src, dst);
        return;
    }
    // Position-major [row_dim, max_ctx]: a view over the first `rows`
    // columns shares the source strides, so the copy covers only the prefix.
    ggml_tensor * src_view = ggml_view_2d(verify_snap_.ctx, const_cast<ggml_tensor *>(src), src->ne[0], rows, src->nb[1], 0);
    ggml_tensor * dst_view = ggml_view_2d(verify_snap_.ctx, dst, dst->ne[0], rows, dst->nb[1], 0);
    ggml_backend_tensor_copy(src_view, dst_view);
}

bool MuseGlimmerDFlashTarget::snapshot_kv() {
    verify_snap_.cur_pos = cache_.cur_pos;
    if (verify_snap_.k_snap.empty()) {
        ggml_init_params ip{};
        ip.mem_size = ggml_tensor_overhead() * (size_t)(w_.n_layer * 2 + 4) + 4096;
        ip.no_alloc = true;
        verify_snap_.ctx = ggml_init(ip);
        if (!verify_snap_.ctx) return false;
        verify_snap_.k_snap.resize(w_.n_layer, nullptr);
        verify_snap_.v_snap.resize(w_.n_layer, nullptr);
        for (int il = 0; il < w_.n_layer; ++il) {
            if (cache_.k[il]) {
                verify_snap_.k_snap[il] = ggml_dup_tensor(verify_snap_.ctx, cache_.k[il]);
                verify_snap_.v_snap[il] = ggml_dup_tensor(verify_snap_.ctx, cache_.v[il]);
            }
        }
        verify_snap_.buf = ggml_backend_alloc_ctx_tensors(verify_snap_.ctx, backend_);
        if (!verify_snap_.buf) {
            // Leave no populated-but-unallocated tensors behind: the next
            // snapshot_kv() would skip initialization and copy into them.
            free_muse_glimmer_snapshot(verify_snap_);
            return false;
        }
    }
    // Copy only the live prefix (first cur_pos rows, position-major): the
    // snapshot is restored to exactly this length, and copying the full
    // max_ctx allocation every speculative step wastes bandwidth.
    for (int il = 0; il < w_.n_layer; ++il) {
        if (cache_.k[il] && verify_snap_.k_snap[il]) {
            const int rows = std::min(cache_.cur_pos, (int)cache_.k[il]->ne[1]);
            copy_kv_prefix(cache_.k[il], verify_snap_.k_snap[il], rows);
            copy_kv_prefix(cache_.v[il], verify_snap_.v_snap[il], rows);
        }
    }
    return true;
}

bool MuseGlimmerDFlashTarget::restore_kv() {
    if (verify_snap_.k_snap.empty()) return false;
    for (int il = 0; il < w_.n_layer; ++il) {
        if (cache_.k[il] && verify_snap_.k_snap[il]) {
            const int rows = std::min(verify_snap_.cur_pos, (int)cache_.k[il]->ne[1]);
            copy_kv_prefix(verify_snap_.k_snap[il], cache_.k[il], rows);
            copy_kv_prefix(verify_snap_.v_snap[il], cache_.v[il], rows);
        }
    }
    cache_.cur_pos = verify_snap_.cur_pos;
    return true;
}

bool MuseGlimmerDFlashTarget::is_eos(int token) const {
    return token == w_.eos_id || token == w_.eot_id;
}

bool MuseGlimmerDFlashTarget::embed_tokens(const int32_t * tokens, int n,
                                           float * out) const {
    // Muse Glimmer embeddings are used raw (output_multiplier lives on the
    // logit side); CpuEmbedder dequantizes the q4_K table on CPU.
    return w_.embedder.embed(tokens, n, out);
}

bool MuseGlimmerDFlashTarget::project_hidden_to_tokens(
        const float * hidden,
        int n_tokens,
        std::vector<int32_t> & tokens_out) {
    // lm_head → per-column argmax. The final-logit
    // scale and tanh softcap are monotonic, so argmax is unchanged.
    tokens_out.assign((size_t)n_tokens, 0);

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 64 * 1024;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;

    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w_.n_embd, n_tokens);
    ggml_set_input(inp);
    // The DFlash drafter already applies its own final RMSNorm; project the
    // draft hidden states straight through the target's lm_head.
    ggml_tensor * logits = ggml_mul_mat(ctx, w_.output, inp);

    ggml_tensor * ids = ggml_argmax(ctx, logits);
    ggml_set_output(ids);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ids);

    ggml_gallocr_t galloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend_));
    bool ok = false;
    if (ggml_gallocr_alloc_graph(galloc, gf)) {
        ggml_backend_tensor_set(inp, hidden, 0,
                                sizeof(float) * (size_t)n_tokens * w_.n_embd);
        {
            ScopedCudaGraphOverrides graph_scope(/*disable_graphs=*/true);
            ok = ggml_backend_graph_compute(backend_, gf) == GGML_STATUS_SUCCESS;
        }
        if (ok) {
            std::vector<int32_t> tmp((size_t)n_tokens);
            ggml_backend_tensor_get(ids, tmp.data(), 0, sizeof(int32_t) * tmp.size());
            tokens_out = std::move(tmp);
        }
    }
    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return ok;
}

bool MuseGlimmerDFlashTarget::project_hidden_to_topk(
        const float * hidden,
        int n_tokens,
        int K,
        float temperature,
        std::vector<float> & top_log_probs,
        std::vector<int32_t> & top_token_ids) {
    // Raw full logits through the target lm_head (no logit scale or softcap),
    // then log-softmax with temperature and per-row top-K on
    // the host. Used by the DFlash2 candidate selector.
    const int vocab = w_.n_vocab;
    top_log_probs.assign((size_t)n_tokens * K, 0.0f);
    top_token_ids.assign((size_t)n_tokens * K, 0);

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 64 * 1024;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;

    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w_.n_embd, n_tokens);
    ggml_set_input(inp);
    // Draft hidden states are already final-RMSNorm'd by the drafter; skip
    // the target's out_norm (applying it twice destroys the candidate logits).
    // Raw target lm_head logits by default (A/B measured on R9700: 51.4% vs 28.9%).
    // Opt into target logit_scale + softcap with LUCE_MUSE_SELECTOR_SCALED_LOGITS=1.
    ggml_tensor * logits = ggml_mul_mat(ctx, w_.output, inp);
    if (std::getenv("LUCE_MUSE_SELECTOR_SCALED_LOGITS")) {
        if (w_.logit_scale != 1.0f) {
            logits = ggml_scale(ctx, logits, w_.logit_scale);
        }
        if (w_.softcap > 0.0f) {
            logits = ggml_scale(ctx, logits, 1.0f / w_.softcap);
            logits = ggml_tanh(ctx, logits);
            logits = ggml_scale(ctx, logits, w_.softcap);
        }
    }
    ggml_set_output(logits);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, logits);

    ggml_gallocr_t galloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend_));
    bool ok = false;
    std::vector<float> all;
    if (ggml_gallocr_alloc_graph(galloc, gf)) {
        ggml_backend_tensor_set(inp, hidden, 0,
                                sizeof(float) * (size_t)n_tokens * w_.n_embd);
        {
            ScopedCudaGraphOverrides graph_scope(/*disable_graphs=*/true);
            ok = ggml_backend_graph_compute(backend_, gf) == GGML_STATUS_SUCCESS;
        }
        if (ok) {
            all.resize((size_t)n_tokens * vocab);
            ggml_backend_tensor_get(logits, all.data(), 0, sizeof(float) * all.size());
        }
    }
    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    if (!ok) return false;

    const float inv_temp = 1.0f / (temperature > 0.0f ? temperature : 1.0f);
    for (int r = 0; r < n_tokens; ++r) {
        const float * row = all.data() + (size_t)r * vocab;
        float mx = -INFINITY;
        for (int j = 0; j < vocab; ++j) {
            const float v = row[j] * inv_temp;
            if (v > mx) mx = v;
        }
        double denom = 0.0;
        for (int j = 0; j < vocab; ++j) denom += std::exp((double)(row[j] * inv_temp - mx));
        const float log_denom = (float)(mx + std::log(denom));

        // Top-K by logit (log-softmax is monotonic in the logit).
        std::vector<int> idx(vocab);
        for (int j = 0; j < vocab; ++j) idx[j] = j;
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                          [&](int a, int b) { return row[a] > row[b]; });
        for (int k = 0; k < K; ++k) {
            const int id = idx[k];
            top_token_ids[(size_t)r * K + k] = id;
            top_log_probs[(size_t)r * K + k] = row[id] * inv_temp - log_denom;
        }
    }
    return true;
}

}  // namespace luce::common