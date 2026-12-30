#pragma once

#include "inkling2_2dsd_executor.h"

namespace luce::common {

// Coda storage is reused by the next advance. Save the certified distribution
// now only if independent of history. Penalties and grammars need the live
// committed history at verify, so retain their full logits.
inline void inkling2_capture_target(const Inkling2TwoDSDAdvanceSampleOut & batch, int row,
                                    const SamplerCfg & cfg, Inkling2TwoDSDDepthRSample & out) {
    out.probs.clear();
    out.logits.clear();
    const int vocab = batch.n_vocab;
    if (row < 0 || vocab <= 0) return;
    if (!cfg.seeded() && (size_t) row < batch.top_cands.size() / kInkling2TopCandsRow &&
        inkling2_top_cands_sample_distribution(
            batch.top_cands.data() + (size_t) row * kInkling2TopCandsRow,
            vocab, cfg, out.probs)) return;
    const auto * logits = batch.logits_dev;
    if (!logits || logits->type != GGML_TYPE_F32 || logits->ne[0] != vocab || row >= logits->ne[1]) return;
    out.logits.resize(vocab);
    ggml_backend_tensor_get(logits, out.logits.data(), (size_t) row * logits->nb[1], vocab * sizeof(float));
}

inline int32_t inkling2_sample_target(const Inkling2TwoDSDDepthRSample & payload, int vocab,
                                      const SamplerCfg & cfg, const std::vector<int32_t> & history,
                                      std::mt19937_64 & rng) {
    if (!payload.probs.empty()) {
        return sampler_draw(payload.probs, std::uniform_real_distribution<double>()(rng));
    }
    if (vocab <= 0 || payload.logits.size() != (size_t) vocab) return -1;
    return sample_logits(payload.logits.data(), vocab, cfg, history, rng);
}

} // namespace luce::common
