// Per-sequence M-RoPE position state for Qwen4Exp multimodal prompts and
// post-image decode/verify/MTP/QSA steps. Pure CPU logic over Qwen35RopePositions
// so it can be shared by single-slot and batched paths and unit-tested without a GPU.
#pragma once

#include "qwen35/qwen35_image_prompt.h"

#include <cstdint>

namespace luce::common {

// Rotary coordinate state of one Qwen4Exp sequence.
//
// For text-only sequences (`prompt.temporal.empty()` and `delta == 0`), logical
// token index `p` maps to `(p, p, p, 0)`, matching 1D RoPE identically.
//
// For multimodal prompts:
// - Logical tokens `[0, prompt_tokens)` use the 3D `(temporal, height, width, 0)`
//   coordinates from `qwen35_image_rope_positions()`.
// - Generated tokens at logical position `p >= prompt_tokens` advance all three
//   axes together at `p + delta`, where `delta = prompt.next - prompt_tokens`.
//
// KV row indices and QSA cell/block selection ALWAYS use logical token indices
// `p`, never M-RoPE positions; only RoPE angle computation reads this struct.
struct Qwen4ExpRopeState {
    Qwen35RopePositions prompt;
    int delta = 0;
    int first_image_begin = -1;

    bool has_images() const {
        return !prompt.temporal.empty();
    }

    bool active() const {
        return !prompt.temporal.empty() || delta != 0;
    }

    void clear() {
        prompt.temporal.clear();
        prompt.height.clear();
        prompt.width.clear();
        prompt.next = 0;
        delta = 0;
        first_image_begin = -1;
    }

    void set_prompt(const Qwen35RopePositions & positions, int image_begin) {
        prompt = positions;
        const int prompt_tokens = static_cast<int>(prompt.temporal.size());
        delta = prompt.next - prompt_tokens;
        first_image_begin = image_begin;
    }

    // Fill `[4 * count]` in axis-major layout [T..., H..., W..., 0...] for
    // logical token indices `[first, first + count)`.
    void fill_range(int32_t * out, int first, int count) const {
        if (count <= 0) return;
        const int prompt_tokens = static_cast<int>(prompt.temporal.size());
        if (prompt_tokens == 0 && delta == 0) {
            for (int i = 0; i < count; ++i) {
                const int32_t p = first + i;
                out[i]             = p;
                out[count + i]     = p;
                out[2 * count + i] = p;
                out[3 * count + i] = 0;
            }
            return;
        }
        if (first >= 0 && first + count <= prompt_tokens) {
            prompt.fill(out, first, count);
            return;
        }
        for (int i = 0; i < count; ++i) {
            const int idx = first + i;
            if (idx >= 0 && idx < prompt_tokens) {
                out[i]             = prompt.temporal[static_cast<size_t>(idx)];
                out[count + i]     = prompt.height[static_cast<size_t>(idx)];
                out[2 * count + i] = prompt.width[static_cast<size_t>(idx)];
            } else {
                const int32_t p = idx + delta;
                out[i]             = p;
                out[count + i]     = p;
                out[2 * count + i] = p;
            }
            out[3 * count + i] = 0;
        }
    }

    // Fill `[T, H, W, 0]` for a single logical token `pos`.
    void fill_one(int32_t * out4, int pos) const {
        const int prompt_tokens = static_cast<int>(prompt.temporal.size());
        if (pos >= 0 && pos < prompt_tokens) {
            out4[0] = prompt.temporal[static_cast<size_t>(pos)];
            out4[1] = prompt.height[static_cast<size_t>(pos)];
            out4[2] = prompt.width[static_cast<size_t>(pos)];
            out4[3] = 0;
        } else {
            const int32_t p = pos + delta;
            out4[0] = p;
            out4[1] = p;
            out4[2] = p;
            out4[3] = 0;
        }
    }

    // Fill `[4 * count]` axis-major M-RoPE positions for QSA pooled blocks
    // `[first_block, first_block + count)`, where block `b` is M-RoPE'd at its
    // first logical token `b * ratio`.
    void fill_qsa_blocks(int32_t * out, int first_block, int count, int ratio) const {
        if (count <= 0) return;
        const int prompt_tokens = static_cast<int>(prompt.temporal.size());
        for (int i = 0; i < count; ++i) {
            const int pos = (first_block + i) * ratio;
            if (pos >= 0 && pos < prompt_tokens) {
                out[i]             = prompt.temporal[static_cast<size_t>(pos)];
                out[count + i]     = prompt.height[static_cast<size_t>(pos)];
                out[2 * count + i] = prompt.width[static_cast<size_t>(pos)];
            } else {
                const int32_t p = pos + delta;
                out[i]             = p;
                out[count + i]     = p;
                out[2 * count + i] = p;
            }
            out[3 * count + i] = 0;
        }
    }
};

}  // namespace luce::common
