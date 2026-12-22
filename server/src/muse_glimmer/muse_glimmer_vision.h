// Vision tower for Muse Glimmer 1.5 (Meta multimodal projector).
//
// The mmproj GGUF published next to Muse Glimmer 1.5 has
// clip.vision.projector_type "muse-glimmer-1.5" (or "muse-glimmer"):
// a 50-block ViT (hidden 1536, 16 heads, head_dim 96, patch 14, LayerNorm,
// exact GELU, 2D RoPE, sparse 32x32 window attention with global attention
// every 4th and the last layer) followed by 2x2 pixel-shuffle downsampling
// (6144) and a 3-layer exact-GELU projector MLP (6144 -> 4096 -> 4096 -> 6656).
//
// Preprocessing runs on the request thread (CPU only); encoding runs the
// tower graph on the projector backend and is serialised with GPU work.
#pragma once

#include "../common/vision/image_decode.h"

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace luce::vision {

struct MuseGlimmerVisionConfig {
    int layers = 0, dimension = 0, heads = 0, intermediate = 0;
    int patch_size = 0, merge = 2, sparse_factor = 4;
    int language_dimension = 0;
    int image_size = 896;
    int min_image_tokens = 1;
    int max_image_tokens = 1024;  // default 32 * 32, matching llama.cpp-nemo
    float epsilon = 1e-5f;
    float rope_theta = 10000.0f;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float deviation[3] = {0.5f, 0.5f, 0.5f};

    bool same_geometry(const MuseGlimmerVisionConfig & o) const {
        return layers == o.layers && dimension == o.dimension && heads == o.heads &&
               intermediate == o.intermediate && patch_size == o.patch_size &&
               merge == o.merge && sparse_factor == o.sparse_factor &&
               language_dimension == o.language_dimension &&
               image_size == o.image_size &&
               min_image_tokens == o.min_image_tokens &&
               max_image_tokens == o.max_image_tokens &&
               epsilon == o.epsilon && rope_theta == o.rope_theta &&
               mean[0] == o.mean[0] && mean[1] == o.mean[1] && mean[2] == o.mean[2] &&
               deviation[0] == o.deviation[0] && deviation[1] == o.deviation[1] &&
               deviation[2] == o.deviation[2];
    }
};

// A resized, normalised image. `planar` is channel major ([3, height, width]).
struct MuseGlimmerPixels {
    int width = 0, height = 0;
    // Merged token grid (patch_size * merge cells).
    int grid_columns = 0, grid_rows = 0;
    std::vector<float> planar;

    int image_tokens() const { return grid_columns * grid_rows; }
};

// Replicates llama.cpp-nemo's muse_glimmer_grid_size() (transformers'
// get_aspect_ratio_preserving_size): returns multiples of patch_size * merge
// with at most max_image_tokens merged tokens.
bool muse_glimmer_vision_target_size(const MuseGlimmerVisionConfig & config,
                                     int width, int height,
                                     int & out_width, int & out_height,
                                     std::string & error);

// Stretches directly (Lanczos-3, no padding) to the target size and normalises.
// CPU only.
bool muse_glimmer_vision_preprocess(const MuseGlimmerVisionConfig & config,
                                    const DecodedRgb & image,
                                    MuseGlimmerPixels & out,
                                    std::string & error);

class MuseGlimmerVisionTower {
public:
    MuseGlimmerVisionTower();
    ~MuseGlimmerVisionTower();
    MuseGlimmerVisionTower(const MuseGlimmerVisionTower &) = delete;
    MuseGlimmerVisionTower & operator=(const MuseGlimmerVisionTower &) = delete;

    // `backend` must outlive the tower. `language_dimension` is the text
    // model's hidden size; a projector built for another model is refused.
    bool load(const std::string & path, ggml_backend_t backend, int language_dimension,
              std::string & error, bool force_f32_matmul = true);

    const MuseGlimmerVisionConfig & config() const;
    bool force_f32_matmul() const;
    size_t weight_bytes() const;

    // Runs the tower. `rows` receives image_tokens() * language_dimension
    // floats in row-major merged patch order. One caller at a time.
    bool encode(const MuseGlimmerPixels & pixels, std::vector<float> & rows,
                std::string & error);

    // Frees the graph scratch between requests; the weights stay loaded.
    void release_scratch();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace luce::vision
