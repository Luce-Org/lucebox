// Vision tower for NemoChonk (Mistral/Pixtral multimodal projector).
//
// The mmproj GGUF published next to NemoChonk has clip.projector_type
// "pixtral": a 30-block ViT (hidden 2048, 16 heads, patch 14, RMS norm,
// SwiGLU, 2D RoPE) followed by a 2x2 patch merger (hidden 2048 -> 2048),
// a GELU projector MLP (2048 -> 3072 -> 3072) and [IMG_BREAK] row
// embeddings. One image becomes a grid of merged tokens in row-major order
// with one [IMG_BREAK] row between consecutive image rows; the text model
// reads the rows at [IMG]/[IMG_BREAK] prompt positions and [IMG_END] as a
// normal text token.
//
// Preprocessing runs on the request thread (CPU only); encoding runs the
// tower graph on the projector backend and is serialised with GPU work.
#pragma once

#include "../common/vision/image_decode.h"

#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace luce::vision {

struct PixtralVisionConfig {
    int layers = 0, dimension = 0, heads = 0, intermediate = 0;
    int patch_size = 0, merge = 0;
    int language_dimension = 0;
    // Preprocessing geometry, matching llama.cpp's Pixtral setup:
    //  - if clip.vision.preproc_image_size is present: longest-edge resize
    //    (floor before align), token cap 46x46 patches / merge^2;
    //  - otherwise the dynamic-size path with 8..1024 image tokens.
    int image_longest_edge = 0;
    int image_size = 0;
    int image_min_pixels = 0;
    int image_max_pixels = 0;
    bool floor_before_align = false;
    int min_image_tokens = 0;
    int max_image_tokens = 0;
    float epsilon = 1e-5f;
    float rope_theta = 10000.0f;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float deviation[3] = {0.5f, 0.5f, 0.5f};

    bool same_geometry(const PixtralVisionConfig & o) const {
        return layers == o.layers && dimension == o.dimension && heads == o.heads &&
               intermediate == o.intermediate && patch_size == o.patch_size &&
               merge == o.merge && language_dimension == o.language_dimension &&
               image_longest_edge == o.image_longest_edge &&
               image_min_pixels == o.image_min_pixels &&
               image_max_pixels == o.image_max_pixels &&
               floor_before_align == o.floor_before_align &&
               mean[0] == o.mean[0] && mean[1] == o.mean[1] && mean[2] == o.mean[2] &&
               deviation[0] == o.deviation[0] && deviation[1] == o.deviation[1] &&
               deviation[2] == o.deviation[2];
    }
};

// A resized, normalised image. `planar` is channel major ([3, height, width]).
struct PixtralPixels {
    int width = 0, height = 0;
    // Merged token grid (patch_size * merge cells).
    int grid_columns = 0, grid_rows = 0;
    std::vector<float> planar;

    // Rows the vision tower outputs: grid_columns * grid_rows patch rows plus
    // one [IMG_BREAK] row between consecutive grid rows.
    int image_tokens() const { return grid_columns * grid_rows + grid_rows - 1; }
    // Prompt tokens the image expands to, including the trailing [IMG_END].
    int prompt_tokens() const { return grid_columns * grid_rows + grid_rows; }
};

// Size the model resizes a width x height image to (multiples of
// patch_size * merge), preserving aspect ratio like llama.cpp's Pixtral
// preprocessor.
bool pixtral_vision_target_size(const PixtralVisionConfig & config, int width, int height,
                                int & out_width, int & out_height, std::string & error);

// Resizes (Pillow-compatible bicubic, as llama.cpp's mtmd pixtral) and
// normalises. CPU only.
bool pixtral_vision_preprocess(const PixtralVisionConfig & config, const DecodedRgb & image,
                               PixtralPixels & out, std::string & error);

class PixtralVisionTower {
public:
    PixtralVisionTower();
    ~PixtralVisionTower();
    PixtralVisionTower(const PixtralVisionTower &) = delete;
    PixtralVisionTower & operator=(const PixtralVisionTower &) = delete;

    // `backend` must outlive the tower. `language_dimension` is the text
    // model's hidden size; a projector built for another model is refused.
    bool load(const std::string & path, ggml_backend_t backend, int language_dimension,
              std::string & error);

    const PixtralVisionConfig & config() const;
    size_t weight_bytes() const;

    // Runs the tower. `rows` receives image_tokens() * language_dimension
    // floats in prompt order (patch rows with [IMG_BREAK] rows between them).
    // One caller at a time.
    bool encode(const PixtralPixels & pixels, std::vector<float> & rows, std::string & error);

    // Frees the graph scratch between requests; the weights stay loaded.
    void release_scratch();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace luce::vision
