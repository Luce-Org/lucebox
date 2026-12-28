#include "nemochonk_vision.h"

#include "../common/cuda_graph_overrides.h"
#include "../common/vision/image_resize.h"
#include "../common/vision/mmproj_file.h"

#include "ggml-alloc.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>

namespace luce::vision {

namespace {

constexpr const char * PROJECTOR_TYPE = "pixtral";
constexpr int DEFAULT_MAX_PATCHES = 46 * 46 * 4;
constexpr size_t GRAPH_NODES = 4096;

struct Block {
    ggml_tensor * ln1_w, * ln2_w;
    ggml_tensor * q_w, * k_w, * v_w, * out_w;
    ggml_tensor * gate_w, * up_w, * down_w;
};

struct ContextDeleter {
    void operator()(ggml_context * ctx) const { ggml_free(ctx); }
};

int round_by_factor(float x, int factor) {
    return (int) std::round(x / (float) factor) * factor;
}
int ceil_by_factor(float x, int factor) {
    return (int) std::ceil(x / (float) factor) * factor;
}
int floor_by_factor(float x, int factor) {
    return (int) std::floor(x / (float) factor) * factor;
}

// Mirrors mtmd-image.cpp's calc_size_preserved_ratio for the Pixtral
// dynamic-size and longest-edge preprocessors.
bool calc_size_preserved_ratio(int width, int height, int align,
                               int min_pixels, int max_pixels, int longest_edge,
                               int & out_width, int & out_height, std::string & error) {
    if (align <= 0 || width <= 0 || height <= 0) {
        error = "image has no pixels";
        return false;
    }
    int w_bar = 0, h_bar = 0;
    if (longest_edge > 0) {
        const float scale = std::min((float) longest_edge / width,
                                     (float) longest_edge / height);
        w_bar = ceil_by_factor(width * scale, align);
        h_bar = ceil_by_factor(height * scale, align);
    } else {
        w_bar = std::max(align, round_by_factor((float) width, align));
        h_bar = std::max(align, round_by_factor((float) height, align));
    }
    if (max_pixels > 0 && (int64_t) h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt(((double) height * (double) width) / (double) max_pixels);
        if (beta > 1.0) {
            h_bar = std::max(align, floor_by_factor((float) ((double) height / beta), align));
            w_bar = std::max(align, floor_by_factor((float) ((double) width / beta), align));
        }
    } else if (min_pixels > 0 && (int64_t) h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt((double) min_pixels / ((double) height * (double) width));
        if (beta > 1.0) {
            h_bar = ceil_by_factor((float) ((double) height * beta), align);
            w_bar = ceil_by_factor((float) ((double) width * beta), align);
        }
    }
    if (max_pixels > 0 && (int64_t) w_bar * h_bar > max_pixels) {
        const int short_edge = std::min(w_bar, h_bar);
        const int limited = std::max(align, max_pixels / short_edge / align * align);
        if (w_bar > h_bar) w_bar = limited;
        else h_bar = limited;
    }
    if (w_bar <= 0 || h_bar <= 0) {
        error = "image dimensions must be positive after resizing";
        return false;
    }
    out_width = w_bar;
    out_height = h_bar;
    return true;
}

ggml_tensor * rope_2d(ggml_context * ctx, ggml_tensor * cur,
                      ggml_tensor * pos_h, ggml_tensor * pos_w, float freq_base) {
    const int64_t head_dim = cur->ne[0];
    const int64_t half = head_dim / 2;
    // Reference llama.cpp build_rope_2d rotates the first half of each head
    // with the row positions at even frequency indices, and the second half
    // with the column positions at odd frequency indices. Engine ggml has no
    // rope offset, so rotate the two halves as views and concatenate them.
    ggml_tensor * first = ggml_view_4d(ctx, cur, half, cur->ne[1], cur->ne[2], cur->ne[3],
                                       cur->nb[1], cur->nb[2], cur->nb[3], 0);
    ggml_tensor * second = ggml_view_4d(ctx, cur, half, cur->ne[1], cur->ne[2], cur->ne[3],
                                        cur->nb[1], cur->nb[2], cur->nb[3],
                                        (size_t) half * ggml_type_size(cur->type));
    first = ggml_rope_ext(ctx, first, pos_h, nullptr, (int) half, GGML_ROPE_TYPE_NORMAL,
                          0, freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    const float freq_scale_odd = std::pow(freq_base, -2.0f / (float) head_dim);
    second = ggml_rope_ext(ctx, second, pos_w, nullptr, (int) half, GGML_ROPE_TYPE_NORMAL,
                           0, freq_base, freq_scale_odd, 0.0f, 1.0f, 0.0f, 0.0f);
    return ggml_concat(ctx, first, second, 0);
}

}  // namespace

bool pixtral_vision_target_size(const PixtralVisionConfig & config, int width, int height,
                                int & out_width, int & out_height, std::string & error) {
    const int align = config.patch_size * config.merge;
    if (config.image_longest_edge > 0) {
        int w = width, h = height;
        const double ratio = (double) std::max(w, h) / config.image_longest_edge;
        if (ratio > 1.0) {
            w = (int) std::floor(w / ratio);
            h = (int) std::floor(h / ratio);
            if (w <= 0 || h <= 0) {
                error = "image dimensions must be positive after resizing";
                return false;
            }
        }
        const int longest = std::min(config.image_longest_edge, std::max(w, h));
        return calc_size_preserved_ratio(w, h, align, config.image_min_pixels,
                                         config.image_max_pixels, longest,
                                         out_width, out_height, error);
    }
    return calc_size_preserved_ratio(width, height, align, config.image_min_pixels,
                                     config.image_max_pixels, 0,
                                     out_width, out_height, error);
}

bool pixtral_vision_preprocess(const PixtralVisionConfig & config, const DecodedRgb & image,
                               PixtralPixels & out, std::string & error) {
    int width = 0, height = 0;
    if (!pixtral_vision_target_size(config, (int) image.width, (int) image.height,
                                    width, height, error)) {
        return false;
    }
    std::vector<uint8_t> resized;
    if (width == (int) image.width && height == (int) image.height) {
        resized = image.pixels;
    } else if (config.image_longest_edge > 0) {
        // llama.cpp's longest-edge preprocessor pads nothing: direct resize.
        if (!resize_rgb_bicubic(image.pixels, (int) image.width, (int) image.height,
                                width, height, resized, error)) {
            return false;
        }
    } else {
        // Dynamic-size preprocessor keeps llama.cpp's default PAD_CEIL style:
        // aspect-preserving resize to fit inside the aligned canvas, then
        // center it on a black canvas.
        const float scale = std::min((float) width / (float) image.width,
                                     (float) height / (float) image.height);
        const int fit_w = std::min((int) std::ceil((float) image.width * scale), width);
        const int fit_h = std::min((int) std::ceil((float) image.height * scale), height);
        std::vector<uint8_t> content;
        if (fit_w == (int) image.width && fit_h == (int) image.height) {
            content = image.pixels;
        } else if (!resize_rgb_bicubic(image.pixels, (int) image.width, (int) image.height,
                                       fit_w, fit_h, content, error)) {
            return false;
        }
        resized.assign((size_t) width * (size_t) height * 3, 0);
        const int off_x = (width - fit_w) / 2;
        const int off_y = (height - fit_h) / 2;
        for (int y = 0; y < fit_h; ++y) {
            std::memcpy(resized.data() + ((size_t) (y + off_y) * width + off_x) * 3,
                        content.data() + (size_t) y * fit_w * 3,
                        (size_t) fit_w * 3);
        }
    }
    const int factor = config.patch_size * config.merge;
    out.width = width;
    out.height = height;
    out.grid_columns = width / factor;
    out.grid_rows = height / factor;
    const size_t plane = (size_t) width * (size_t) height;
    out.planar.resize(3 * plane);
    for (int channel = 0; channel < 3; ++channel) {
        float * dst = out.planar.data() + channel * plane;
        for (size_t i = 0; i < plane; ++i) {
            dst[i] = ((float) resized[3 * i + channel] / 255.0f - config.mean[channel]) /
                     config.deviation[channel];
        }
    }
    return true;
}

struct PixtralVisionTower::Impl {
    PixtralVisionConfig config;
    MmprojFile file;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t allocator = nullptr;
    std::vector<Block> blocks;
    ggml_tensor * patch_w = nullptr;
    ggml_tensor * pre_ln_w = nullptr, * post_ln_w = nullptr;
    ggml_tensor * mm_input_norm_w = nullptr;
    ggml_tensor * patch_merger_w = nullptr;
    ggml_tensor * mm_1_w = nullptr, * mm_2_w = nullptr;
    ggml_tensor * img_break = nullptr;

    ~Impl() {
        if (allocator) ggml_gallocr_free(allocator);
    }

    ggml_tensor * need(const std::string & name, std::initializer_list<int64_t> shape,
                       std::string & error) {
        ggml_tensor * t = file.tensor(name);
        bool ok = t != nullptr && shape.size() <= GGML_MAX_DIMS;
        int axis = 0;
        for (int64_t extent : shape) ok = ok && t->ne[axis++] == extent;
        for (; ok && axis < GGML_MAX_DIMS; ++axis) ok = ok && t->ne[axis] == 1;
        if (!ok && error.empty()) error = "projector tensor is missing or has the wrong shape: " + name;
        return ok ? t : nullptr;
    }

    bool read_config(int language_dimension, std::string & error) {
        uint32_t layers = 0, dimension = 0, heads = 0, intermediate = 0, patch = 0;
        uint32_t merge = 1, projection = 0, preproc_edge = 0, image_size = 0;
        std::vector<float> mean, deviation;
        if (!file.u32("clip.vision.block_count", layers) ||
            !file.u32("clip.vision.embedding_length", dimension) ||
            !file.u32("clip.vision.attention.head_count", heads) ||
            !file.u32("clip.vision.feed_forward_length", intermediate) ||
            !file.u32("clip.vision.patch_size", patch) ||
            !file.u32("clip.vision.projection_dim", projection) ||
            !file.f32("clip.vision.attention.layer_norm_epsilon", config.epsilon) ||
            !file.f32_array("clip.vision.image_mean", mean) || mean.size() != 3 ||
            !file.f32_array("clip.vision.image_std", deviation) || deviation.size() != 3) {
            error = "projector metadata is incomplete";
            return false;
        }
        file.u32("clip.vision.spatial_merge_size", merge);
        file.u32("clip.vision.preproc_image_size", preproc_edge);
        file.u32("clip.vision.image_size", image_size);
        if (layers == 0 || layers > 256 || heads == 0 || dimension == 0 || dimension > 16384 ||
            dimension % heads != 0 || (dimension / heads) % 4 != 0 || intermediate == 0 ||
            patch == 0 || patch > 64 || merge == 0 || merge > 8) {
            error = "projector geometry is not supported";
            return false;
        }
        if ((int) projection != language_dimension) {
            error = "projector was built for a model of width " + std::to_string(projection) +
                    ", this model is " + std::to_string(language_dimension);
            return false;
        }
        for (int i = 0; i < 3; ++i) {
            if (!(deviation[i] > 0.0f)) { error = "projector image_std must be positive"; return false; }
            config.mean[i] = mean[i];
            config.deviation[i] = deviation[i];
        }
        config.layers = (int) layers;
        config.dimension = (int) dimension;
        config.heads = (int) heads;
        config.intermediate = (int) intermediate;
        config.patch_size = (int) patch;
        config.merge = (int) merge;
        config.language_dimension = language_dimension;
        config.rope_theta = 10000.0f;
        if (preproc_edge > (uint32_t) std::numeric_limits<int>::max() ||
            image_size > (uint32_t) std::numeric_limits<int>::max()) {
            error = "Pixtral preprocessing image size is too large";
            return false;
        }
        config.image_size = (int) image_size;
        config.image_longest_edge = (int) preproc_edge;
        const int64_t patch_area = (int64_t) patch * patch * merge * merge;
        const int max_default_tokens = DEFAULT_MAX_PATCHES / ((int) merge * (int) merge);
        if (config.image_longest_edge > 0) {
            const int64_t merged_patch = (int64_t) patch * merge;
            const int64_t side = (config.image_longest_edge + merged_patch - 1) / merged_patch;
            if (side * merged_patch > std::sqrt((double) std::numeric_limits<int>::max())) {
                error = "Pixtral preprocessing image size is too large";
                return false;
            }
            config.floor_before_align = true;
            config.min_image_tokens = 0;
            config.max_image_tokens = (int) (side * side);
        } else {
            config.floor_before_align = false;
            config.min_image_tokens = 8;
            config.max_image_tokens = 1024;
        }
        if (config.max_image_tokens > max_default_tokens) {
            config.max_image_tokens = max_default_tokens;
        }
        if (config.min_image_tokens > config.max_image_tokens) {
            config.min_image_tokens = config.max_image_tokens;
        }
        config.image_min_pixels = (int) (config.min_image_tokens * patch_area);
        config.image_max_pixels = (int) (config.max_image_tokens * patch_area);
        return true;
    }

    bool bind_tensors(std::string & error) {
        const int64_t d = config.dimension, ff = config.intermediate, p = config.patch_size;
        const int64_t merged = d * config.merge * config.merge;
        patch_w = need("v.patch_embd.weight", {p, p, 3, d}, error);
        pre_ln_w = need("v.pre_ln.weight", {d}, error);
        post_ln_w = file.tensor("v.post_ln.weight");  // optional, as in llama.cpp
        if (post_ln_w && (post_ln_w->ne[0] != d || post_ln_w->ne[1] != 1 ||
                          post_ln_w->ne[2] != 1 || post_ln_w->ne[3] != 1)) {
            if (error.empty()) error = "projector tensor has the wrong shape: v.post_ln.weight";
            return false;
        }
        mm_input_norm_w = need("mm.input_norm.weight", {d}, error);
        patch_merger_w = file.tensor("mm.patch_merger.weight");
        if (!patch_merger_w || patch_merger_w->ne[0] != merged || patch_merger_w->ne[1] != d ||
            patch_merger_w->ne[2] != 1 || patch_merger_w->ne[3] != 1) {
            if (error.empty()) error = "projector tensor is missing or has the wrong shape: mm.patch_merger.weight";
            return false;
        }
        mm_1_w = file.tensor("mm.1.weight");
        mm_2_w = file.tensor("mm.2.weight");
        if (!mm_1_w || !mm_2_w || mm_1_w->ne[0] != d ||
            mm_1_w->ne[2] != 1 || mm_1_w->ne[3] != 1 ||
            mm_2_w->ne[0] != mm_1_w->ne[1] || mm_2_w->ne[1] != config.language_dimension ||
            mm_2_w->ne[2] != 1 || mm_2_w->ne[3] != 1) {
            if (error.empty()) error = "projector MLP tensors are missing or have the wrong shape";
            return false;
        }
        img_break = need("v.token_embd.img_break", {config.language_dimension}, error);
        blocks.resize(config.layers);
        for (int i = 0; i < config.layers; ++i) {
            const std::string prefix = "v.blk." + std::to_string(i) + ".";
            Block & b = blocks[i];
            b.ln1_w = need(prefix + "ln1.weight", {d}, error);
            b.ln2_w = need(prefix + "ln2.weight", {d}, error);
            b.q_w = need(prefix + "attn_q.weight", {d, d}, error);
            b.k_w = need(prefix + "attn_k.weight", {d, d}, error);
            b.v_w = need(prefix + "attn_v.weight", {d, d}, error);
            b.out_w = need(prefix + "attn_out.weight", {d, d}, error);
            b.gate_w = need(prefix + "ffn_gate.weight", {d, ff}, error);
            b.up_w = need(prefix + "ffn_up.weight", {d, ff}, error);
            b.down_w = need(prefix + "ffn_down.weight", {ff, d}, error);
        }
        return error.empty();
    }
};

PixtralVisionTower::PixtralVisionTower() : impl_(std::make_unique<Impl>()) {}
PixtralVisionTower::~PixtralVisionTower() = default;

const PixtralVisionConfig & PixtralVisionTower::config() const { return impl_->config; }
size_t PixtralVisionTower::weight_bytes() const { return impl_->file.weight_bytes(); }

bool PixtralVisionTower::load(const std::string & path, ggml_backend_t backend,
                              int language_dimension, std::string & error) {
    Impl & m = *impl_;
    if (!m.file.load(path, backend, error)) return false;
    if (m.file.projector_type() != PROJECTOR_TYPE) {
        error = "projector type '" + m.file.projector_type() + "' is not " + PROJECTOR_TYPE;
        return false;
    }
    m.backend = backend;
    return m.read_config(language_dimension, error) && m.bind_tensors(error);
}

bool PixtralVisionTower::encode(const PixtralPixels & pixels, std::vector<float> & rows,
                                std::string & error) {
    Impl & m = *impl_;
    const PixtralVisionConfig & c = m.config;
    const int patch = c.patch_size;
    const int columns = pixels.width / patch;   // patch columns
    const int lines = pixels.height / patch;    // patch rows
    const int64_t patches = (int64_t) columns * lines;
    const int64_t p_x = pixels.grid_columns;
    const int64_t p_y = pixels.grid_rows;
    const int64_t tokens = pixels.image_tokens();
    if (!m.backend || tokens <= 0 ||
        pixels.width % (patch * c.merge) != 0 || pixels.height % (patch * c.merge) != 0 ||
        columns != p_x * c.merge || lines != p_y * c.merge ||
        pixels.planar.size() != (size_t) 3 * pixels.width * pixels.height) {
        error = "image was not prepared for this projector";
        return false;
    }
    const int language_dim = c.language_dimension;
    const int d = c.dimension;
    const int head = d / c.heads;

    // Each ViT block adds ~34 tensors/nodes plus ~35 outside the loop; size
    // dynamically from the validated block count so deeper projectors (up to
    // 256 layers) never hit ggml's graph-node capacity assert.
    const size_t graph_nodes = std::max<size_t>(GRAPH_NODES, 128 + m.blocks.size() * 48);
    ggml_init_params params{ggml_tensor_overhead() * graph_nodes +
                                ggml_graph_overhead_custom(graph_nodes, false),
                            nullptr, /*no_alloc=*/true};
    std::unique_ptr<ggml_context, ContextDeleter> owner(ggml_init(params));
    ggml_context * ctx = owner.get();
    if (!ctx) { error = "vision graph context allocation failed"; return false; }
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, graph_nodes, false);

    ggml_tensor * image = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, pixels.width, pixels.height, 3, 1);
    ggml_tensor * pos_h = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, patches);
    ggml_tensor * pos_w = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, patches);
    ggml_set_input(image);
    ggml_set_input(pos_h);
    ggml_set_input(pos_w);

    // Patch embedding: [W,H,3] -> [n_embd, patches] in raster order.
    ggml_tensor * x = ggml_conv_2d(ctx, m.patch_w, image, patch, patch, 0, 0, 1, 1);
    x = ggml_reshape_3d(ctx, x, patches, d, 1);
    x = ggml_cont(ctx, ggml_transpose(ctx, x));

    // Pre-layernorm (RMS).
    x = ggml_mul(ctx, ggml_rms_norm(ctx, x, c.epsilon), m.pre_ln_w);

    const float attention_scale = 1.0f / std::sqrt((float) head);
    for (const Block & b : m.blocks) {
        ggml_tensor * cur = ggml_mul(ctx, ggml_rms_norm(ctx, x, c.epsilon), b.ln1_w);
        ggml_tensor * q = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, b.q_w, cur), head, c.heads, patches, 1);
        ggml_tensor * k = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, b.k_w, cur), head, c.heads, patches, 1);
        ggml_tensor * v = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, b.v_w, cur), head, c.heads, patches, 1);
        q = rope_2d(ctx, q, pos_h, pos_w, c.rope_theta);
        k = rope_2d(ctx, k, pos_h, pos_w, c.rope_theta);
        ggml_tensor * qf = ggml_permute(ctx, q, 0, 2, 1, 3);
        ggml_tensor * kf = ggml_permute(ctx, ggml_cast(ctx, k, GGML_TYPE_F16), 0, 2, 1, 3);
        ggml_tensor * vf = ggml_permute(ctx, ggml_cast(ctx, v, GGML_TYPE_F16), 0, 2, 1, 3);
        ggml_tensor * mixed = ggml_flash_attn_ext(ctx, qf, kf, vf, nullptr,
                                                  attention_scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(mixed, GGML_PREC_F32);
        cur = ggml_reshape_2d(ctx, mixed, d, patches);
        cur = ggml_mul_mat(ctx, b.out_w, cur);
        x = ggml_add(ctx, x, cur);

        cur = ggml_mul(ctx, ggml_rms_norm(ctx, x, c.epsilon), b.ln2_w);
        ggml_tensor * gate = ggml_mul_mat(ctx, b.gate_w, cur);
        ggml_tensor * up = ggml_mul_mat(ctx, b.up_w, cur);
        cur = ggml_swiglu_split(ctx, gate, up);
        cur = ggml_mul_mat(ctx, b.down_w, cur);
        x = ggml_add(ctx, x, cur);
    }

    // Post-layernorm (RMS, when the file has one) then merger's RMS norm.
    if (m.post_ln_w) x = ggml_mul(ctx, ggml_rms_norm(ctx, x, c.epsilon), m.post_ln_w);
    x = ggml_mul(ctx, ggml_rms_norm(ctx, x, c.epsilon), m.mm_input_norm_w);

    // 2x2 patch merge via im2col.
    x = ggml_reshape_3d(ctx, x, d, columns, lines);
    x = ggml_permute(ctx, x, 2, 0, 1, 3);  // [columns, lines, d]
    x = ggml_cont(ctx, x);
    ggml_tensor * kernel = ggml_view_3d(ctx, x, c.merge, c.merge, x->ne[2], 0, 0, 0);
    x = ggml_im2col(ctx, kernel, x, c.merge, c.merge, 0, 0, 1, 1, true, GGML_TYPE_F32);
    x = ggml_reshape_2d(ctx, x, x->ne[0], x->ne[1] * x->ne[2]);
    x = ggml_mul_mat(ctx, m.patch_merger_w, x);

    // Projector MLP (GELU).
    x = ggml_mul_mat(ctx, m.mm_1_w, x);
    x = ggml_gelu(ctx, x);
    x = ggml_mul_mat(ctx, m.mm_2_w, x);

    // Append one [IMG_BREAK] row after each image row, then drop the trailing
    // one (matching llama.cpp's pixtral graph).
    ggml_tensor * tmp = ggml_reshape_3d(ctx, x, language_dim, p_x, p_y);
    ggml_tensor * brk = m.img_break->type == GGML_TYPE_F32
        ? m.img_break
        : ggml_cast(ctx, m.img_break, GGML_TYPE_F32);
    ggml_tensor * tok = ggml_repeat_4d(ctx, brk, language_dim, 1, p_y, 1);
    tmp = ggml_concat(ctx, tmp, tok, 1);
    x = ggml_view_2d(ctx, tmp, language_dim, tokens,
                     ggml_row_size(tmp->type, language_dim), 0);
    ggml_set_output(x);
    ggml_build_forward_expand(graph, x);

    if (!m.allocator) m.allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m.backend));
    if (!m.allocator || !ggml_gallocr_alloc_graph(m.allocator, graph)) {
        error = "not enough device memory for the vision tower scratch";
        return false;
    }

    std::vector<int32_t> positions_h((size_t) patches), positions_w((size_t) patches);
    for (int i = 0; i < (int) patches; ++i) {
        positions_h[(size_t) i] = i / columns;
        positions_w[(size_t) i] = i % columns;
    }
    ggml_backend_tensor_set(image, pixels.planar.data(), 0, ggml_nbytes(image));
    ggml_backend_tensor_set(pos_h, positions_h.data(), 0, ggml_nbytes(pos_h));
    ggml_backend_tensor_set(pos_w, positions_w.data(), 0, ggml_nbytes(pos_w));

    {
        luce::common::ScopedCudaGraphOverrides graph_overrides(/*disable_graphs=*/true);
        if (ggml_backend_graph_compute(m.backend, graph) != GGML_STATUS_SUCCESS) {
            error = "vision tower compute failed";
            return false;
        }
    }
    rows.resize((size_t) tokens * language_dim);
    ggml_backend_tensor_get(x, rows.data(), 0, ggml_nbytes(x));
    return true;
}

void PixtralVisionTower::release_scratch() {
    if (impl_->allocator) {
        ggml_gallocr_free(impl_->allocator);
        impl_->allocator = nullptr;
    }
}

}  // namespace luce::vision
