#include "muse_glimmer_vision.h"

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

constexpr int DEFAULT_MERGE = 2;
constexpr int DEFAULT_SPARSE_FACTOR = 4;
constexpr int DEFAULT_MAX_IMAGE_TOKENS = 32 * 32;  // 1024
constexpr int LIMIT_MAX_IMAGE_TOKENS = 4096;
constexpr int DEFAULT_IMAGE_SIZE = 896;
constexpr size_t GRAPH_NODES = 4096;

struct Block {
    ggml_tensor * ln1_w = nullptr, * ln1_b = nullptr;
    ggml_tensor * ln2_w = nullptr, * ln2_b = nullptr;
    ggml_tensor * q_w = nullptr, * q_b = nullptr;
    ggml_tensor * k_w = nullptr, * k_b = nullptr;
    ggml_tensor * v_w = nullptr, * v_b = nullptr;
    ggml_tensor * out_w = nullptr, * out_b = nullptr;
    ggml_tensor * up_w = nullptr, * up_b = nullptr;
    ggml_tensor * down_w = nullptr, * down_b = nullptr;
};

struct ContextDeleter {
    void operator()(ggml_context * ctx) const { ggml_free(ctx); }
};

bool is_supported_projector_type(const std::string & t) {
    return t == "muse-glimmer" || t == "muse-glimmer-1.5";
}

ggml_tensor * layer_norm(ggml_context * ctx, ggml_tensor * x,
                         ggml_tensor * w, ggml_tensor * b, float eps) {
    ggml_tensor * cur = ggml_norm(ctx, x, eps);
    if (w) cur = ggml_mul(ctx, cur, w);
    if (b) cur = ggml_add(ctx, cur, b);
    return cur;
}

ggml_tensor * linear(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b,
                     ggml_tensor * x, bool force_f32) {
    ggml_tensor * cur = ggml_mul_mat(ctx, w, x);
    if (force_f32) ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
    if (b) cur = ggml_add(ctx, cur, b);
    return cur;
}

// 2D RoPE with interleave_freq = false: first half uses pos_w, second half
// uses pos_h, both with frequency scale 1.0. Engine ggml has no
// ggml_rope_set_offset, so rotate the two halves as views and concatenate.
ggml_tensor * rope_2d_muse(ggml_context * ctx, ggml_tensor * cur,
                           ggml_tensor * pos_w, ggml_tensor * pos_h,
                           float freq_base) {
    const int64_t head_dim = cur->ne[0];
    const int64_t half = head_dim / 2;
    ggml_tensor * first = ggml_view_4d(ctx, cur, half, cur->ne[1], cur->ne[2], cur->ne[3],
                                       cur->nb[1], cur->nb[2], cur->nb[3], 0);
    ggml_tensor * second = ggml_view_4d(ctx, cur, half, cur->ne[1], cur->ne[2], cur->ne[3],
                                        cur->nb[1], cur->nb[2], cur->nb[3],
                                        (size_t) half * ggml_type_size(cur->type));
    first = ggml_rope_ext(ctx, first, pos_w, nullptr, (int) half, GGML_ROPE_TYPE_NORMAL,
                          0, freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    second = ggml_rope_ext(ctx, second, pos_h, nullptr, (int) half, GGML_ROPE_TYPE_NORMAL,
                           0, freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    return ggml_concat(ctx, first, second, 0);
}

}  // namespace

bool muse_glimmer_vision_target_size(const MuseGlimmerVisionConfig & config,
                                     int width, int height,
                                     int & out_width, int & out_height,
                                     std::string & error) {
    error.clear();
    const int patch_hw = config.patch_size * config.merge;
    const int max_tokens = config.max_image_tokens;
    if (width <= 0 || height <= 0 || config.patch_size <= 0 || config.merge <= 0 ||
        patch_hw <= 0 || max_tokens <= 0) {
        error = "invalid image or projector geometry";
        return false;
    }

    double i_nph = (double) height / (double) patch_hw;
    double i_npw = (double) width / (double) patch_hw;
    const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
    if (i_nph * i_npw > (double) max_tokens) {
        i_nph = std::sqrt((double) max_tokens / ratio);
        i_npw = i_nph * ratio;
    }
    const int hs[2] = { (int) std::floor(i_nph), (int) std::ceil(i_nph) };
    const int ws[2] = { (int) std::floor(i_npw), (int) std::ceil(i_npw) };
    const double target_ar = (double) height / (double) width;
    int best_nph = -1;
    int best_npw = -1;
    double best_d = 0.0;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const int nph = hs[a];
            const int npw = ws[b];
            if (nph < 1 || npw < 1 || (int64_t) nph * npw > max_tokens) {
                continue;
            }
            const double d = std::fabs((double) nph / (double) npw - target_ar);
            const int64_t n_tokens = (int64_t) nph * npw;
            const int64_t best_n_tokens = (int64_t) best_nph * best_npw;
            if (best_nph < 0 || d < best_d || (d == best_d && n_tokens > best_n_tokens)) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    }
    if (best_nph < 0) {
        // No rounded grid fit the cap (an extreme aspect ratio where one
        // dimension rounded to zero before clamping). Pick a feasible grid
        // under max_tokens instead of rounding both dimensions independently.
        best_nph = std::max(1, std::min(max_tokens, (int) std::lround(i_nph)));
        const int max_npw = std::max(1, max_tokens / best_nph);
        best_npw = std::max(1, std::min(max_npw, (int) std::lround(i_npw)));
    }
    out_width = best_npw * patch_hw;
    out_height = best_nph * patch_hw;
    return out_width > 0 && out_height > 0;
}

bool muse_glimmer_vision_preprocess(const MuseGlimmerVisionConfig & config,
                                    const DecodedRgb & image,
                                    MuseGlimmerPixels & out,
                                    std::string & error) {
    int width = 0, height = 0;
    if (!muse_glimmer_vision_target_size(config, (int) image.width, (int) image.height,
                                         width, height, error)) {
        return false;
    }
    std::vector<uint8_t> resized;
    if (width == (int) image.width && height == (int) image.height) {
        resized = image.pixels;
    } else if (!resize_rgb_lanczos(image.pixels, (int) image.width, (int) image.height,
                                   width, height, resized, error)) {
        return false;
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

struct MuseGlimmerVisionTower::Impl {
    MuseGlimmerVisionConfig config;
    MmprojFile file;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t allocator = nullptr;
    bool force_f32_matmul = true;
    std::vector<Block> blocks;
    ggml_tensor * patch_w = nullptr;
    ggml_tensor * pos_embd = nullptr;
    int pos_grid = 0;
    ggml_tensor * pre_ln_w = nullptr, * pre_ln_b = nullptr;
    ggml_tensor * post_ln_w = nullptr, * post_ln_b = nullptr;
    ggml_tensor * mm_0_w = nullptr, * mm_1_w = nullptr, * mm_2_w = nullptr;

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
        if (!ok && error.empty()) {
            error = "projector tensor is missing or has the wrong shape: " + name;
        }
        return ok ? t : nullptr;
    }

    ggml_tensor * optional(const std::string & name, std::initializer_list<int64_t> shape,
                           std::string & error) {
        ggml_tensor * t = file.tensor(name);
        if (!t) return nullptr;
        bool ok = shape.size() <= GGML_MAX_DIMS;
        int axis = 0;
        for (int64_t extent : shape) ok = ok && t->ne[axis++] == extent;
        for (; ok && axis < GGML_MAX_DIMS; ++axis) ok = ok && t->ne[axis] == 1;
        if (!ok && error.empty()) {
            error = "projector tensor has the wrong shape: " + name;
        }
        return ok ? t : nullptr;
    }

    bool read_config(int language_dimension, std::string & error) {
        uint32_t layers = 0, dimension = 0, heads = 0, intermediate = 0, patch = 0;
        uint32_t merge = DEFAULT_MERGE, projection = 0, image_size = DEFAULT_IMAGE_SIZE;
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
            if (!(deviation[i] > 0.0f)) {
                error = "projector image_std must be positive";
                return false;
            }
            config.mean[i] = mean[i];
            config.deviation[i] = deviation[i];
        }
        config.layers = (int) layers;
        config.dimension = (int) dimension;
        config.heads = (int) heads;
        config.intermediate = (int) intermediate;
        config.patch_size = (int) patch;
        config.merge = (int) merge;
        config.sparse_factor = DEFAULT_SPARSE_FACTOR;
        config.language_dimension = language_dimension;
        config.image_size = (int) std::min<uint32_t>(image_size, (uint32_t) std::numeric_limits<int>::max());
        config.min_image_tokens = 1;
        config.max_image_tokens = std::min(DEFAULT_MAX_IMAGE_TOKENS, LIMIT_MAX_IMAGE_TOKENS);
        config.rope_theta = 10000.0f;
        return true;
    }

    bool bind_tensors(std::string & error) {
        const int64_t d = config.dimension, ff = config.intermediate, p = config.patch_size;
        const int64_t merged = d * config.merge * config.merge;
        patch_w = need("v.patch_embd.weight", {p, p, 3, d}, error);
        pos_embd = file.tensor("v.position_embd.weight");
        if (!pos_embd || pos_embd->ne[0] != d || pos_embd->ne[1] <= 0 ||
            pos_embd->ne[2] != 1 || pos_embd->ne[3] != 1) {
            if (error.empty()) error = "projector tensor is missing or has the wrong shape: v.position_embd.weight";
            return false;
        }
        pos_grid = (int) std::lround(std::sqrt((double) pos_embd->ne[1]));
        if (pos_grid <= 0 || (int64_t) pos_grid * pos_grid != pos_embd->ne[1]) {
            if (error.empty()) error = "v.position_embd.weight does not form a square grid";
            return false;
        }
        pre_ln_w = need("v.pre_ln.weight", {d}, error);
        pre_ln_b = optional("v.pre_ln.bias", {d}, error);
        post_ln_w = optional("v.post_ln.weight", {d}, error);
        post_ln_b = optional("v.post_ln.bias", {d}, error);

        mm_0_w = file.tensor("mm.0.weight");
        mm_1_w = file.tensor("mm.1.weight");
        mm_2_w = file.tensor("mm.2.weight");
        if (!mm_0_w || !mm_1_w || !mm_2_w ||
            mm_0_w->ne[0] != merged || mm_0_w->ne[2] != 1 || mm_0_w->ne[3] != 1 ||
            mm_1_w->ne[0] != mm_0_w->ne[1] || mm_1_w->ne[2] != 1 || mm_1_w->ne[3] != 1 ||
            mm_2_w->ne[0] != mm_1_w->ne[1] || mm_2_w->ne[1] != config.language_dimension ||
            mm_2_w->ne[2] != 1 || mm_2_w->ne[3] != 1) {
            if (error.empty()) error = "projector MLP tensors are missing or have the wrong shape";
            return false;
        }

        blocks.resize((size_t) config.layers);
        for (int i = 0; i < config.layers; ++i) {
            const std::string prefix = "v.blk." + std::to_string(i) + ".";
            Block & b = blocks[(size_t) i];
            b.ln1_w = need(prefix + "ln1.weight", {d}, error);
            b.ln1_b = need(prefix + "ln1.bias", {d}, error);
            b.ln2_w = need(prefix + "ln2.weight", {d}, error);
            b.ln2_b = need(prefix + "ln2.bias", {d}, error);
            b.q_w = need(prefix + "attn_q.weight", {d, d}, error);
            b.q_b = need(prefix + "attn_q.bias", {d}, error);
            b.k_w = need(prefix + "attn_k.weight", {d, d}, error);
            b.k_b = need(prefix + "attn_k.bias", {d}, error);
            b.v_w = need(prefix + "attn_v.weight", {d, d}, error);
            b.v_b = need(prefix + "attn_v.bias", {d}, error);
            b.out_w = need(prefix + "attn_out.weight", {d, d}, error);
            b.out_b = need(prefix + "attn_out.bias", {d}, error);
            b.up_w = need(prefix + "ffn_up.weight", {d, ff}, error);
            b.up_b = need(prefix + "ffn_up.bias", {ff}, error);
            b.down_w = need(prefix + "ffn_down.weight", {ff, d}, error);
            b.down_b = need(prefix + "ffn_down.bias", {d}, error);
        }
        return error.empty();
    }
};

MuseGlimmerVisionTower::MuseGlimmerVisionTower() : impl_(std::make_unique<Impl>()) {}
MuseGlimmerVisionTower::~MuseGlimmerVisionTower() = default;

const MuseGlimmerVisionConfig & MuseGlimmerVisionTower::config() const { return impl_->config; }
bool MuseGlimmerVisionTower::force_f32_matmul() const { return impl_->force_f32_matmul; }
size_t MuseGlimmerVisionTower::weight_bytes() const { return impl_->file.weight_bytes(); }

bool MuseGlimmerVisionTower::load(const std::string & path, ggml_backend_t backend,
                                  int language_dimension, std::string & error,
                                  bool force_f32_matmul) {
    Impl & m = *impl_;
    if (!m.file.load(path, backend, error)) return false;
    const std::string pt = m.file.projector_type();
    if (!is_supported_projector_type(pt)) {
        error = "projector type '" + pt + "' is not muse-glimmer / muse-glimmer-1.5";
        return false;
    }
    m.backend = backend;
    m.force_f32_matmul = force_f32_matmul;
    return m.read_config(language_dimension, error) && m.bind_tensors(error);
}

bool MuseGlimmerVisionTower::encode(const MuseGlimmerPixels & pixels,
                                    std::vector<float> & rows,
                                    std::string & error) {
    Impl & m = *impl_;
    const MuseGlimmerVisionConfig & c = m.config;
    const int patch = c.patch_size;
    const int ds = c.merge;
    const int columns = pixels.width / patch;   // n_patches_x
    const int lines = pixels.height / patch;    // n_patches_y
    const int n_tok = columns * lines;
    const int n_out = pixels.image_tokens();
    if (!m.backend || n_tok <= 0 || n_out <= 0 ||
        pixels.width % (patch * ds) != 0 || pixels.height % (patch * ds) != 0 ||
        columns != pixels.grid_columns * ds || lines != pixels.grid_rows * ds ||
        pixels.planar.size() != (size_t) 3 * (size_t) pixels.width * (size_t) pixels.height) {
        error = "image was not prepared for this projector";
        return false;
    }

    const int d = c.dimension;
    const int head = d / c.heads;
    const int language_dim = c.language_dimension;

    const size_t graph_nodes = std::max<size_t>(GRAPH_NODES, 256 + m.blocks.size() * 64);
    ggml_init_params params{ggml_tensor_overhead() * graph_nodes +
                                ggml_graph_overhead_custom(graph_nodes, false),
                            nullptr, /*no_alloc=*/true};
    std::unique_ptr<ggml_context, ContextDeleter> owner(ggml_init(params));
    ggml_context * ctx = owner.get();
    if (!ctx) { error = "vision graph context allocation failed"; return false; }
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, graph_nodes, false);

    ggml_tensor * image = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, pixels.width, pixels.height, 3, 1);
    ggml_tensor * pos_w = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
    ggml_tensor * pos_h = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
    ggml_tensor * sp_perm = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
    ggml_tensor * inv_perm = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
    ggml_tensor * ds_perm = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
    ggml_tensor * sp_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_tok, n_tok);
    ggml_set_input(image);
    ggml_set_input(pos_w);
    ggml_set_input(pos_h);
    ggml_set_input(sp_perm);
    ggml_set_input(inv_perm);
    ggml_set_input(ds_perm);
    ggml_set_input(sp_mask);

    // Patchify via conv2d: [W, H, 3, 1] -> [d, n_tok]
    ggml_tensor * x = ggml_conv_2d(ctx, m.patch_w, image, patch, patch, 0, 0, 1, 1);
    x = ggml_reshape_3d(ctx, x, n_tok, d, 1);
    x = ggml_cont(ctx, ggml_transpose(ctx, x));
    x = ggml_reshape_2d(ctx, x, d, n_tok);

    // Bilinear-resized learned position embeddings (height and width swapped
    // to match llama.cpp-nemo / Meta trainer reference).
    ggml_tensor * pos_f32 = m.pos_embd->type == GGML_TYPE_F32
        ? m.pos_embd
        : ggml_cast(ctx, m.pos_embd, GGML_TYPE_F32);
    ggml_tensor * pos_embd = ggml_reshape_3d(ctx, pos_f32, d, m.pos_grid, m.pos_grid);
    pos_embd = ggml_permute(ctx, pos_embd, 2, 0, 1, 3);
    pos_embd = ggml_interpolate(ctx, pos_embd, lines, columns, d, 1, GGML_SCALE_MODE_BILINEAR);
    pos_embd = ggml_permute(ctx, pos_embd, 1, 2, 0, 3);
    pos_embd = ggml_cont_2d(ctx, pos_embd, d, n_tok);
    x = ggml_add(ctx, x, pos_embd);

    // Window grouping permutation (sparse attention order).
    x = ggml_get_rows(ctx, x, sp_perm);

    // Pre-layernorm.
    x = layer_norm(ctx, x, m.pre_ln_w, m.pre_ln_b, c.epsilon);

    const float attention_scale = 1.0f / std::sqrt((float) head);
    for (int il = 0; il < c.layers; ++il) {
        const Block & b = m.blocks[(size_t) il];
        const bool is_global = (il == c.layers - 1) || ((il + 1) % c.sparse_factor == 0);
        ggml_tensor * attn_mask = is_global ? nullptr : sp_mask;

        ggml_tensor * cur = layer_norm(ctx, x, b.ln1_w, b.ln1_b, c.epsilon);
        ggml_tensor * q = ggml_reshape_4d(ctx, linear(ctx, b.q_w, b.q_b, cur, m.force_f32_matmul), head, c.heads, n_tok, 1);
        ggml_tensor * k = ggml_reshape_4d(ctx, linear(ctx, b.k_w, b.k_b, cur, m.force_f32_matmul), head, c.heads, n_tok, 1);
        ggml_tensor * v = ggml_reshape_4d(ctx, linear(ctx, b.v_w, b.v_b, cur, m.force_f32_matmul), head, c.heads, n_tok, 1);
        q = rope_2d_muse(ctx, q, pos_w, pos_h, c.rope_theta);
        k = rope_2d_muse(ctx, k, pos_w, pos_h, c.rope_theta);

        ggml_tensor * qf = ggml_permute(ctx, q, 0, 2, 1, 3);
        ggml_tensor * kf = ggml_permute(ctx, ggml_cast(ctx, k, GGML_TYPE_F16), 0, 2, 1, 3);
        ggml_tensor * vf = ggml_permute(ctx, ggml_cast(ctx, v, GGML_TYPE_F16), 0, 2, 1, 3);
        ggml_tensor * mixed = ggml_flash_attn_ext(ctx, qf, kf, vf, attn_mask,
                                                  attention_scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(mixed, GGML_PREC_F32);
        cur = ggml_reshape_2d(ctx, mixed, d, n_tok);
        cur = linear(ctx, b.out_w, b.out_b, cur, m.force_f32_matmul);
        x = ggml_add(ctx, x, cur);

        cur = layer_norm(ctx, x, b.ln2_w, b.ln2_b, c.epsilon);
        cur = linear(ctx, b.up_w, b.up_b, cur, m.force_f32_matmul);
        cur = ggml_gelu_erf(ctx, cur);
        cur = linear(ctx, b.down_w, b.down_b, cur, m.force_f32_matmul);
        x = ggml_add(ctx, x, cur);
    }

    // Post-layernorm.
    if (m.post_ln_w) {
        x = layer_norm(ctx, x, m.post_ln_w, m.post_ln_b, c.epsilon);
    }

    // Un-permute back to original raster order.
    x = ggml_get_rows(ctx, x, inv_perm);

    // Pixel-shuffle downsample: gather ds*ds spatial neighbors then concat channel-outer.
    x = ggml_get_rows(ctx, x, ds_perm);
    x = ggml_reshape_3d(ctx, x, d, ds * ds, n_out);
    x = ggml_permute(ctx, x, 1, 0, 2, 3);
    x = ggml_cont(ctx, x);
    x = ggml_reshape_2d(ctx, x, d * ds * ds, n_out);

    // Adapter MLP (6144 -> 4096 -> 4096) + vision projection (4096 -> language_dim).
    x = linear(ctx, m.mm_0_w, nullptr, x, m.force_f32_matmul);
    x = ggml_gelu_erf(ctx, x);
    x = linear(ctx, m.mm_1_w, nullptr, x, m.force_f32_matmul);
    x = ggml_gelu_erf(ctx, x);
    x = linear(ctx, m.mm_2_w, nullptr, x, m.force_f32_matmul);
    ggml_set_output(x);
    ggml_build_forward_expand(graph, x);

    if (!m.allocator) {
        m.allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m.backend));
    }
    if (!m.allocator || !ggml_gallocr_alloc_graph(m.allocator, graph)) {
        error = "not enough device memory for the vision tower scratch";
        return false;
    }

    // --- host precomputation (matching mtmd-subcontext.cpp:1463-1514) ---
    const int win = m.pos_grid;
    const int nwin_h = (lines + win - 1) / win;
    const int nwin_w = (columns + win - 1) / win;
    std::vector<int32_t> h_sp_perm;
    h_sp_perm.reserve((size_t) n_tok);
    std::vector<int> sp_slens;
    for (int wy = 0; wy < nwin_h; ++wy) {
        for (int wx = 0; wx < nwin_w; ++wx) {
            int cnt = 0;
            for (int hh = 0; hh < win; ++hh) {
                for (int ww = 0; ww < win; ++ww) {
                    const int gy = wy * win + hh;
                    const int gx = wx * win + ww;
                    if (gy < lines && gx < columns) {
                        h_sp_perm.push_back(gy * columns + gx);
                        ++cnt;
                    }
                }
            }
            if (cnt > 0) sp_slens.push_back(cnt);
        }
    }
    std::vector<int32_t> h_pos_w((size_t) n_tok), h_pos_h((size_t) n_tok), h_inv_perm((size_t) n_tok);
    for (int i = 0; i < n_tok; ++i) {
        const int orig = h_sp_perm[(size_t) i];
        h_pos_w[(size_t) i] = (orig % columns) + 1;  // 1-indexed
        h_pos_h[(size_t) i] = (orig / columns) + 1;
        h_inv_perm[(size_t) orig] = i;
    }

    const ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-INFINITY);
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    std::vector<ggml_fp16_t> h_sp_mask((size_t) n_tok * (size_t) n_tok, neg_inf);
    {
        int off = 0;
        for (int s : sp_slens) {
            for (int a = 0; a < s; ++a) {
                ggml_fp16_t * row = h_sp_mask.data() + (size_t) (off + a) * (size_t) n_tok;
                for (int b = 0; b < s; ++b) {
                    row[off + b] = zero;
                }
            }
            off += s;
        }
    }

    std::vector<int32_t> h_ds_perm;
    h_ds_perm.reserve((size_t) n_tok);
    for (int oy = 0; oy < lines / ds; ++oy) {
        for (int ox = 0; ox < columns / ds; ++ox) {
            for (int ry = 0; ry < ds; ++ry) {
                for (int rx = 0; rx < ds; ++rx) {
                    h_ds_perm.push_back((oy * ds + ry) * columns + (ox * ds + rx));
                }
            }
        }
    }

    ggml_backend_tensor_set(image, pixels.planar.data(), 0, ggml_nbytes(image));
    ggml_backend_tensor_set(pos_w, h_pos_w.data(), 0, ggml_nbytes(pos_w));
    ggml_backend_tensor_set(pos_h, h_pos_h.data(), 0, ggml_nbytes(pos_h));
    ggml_backend_tensor_set(sp_perm, h_sp_perm.data(), 0, ggml_nbytes(sp_perm));
    ggml_backend_tensor_set(inv_perm, h_inv_perm.data(), 0, ggml_nbytes(inv_perm));
    ggml_backend_tensor_set(ds_perm, h_ds_perm.data(), 0, ggml_nbytes(ds_perm));
    ggml_backend_tensor_set(sp_mask, h_sp_mask.data(), 0, ggml_nbytes(sp_mask));

    if (ggml_backend_graph_compute(m.backend, graph) != GGML_STATUS_SUCCESS) {
        error = "vision tower compute failed";
        return false;
    }
    rows.resize((size_t) n_out * (size_t) language_dim);
    ggml_backend_tensor_get(x, rows.data(), 0, ggml_nbytes(x));
    return true;
}

void MuseGlimmerVisionTower::release_scratch() {
    if (impl_->allocator) {
        ggml_gallocr_free(impl_->allocator);
        impl_->allocator = nullptr;
    }
}

}  // namespace luce::vision
