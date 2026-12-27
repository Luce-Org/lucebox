// Image input for MuseGlimmerBackend: projector loading, request preparation,
// and encoding.
#include "muse_glimmer_backend.h"

#include "common/backend_precision.h"
#include "common/image_prompt.h"
#include "common/vision/image_decode.h"

#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace luce::common {

bool MuseGlimmerBackend::load_vision() {
    if (cfg_.mmproj_path.empty()) return true;
    if (w_.image_pad_id < 0 || w_.image_start_id < 0 || w_.image_end_id < 0) {
        std::fprintf(stderr,
                     "[vision] Muse Glimmer vocabulary lacks image markers "
                     "(patch=%d start=%d end=%d)\n",
                     w_.image_pad_id, w_.image_start_id, w_.image_end_id);
        return false;
    }

    ggml_backend_t vision_backend = backend_;
    bool newly_owned_backend = false;
    if (cfg_.mmproj_gpu >= 0 && cfg_.mmproj_gpu != cfg_.device.gpu) {
        if (vision_backend_owned_ && vision_backend_) {
            vision_backend = vision_backend_;
        } else {
            vision_backend = ggml_backend_cuda_init(cfg_.mmproj_gpu);
            if (!vision_backend) {
                std::fprintf(stderr, "[vision] projector backend init failed for GPU %d\n",
                             cfg_.mmproj_gpu);
                return false;
            }
            newly_owned_backend = true;
        }
    }

    auto cleanup_new_backend = [&]() {
        if (newly_owned_backend && vision_backend) {
            ggml_backend_free(vision_backend);
            vision_backend = nullptr;
        }
    };

    // RDNA4 (gfx12xx), CDNA (gfx908/90a/94x/95x), and Volta (sm70) run
    // FP16-input cublasGemmEx with CUBLAS_COMPUTE_32F and FP32 output under
    // GGML_PREC_DEFAULT (no FP16 overflow). Other GPUs (e.g. Strix Halo
    // gfx1151) accumulate in FP16 and overflow in this 50-layer ViT unless
    // GGML_PREC_F32 is forced.
    const auto prec_policy = select_activation_precision_policy(vision_backend);
    const std::string & arch = prec_policy.runtime_arch;
    auto starts_with = [](const std::string & s, const char * p) {
        return s.compare(0, std::strlen(p), p) == 0;
    };
    bool native_f32_accum_fp16 =
        starts_with(arch, "gfx12") ||
        starts_with(arch, "gfx908") || starts_with(arch, "gfx90a") ||
        starts_with(arch, "gfx94") || starts_with(arch, "gfx95") ||
        prec_policy.cuda_sm == 70;
    bool force_f32_matmul = !native_f32_accum_fp16;
    if (const char * env = std::getenv("LUCE_MUSE_VISION_F32")) {
        if (std::strcmp(env, "1") == 0) force_f32_matmul = true;
        else if (std::strcmp(env, "0") == 0) force_f32_matmul = false;
    }

    auto tower = std::make_unique<vision::MuseGlimmerVisionTower>();
    std::string error;
    if (!tower->load(cfg_.mmproj_path, vision_backend, w_.n_embd, error, force_f32_matmul)) {
        std::fprintf(stderr, "[vision] %s\n", error.c_str());
        tower.reset();
        cleanup_new_backend();
        return false;
    }
    if (!image_input_) {
        vision_config_ = tower->config();
        image_pad_id_ = w_.image_pad_id;
        image_input_ = true;
    } else if (!tower->config().same_geometry(vision_config_)) {
        std::fprintf(stderr, "[vision] the projector file changed while the model was parked\n");
        vision_embed_lru_.clear();
        vision_embed_index_.clear();
        tower.reset();
        cleanup_new_backend();
        return false;
    }
    vision_backend_ = vision_backend;
    if (newly_owned_backend) vision_backend_owned_ = true;
    vision_ = std::move(tower);
    std::printf("[vision] projector loaded: %d layers, %.0f MiB, up to %d tokens per image (%s, matmul=%s)\n",
                vision_config_.layers, vision_->weight_bytes() / (1024.0 * 1024.0),
                vision_config_.max_image_tokens,
                vision_backend == backend_ ? "target device" : "separate device",
                vision_->force_f32_matmul() ? "f32" : "wmma-f16->f32");
    std::fflush(stdout);
    return true;
}

std::string MuseGlimmerBackend::image_placeholder() const {
    return image_input_ ? MUSE_GLIMMER_IMAGE_PLACEHOLDER : "";
}

ImagePrepareStatus MuseGlimmerBackend::prepare_images(std::vector<int32_t> & tokens,
                                                      std::vector<EncodedImage> images,
                                                      uint64_t context_capacity,
                                                      uint64_t output_reserve,
                                                      ImagePromptHandle & payload,
                                                      std::string & error) const {
    payload.reset();
    if (images.empty()) {
        if (image_input_ && image_pad_id_ >= 0 &&
            std::find(tokens.begin(), tokens.end(), image_pad_id_) != tokens.end()) {
            error = "image marker in a prompt without images";
            return ImagePrepareStatus::invalid;
        }
        return ImagePrepareStatus::ok;
    }
    if (!image_input_) {
        error = "this model was started without --mmproj";
        return ImagePrepareStatus::invalid;
    }
    if (exceeds_request_image_limit(images.size(), cfg_.max_request_images)) {
        error = "too many images in request";
        return ImagePrepareStatus::invalid;
    }
    if (image_pad_id_ < 0) {
        error = "this model's vocabulary lacks the <|patch|> image marker";
        return ImagePrepareStatus::invalid;
    }
    try {
        auto prompt = std::make_shared<MuseGlimmerImagePrompt>();
        prompt->owner = this;
        for (const EncodedImage & image : images) {
            auto decoded = vision::decode_image({image.bytes.data(), image.bytes.size()});
            if (!decoded) {
                error = decoded.status.message;
                return ImagePrepareStatus::invalid;
            }
            vision::MuseGlimmerPixels pixels;
            if (!vision::muse_glimmer_vision_preprocess(vision_config_, decoded.image, pixels, error)) {
                return ImagePrepareStatus::invalid;
            }
            MuseGlimmerImageSlot slot;
            slot.columns = pixels.grid_columns;
            slot.rows = pixels.grid_rows;
            prompt->image_keys.push_back(muse_glimmer_hash_image_key(
                image.bytes.data(), image.bytes.size(), pixels.grid_columns, pixels.grid_rows));
            prompt->slots.push_back(slot);
            prompt->pixels.push_back(std::move(pixels));
        }
        const uint64_t limit = context_capacity > output_reserve ? context_capacity - output_reserve : 0;
        if (!muse_glimmer_expand_image_tokens(tokens, image_pad_id_, prompt->slots, limit, error)) {
            return ImagePrepareStatus::invalid;
        }
        prompt->expanded_tokens = tokens;
        payload = std::move(prompt);
        return ImagePrepareStatus::ok;
    } catch (const std::bad_alloc &) {
        error = "image preparation allocation failed";
        return ImagePrepareStatus::invalid;
    }
}

bool MuseGlimmerBackend::encode_images(const MuseGlimmerImagePrompt & prompt,
                                       MuseGlimmerImageRows & rows,
                                       std::string & error,
                                       int min_pos) {
    if (prompt.owner != this || !vision_) {
        error = "image binding does not belong to the loaded backend";
        return false;
    }
    rows.prompt = &prompt;
    bool ok = true;
    int tokens = 0;
    int encoded_gpu = 0;
    int cache_hits = 0;
    int skipped_prefix = 0;
    const auto start = std::chrono::steady_clock::now();
    try {
        rows.rows.clear();
        rows.rows.resize(prompt.pixels.size());
        for (size_t i = 0; ok && i < prompt.pixels.size(); ++i) {
            const MuseGlimmerImageSlot & slot = prompt.slots[i];
            if (slot.begin + slot.tokens() <= min_pos) {
                ++skipped_prefix;
                continue;
            }
            const bool has_key = (i < prompt.image_keys.size());
            if (has_key) {
                auto it = vision_embed_index_.find(prompt.image_keys[i]);
                if (it != vision_embed_index_.end()) {
                    vision_embed_lru_.splice(vision_embed_lru_.begin(), vision_embed_lru_, it->second);
                    rows.rows[i] = it->second->rows;
                    tokens += prompt.pixels[i].image_tokens();
                    ++cache_hits;
                    continue;
                }
            }
            ok = vision_->encode(prompt.pixels[i], rows.rows[i], error);
            if (!ok) break;
            ++encoded_gpu;
            tokens += prompt.pixels[i].image_tokens();
            if (has_key) {
                while (vision_embed_lru_.size() >= kVisionEmbedCacheMax) {
                    const auto & back = vision_embed_lru_.back();
                    vision_embed_index_.erase(back.key);
                    vision_embed_lru_.pop_back();
                }
                vision_embed_lru_.push_front({prompt.image_keys[i], rows.rows[i]});
                vision_embed_index_[prompt.image_keys[i]] = vision_embed_lru_.begin();
            }
        }
    } catch (const std::bad_alloc &) {
        error = "image encoding allocation failed";
        ok = false;
    }
    if (encoded_gpu > 0) {
        if (vision_backend_) ggml_backend_synchronize(vision_backend_);
        vision_->release_scratch();
    }
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    if (ok && (encoded_gpu > 0 || cache_hits > 0 || skipped_prefix > 0)) {
        std::printf("[vision] images=%zu encoded=%d cached=%d skipped_prefix=%d tokens=%d in %.0f ms\n",
                    prompt.pixels.size(), encoded_gpu, cache_hits, skipped_prefix, tokens, ms);
        std::fflush(stdout);
    }
    return ok;
}

}  // namespace luce::common
