// Image input for NemochonkBackend: projector loading, request preparation,
// and encoding. The prefill changes live next to the code they touch in
// nemochonk_backend.cpp.
#include "nemochonk_backend.h"

#include "common/gguf_inspect.h"
#include "common/image_prompt.h"
#include "common/vision/image_decode.h"

#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>

namespace luce::common {

bool NemochonkBackend::load_vision() {
    if (cfg_.mmproj_path.empty()) return true;
    const GgufMetadata meta = read_gguf_metadata(cfg_.model_path, false);
    const int language_dim = meta.embedding_length;
    if (language_dim <= 0) {
        std::fprintf(stderr, "[vision] cannot read the model's embedding width from %s\n",
                     cfg_.model_path.c_str());
        return false;
    }

    ggml_backend_t vision_backend = backend_;
    bool newly_owned_backend = false;
    if (cfg_.mmproj_gpu >= 0 && cfg_.mmproj_gpu != cfg_.device.gpu) {
        if (expert_backend_ && cfg_.expert_device &&
            cfg_.expert_device->gpu == cfg_.mmproj_gpu) {
            vision_backend = expert_backend_;
        } else if (vision_backend_owned_ && vision_backend_) {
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

    auto tower = std::make_unique<vision::PixtralVisionTower>();
    std::string error;
    if (!tower->load(cfg_.mmproj_path, vision_backend, language_dim, error)) {
        std::fprintf(stderr, "[vision] %s\n", error.c_str());
        tower.reset();
        cleanup_new_backend();
        return false;
    }
    if (!image_input_) {
        vision_config_ = tower->config();
        image_input_ = true;
    } else if (!tower->config().same_geometry(vision_config_)) {
        std::fprintf(stderr, "[vision] the projector file changed while the model was parked\n");
        tower.reset();
        cleanup_new_backend();
        return false;
    }
    vision_backend_ = vision_backend;
    if (newly_owned_backend) vision_backend_owned_ = true;
    vision_ = std::move(tower);
    std::printf("[vision] projector loaded: %d layers, %.0f MiB, up to %d tokens per image (%s)\n",
                vision_config_.layers, vision_->weight_bytes() / (1024.0 * 1024.0),
                vision_config_.max_image_tokens,
                vision_backend == backend_ ? "target device" : "separate device");
    return true;
}

std::string NemochonkBackend::image_placeholder() const {
    return image_input_ ? NEMOCHONK_IMAGE_PLACEHOLDER : "";
}

ImagePrepareStatus NemochonkBackend::prepare_images(std::vector<int32_t> & tokens,
                                                   std::vector<EncodedImage> images,
                                                   uint64_t context_capacity, uint64_t output_reserve,
                                                   ImagePromptHandle & payload,
                                                   std::string & error) const {
    payload.reset();
    if (images.empty()) {
        if (image_input_ && img_id_ >= 0 &&
            std::find(tokens.begin(), tokens.end(), img_id_) != tokens.end()) {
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
    if (img_id_ < 0 || img_break_id_ < 0 || img_end_id_ < 0) {
        error = "this model's vocabulary lacks the image markers";
        return ImagePrepareStatus::invalid;
    }
    try {
        auto prompt = std::make_shared<NemochonkImagePrompt>();
        prompt->owner = this;
        for (const EncodedImage & image : images) {
            auto decoded = vision::decode_image({image.bytes.data(), image.bytes.size()});
            if (!decoded) { error = decoded.status.message; return ImagePrepareStatus::invalid; }
            vision::PixtralPixels pixels;
            if (!vision::pixtral_vision_preprocess(vision_config_, decoded.image, pixels, error)) {
                return ImagePrepareStatus::invalid;
            }
            NemochonkImageSlot slot;
            slot.columns = pixels.grid_columns;
            slot.rows = pixels.grid_rows;
            prompt->slots.push_back(slot);
            prompt->pixels.push_back(std::move(pixels));
        }
        const uint64_t limit = context_capacity > output_reserve ? context_capacity - output_reserve : 0;
        if (!nemochonk_expand_image_tokens(tokens, img_id_, img_break_id_, img_end_id_,
                                           prompt->slots, limit, error)) {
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

bool NemochonkBackend::encode_images(const NemochonkImagePrompt & prompt,
                                     NemochonkImageRows & rows, std::string & error) {
    if (prompt.owner != this || !vision_) {
        error = "image binding does not belong to the loaded backend";
        return false;
    }
    rows.prompt = &prompt;
    bool ok = true;
    int tokens = 0;
    const auto start = std::chrono::steady_clock::now();
    try {
        rows.rows.resize(prompt.pixels.size());
        for (size_t i = 0; ok && i < prompt.pixels.size(); ++i) {
            ok = vision_->encode(prompt.pixels[i], rows.rows[i], error);
            tokens += prompt.pixels[i].image_tokens();
        }
    } catch (const std::bad_alloc &) {
        error = "image encoding allocation failed";
        ok = false;
    }
    if (vision_backend_) ggml_backend_synchronize(vision_backend_);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (ok) {
        std::printf("[vision] encoded %zu image(s), %d tokens, in %.0f ms\n",
                    prompt.pixels.size(), tokens, ms);
        std::fflush(stdout);
    }
    // The attention scratch is large and only needed here; give it back
    // before prefill sizes its own graphs.
    vision_->release_scratch();
    return ok;
}

}  // namespace luce::common
