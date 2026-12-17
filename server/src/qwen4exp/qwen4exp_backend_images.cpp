// Image input for Qwen4ExpBackend: projector loading, request preparation, and
// encoding. Reuses the Qwen3VL vision tower and M-RoPE prompt layout from qwen35;
// the prefill, decode, and snapshot hooks live in qwen4exp_backend.cpp and
// qwen4exp_batch_engine.cpp.
#include "qwen4exp_backend.h"

#include "common/image_prompt.h"
#include "common/vision/image_decode.h"
#include "qwen35/qwen35_image_prompt.h"
#include "qwen35/qwen35_image_request.h"

#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <new>

namespace luce::common {

namespace {
constexpr size_t kQwen4ExpVisionScratchReserve = 1024ull << 20;
}  // namespace

size_t Qwen4ExpBackend::vision_scratch_reserve(ggml_backend_t device) const {
    if (!vision_ || device != backend_) return 0;
    return kQwen4ExpVisionScratchReserve;
}

bool Qwen4ExpBackend::load_vision() {
    if (cfg_.mmproj_path.empty()) return true;
    if (weights_.image_pad_id < 0) {
        std::fprintf(stderr, "[vision] this model's vocabulary has no <|image_pad|> token\n");
        return false;
    }
    auto tower = std::make_unique<vision::Qwen35VisionTower>();
    std::string error;
    if (!tower->load(cfg_.mmproj_path, backend_, weights_.n_embd, error)) {
        std::fprintf(stderr, "[vision] %s\n", error.c_str());
        return false;
    }
    // Request threads read these without a lock, so they are written once.
    // A reload after unpark or reinstate must bring back the same projector.
    if (!image_input_) {
        vision_config_ = tower->config();
        image_pad_id_ = weights_.image_pad_id;
        image_input_ = true;
    } else if (!tower->config().same_geometry(vision_config_)) {
        std::fprintf(stderr, "[vision] the projector file changed while the model was parked or released\n");
        return false;
    }
    vision_ = std::move(tower);
    std::printf("[vision] projector loaded: %d layers, %.0f MiB, up to %d tokens per image\n",
                vision_config_.layers, vision_->weight_bytes() / (1024.0 * 1024.0),
                vision_config_.max_image_tokens);
    std::fflush(stdout);
    return true;
}

std::string Qwen4ExpBackend::image_placeholder() const {
    return image_input_ ? QWEN35_IMAGE_PLACEHOLDER : "";
}

ImagePrepareStatus Qwen4ExpBackend::prepare_images(std::vector<int32_t> & tokens,
                                                   std::vector<EncodedImage> images,
                                                   uint64_t context_capacity,
                                                   uint64_t output_reserve,
                                                   ImagePromptHandle & payload,
                                                   std::string & error,
                                                   size_t max_request_images) const {
    payload.reset();
    if (images.empty()) {
        // A pad typed into a text prompt would be embedded as an ordinary
        // token, with no image behind it.
        if (image_input_ && std::find(tokens.begin(), tokens.end(), image_pad_id_) != tokens.end()) {
            error = "image marker in a prompt without images";
            return ImagePrepareStatus::invalid;
        }
        return ImagePrepareStatus::ok;
    }
    if (!image_input_) {
        error = "this model was started without --mmproj";
        return ImagePrepareStatus::invalid;
    }
    if (!image_count_allowed(images.size(), max_request_images)) {
        error = "too many images in request";
        return ImagePrepareStatus::invalid;
    }
    try {
        auto prompt = std::make_shared<Qwen35ImagePrompt>();
        prompt->owner = this;
        for (const EncodedImage & image : images) {
            auto decoded = vision::decode_image({image.bytes.data(), image.bytes.size()});
            if (!decoded) {
                error = decoded.status.message;
                return ImagePrepareStatus::invalid;
            }
            vision::Qwen35Pixels pixels;
            if (!vision::qwen35_vision_preprocess(vision_config_, decoded.image, pixels, error)) {
                return ImagePrepareStatus::invalid;
            }
            Qwen35ImageSlot slot;
            slot.columns = pixels.grid_columns;
            slot.rows = pixels.grid_rows;
            prompt->slots.push_back(slot);
            prompt->pixels.push_back(std::move(pixels));
        }
        const uint64_t limit = context_capacity > output_reserve ? context_capacity - output_reserve : 0;
        if (!qwen35_expand_image_tokens(tokens, image_pad_id_, prompt->slots, limit, error)) {
            return ImagePrepareStatus::invalid;
        }
        prompt->expanded_tokens = tokens;
        prompt->positions = qwen35_image_rope_positions(static_cast<int>(tokens.size()), prompt->slots);
        payload = std::move(prompt);
        return ImagePrepareStatus::ok;
    } catch (const std::bad_alloc &) {
        error = "image preparation allocation failed";
        return ImagePrepareStatus::invalid;
    }
}

bool Qwen4ExpBackend::encode_images(const Qwen35ImagePrompt & prompt, Qwen35ImageRows & rows,
                                    std::string & error) {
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
            if (!ok) {
                // Trim cached CUDA/HIP pool blocks left by prior prefills and retry once.
                vision_->release_scratch();
                if (ggml_backend_cuda_trim_pool(backend_) > 0) {
                    error.clear();
                    ok = vision_->encode(prompt.pixels[i], rows.rows[i], error);
                }
            }
            tokens += prompt.pixels[i].tokens();
        }
    } catch (const std::bad_alloc &) {
        error = "image encoding allocation failed";
        ok = false;
    }
    ggml_backend_synchronize(backend_);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (ok) {
        std::printf("[vision] encoded %zu image(s), %d tokens, in %.0f ms\n", prompt.pixels.size(), tokens, ms);
        std::fflush(stdout);
    }
    // The attention scratch is large and only needed here; give it back
    // before prefill sizes its own graphs.
    vision_->release_scratch();
    return ok;
}

}  // namespace luce::common
