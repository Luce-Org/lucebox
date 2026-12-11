#include "luce_engine.h"

#include "common/model_backend.h"

#include <stdexcept>
#include <utility>

namespace luce::engine {

LuceEngine::LuceEngine(std::unique_ptr<common::ModelBackend> backend)
    : backend_(std::move(backend)) {
    if (!backend_) {
        throw std::invalid_argument("LuceEngine requires a backend");
    }
}

LuceEngine::~LuceEngine() {
    stop_serving();
}

common::ModelBackend &LuceEngine::backend() noexcept {
    return *backend_;
}

const common::ModelBackend &LuceEngine::backend() const noexcept {
    return *backend_;
}

bool LuceEngine::start_serving(ServingLoops loops, bool allow_concurrent) {
    std::lock_guard<std::mutex> lock(lifecycle_mu_);
    if (worker_.joinable() || !loops.serial || !loops.concurrent ||
        !loops.request_stop) {
        return false;
    }

    common::BatchEngine *batch_engine =
        allow_concurrent ? backend_->batch_engine() : nullptr;
    request_stop_ = std::move(loops.request_stop);

    try {
        if (batch_engine) {
            auto concurrent = std::move(loops.concurrent);
            worker_ = std::thread(
                [concurrent = std::move(concurrent), batch_engine]() mutable {
                    concurrent(*batch_engine);
                });
        } else {
            worker_ = std::thread(std::move(loops.serial));
        }
    } catch (...) {
        request_stop_ = {};
        throw;
    }

    return true;
}

void LuceEngine::stop_serving() {
    std::lock_guard<std::mutex> lock(lifecycle_mu_);
    if (!worker_.joinable()) {
        return;
    }

    request_stop_();
    worker_.join();
    request_stop_ = {};
}

bool LuceEngine::is_serving() const {
    std::lock_guard<std::mutex> lock(lifecycle_mu_);
    return worker_.joinable();
}

} // namespace luce::engine
