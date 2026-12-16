// Model-level proof: preserve B while A grows into its returned pages, then
// compare B's resumed tokens with an uninterrupted control. CPU copy tests
// cannot establish recurrent/compressor/draft isolation on the real graphs.
#include "CppUnitTestFramework.hpp"
#include "model_test_paths.h"
#include "common/backend_factory.h"
#include "common/model_backend.h"
#include "common/batching/batch_engine.h"
#include "server/tokenizer.h"
#include "ggml-cuda.h"

#include <array>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace {
using namespace luce::common;
struct DecodeKvOffloadGpuFixture {};
#define GPU_OFFLOAD_CHECK(x) do { if (!(x)) throw std::runtime_error( \
    std::string("GPU KV offload line ") + std::to_string(__LINE__) + ": " #x); } while (false)

struct Transcript {
    std::vector<int32_t> tokens;
    std::vector<int32_t> replay_prompt;
    int speculative_children = 0;
};

enum class Recovery { none, ram, recompute, checkpoint_recompute };

SamplerCfg replay_sampler(bool speculative = false) {
    SamplerCfg sampler;
    sampler.temp = 0.0f;
    sampler.rep_pen = speculative ? 1.0f : 1.1f;
    sampler.freq_pen = speculative ? 0.0f : 0.1f;
    sampler.seed = 12345;
    return sampler;
}

// Both the recovered slot and a fresh admission replay the same tokens with
// identical graph shapes. Greedy sampling with penalties also checks that
// replay does not duplicate the history used by the sampler.
Transcript replay_continuation(BatchEngine & engine, int slot, bool speculative) {
    Transcript transcript;
    auto & tokens = transcript.tokens;
    for (int round = 0; tokens.empty(); ++round) {
        GPU_OFFLOAD_CHECK(round < engine.max_context());
        BatchEngine::StepPlan plan;
        plan.prefills = plan_prefill_slices({{slot, 0}}, engine.step_plan_limits(0), 0);
        GPU_OFFLOAD_CHECK(engine.reserve_decode(plan));
        const auto result = engine.step(plan);
        GPU_OFFLOAD_CHECK(result.ok());
        GPU_OFFLOAD_CHECK(validate_step_result(plan, result, engine.slot_count()).empty());
        for (const auto & output : result.prefills) {
            GPU_OFFLOAD_CHECK(output.status != BatchEngine::PrefillOutput::Status::failed);
            if (output.status == BatchEngine::PrefillOutput::Status::completed) {
                tokens.push_back(output.token);
            }
        }
    }
    while (tokens.size() < 33) {
        BatchEngine::StepPlan plan;
        plan.decode.push_back({slot, tokens.back(), speculative});
        GPU_OFFLOAD_CHECK(engine.reserve_decode(plan));
        const auto result = engine.step(plan);
        GPU_OFFLOAD_CHECK(result.ok());
        GPU_OFFLOAD_CHECK(validate_step_result(plan, result, engine.slot_count()).empty());
        GPU_OFFLOAD_CHECK(!result.decode[0].failed);
        const auto & output = result.decode[0];
        transcript.speculative_children += (int)output.committed_tokens.size();
        consume_decode_output_tokens(output, [&](int32_t token) {
            tokens.push_back(token);
            return true;
        });
    }
    tokens.resize(33);
    return transcript;
}

Transcript continue_request(BatchEngine & engine, const std::vector<int32_t> & prompt,
                            Recovery recovery, bool speculative) {
    struct Retire {
        BatchEngine & engine;
        ~Retire() { for (int i = 0; i < engine.slot_count(); ++i) engine.retire(i); }
    } cleanup{engine};
    const bool recompute = recovery == Recovery::recompute ||
                           recovery == Recovery::checkpoint_recompute;
    SamplerCfg sampler = recompute ? replay_sampler(speculative) : SamplerCfg{};
    sampler.temp = speculative || recompute ? 0.0f : 0.7f;
    sampler.seed = 12345;
    const auto a = engine.admit(1, prompt, sampler);
    const auto b = engine.admit(2, prompt, sampler);
    GPU_OFFLOAD_CHECK(a.status == BatchEngine::AdmitResult::Status::admitted);
    GPU_OFFLOAD_CHECK(b.status == BatchEngine::AdmitResult::Status::admitted);
    GPU_OFFLOAD_CHECK(a.slot == 0 && b.slot == 1);
    std::array<int32_t, 2> pending{-1, -1};
    std::array<int, 2> positions{(int)prompt.size(), (int)prompt.size()};
    std::array<bool, 2> prefill{true, true};
    Transcript transcript;
    auto run = [&](const BatchEngine::StepPlan & plan) {
        if (!engine.reserve_decode(plan)) return false;
        const auto result = engine.step(plan);
        GPU_OFFLOAD_CHECK(result.ok());
        GPU_OFFLOAD_CHECK(validate_step_result(plan, result, 2).empty());
        for (const auto & output : result.prefills) {
            GPU_OFFLOAD_CHECK(output.status != BatchEngine::PrefillOutput::Status::failed);
            if (output.status == BatchEngine::PrefillOutput::Status::completed) {
                prefill[(size_t)output.slot] = false;
                pending[(size_t)output.slot] = output.token;
                if (output.slot == b.slot) transcript.tokens.push_back(output.token);
            }
        }
        for (const auto & output : result.decode) {
            GPU_OFFLOAD_CHECK(!output.failed);
            pending[(size_t)output.slot] = output.token;
            positions[(size_t)output.slot] += 1 + (int)output.committed_tokens.size();
            if (output.slot == b.slot) {
                transcript.speculative_children += (int)output.committed_tokens.size();
                consume_decode_output_tokens(output, [&](int32_t token) {
                    transcript.tokens.push_back(token);
                    return true;
                });
            }
        }
        return true;
    };
    for (int round = 0; prefill[0] || prefill[1]; ++round) {
        GPU_OFFLOAD_CHECK(round < 1024);
        BatchEngine::StepPlan plan;
        std::vector<PrefillCandidate> candidates;
        for (int slot = 0; slot < 2; ++slot) {
            if (prefill[(size_t)slot]) candidates.push_back({slot, (uint64_t)slot});
            else plan.decode.push_back({slot, pending[(size_t)slot], speculative});
        }
        plan.prefills = plan_prefill_slices(candidates,
            engine.step_plan_limits((int)plan.decode.size()), 0);
        GPU_OFFLOAD_CHECK(run(plan));
    }
    // Both contexts grow until even a one-token round cannot fit. The
    // control releases A at this same boundary; the candidate preserves B
    // while A consumes the released pages before completing.
    for (int round = 0; ; ++round) {
        GPU_OFFLOAD_CHECK(round < 1024);
        BatchEngine::StepPlan plan;
        for (int slot = 0; slot < 2; ++slot) plan.decode.push_back({slot, pending[(size_t)slot], speculative});
        if (!run(plan)) {
            for (auto & input : plan.decode) input.allow_speculation = false;
            if (!run(plan)) break;
        }
    }
    std::printf("decode pool exhausted at positions %d/%d\n", positions[0], positions[1]);
    if (recovery != Recovery::none) {
        std::string error;
        if (recovery != Recovery::recompute) {
            GPU_OFFLOAD_CHECK(engine.offload_kv(b.slot, size_t(1) << 30, error));
            const auto state = engine.kv_offload_state(b.slot);
            GPU_OFFLOAD_CHECK(state.parked && state.bytes > 0);
            std::printf("suspended slot %d: %zu KV bytes at position %d\n",
                        b.slot, state.bytes, positions[(size_t)b.slot]);
        }
        if (recompute) {
            transcript.replay_prompt = prompt;
            transcript.replay_prompt.insert(transcript.replay_prompt.end(),
                transcript.tokens.begin(), transcript.tokens.end());
            GPU_OFFLOAD_CHECK(engine.evict_kv(b.slot, pending[(size_t)b.slot], error));
            const auto state = engine.kv_offload_state(b.slot);
            GPU_OFFLOAD_CHECK(state.parked && state.recompute && state.bytes == 0);
        }
        // A consumes the physical pages formerly owned by B; B's per-slot
        // recurrent/compressor/draft state must stay untouched throughout.
        while (positions[(size_t)a.slot] < 640) {
            BatchEngine::StepPlan plan;
            plan.decode.push_back({a.slot, pending[(size_t)a.slot], speculative});
            GPU_OFFLOAD_CHECK(run(plan));
        }
        engine.retire(a.slot);
        GPU_OFFLOAD_CHECK(engine.restore_kv(b.slot, error));
        GPU_OFFLOAD_CHECK(!engine.kv_offload_state(b.slot).parked);
        GPU_OFFLOAD_CHECK(engine.kv_offload_state(b.slot).bytes == 0);
    } else {
        engine.retire(a.slot);
    }
    if (recompute) {
        auto resumed = replay_continuation(engine, b.slot, speculative);
        resumed.replay_prompt = std::move(transcript.replay_prompt);
        return resumed;
    }
    // The control and candidate execute identical B-only shapes from the
    // same logical state, even though its physical block IDs have changed.
    for (int round = 0; round < 32; ++round) {
        BatchEngine::StepPlan plan;
        plan.decode.push_back({b.slot, pending[(size_t)b.slot], speculative});
        GPU_OFFLOAD_CHECK(run(plan));
    }
    return transcript;
}

// Two concurrent sequences over a 768-token paged pool.
std::unique_ptr<ModelBackend> paged_backend(const std::string & model, const std::string & draft) {
    if (ggml_backend_cuda_get_device_count() == 0) {
        throw CppUnitTestFramework::TestSkippedException("GPU is unavailable");
    }
    BackendArgs args;
    args.model_path = model;
    if (!draft.empty()) args.draft_path = draft;
    args.device.backend = compiled_placement_backend();
    args.device.max_ctx = 1024;
    args.draft_device = args.device;
    args.max_concurrency = 2;
    args.paged_attention = true;
    args.kv_pool_tokens = 768;
    args.cache_type_k = args.cache_type_v = GGML_TYPE_Q8_0;
    auto prepared = prepare_backend(args);
    if (const auto * failure = std::get_if<BackendPreparationFailure>(&prepared)) {
        throw std::runtime_error(failure->message);
    }
    auto backend = create_backend(std::get<BackendPlan>(prepared));
    GPU_OFFLOAD_CHECK(backend && backend->batch_engine());
    return backend;
}

// `text` repeated to 130 tokens: crosses DS4's first compressed-page boundary.
std::vector<int32_t> repeated_prompt(const Tokenizer & tokenizer, const char * text) {
    const auto words = tokenizer.encode(text);
    GPU_OFFLOAD_CHECK(!words.empty());
    std::vector<int32_t> prompt;
    while (prompt.size() < 130) prompt.insert(prompt.end(), words.begin(), words.end());
    prompt.resize(130);
    return prompt;
}

void check_model(std::string_view model_env, bool speculative, bool recompute = false) {
    const std::string model = luce_test::require_model(model_env).string();
    const std::string draft = speculative
        ? luce_test::require_model(luce_test::kDraftModelEnv).string() : std::string();
    auto backend = paged_backend(model, draft);
    Tokenizer tokenizer;
    GPU_OFFLOAD_CHECK(tokenizer.load_from_gguf(model.c_str()));
    const auto prompt = repeated_prompt(tokenizer, "The quick brown fox jumps over the lazy dog. ");
    auto & engine = *backend->batch_engine();
    if (recompute) {
        for (Recovery recovery : {Recovery::recompute, Recovery::checkpoint_recompute}) {
            const auto resumed = continue_request(engine, prompt, recovery, speculative);
            const auto fresh = engine.admit(3, resumed.replay_prompt, replay_sampler(speculative));
            GPU_OFFLOAD_CHECK(fresh.status == BatchEngine::AdmitResult::Status::admitted);
            const auto control = replay_continuation(engine, fresh.slot, speculative);
            engine.retire(fresh.slot);
            GPU_OFFLOAD_CHECK(control.tokens == resumed.tokens);
            if (speculative) {
                GPU_OFFLOAD_CHECK(control.speculative_children > 0);
                GPU_OFFLOAD_CHECK(resumed.speculative_children > 0);
            }
            std::printf("matched %zu tokens after replay of %zu retained tokens (%s)\n",
                control.tokens.size(), resumed.replay_prompt.size(),
                recovery == Recovery::recompute ? "direct eviction" : "discarded checkpoint");
        }
        return;
    }
    const auto control = continue_request(engine, prompt, Recovery::none, speculative);
    const auto resumed = continue_request(engine, prompt, Recovery::ram, speculative);
    GPU_OFFLOAD_CHECK(control.tokens == resumed.tokens);
    if (speculative) GPU_OFFLOAD_CHECK(resumed.speculative_children > 0);
    std::printf("matched %zu continuation tokens (%d speculative children)\n",
                resumed.tokens.size(), resumed.speculative_children);
}
}

// A disk hit reaches the engine as a host checkpoint the KV cache adopted
// into a snapshot slot behind its back (snapshot_free, then snapshot_adopt).
// Restoring it must read its own rows, not the GPU pages still pinned for the
// slot's previous checkpoint of the same length.
TEST_CASE(DecodeKvOffloadGpuFixture, QwenAdoptedCheckpointIgnoresStalePrefixPin) {
    const std::string model = luce_test::require_model(luce_test::kQwen35ModelEnv).string();
    auto backend = paged_backend(model, std::string());
    Tokenizer tokenizer;
    GPU_OFFLOAD_CHECK(tokenizer.load_from_gguf(model.c_str()));
    const auto a = repeated_prompt(tokenizer, "The quick brown fox jumps over the lazy dog. ");
    const auto b = repeated_prompt(tokenizer, "Seven green parrots sang loudly above the harbor at dawn. ");
    auto & engine = *backend->batch_engine();
    constexpr int kTokens = 96;                            // six whole 16-token pages
    constexpr int kStaging = ModelBackend::kMaxSlots - 1;  // where disk hits land
    const auto ref = [](int slot) { return PrefixStoreRef{(uint64_t)slot + 1, kTokens}; };
    const auto run = [&](uint64_t id, const std::vector<int32_t> & prompt,
                         const PrefixStorePlan & plan) {
        const auto admitted = engine.admit_with_prefix(id, prompt, SamplerCfg{}, plan);
        GPU_OFFLOAD_CHECK(admitted.status == BatchEngine::AdmitResult::Status::admitted);
        GPU_OFFLOAD_CHECK(admitted.prefix_store.restored == plan.restore);
        auto transcript = replay_continuation(engine, admitted.slot, false);
        engine.retire(admitted.slot);
        return transcript.tokens;
    };
    PrefixStorePlan capture_a;
    capture_a.capture = {1, ref(kStaging)};
    run(1, a, capture_a);   // pins A's pages for the staging slot
    // The control: B prefilled with the same cut at kTokens that a restore
    // makes (the engine's numerics depend on where a forward ends).
    PrefixStorePlan capture_b;
    capture_b.capture = {2, ref(1)};
    const auto control = run(2, b, capture_b);
    GPU_OFFLOAD_CHECK(backend->snapshot_cur_pos(kStaging) == kTokens);
    GPU_OFFLOAD_CHECK(backend->snapshot_cur_pos(1) == kTokens);

    backend->snapshot_free(kStaging);
    OwnedSnapshot disk = backend->snapshot_detach(1);
    GPU_OFFLOAD_CHECK(backend->snapshot_adopt(kStaging, disk.ctx(), disk.buf(),
                                              disk.cur_pos(), disk.last_tok()));
    disk.release();

    PrefixStorePlan restore_b;
    restore_b.restore = ref(kStaging);
    GPU_OFFLOAD_CHECK(run(3, b, restore_b) == control);
    std::printf("restored checkpoint matched %zu control tokens\n", control.size());
}

TEST_CASE(DecodeKvOffloadGpuFixture, QwenSeededContinuationMatchesControl) {
    check_model(luce_test::kQwen35ModelEnv, false);
}
TEST_CASE(DecodeKvOffloadGpuFixture, QwenDraftContinuationMatchesControl) {
    check_model(luce_test::kQwen35ModelEnv, true);
}
TEST_CASE(DecodeKvOffloadGpuFixture, DeepSeekSeededContinuationMatchesControl) {
    check_model(luce_test::kDeepSeek4ModelEnv, false);
}

TEST_CASE(DecodeKvOffloadGpuFixture, QwenRecomputeMatchesFreshReplay) {
    check_model(luce_test::kQwen35ModelEnv, false, true);
}
TEST_CASE(DecodeKvOffloadGpuFixture, QwenDraftRecomputeMatchesFreshReplay) {
    check_model(luce_test::kQwen35ModelEnv, true, true);
}
TEST_CASE(DecodeKvOffloadGpuFixture, DeepSeekRecomputeMatchesFreshReplay) {
    check_model(luce_test::kDeepSeek4ModelEnv, false, true);
}

#undef GPU_OFFLOAD_CHECK
