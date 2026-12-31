// Unit tests for NemoChonk request-local dynamic hot-vocab Q4_0 MTP draft
// shortlist: bijection invariants, prompt warming, ring wraparound & eviction,
// strict cross-request tenant isolation (both per-slot and bulk restore paths),
// and self-calibrating OOD miss-rate fallback.

#include "CppUnitTestFramework.hpp"
#include "common/anticone_vocab.h"
#include "nemochonk/nemochonk_cache.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using namespace luce::common;

namespace {

struct NemochonkShortlistFixture {};

// Synthetic tiny-width Q4_0 shortlist harness backed by a real CPU ggml backend.
// Each row r of draft_output stores a unique recognizable byte tag derived from
// r so we can assert both index-map and actual Q4_0 tensor row parity.
struct ShortlistHarness {
    static constexpr int kEmbd = 32;  // 1 Q4_0 block (18 bytes) per row
    static constexpr int kVocab = 2 * kNemochonkDraftShortVocab + 1024;

    ggml_backend_t cpu = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    NemoChonkWeights w;
    NemochonkCache cache;

    ShortlistHarness() {
        cpu = ggml_backend_cpu_init();
        ggml_init_params ip{};
        ip.mem_size = ggml_tensor_overhead() * 16 + 4096;
        ip.no_alloc = true;
        ctx = ggml_init(ip);

        w.n_embd = kEmbd;
        w.n_vocab = kVocab;
        w.eos_id = kNemochonkDraftShortBase + 5000;  // EOS above base to test warming
        w.mtp.present = true;
        w.mtp.layer.expert_on_target = true;
        w.mtp.draft_output = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, kEmbd, kVocab);

        cache.backend = cpu;
        cache.n_vocab = kVocab;
        cache.draft_short_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, kEmbd, kNemochonkDraftShortVocab);
        cache.draft_short_map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, kNemochonkDraftShortVocab);

        buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);

        // Fill each row r of draft_output with a unique 4-byte tag inside its Q4_0 payload.
        const size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_0, kEmbd);
        std::vector<uint8_t> table(row_bytes * (size_t) kVocab, 0);
        for (int32_t r = 0; r < kVocab; ++r) {
            uint8_t * dst = table.data() + (size_t) r * row_bytes;
            std::memcpy(dst + 2, &r, sizeof(r));
        }
        ggml_backend_tensor_set(w.mtp.draft_output, table.data(), 0, table.size());

        cache.draft_short_l2g.resize((size_t) kNemochonkDraftShortVocab);
        cache.draft_short_g2l.assign((size_t) kVocab, -1);
        for (int i = 0; i < kNemochonkDraftShortVocab; ++i) {
            cache.draft_short_l2g[(size_t) i] = i;
            cache.draft_short_g2l[(size_t) i] = i;
        }
        cache.draft_short_dirty_mark.assign((size_t) kNemochonkDraftShortRing, 0);
    }

    ~ShortlistHarness() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
        if (cpu) ggml_backend_free(cpu);
    }

    int32_t read_row_tag(int slot) const {
        const size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_0, kEmbd);
        std::vector<uint8_t> row(row_bytes, 0);
        ggml_backend_tensor_get(cache.draft_short_w, row.data(),
                                (size_t) slot * row_bytes, row_bytes);
        int32_t tag = -1;
        std::memcpy(&tag, row.data() + 2, sizeof(tag));
        return tag;
    }

    std::vector<int32_t> read_map() const {
        std::vector<int32_t> out((size_t) kNemochonkDraftShortVocab, -1);
        ggml_backend_tensor_get(cache.draft_short_map, out.data(),
                                0, out.size() * sizeof(int32_t));
        return out;
    }

    std::string validate_bijection_and_tensors(const char * label) const {
        const auto dev_map = read_map();
        if (dev_map.size() != cache.draft_short_l2g.size()) {
            return std::string(label) + ": dev_map size mismatch";
        }
        int mapped_count = 0;
        for (int slot = 0; slot < kNemochonkDraftShortVocab; ++slot) {
            const int32_t g = cache.draft_short_l2g[(size_t) slot];
            if (g < 0 || g >= kVocab) return std::string(label) + ": global id out of range";
            if (cache.draft_short_g2l[(size_t) g] != slot) return std::string(label) + ": g2l mismatch";
            if (dev_map[(size_t) slot] != g) return std::string(label) + ": dev_map mismatch";
            // Spot-check row bytes for the entire dynamic ring and boundary base rows.
            if (slot < 8 || slot >= kNemochonkDraftShortBase - 2) {
                if (read_row_tag(slot) != g) return std::string(label) + ": Q4_0 row tag mismatch";
            }
        }
        for (int32_t g = 0; g < kVocab; ++g) {
            const int32_t s = cache.draft_short_g2l[(size_t) g];
            if (s >= 0) {
                ++mapped_count;
                if (cache.draft_short_l2g[(size_t) s] != g) return std::string(label) + ": reverse bijection mismatch";
            }
        }
        if (mapped_count != kNemochonkDraftShortVocab) {
            return std::string(label) + ": mapped_count mismatch";
        }
        return {};
    }
};

}  // namespace

TEST_CASE(NemochonkShortlistFixture, test_shortlist_warm_observe_and_tenant_isolation) {
    ShortlistHarness h;
    // Request 1: warm a few high-ID prompt tokens plus EOS.
    const std::vector<int32_t> p1 = {10, 42, 40000, 50000, 40000, 60000};
    nemochonk_draft_shortlist_reset(h.cache, h.w, p1.data(), (int) p1.size());
    REQUIRE_TRUE(h.cache.draft_short_active);
    REQUIRE_TRUE(h.cache.draft_short_g2l[(size_t) h.w.eos_id] >= kNemochonkDraftShortBase);
    REQUIRE_TRUE(h.cache.draft_short_g2l[40000] >= kNemochonkDraftShortBase);
    REQUIRE_TRUE(h.cache.draft_short_g2l[50000] >= kNemochonkDraftShortBase);
    REQUIRE_TRUE(h.cache.draft_short_g2l[60000] >= kNemochonkDraftShortBase);
    REQUIRE_EQUAL(h.validate_bijection_and_tensors("after_req1_reset"), std::string());

    // Observe online misses and verify admission.
    const std::vector<int32_t> emitted = {12, 55000, 13, 55000};
    nemochonk_draft_shortlist_observe(h.cache, h.w, emitted.data(), (int) emitted.size());
    REQUIRE_TRUE(h.cache.draft_short_active);
    REQUIRE_TRUE(h.cache.draft_short_g2l[55000] >= kNemochonkDraftShortBase);
    REQUIRE_EQUAL(h.validate_bijection_and_tensors("after_req1_observe"), std::string());

    // Request 2 (small dirty count <= 16 -> per-slot restore): prior tenant's
    // high-ID tokens MUST be completely evicted back to canonical identity.
    const std::vector<int32_t> p2 = {1, 2, 3};
    nemochonk_draft_shortlist_reset(h.cache, h.w, p2.data(), (int) p2.size());
    REQUIRE_TRUE(h.cache.draft_short_active);
    REQUIRE_EQUAL(h.cache.draft_short_g2l[40000], -1);
    REQUIRE_EQUAL(h.cache.draft_short_g2l[50000], -1);
    REQUIRE_EQUAL(h.cache.draft_short_g2l[55000], -1);
    REQUIRE_EQUAL(h.cache.draft_short_g2l[60000], -1);
    REQUIRE_EQUAL(h.validate_bijection_and_tensors("after_req2_small_reset"), std::string());
}

TEST_CASE(NemochonkShortlistFixture, test_shortlist_ring_wrap_and_bulk_restore_bijection) {
    ShortlistHarness h;
    h.w.eos_id = 2;  // EOS inside base

    // Warm >16 unique high-ID tokens (exercises bulk restore path) and then
    // wrap past the full 4096-slot ring AND re-admit an evicted canonical ring ID
    // into a different slot to stress the two-pass reset invariant.
    std::vector<int32_t> prompt;
    for (int i = 0; i < 64; ++i) prompt.push_back(40000 + i);
    nemochonk_draft_shortlist_reset(h.cache, h.w, prompt.data(), (int) prompt.size());
    REQUIRE_EQUAL(h.validate_bijection_and_tensors("after_bulk_warm"), std::string());

    // Fill the entire ring (evicting canonical ring slots [Base, Base+Ring)) while
    // interleaving 11 base hits per miss (~8.3% miss rate, staying below 10% cutoff).
    const int base = kNemochonkDraftShortBase;
    for (int i = 0; i < kNemochonkDraftShortRing + 10; ++i) {
        int32_t batch[12] = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 45000 + i};
        nemochonk_draft_shortlist_observe(h.cache, h.w, batch, 12);
    }
    REQUIRE_TRUE(h.cache.draft_short_active);
    REQUIRE_EQUAL(h.cache.draft_short_dirty.size(), (size_t) kNemochonkDraftShortRing);
    REQUIRE_EQUAL(h.cache.draft_short_ring_head, 74);
    // Re-admit canonical ring ID `base + 1` into a different ring slot!
    const int32_t readmit[12] = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, base + 1};
    nemochonk_draft_shortlist_observe(h.cache, h.w, readmit, 12);
    REQUIRE_TRUE(h.cache.draft_short_g2l[(size_t) (base + 1)] >= base);
    REQUIRE_EQUAL(h.validate_bijection_and_tensors("after_ring_wrap_readmit"), std::string());

    // Reset with an empty prompt: bulk restore must recover exact identity bijection
    // for every slot including `base + 1` with zero clobbering.
    nemochonk_draft_shortlist_reset(h.cache, h.w, nullptr, 0);
    REQUIRE_TRUE(h.cache.draft_short_active);
    for (int slot = 0; slot < kNemochonkDraftShortVocab; ++slot) {
        REQUIRE_EQUAL(h.cache.draft_short_l2g[(size_t) slot], slot);
        REQUIRE_EQUAL(h.cache.draft_short_g2l[(size_t) slot], slot);
    }
    REQUIRE_EQUAL(h.validate_bijection_and_tensors("after_bulk_reset_identity"), std::string());
}

TEST_CASE(NemochonkShortlistFixture, test_shortlist_ood_fallback_and_recovery) {
    ShortlistHarness h;
    h.w.eos_id = 2;
    nemochonk_draft_shortlist_reset(h.cache, h.w, nullptr, 0);
    REQUIRE_TRUE(h.cache.draft_short_active);

    // Feed 32 distinct unseen out-of-shortlist tokens -> rolling miss rate hits
    // 100% (> 10% after >= 24 observations) and disables shortlist for this request.
    std::vector<int32_t> ood;
    for (int i = 0; i < 32; ++i) ood.push_back(50000 + i);
    nemochonk_draft_shortlist_observe(h.cache, h.w, ood.data(), (int) ood.size());
    REQUIRE_FALSE(h.cache.draft_short_active);

    // Next request resets cleanly and re-enables the shortlist.
    nemochonk_draft_shortlist_reset(h.cache, h.w, nullptr, 0);
    REQUIRE_TRUE(h.cache.draft_short_active);
    REQUIRE_EQUAL(h.validate_bijection_and_tensors("after_ood_recovery"), std::string());
}

TEST_CASE(NemochonkShortlistFixture, test_anticone_rank_scores_ordering) {
    // High-frequency tokens have the most negative dot(w_i, mean_w).
    // Include NaN and +/-inf to verify strict weak ordering pushes non-finite last.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf  = std::numeric_limits<float>::infinity();
    const std::vector<float> scores = {2.0f, -0.5f, qnan, -4.0f, inf, -2.5f, -inf, -1.0f};
    const auto ranked = anticone_rank_scores(scores.data(), (int) scores.size(), 8, {2, 2, -1, 99});
    REQUIRE_EQUAL(ranked.size(), (size_t) 8);
    REQUIRE_EQUAL(ranked[0], 2);  // required token placed first even if non-finite
    REQUIRE_EQUAL(ranked[1], 3);  // -4.0
    REQUIRE_EQUAL(ranked[2], 5);  // -2.5
    REQUIRE_EQUAL(ranked[3], 7);  // -1.0
    REQUIRE_EQUAL(ranked[4], 1);  // -0.5
    REQUIRE_EQUAL(ranked[5], 0);  // +2.0
    REQUIRE_EQUAL(ranked[6], 4);  // non-finite sorted by ID ascending
    REQUIRE_EQUAL(ranked[7], 6);
}

TEST_CASE(NemochonkShortlistFixture, test_anticone_rank_vocab_isotropic_and_anisotropic) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 8 + 4096;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    constexpr int kEmbd = 32;
    constexpr int kVocab = 256;
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kEmbd, kVocab);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);

    // 1. Isotropic zero-mean matrix -> falls back cleanly to canonical 0..budget-1.
    std::vector<float> data((size_t) kEmbd * kVocab, 0.0f);
    for (int r = 0; r < kVocab; ++r) {
        const float s = (r % 2 == 0) ? 1.0f : -1.0f;
        data[(size_t) r * kEmbd] = s;
    }
    ggml_backend_tensor_set(w, data.data(), 0, data.size() * sizeof(float));
    const auto iso = anticone_rank_vocab(cpu, w, kVocab, 16, {});
    REQUIRE_EQUAL(iso.size(), (size_t) 16);
    for (int i = 0; i < 16; ++i) REQUIRE_EQUAL(iso[(size_t) i], i);

    // 2. Anisotropic matrix: rare rows cluster along +e0, 4 "hot" high-ID rows point along -e0.
    std::fill(data.begin(), data.end(), 0.0f);
    for (int r = 0; r < kVocab; ++r) data[(size_t) r * kEmbd] = 1.0f;
    data[(size_t) 250 * kEmbd] = -3.0f;
    data[(size_t) 240 * kEmbd] = -2.0f;
    data[(size_t) 230 * kEmbd] = -1.5f;
    data[(size_t) 220 * kEmbd] = -1.0f;
    ggml_backend_tensor_set(w, data.data(), 0, data.size() * sizeof(float));
    const auto anti = anticone_rank_vocab(cpu, w, kVocab, 8, {200});
    REQUIRE_EQUAL(anti.size(), (size_t) 8);
    REQUIRE_EQUAL(anti[0], 200);
    REQUIRE_EQUAL(anti[1], 250);
    REQUIRE_EQUAL(anti[2], 240);
    REQUIRE_EQUAL(anti[3], 230);
    REQUIRE_EQUAL(anti[4], 220);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}
