// Unit tests for AdaptiveKeepRatioState + HttpServerSessions — no GPU, no model files.

#include "CppUnitTestFramework.hpp"
#include "server/adaptive_keep_ratio.h"

#include <cmath>
#include <string>

using namespace luce::common;

namespace {
struct AdaptiveKeepRatioFixture {};
}

static inline bool approx_eq(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) < eps;
}

TEST_CASE(AdaptiveKeepRatioFixture, first_turn_sets_ema_to_observed) {
    AdaptiveKeepRatioState s{};
    auto next = step_adaptive_keep_ratio(s, 0.82f);
    CHECK(approx_eq(next.ema, 0.82f));
    CHECK(next.turn_count == 1);
}

TEST_CASE(AdaptiveKeepRatioFixture, high_accept_decreases_keep) {
    AdaptiveKeepRatioState s{};
    s.turn_count = 1;
    s.ema = 0.88f;
    s.last_keep = 0.10f;
    auto next = step_adaptive_keep_ratio(s, 0.88f);
    CHECK(next.last_keep < s.last_keep);
}

TEST_CASE(AdaptiveKeepRatioFixture, low_accept_increases_keep) {
    AdaptiveKeepRatioState s{};
    s.turn_count = 1;
    s.ema = 0.65f;
    s.last_keep = 0.10f;
    auto next = step_adaptive_keep_ratio(s, 0.65f);
    CHECK(next.last_keep > s.last_keep);
}

TEST_CASE(AdaptiveKeepRatioFixture, in_band_no_change) {
    AdaptiveKeepRatioState s{};
    s.turn_count = 1;
    s.ema = 0.80f;
    s.last_keep = 0.10f;
    auto next = step_adaptive_keep_ratio(s, 0.80f);
    CHECK(approx_eq(next.last_keep, s.last_keep));
}

TEST_CASE(AdaptiveKeepRatioFixture, respects_lower_bound) {
    AdaptiveKeepRatioState s{};
    s.turn_count = 5;
    s.ema = 0.95f;
    s.last_keep = kBanditKeepMin;
    auto next = step_adaptive_keep_ratio(s, 0.99f);
    CHECK(approx_eq(next.last_keep, kBanditKeepMin));
}

TEST_CASE(AdaptiveKeepRatioFixture, respects_upper_bound) {
    AdaptiveKeepRatioState s{};
    s.turn_count = 5;
    s.ema = 0.40f;
    s.last_keep = kBanditKeepMax;
    auto next = step_adaptive_keep_ratio(s, 0.40f);
    CHECK(approx_eq(next.last_keep, kBanditKeepMax));
}

TEST_CASE(AdaptiveKeepRatioFixture, escalation_far_outside_band) {
    AdaptiveKeepRatioState s{};
    s.turn_count = 1;
    s.ema = 0.92f;
    s.last_keep = 0.10f;
    auto next = step_adaptive_keep_ratio(s, 0.92f);
    float drop = s.last_keep - next.last_keep;
    CHECK(approx_eq(drop, kBanditStepLarge, 1e-4f));
}

TEST_CASE(AdaptiveKeepRatioFixture, sessions_isolated) {
    HttpServerSessions mgr;
    mgr.update("s1", 0.90f);
    mgr.update("s2", 0.50f);
    float k1 = mgr.get_keep_ratio("s1");
    float k2 = mgr.get_keep_ratio("s2");
    CHECK(k1 < k2);
    CHECK(mgr.turn_count("s1") == 1);
    CHECK(mgr.turn_count("s2") == 1);
    CHECK(mgr.size() == 2);
}

TEST_CASE(AdaptiveKeepRatioFixture, unknown_session_returns_default) {
    HttpServerSessions mgr;
    float k = mgr.get_keep_ratio("no-such-session");
    CHECK(approx_eq(k, 0.10f));
    CHECK(mgr.turn_count("no-such-session") == 0);
}

TEST_CASE(AdaptiveKeepRatioFixture, get_ema_reflects_post_update_value) {
    HttpServerSessions mgr;
    CHECK(approx_eq(mgr.get_ema("s1"), 0.0f));
    mgr.update("s1", 0.80f);
    CHECK(approx_eq(mgr.get_ema("s1"), 0.80f));
    mgr.update("s1", 0.60f);
    CHECK(approx_eq(mgr.get_ema("s1"), 0.74f));  // 0.7 * 0.80 + 0.3 * 0.60
}

TEST_CASE(AdaptiveKeepRatioFixture, lru_eviction_bounds_map_size) {
    HttpServerSessions mgr;

    const std::size_t over = kMaxSessions + 100;
    for (std::size_t i = 0; i < over; ++i) {
        mgr.update("sess-" + std::to_string(i), 0.80f);
    }
    CHECK(mgr.size() <= kMaxSessions);

    float k0 = mgr.get_keep_ratio("sess-0");
    CHECK(mgr.size() <= kMaxSessions);
    (void) k0;

    const std::string pinned = "sess-" + std::to_string(over - 1);
    for (int t = 0; t < 3; ++t) {
        mgr.update(pinned, 0.80f);
    }
    for (std::size_t i = over; i < over + 200; ++i) {
        mgr.update("wave2-" + std::to_string(i), 0.80f);
    }

    CHECK(mgr.size() <= kMaxSessions);
    CHECK(mgr.turn_count(pinned) >= 3);
}

TEST_CASE(AdaptiveKeepRatioFixture, readonly_lookups_do_not_prevent_eviction) {
    HttpServerSessions mgr;

    // Fill the cache to capacity.
    for (std::size_t i = 0; i < kMaxSessions; ++i) {
        mgr.update("fill-" + std::to_string(i), 0.80f);
    }
    CHECK(mgr.size() == kMaxSessions);

    // The oldest entry ("fill-0") is LRU.  Read it many times — this should
    // NOT promote it, so a subsequent wave of inserts must evict it.
    for (int r = 0; r < 50; ++r) {
        (void) mgr.get_keep_ratio("fill-0");
        (void) mgr.get_ema("fill-0");
        (void) mgr.turn_count("fill-0");
    }

    // Insert enough new sessions to force eviction of fill-0.
    for (std::size_t i = 0; i < 10; ++i) {
        mgr.update("new-" + std::to_string(i), 0.80f);
    }

    // fill-0 was the LRU entry and should have been evicted despite the reads.
    CHECK(mgr.turn_count("fill-0") == 0);
    CHECK(mgr.size() <= kMaxSessions);
}
