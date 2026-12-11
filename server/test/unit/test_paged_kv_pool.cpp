// Unit tests for PagedKvPool (paged_kv_pool.h). No ggml, no GPU.

#include "CppUnitTestFramework.hpp"
#include "common/batching/paged_kv_pool.h"
#include "../../src/common/paged_attention_config.h"

#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace luce::common;

namespace {
struct PagedKvPoolFixture {};
}

static PagedKvSequenceHandle acquire(PagedKvPool & pool,
                                     PagedKvRequestId request_id) {
    PagedKvSequenceHandle handle;
    if (pool.acquire(request_id, handle) != PagedKvStatus::Ok) {
        throw std::runtime_error("acquire failed");
    }
    return handle;
}

static PagedKvSequenceSnapshot sequence(PagedKvPool & pool,
                                        PagedKvSequenceHandle handle) {
    PagedKvSequenceSnapshot snapshot;
    if (pool.sequence(handle, snapshot) != PagedKvStatus::Ok) {
        throw std::runtime_error("sequence failed");
    }
    return snapshot;
}

static bool equals(const std::vector<uint32_t> & actual,
                   std::initializer_list<uint32_t> expected) {
    return actual == std::vector<uint32_t>(expected);
}

// True when `op` left the sequence's length and block table, and the pool's
// free-block count, unchanged.
template <typename Op>
static bool state_unchanged(PagedKvPool & pool,
                            PagedKvSequenceHandle handle,
                            Op && op) {
    const auto before = sequence(pool, handle);
    const uint32_t free_before = pool.free_block_count();
    op();
    const auto after = sequence(pool, handle);
    return after.kv_seq_len == before.kv_seq_len &&
           after.block_table == before.block_table &&
           after.reserved_block_count == before.reserved_block_count &&
           pool.free_block_count() == free_before;
}

// True when every handle-taking operation rejects `handle` as stale.
static bool all_ops_stale(PagedKvPool & pool, PagedKvSequenceHandle handle) {
    PagedKvSequenceSnapshot snapshot;
    uint32_t owned_blocks = 0;
    return pool.append(handle, 1).status == PagedKvStatus::StaleHandle &&
           pool.append(handle, 1, /*only_first_last_slots=*/true).status ==
               PagedKvStatus::StaleHandle &&
           pool.reserve_capacity(handle, 16) ==
               PagedKvStatus::StaleHandle &&
           pool.release(handle) == PagedKvStatus::StaleHandle &&
           pool.sequence(handle, snapshot) == PagedKvStatus::StaleHandle &&
           pool.owned_block_count(handle, owned_blocks) ==
               PagedKvStatus::StaleHandle;
}

TEST_CASE(PagedKvPoolFixture, block_boundaries) {
    const uint32_t lengths[] = {1, 15, 16, 17, 31, 32, 33};
    for (uint32_t length : lengths) {
        PagedKvPool pool(8, 2, 16);
        const auto handle = acquire(pool, 1000 + length);
        const auto append = pool.append(handle, length);
        CHECK(append.status == PagedKvStatus::Ok);
        CHECK(append.token_count == length);
        CHECK(append.write_slots.size() == length);

        const auto snapshot = sequence(pool, handle);
        const uint32_t expected_blocks = (length + 15) / 16;
        CHECK(snapshot.kv_seq_len == length);
        CHECK(snapshot.block_table.size() == expected_blocks);
        CHECK(pool.free_block_count() == 8 - expected_blocks);

        for (uint32_t i = 0; i < length; ++i) {
            const auto & slot = append.write_slots[i];
            CHECK(slot.logical_position == i);
            CHECK(slot.physical_block == i / 16);
            CHECK(slot.block_offset == i % 16);
            CHECK(slot.physical_token_index == i);
        }
    }
}

TEST_CASE(PagedKvPoolFixture, nondefault_block_size) {
    PagedKvPool pool(5, 3, 7);
    CHECK(pool.block_size() == 7);
    CHECK(pool.max_sequences() == 3);

    const auto handle = acquire(pool, 77);
    const auto append = pool.append(handle, 15);
    CHECK(append.status == PagedKvStatus::Ok);
    CHECK(equals(sequence(pool, handle).block_table, {0, 1, 2}));
    CHECK(append.write_slots[6].block_offset == 6);
    CHECK(append.write_slots[7].physical_block == 1);
    CHECK(append.write_slots[14].physical_token_index == 14);
}

TEST_CASE(PagedKvPoolFixture, reserved_acquire_feeds_chunked_append) {
    PagedKvPool pool(/*physical_block_count=*/6,
                     /*max_sequences=*/3, /*block_size=*/16);
    PagedKvSequenceHandle handle;
    CHECK(pool.acquire_reserved(77, /*token_capacity=*/40, handle) ==
          PagedKvStatus::Ok);
    CHECK(pool.active_sequence_count() == 1);
    CHECK(pool.free_block_count() == 3);

    auto snapshot = sequence(pool, handle);
    CHECK(snapshot.kv_seq_len == 0);
    CHECK(snapshot.block_table.empty());
    CHECK(snapshot.reserved_block_count == 3);
    uint32_t owned_blocks = 0;
    CHECK(pool.owned_block_count(handle, owned_blocks) == PagedKvStatus::Ok);
    CHECK(owned_blocks == 3);

    const auto first = pool.append(handle, 17);
    CHECK(first.status == PagedKvStatus::Ok);
    CHECK(equals(sequence(pool, handle).block_table, {0, 1}));
    CHECK(sequence(pool, handle).reserved_block_count == 1);
    CHECK(pool.owned_block_count(handle, owned_blocks) == PagedKvStatus::Ok);
    CHECK(owned_blocks == 3);
    // Consuming a reservation never changes globally available capacity.
    CHECK(pool.free_block_count() == 3);

    const auto tail = pool.append(handle, 23);
    CHECK(tail.status == PagedKvStatus::Ok);
    snapshot = sequence(pool, handle);
    CHECK(snapshot.kv_seq_len == 40);
    CHECK(equals(snapshot.block_table, {0, 1, 2}));
    CHECK(snapshot.reserved_block_count == 0);
    CHECK(pool.free_block_count() == 3);
    CHECK(pool.owned_block_count(handle, owned_blocks) == PagedKvStatus::Ok);
    CHECK(owned_blocks == 3);

    CHECK(pool.release(handle) == PagedKvStatus::Ok);
    CHECK(pool.free_block_count() == 6);
}

TEST_CASE(PagedKvPoolFixture, reserved_acquire_is_atomic_and_isolated) {
    PagedKvPool pool(/*physical_block_count=*/4,
                     /*max_sequences=*/3, /*block_size=*/16);
    PagedKvSequenceHandle first;
    CHECK(pool.acquire_reserved(1, /*token_capacity=*/48, first) ==
          PagedKvStatus::Ok);
    CHECK(pool.free_block_count() == 1);

    PagedKvSequenceHandle unchanged{77, 88};
    CHECK(pool.acquire_reserved(2, /*token_capacity=*/32, unchanged) ==
          PagedKvStatus::BlocksExhausted);
    CHECK(unchanged.slot == 77);
    CHECK(unchanged.generation == 88);
    CHECK(pool.active_sequence_count() == 1);
    CHECK(pool.free_block_count() == 1);

    // Unreserved work cannot steal the first sequence's promised pages.
    const auto second = acquire(pool, 2);
    CHECK(pool.append(second, 32).status == PagedKvStatus::BlocksExhausted);
    CHECK(pool.append(first, 48).status == PagedKvStatus::Ok);
    CHECK(equals(sequence(pool, first).block_table, {0, 1, 2}));

    CHECK(pool.release(first) == PagedKvStatus::Ok);
    CHECK(pool.free_block_count() == 4);
    CHECK(pool.release(second) == PagedKvStatus::Ok);

    // Retirement also returns reservations that prefill never consumed.
    PagedKvSequenceHandle unused;
    CHECK(pool.acquire_reserved(3, /*token_capacity=*/32, unused) ==
          PagedKvStatus::Ok);
    CHECK(pool.free_block_count() == 2);
    CHECK(sequence(pool, unused).reserved_block_count == 2);
    CHECK(pool.release(unused) == PagedKvStatus::Ok);
    CHECK(pool.free_block_count() == 4);
}

TEST_CASE(PagedKvPoolFixture, capacity_top_up_is_atomic_and_private) {
    PagedKvPool pool(/*physical_block_count=*/3,
                     /*max_sequences=*/2, /*block_size=*/16);
    const auto first = acquire(pool, 1);
    const auto second = acquire(pool, 2);
    CHECK(pool.append(first, 16).status == PagedKvStatus::Ok);
    CHECK(pool.append(second, 16).status == PagedKvStatus::Ok);
    CHECK(pool.free_block_count() == 1);

    // Asking for two more blocks fails atomically: neither the logical length
    // nor either ownership view changes.
    CHECK(state_unchanged(pool, first, [&] {
        CHECK(pool.reserve_capacity(first, /*token_capacity=*/48) ==
              PagedKvStatus::BlocksExhausted);
    }));

    // A one-page top-up succeeds without advancing logical state or exposing
    // a block-table entry.
    CHECK(pool.reserve_capacity(first, /*token_capacity=*/32) ==
          PagedKvStatus::Ok);
    auto first_state = sequence(pool, first);
    CHECK(first_state.kv_seq_len == 16);
    CHECK(equals(first_state.block_table, {0}));
    CHECK(first_state.reserved_block_count == 1);
    CHECK(pool.free_block_count() == 0);

    // The other sequence cannot steal the promised page; its own state stays
    // unchanged while the owner can consume the reservation.
    CHECK(state_unchanged(pool, second, [&] {
        CHECK(pool.append(second, 1).status ==
              PagedKvStatus::BlocksExhausted);
    }));
    CHECK(pool.append(first, 1).status == PagedKvStatus::Ok);
    first_state = sequence(pool, first);
    CHECK(equals(first_state.block_table, {0, 2}));
    CHECK(first_state.reserved_block_count == 0);

    // Top-ups are monotonic no-ops when the sequence already owns enough.
    CHECK(state_unchanged(pool, first, [&] {
        CHECK(pool.reserve_capacity(first, /*token_capacity=*/17) ==
              PagedKvStatus::Ok);
    }));
}

TEST_CASE(PagedKvPoolFixture, zero_token_append_is_a_no_op) {
    PagedKvPool pool(4, 2, 16);
    const auto handle = acquire(pool, 7);
    const auto append = pool.append(handle, 17);
    CHECK(append.status == PagedKvStatus::Ok);
    CHECK(equals(sequence(pool, handle).block_table, {0, 1}));

    CHECK(state_unchanged(pool, handle, [&] {
        const auto append_zero = pool.append(handle, 0);
        CHECK(append_zero.status == PagedKvStatus::Ok);
        CHECK(append_zero.write_slots.empty());
    }));
}

TEST_CASE(PagedKvPoolFixture, first_last_slots_append) {
    PagedKvPool pool(8, 1, 16);
    const auto handle = acquire(pool, 123);

    const auto prompt = pool.append(
        handle, 33, /*only_first_last_slots=*/true);
    CHECK(prompt.status == PagedKvStatus::Ok);
    CHECK(prompt.token_count == 33);
    CHECK(prompt.write_slots.empty());
    CHECK(prompt.first.logical_position == 0);
    CHECK(prompt.first.physical_token_index == 0);
    CHECK(prompt.last.logical_position == 32);
    CHECK(prompt.last.physical_block == 2);
    CHECK(prompt.last.block_offset == 0);
    CHECK(sequence(pool, handle).kv_seq_len == 33);

    const auto token = pool.append(
        handle, 1, /*only_first_last_slots=*/true);
    CHECK(token.status == PagedKvStatus::Ok);
    CHECK(token.token_count == 1);
    CHECK(token.first.logical_position == 33);
    CHECK(token.first.physical_token_index == 33);
    CHECK(token.last.logical_position == token.first.logical_position);

    const auto empty = pool.append(
        handle, 0, /*only_first_last_slots=*/true);
    CHECK(empty.status == PagedKvStatus::Ok);
    CHECK(empty.token_count == 0);
    CHECK(sequence(pool, handle).kv_seq_len == 34);
}

TEST_CASE(PagedKvPoolFixture, rollback_append_restores_visible_sequence) {
    PagedKvPool pool(4, 1, 4);
    PagedKvSequenceHandle handle;
    CHECK(pool.acquire_reserved(123, 8, handle) == PagedKvStatus::Ok);
    CHECK(pool.append(handle, 3));
    const PagedKvSequenceSnapshot before = sequence(pool, handle);
    const uint32_t free_before = pool.free_block_count();

    CHECK(pool.append(handle, 5));
    CHECK(sequence(pool, handle).kv_seq_len == 8);
    CHECK(pool.rollback_append(handle, 5) == PagedKvStatus::Ok);

    const PagedKvSequenceSnapshot after = sequence(pool, handle);
    CHECK(after.kv_seq_len == before.kv_seq_len);
    CHECK(after.block_table == before.block_table);
    CHECK(after.reserved_block_count == before.reserved_block_count);
    CHECK(pool.free_block_count() == free_before);
    CHECK(state_unchanged(pool, handle, [&] {
        CHECK(pool.rollback_append(handle, 4) ==
              PagedKvStatus::InvalidArgument);
    }));
}

TEST_CASE(PagedKvPoolFixture, rollback_retry_preserves_mixed_allocation_order) {
    PagedKvPool pool(/*physical_block_count=*/5,
                     /*max_sequences=*/2, /*block_size=*/1);
    PagedKvSequenceHandle first;
    CHECK(pool.acquire_reserved(1, 2, first) == PagedKvStatus::Ok);
    CHECK(pool.append(first, 2));

    PagedKvSequenceHandle victim;
    CHECK(pool.acquire_reserved(2, 2, victim) == PagedKvStatus::Ok);
    CHECK(pool.release(first) == PagedKvStatus::Ok);

    const auto initial = pool.append(victim, 3);
    CHECK(initial.status == PagedKvStatus::Ok);
    CHECK(equals(sequence(pool, victim).block_table, {2, 3, 0}));

    CHECK(pool.rollback_append(victim, 3) == PagedKvStatus::Ok);
    const auto rolled_back = sequence(pool, victim);
    CHECK(rolled_back.block_table.empty());
    CHECK(rolled_back.reserved_block_count == 3);
    CHECK(pool.free_block_count() == 2);
    const auto retry = pool.append(victim, 3);
    CHECK(retry.status == PagedKvStatus::Ok);
    CHECK(equals(sequence(pool, victim).block_table, {2, 3, 0}));
}

TEST_CASE(PagedKvPoolFixture, noncontiguous_reuse_and_isolation) {
    PagedKvPool pool(6, 3, 16);
    const auto first = acquire(pool, 101);
    const auto second = acquire(pool, 202);

    CHECK(pool.append(first, 17));
    CHECK(pool.append(second, 17));
    CHECK(equals(sequence(pool, first).block_table, {0, 1}));
    CHECK(equals(sequence(pool, second).block_table, {2, 3}));

    CHECK(pool.release(first) == PagedKvStatus::Ok);
    const auto second_more = pool.append(second, 16);
    CHECK(second_more.status == PagedKvStatus::Ok);
    CHECK(equals(sequence(pool, second).block_table, {2, 3, 0}));
    CHECK(second_more.write_slots.back().physical_block == 0);
    CHECK(second_more.write_slots.back().block_offset == 0);

    const auto third = acquire(pool, 303);
    CHECK(pool.append(third, 17));
    CHECK(equals(sequence(pool, third).block_table, {1, 4}));
    CHECK(equals(sequence(pool, second).block_table, {2, 3, 0}));

    CHECK(pool.release(third) == PagedKvStatus::Ok);
    CHECK(equals(sequence(pool, second).block_table, {2, 3, 0}));
    CHECK(pool.free_block_count() == 3);
}

TEST_CASE(PagedKvPoolFixture, exhaustion_rolls_back) {
    PagedKvPool pool(3, 2, 16);
    const auto first = acquire(pool, 1);
    const auto second = acquire(pool, 2);
    CHECK(pool.append(first, 17));
    CHECK(pool.append(second, 1));
    CHECK(pool.free_block_count() == 0);

    CHECK(state_unchanged(pool, first, [&] {
        const auto failed_append = pool.append(first, 16);
        CHECK(failed_append.status == PagedKvStatus::BlocksExhausted);
        CHECK(failed_append.write_slots.empty());
    }));

    const auto fits_existing_blocks = pool.append(first, 15);
    CHECK(fits_existing_blocks.status == PagedKvStatus::Ok);
    CHECK(sequence(pool, first).kv_seq_len == 32);

    PagedKvSequenceHandle unchanged{77, 88};
    CHECK(pool.acquire(3, unchanged) ==
          PagedKvStatus::SequenceSlotsExhausted);
    CHECK(unchanged.slot == 77);
    CHECK(unchanged.generation == 88);
    CHECK(pool.active_sequence_count() == 2);
}

TEST_CASE(PagedKvPoolFixture, request_identity_and_stale_handles) {
    PagedKvPool pool(4, 2, 16);
    const auto old_handle = acquire(pool, 9001);
    const auto other_handle = acquire(pool, 42);
    CHECK(old_handle.slot == 0);
    CHECK(other_handle.slot == 1);

    CHECK(pool.release(old_handle) == PagedKvStatus::Ok);

    const auto replacement = acquire(pool, 123456);
    CHECK(replacement.slot == old_handle.slot);
    CHECK(replacement.generation != old_handle.generation);
    CHECK(all_ops_stale(pool, old_handle));

    CHECK(pool.append(replacement, 1));
    pool.reset();
    CHECK(pool.active_sequence_count() == 0);
    CHECK(pool.free_block_count() == 4);
    CHECK(all_ops_stale(pool, replacement));

    const auto after_reset = acquire(pool, 555);
    CHECK(after_reset.slot == 0);
    CHECK(after_reset.generation != replacement.generation);
    CHECK(pool.append(after_reset, 1));
    CHECK(sequence(pool, after_reset).block_table.front() == 0);

    const PagedKvSequenceHandle out_of_range{
        std::numeric_limits<uint32_t>::max(), 1};
    CHECK(all_ops_stale(pool, out_of_range));
}

TEST_CASE(PagedKvPoolFixture, duplicate_request_is_transactional) {
    PagedKvPool pool(2, 2, 16);
    acquire(pool, 88);
    PagedKvSequenceHandle output{9, 10};
    CHECK(pool.acquire(88, output) == PagedKvStatus::DuplicateRequest);
    CHECK(output.slot == 9);
    CHECK(output.generation == 10);
    CHECK(pool.active_sequence_count() == 1);
}

static bool constructor_rejects(uint32_t physical_blocks,
                                uint32_t max_sequences,
                                uint32_t block_size) {
    try {
        PagedKvPool pool(physical_blocks, max_sequences, block_size);
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

TEST_CASE(PagedKvPoolFixture, invalid_arguments) {
    CHECK(constructor_rejects(0, 1, 16));
    CHECK(constructor_rejects(
        0, std::numeric_limits<uint32_t>::max(), 16));
    CHECK(constructor_rejects(1, 0, 16));
    CHECK(constructor_rejects(1, 1, 0));
    CHECK(constructor_rejects(
        2, 1, std::numeric_limits<uint32_t>::max()));

    PagedKvPool pool(
        1, 1, std::numeric_limits<uint32_t>::max());
    const auto handle = acquire(pool, 99);
    CHECK(pool.append(handle, 1).status == PagedKvStatus::Ok);
    CHECK(state_unchanged(pool, handle, [&] {
        const auto overflow =
            pool.append(handle, std::numeric_limits<uint32_t>::max());
        CHECK(overflow.status == PagedKvStatus::InvalidArgument);
        CHECK(overflow.write_slots.empty());
    }));
}

TEST_CASE(PagedKvPoolFixture, auto_pool_sizing) {
    PagedKvAutoBudget budget;
    budget.free_bytes = 10'000;
    budget.fixed_cache_bytes = 1'000;
    budget.reserve_bytes = 1'000;
    budget.bytes_per_token = 10;
    // Memory could hold 800 tokens, but four 128-token logical contexts cap
    // the useful physical pool at 512.
    CHECK(paged_kv_auto_pool_tokens(128, 4, budget) == 512);

    budget.free_bytes = 5'000;
    // 300 raw tokens round down to 288 (18 whole blocks).
    CHECK(paged_kv_auto_pool_tokens(128, 4, budget) == 288);
    budget.free_bytes = 1'999;
    CHECK(paged_kv_auto_pool_tokens(128, 4, budget) == 0);
    budget.free_bytes = 5'000;
    budget.bytes_per_token = 0;
    CHECK(paged_kv_auto_pool_tokens(128, 4, budget) == 0);

    // A representative 24 GiB-card post-weight budget can keep one 32K
    // context plus oversubscription headroom without allocating 16 x 32K.
    budget.free_bytes = 10LL * 1024 * 1024 * 1024;
    budget.fixed_cache_bytes = 4LL * 1024 * 1024 * 1024;
    budget.reserve_bytes = 1536LL * 1024 * 1024;
    budget.bytes_per_token = 64 * 1024;
    const int64_t headline =
        paged_kv_auto_pool_tokens(32768, 16, budget);
    CHECK(headline == 73728);
    CHECK(headline >= 32768);
    CHECK(headline < 16LL * 32768);
}

TEST_CASE(PagedKvPoolFixture, shared_prefix_refcounting) {
    // 10 physical blocks, 4 sequences, 16 tokens per block. A 3-block
    // (48-token) prefix shared by 4 requests, plus 1 private suffix block
    // each, fits in 3 + 4 = 7 blocks.
    PagedKvPool pool(/*physical_block_count=*/10, /*max_sequences=*/4, /*block_size=*/16);

    const auto s0 = acquire(pool, 1);
    CHECK(pool.append(s0, 48).status == PagedKvStatus::Ok);
    CHECK(pool.free_block_count() == 7);
    CHECK(pool.pinned_only_block_count() == 0);

    std::vector<uint32_t> pinned;
    CHECK(pool.pin_prefix_blocks(s0, 3, pinned) == PagedKvStatus::Ok);
    CHECK(equals(pinned, {0, 1, 2}));
    CHECK(pool.free_block_count() == 7);
    CHECK(pool.pinned_only_block_count() == 0);  // s0 still active
    for (uint32_t b : pinned) {
        CHECK(pool.block_refcount(b) == 2);
        CHECK(pool.is_block_shared(b));
    }

    // s0 appends suffix into private block 3 and retires: blocks 0,1,2 stay
    // pinned on GPU (pinned_only_block_count == 3), block 3 frees immediately.
    CHECK(pool.append(s0, 5).status == PagedKvStatus::Ok);
    CHECK(sequence(pool, s0).block_table.back() == 3);
    CHECK(pool.release(s0) == PagedKvStatus::Ok);
    CHECK(pool.free_block_count() == 7);
    CHECK(pool.pinned_only_block_count() == 3);
    for (uint32_t b : pinned) {
        CHECK(pool.block_refcount(b) == 1);
        CHECK(!pool.is_block_shared(b));
    }

    // 4 concurrent requests share those 3 prefix blocks.
    PagedKvSequenceHandle h[4];
    for (int i = 0; i < 4; ++i) {
        CHECK(pool.acquire_reserved(100 + i, /*token_capacity=*/16, h[i]) ==
              PagedKvStatus::Ok);
        CHECK(pool.seed_shared_prefix(h[i], pinned.data(), 3, 48) ==
              PagedKvStatus::Ok);
        CHECK(pool.append(h[i], 10).status == PagedKvStatus::Ok);
        const auto snap = sequence(pool, h[i]);
        CHECK(snap.kv_seq_len == 58);
        CHECK(snap.block_table.size() == 4);
        CHECK(snap.block_table[0] == 0);
        CHECK(snap.block_table[1] == 1);
        CHECK(snap.block_table[2] == 2);
        CHECK(snap.block_table[3] == static_cast<uint32_t>(3 + i));
    }
    CHECK(pool.pinned_only_block_count() == 0);
    CHECK(pool.free_block_count() == 3);  // 10 - (3 shared + 4 private)
    for (uint32_t b : pinned) CHECK(pool.block_refcount(b) == 5);  // 4 seqs + 1 pin

    // Unpinning while the sequences are live leaves the blocks to them.
    CHECK(pool.unpin_prefix_blocks(pinned) == PagedKvStatus::Ok);
    CHECK(pool.pinned_only_block_count() == 0);
    CHECK(pool.free_block_count() == 3);
    for (uint32_t b : pinned) CHECK(pool.block_refcount(b) == 4);

    // Release 3 of the 4 sequences: private blocks return, shared blocks stay.
    for (int i = 0; i < 3; ++i) {
        CHECK(pool.release(h[i]) == PagedKvStatus::Ok);
    }
    CHECK(pool.free_block_count() == 6);
    for (uint32_t b : pinned) CHECK(pool.block_refcount(b) == 1);

    // Release final sequence: all 10 blocks are reclaimed cleanly.
    CHECK(pool.release(h[3]) == PagedKvStatus::Ok);
    CHECK(pool.free_block_count() == 10);
    CHECK(pool.pinned_only_block_count() == 0);
    for (uint32_t b = 0; b < 10; ++b) CHECK(pool.block_refcount(b) == 0);
}

TEST_CASE(PagedKvPoolFixture, shared_prefix_partial_tail_cow_isolation) {
    PagedKvPool pool(/*physical_block_count=*/8, /*max_sequences=*/3, /*block_size=*/16);
    const auto src = acquire(pool, 1);
    CHECK(pool.append(src, 37).status == PagedKvStatus::Ok);  // 2 full blocks + 5 tail tokens

    // Partial block 2 cannot be pinned; only the 2 full blocks can.
    std::vector<uint32_t> pinned;
    CHECK(pool.pin_prefix_blocks(src, 3, pinned) == PagedKvStatus::InvalidArgument);
    CHECK(pool.pin_prefix_blocks(src, 2, pinned) == PagedKvStatus::Ok);
    CHECK(equals(pinned, {0, 1}));

    // Two new sequences restore the unaligned 37-token prefix: both share
    // blocks {0, 1}, and each gets its own private block for logical block 2.
    // `a` was admitted with that tail block reserved (as the engine admits a
    // shared-prefix restore); `b` takes it from the free list.
    PagedKvSequenceHandle a;
    CHECK(pool.acquire_reserved(2, /*token_capacity=*/16, a) == PagedKvStatus::Ok);
    CHECK(sequence(pool, a).reserved_block_count == 1);
    const uint32_t free_before = pool.free_block_count();
    const auto b = acquire(pool, 3);
    CHECK(pool.seed_shared_prefix(a, pinned.data(), 2, 37) == PagedKvStatus::Ok);
    CHECK(sequence(pool, a).reserved_block_count == 0);
    CHECK(pool.free_block_count() == free_before);
    CHECK(pool.seed_shared_prefix(b, pinned.data(), 2, 37) == PagedKvStatus::Ok);
    CHECK(pool.free_block_count() == free_before - 1);

    const auto sa = sequence(pool, a);
    const auto sb = sequence(pool, b);
    CHECK(sa.kv_seq_len == 37);
    CHECK(sb.kv_seq_len == 37);
    CHECK(sa.block_table[0] == 0 && sb.block_table[0] == 0);
    CHECK(sa.block_table[1] == 1 && sb.block_table[1] == 1);
    CHECK(sa.block_table[2] != sb.block_table[2]);
    CHECK(sa.block_table[2] != sequence(pool, src).block_table[2]);
    CHECK(pool.block_refcount(sa.block_table[2]) == 1);
    CHECK(pool.block_refcount(sb.block_table[2]) == 1);

    // Appending tokens to `a` and `b` writes only into their private tail blocks.
    const auto app_a = pool.append(a, 5);
    const auto app_b = pool.append(b, 5);
    CHECK(app_a.status == PagedKvStatus::Ok);
    CHECK(app_b.status == PagedKvStatus::Ok);
    CHECK(app_a.write_slots[0].physical_block == sa.block_table[2]);
    CHECK(app_b.write_slots[0].physical_block == sb.block_table[2]);

    // Rollback of private suffix succeeds, but rolling back into shared block 1 fails.
    CHECK(pool.rollback_append(a, 5) == PagedKvStatus::Ok);
    CHECK(pool.rollback_append(a, 5) == PagedKvStatus::Ok);  // lands at exact boundary 32
    CHECK(sequence(pool, a).kv_seq_len == 32);
    CHECK(pool.rollback_append(a, 1) == PagedKvStatus::InvalidArgument);
    CHECK(sequence(pool, a).kv_seq_len == 32);

    CHECK(pool.release(src) == PagedKvStatus::Ok);
    CHECK(pool.release(a) == PagedKvStatus::Ok);
    CHECK(pool.release(b) == PagedKvStatus::Ok);
    CHECK(pool.unpin_prefix_blocks(pinned) == PagedKvStatus::Ok);
    CHECK(pool.free_block_count() == 8);
}

TEST_CASE(PagedKvPoolFixture, shared_prefix_overlapping_pins) {
    PagedKvPool pool(/*physical_block_count=*/10, /*max_sequences=*/2, /*block_size=*/16);
    const auto t1 = acquire(pool, 1);
    CHECK(pool.append(t1, 64).status == PagedKvStatus::Ok);  // blocks 0..3

    // Turn 1 pins blocks 0..1; turn 2 pins blocks 0..3, overlapping it.
    std::vector<uint32_t> pin1, pin2;
    CHECK(pool.pin_prefix_blocks(t1, 2, pin1) == PagedKvStatus::Ok);
    CHECK(pool.pin_prefix_blocks(t1, 4, pin2) == PagedKvStatus::Ok);
    // While live sequence t1 still references 0..3, neither pin has pinned-only blocks.
    CHECK(pool.reclaimable_on_unpin(pin1) == 0);
    CHECK(pool.reclaimable_on_unpin(pin2) == 0);
    CHECK(pool.pinned_only_in(pin1) == 0);
    CHECK(pool.pinned_only_in(pin2) == 0);
    CHECK(pool.release(t1) == PagedKvStatus::Ok);
    CHECK(pool.free_block_count() == 6);
    CHECK(pool.pinned_only_block_count() == 4);
    // Blocks 0..1 have pin_refcount==2 (covered by both pins); blocks 2..3 have pin_refcount==1.
    CHECK(pool.reclaimable_on_unpin(pin1) == 0);
    CHECK(pool.pinned_only_in(pin1) == 2);
    CHECK(pool.reclaimable_on_unpin(pin2) == 2);
    CHECK(pool.pinned_only_in(pin2) == 4);

    // Dropping turn 1 leaves turn 2's blocks 0..3 intact, now all 4 reclaimable by pin2.
    CHECK(pool.unpin_prefix_blocks(pin1) == PagedKvStatus::Ok);
    CHECK(pool.free_block_count() == 6);
    CHECK(pool.pinned_only_block_count() == 4);
    CHECK(pool.reclaimable_on_unpin(pin2) == 4);

    // Identical pins on the same blocks: both report reclaimable==0 until one is peeled,
    // while pinned_only_in>0 identifies them as peelable without touching live-seq pins.
    const auto t_dup = acquire(pool, 9);
    CHECK(pool.append(t_dup, 32).status == PagedKvStatus::Ok);
    std::vector<uint32_t> dup_a, dup_b;
    CHECK(pool.pin_prefix_blocks(t_dup, 2, dup_a) == PagedKvStatus::Ok);
    CHECK(pool.pin_prefix_blocks(t_dup, 2, dup_b) == PagedKvStatus::Ok);
    CHECK(pool.release(t_dup) == PagedKvStatus::Ok);
    CHECK(pool.reclaimable_on_unpin(dup_a) == 0);
    CHECK(pool.reclaimable_on_unpin(dup_b) == 0);
    CHECK(pool.pinned_only_in(dup_a) == 2);
    CHECK(pool.pinned_only_in(dup_b) == 2);
    CHECK(pool.unpin_prefix_blocks(dup_a) == PagedKvStatus::Ok);
    CHECK(pool.reclaimable_on_unpin(dup_b) == 2);
    // Duplicate block entries exceeding the pin refcount are rejected atomically.
    const std::vector<uint32_t> dup_over_unpin = {dup_b.front(), dup_b.front()};
    CHECK(pool.unpin_prefix_blocks(dup_over_unpin) == PagedKvStatus::InvalidArgument);
    CHECK(pool.reclaimable_on_unpin(dup_b) == 2);
    CHECK(pool.unpin_prefix_blocks(dup_b) == PagedKvStatus::Ok);

    // Unpinned blocks (even if owned by an active sequence) cannot be seeded as shared.
    const auto t2 = acquire(pool, 2);
    CHECK(pool.append(t2, 16).status == PagedKvStatus::Ok);
    const uint32_t unpinned_block = sequence(pool, t2).block_table.front();
    const auto t3 = acquire(pool, 3);
    CHECK(pool.seed_shared_prefix(t3, &unpinned_block, 1, 16) == PagedKvStatus::InvalidArgument);
    CHECK(pool.release(t3) == PagedKvStatus::Ok);
    CHECK(pool.release(t2) == PagedKvStatus::Ok);

    CHECK(pool.unpin_prefix_blocks(pin2) == PagedKvStatus::Ok);
    CHECK(pool.free_block_count() == 10);
    CHECK(pool.pinned_only_block_count() == 0);
}

TEST_CASE(PagedKvPoolFixture, exclusive_block_count_tracks_shared_and_pinned_blocks) {
    PagedKvPool pool(/*physical_block_count=*/10, /*max_sequences=*/3, /*block_size=*/16);
    const auto a = acquire(pool, 1);
    CHECK(pool.append(a, 48).status == PagedKvStatus::Ok);  // 3 blocks: 0, 1, 2
    uint32_t excl = 99;
    CHECK(pool.exclusive_block_count(a, excl) == PagedKvStatus::Ok);
    CHECK(excl == 3);

    // Pin blocks 0, 1: only block 2 remains exclusive to `a`.
    std::vector<uint32_t> pinned;
    CHECK(pool.pin_prefix_blocks(a, 2, pinned) == PagedKvStatus::Ok);
    CHECK(pool.exclusive_block_count(a, excl) == PagedKvStatus::Ok);
    CHECK(excl == 1);

    // `b` shares blocks 0, 1 zero-copy with 0 private blocks -> 0 exclusive.
    const auto b = acquire(pool, 2);
    CHECK(pool.seed_shared_prefix(b, pinned.data(), 2, 32) == PagedKvStatus::Ok);
    CHECK(pool.exclusive_block_count(b, excl) == PagedKvStatus::Ok);
    CHECK(excl == 0);

    // Unpinning while both `a` and `b` hold blocks 0, 1 still leaves them shared.
    CHECK(pool.unpin_prefix_blocks(pinned) == PagedKvStatus::Ok);
    CHECK(pool.exclusive_block_count(a, excl) == PagedKvStatus::Ok && excl == 1);
    CHECK(pool.exclusive_block_count(b, excl) == PagedKvStatus::Ok && excl == 0);

    // Once `a` releases, `b` becomes sole owner of blocks 0, 1 -> 2 exclusive.
    CHECK(pool.release(a) == PagedKvStatus::Ok);
    CHECK(pool.exclusive_block_count(b, excl) == PagedKvStatus::Ok && excl == 2);

    // Private reserved blocks also count as exclusive.
    CHECK(pool.reserve_capacity(b, 64) == PagedKvStatus::Ok);  // +2 reserved blocks
    CHECK(pool.exclusive_block_count(b, excl) == PagedKvStatus::Ok && excl == 4);

    CHECK(pool.release(b) == PagedKvStatus::Ok);
    CHECK(pool.exclusive_block_count(b, excl) == PagedKvStatus::StaleHandle);
    CHECK(pool.free_block_count() == 10);
}

TEST_CASE(PagedKvPoolFixture, append_rows_into_parity_and_capacity_reuse) {
    // Parity across block boundaries against append(), plus capacity reuse.
    const uint32_t lengths[] = {0, 1, 15, 16, 17, 32, 33};
    std::vector<int64_t> rows;
    std::vector<int32_t> new_blocks;
    rows.reserve(64);
    new_blocks.reserve(16);
    const int64_t * rows_ptr = rows.data();
    const size_t rows_cap = rows.capacity();
    const int32_t * blocks_ptr = new_blocks.data();
    const size_t blocks_cap = new_blocks.capacity();

    for (uint32_t length : lengths) {
        PagedKvPool ref_pool(8, 2, 16);
        PagedKvPool fast_pool(8, 2, 16);
        const auto ref_h = acquire(ref_pool, 100 + length);
        const auto fast_h = acquire(fast_pool, 100 + length);

        const auto ref_res = ref_pool.append(ref_h, length);
        int first_new_block = 999;
        const auto fast_st = fast_pool.append_rows_into(
            fast_h, length, rows, new_blocks, first_new_block);
        CHECK(ref_res.status == PagedKvStatus::Ok);
        CHECK(fast_st == PagedKvStatus::Ok);
        CHECK(rows.size() == ref_res.write_slots.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            CHECK(rows[i] == static_cast<int64_t>(ref_res.write_slots[i].physical_token_index));
        }

        const auto ref_snap = sequence(ref_pool, ref_h);
        const auto fast_snap = sequence(fast_pool, fast_h);
        CHECK(fast_snap.kv_seq_len == ref_snap.kv_seq_len);
        CHECK(fast_snap.block_table == ref_snap.block_table);
        if (length == 0) {
            CHECK(new_blocks.empty());
            CHECK(first_new_block == -1);
        } else {
            CHECK(first_new_block == 0);
            CHECK(new_blocks.size() == ref_snap.block_table.size());
            for (size_t i = 0; i < new_blocks.size(); ++i) {
                CHECK(new_blocks[i] == static_cast<int32_t>(ref_snap.block_table[i]));
            }
        }
        CHECK(rows.data() == rows_ptr && rows.capacity() == rows_cap);
        CHECK(new_blocks.data() == blocks_ptr && new_blocks.capacity() == blocks_cap);
    }

    // Incremental delta append + failure preservation.
    PagedKvPool pool(4, 2, 16);
    const auto h = acquire(pool, 777);
    int first_new = -1;
    CHECK(pool.append_rows_into(h, 10, rows, new_blocks, first_new) == PagedKvStatus::Ok);
    CHECK(first_new == 0 && new_blocks.size() == 1 && new_blocks[0] == 0);
    // Remaining 6 tokens in block 0: no new blocks.
    CHECK(pool.append_rows_into(h, 6, rows, new_blocks, first_new) == PagedKvStatus::Ok);
    CHECK(first_new == -1 && new_blocks.empty());
    CHECK(rows.size() == 6 && rows.front() == 10 && rows.back() == 15);
    // Failure on expected_start_pos mismatch leaves pool state unchanged.
    CHECK(state_unchanged(pool, h, [&] {
        CHECK(pool.append_rows_into(h, 4, rows, new_blocks, first_new, /*expected_start_pos=*/15u) ==
              PagedKvStatus::InvalidArgument);
    }));
    // Failure on BlocksExhausted leaves pool state unchanged.
    CHECK(state_unchanged(pool, h, [&] {
        CHECK(pool.append_rows_into(h, 64, rows, new_blocks, first_new) ==
              PagedKvStatus::BlocksExhausted);
    }));
    CHECK(pool.release(h) == PagedKvStatus::Ok);
    CHECK(pool.append_rows_into(h, 1, rows, new_blocks, first_new) ==
          PagedKvStatus::StaleHandle);
}

TEST_CASE(PagedKvPoolFixture, unpin_prefix_blocks_stack_and_heap_paths) {
    // Exercise both stack buffer (<= 256 blocks) and heap fallback (> 256 blocks),
    // including duplicate refcount validation.
    for (uint32_t n_blocks : {32u, 256u, 300u}) {
        PagedKvPool pool(/*physical_block_count=*/n_blocks, /*max_sequences=*/2, /*block_size=*/4);
        const auto h = acquire(pool, 1);
        CHECK(pool.append(h, n_blocks * 4).status == PagedKvStatus::Ok);
        std::vector<uint32_t> pin_a, pin_b;
        CHECK(pool.pin_prefix_blocks(h, n_blocks, pin_a) == PagedKvStatus::Ok);
        CHECK(pool.pin_prefix_blocks(h, n_blocks, pin_b) == PagedKvStatus::Ok);
        CHECK(pool.release(h) == PagedKvStatus::Ok);
        CHECK(pool.free_block_count() == 0);
        CHECK(pool.pinned_only_block_count() == n_blocks);

        // Over-unpinning a duplicated entry fails atomically without altering refcounts.
        std::vector<uint32_t> bad = pin_a;
        bad.push_back(pin_a.front());
        bad.push_back(pin_a.front());
        CHECK(pool.unpin_prefix_blocks(bad) == PagedKvStatus::InvalidArgument);
        CHECK(pool.pinned_only_block_count() == n_blocks);

        CHECK(pool.unpin_prefix_blocks(pin_a) == PagedKvStatus::Ok);
        CHECK(pool.pinned_only_block_count() == n_blocks);
        CHECK(pool.free_block_count() == 0);

        CHECK(pool.unpin_prefix_blocks(pin_b) == PagedKvStatus::Ok);
        CHECK(pool.pinned_only_block_count() == 0);
        CHECK(pool.free_block_count() == n_blocks);
    }
}
