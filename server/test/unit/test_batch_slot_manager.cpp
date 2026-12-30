// Host-side unit test for Qwen35SlotManager (concurrent decode slots).
//
// Mirrors test_paged_kv_pool: no model, ggml, or GPU required. Covers the
// admission checks, atomic prompt-plus-headroom reservation, rolling decode
// protection, block-table deltas, exhaustion atomicity, and pool-handle
// lifecycle across retire.

#include "qwen35/batching/qwen35_slot_manager.h"
#include "host_check.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

using namespace luce::common;

static int g_checks = 0;

static SamplerCfg greedy_sampler() {
    return SamplerCfg{};
}

static std::vector<int32_t> prompt_tokens(int count) {
    return std::vector<int32_t>((size_t)count, 1);
}

static BatchEngine::AdmitResult admit(
        Qwen35SlotManager & manager, uint64_t request_id,
        const std::vector<int32_t> & prompt, const SamplerCfg & sampler) {
    return manager.admit(
        request_id, prompt, sampler);
}

static bool is_admitted(const BatchEngine::AdmitResult & result) {
    return result.status == BatchEngine::AdmitResult::Status::admitted;
}

static bool is_busy(const BatchEngine::AdmitResult & result) {
    return result.status == BatchEngine::AdmitResult::Status::busy;
}

int main() {
    // Destroying the manager retires any requests still active in its pool.
    {
        PagedKvPool pool(/*physical_block_count=*/4, /*max_sequences=*/2,
                         /*block_size=*/16);
        {
            Qwen35SlotManager mgr(pool, /*max_ctx=*/64);
            auto active = admit(mgr, 1, prompt_tokens(20), greedy_sampler());
            CHECK(is_admitted(active));
            CHECK(pool.active_sequence_count() == 1);
            CHECK(pool.free_block_count() == 1);
        }
        CHECK(pool.active_sequence_count() == 0);
        CHECK(pool.free_block_count() == 4);
    }

    // A copied prefix checkpoint resumes into freshly-owned pages. The
    // checkpoint never lends its original physical blocks to the new request:
    // the slot consumes its own admission reservation, exposes the resulting
    // block-table delta, and starts the remaining prefill at the restored
    // logical position.
    {
        PagedKvPool pool(/*physical_block_count=*/8, /*max_sequences=*/2,
                         /*block_size=*/16);
        Qwen35SlotManager mgr(pool, /*max_ctx=*/64);
        const std::vector<int32_t> prompt = prompt_tokens(40);

        auto first = admit(mgr, 1, prompt, greedy_sampler());
        CHECK(is_admitted(first));
        auto original = mgr.append_prefill(first.slot, 24);
        CHECK(original.ok && original.rows.front() == 0 &&
              original.rows.back() == 23);

        auto restored = admit(mgr, 2, prompt, greedy_sampler());
        CHECK(is_admitted(restored));
        auto seeded = mgr.seed_restored_prefix(restored.slot, 24);
        CHECK(seeded.ok && seeded.rows.size() == 24);
        for (int64_t row : seeded.rows) {
            CHECK(std::find(original.rows.begin(), original.rows.end(), row) ==
                  original.rows.end());
        }
        CHECK(mgr.slot(restored.slot).cur_pos == 24);
        CHECK(mgr.slot(restored.slot).prefilling());
        CHECK(seeded.first_new_block == 0 && seeded.new_blocks.size() == 2);
        mgr.retire(first.slot);

        auto suffix = mgr.append_prefill(restored.slot, 16);
        CHECK(suffix.ok && suffix.rows.size() == 16);
        CHECK(mgr.slot(restored.slot).cur_pos == 40);
        mgr.commit_prefill(restored.slot);
        CHECK(mgr.slot(restored.slot).decoding());
    }

    // 8 blocks x 16 tokens = 128 pool tokens, 2 slots, per-seq max_ctx 64.
    {
        PagedKvPool pool(/*physical_block_count=*/8, /*max_sequences=*/2,
                         /*block_size=*/16);
        Qwen35SlotManager mgr(pool, /*max_ctx=*/64);
        CHECK(mgr.slot_count() == 2);
        CHECK(mgr.max_context() == 64);
        CHECK(!mgr.is_active(0) && !mgr.is_active(1));

        // Invalid asks are hard errors, not busy.
        CHECK(!is_admitted(admit(mgr, 1, prompt_tokens(0), greedy_sampler())));
        CHECK(!is_admitted(admit(mgr, 1, prompt_tokens(65), greedy_sampler())));
        CHECK(!mgr.is_active(0) && !mgr.is_active(1));
        CHECK(pool.active_sequence_count() == 0);

        // Admission reserves the prompt's two blocks plus its next decode page
        // without advancing logical length; chunked append consumes only the
        // prompt portion of that private reservation.
        const std::vector<int32_t> admitted_prompt = prompt_tokens(20);
        auto a = admit(mgr, 1, admitted_prompt, greedy_sampler());
        CHECK(is_admitted(a) && !is_busy(a));
        CHECK(a.slot == 0);
        CHECK(pool.free_block_count() == 5);
        CHECK(mgr.is_active(0));
        CHECK(mgr.slot(0).sample_history == admitted_prompt);

        // Prompt allocation follows the chunks actually scheduled. The first
        // ten rows open block 0; the next ten consume its tail and open block
        // 1, returning only that block-table delta.
        auto p0 = mgr.append_prefill(a.slot, 10);
        CHECK(p0.ok);
        CHECK(p0.rows.size() == 10 && p0.rows.front() == 0 &&
              p0.rows.back() == 9);
        CHECK(p0.first_new_block == 0 && p0.new_blocks.size() == 1 &&
              p0.new_blocks[0] == 0);
        CHECK(pool.free_block_count() == 5);
        auto p1 = mgr.append_prefill(a.slot, 10);
        CHECK(p1.ok);
        CHECK(p1.rows.size() == 10 && p1.rows.front() == 10 &&
              p1.rows.back() == 19);
        CHECK(p1.first_new_block == 1 && p1.new_blocks.size() == 1 &&
              p1.new_blocks[0] == 1);
        CHECK(pool.free_block_count() == 5);
        mgr.commit_prefill(0);
        CHECK(mgr.slot(0).cur_pos == 20);

        auto st = mgr.append_token(0, /*fed_token=*/42);
        CHECK(st.ok);
        CHECK(st.position == 20);
        CHECK(st.physical_row == 20);     // tail of the prompt's last block
        CHECK(st.new_block < 0 && st.new_block_index < 0);
        CHECK(mgr.slot(0).cur_pos == 20);
        CHECK(mgr.slot(0).sample_history.size() == 20);
        CHECK(mgr.slot(0).staged_tokens.size() == 1 &&
              mgr.slot(0).staged_tokens.back() == 42);
        mgr.commit_step(0);
        CHECK(mgr.slot(0).cur_pos == 21);
        CHECK(mgr.slot(0).sample_history.size() == 21 &&
              mgr.slot(0).sample_history.back() == 42);
        CHECK(mgr.slot(0).staged_tokens.empty());

        // Second admission lands in slot 1 with non-identity rows.
        auto b = admit(mgr, 2, prompt_tokens(20), greedy_sampler());
        CHECK(is_admitted(b) && b.slot == 1);
        auto pb = mgr.append_prefill(b.slot, 20);
        CHECK(pb.ok && pb.rows.front() != 0);
        mgr.commit_prefill(1);

        // Third admission: no free slot -> busy.
        auto c = admit(mgr, 3, prompt_tokens(8), greedy_sampler());
        CHECK(!is_admitted(c) && is_busy(c));

        // Retire frees the slot AND the pool blocks.
        const uint32_t free_before = pool.free_block_count();
        mgr.retire(0);
        CHECK(!mgr.is_active(0));
        CHECK(pool.free_block_count() > free_before);
        CHECK(mgr.is_active(1));

        // The freed slot admits again.
        auto d = admit(mgr, 3, prompt_tokens(8), greedy_sampler());
        CHECK(is_admitted(d) && d.slot == 0);

        // Inactive-slot calls are safe no-ops.
        mgr.retire(0);
        mgr.retire(0);
        CHECK(!mgr.append_prefill(0, 1).ok);
        CHECK(!mgr.append_token(0, 1).ok);
        mgr.commit_step(0);
        mgr.retire(-1);
        mgr.retire(99);
    }

    // A physically impossible headroom page does not make an otherwise useful
    // prompt impossible: this one-block pool falls back to prompt-only.
    {
        PagedKvPool pool(/*physical_block_count=*/1,
                         /*max_sequences=*/2, /*block_size=*/16);
        Qwen35SlotManager mgr(pool, /*max_ctx=*/128);
        auto a = admit(mgr, 1, prompt_tokens(8), greedy_sampler());
        CHECK(is_admitted(a));
        CHECK(pool.free_block_count() == 0);
        CHECK(mgr.append_prefill(a.slot, 8).ok);
        CHECK(pool.free_block_count() == 0);
    }

    // Busy-vs-never-fits classification against a small pool.
    {
        // 4 blocks x 16 = 64 pool tokens, 2 slots, max_ctx 64.
        PagedKvPool pool(4, 2, /*block_size=*/16);
        Qwen35SlotManager mgr(pool, 64);

        // A near-limit prompt needs no additional physical page before max_ctx.
        auto exact = admit(mgr, 1, prompt_tokens(60), greedy_sampler());
        CHECK(is_admitted(exact) && mgr.max_context() == 64);
        CHECK(pool.free_block_count() == 0);
        CHECK(mgr.append_prefill(exact.slot, 60).ok);
        mgr.retire(exact.slot);

        // Occupy most of the pool, then a second request that WOULD fit an
        // empty pool reports busy (blocks held by a live sequence).
        auto big = admit(mgr, 2, prompt_tokens(48), greedy_sampler());  // 3 prompt + 1 headroom
        CHECK(is_admitted(big));
        CHECK(mgr.append_prefill(big.slot, 48).ok);
        auto blocked = admit(mgr, 3, prompt_tokens(32), greedy_sampler());  // 2 blocks
        CHECK(!is_admitted(blocked) && is_busy(blocked));
        mgr.retire(big.slot);
        auto now_fits = admit(mgr, 3, prompt_tokens(32), greedy_sampler());
        CHECK(is_admitted(now_fits));
    }

    // Never-fits: a prompt beyond the WHOLE pool is a hard error, not
    // busy — waiting for a drain could never help.
    {
        // 4 blocks x 16 = 64 pool tokens, but max_ctx allows asking for more.
        PagedKvPool pool(4, 2, /*block_size=*/16);
        Qwen35SlotManager mgr(pool, /*max_ctx=*/128);
        auto never = admit(mgr, 1, prompt_tokens(100), greedy_sampler());
        CHECK(never.status == BatchEngine::AdmitResult::Status::capacity_exceeded); // prompt 100 > pool 64
        CHECK(pool.active_sequence_count() == 0);

        // Impossibility wins over temporary slot pressure: do not queue an
        // oversized prompt merely because every sequence slot is occupied.
        auto live = admit(mgr, 2, prompt_tokens(16), greedy_sampler());
        CHECK(is_admitted(live));
        auto live2 = admit(mgr, 3, prompt_tokens(16), greedy_sampler());
        CHECK(is_admitted(live2));
        auto still_never = admit(mgr, 4, prompt_tokens(100), greedy_sampler());
        CHECK(!is_admitted(still_never) && !is_busy(still_never));
    }

    // Aggregate prompt reservations prevent two partial prefills from
    // consuming the same capacity and reaching a no-progress deadlock.
    {
        PagedKvPool pool(/*physical_block_count=*/4,
                         /*max_sequences=*/3, /*block_size=*/16);
        Qwen35SlotManager mgr(pool, /*max_ctx=*/64);
        auto a = admit(mgr, 1, prompt_tokens(48), greedy_sampler());
        CHECK(is_admitted(a));
        CHECK(pool.free_block_count() == 0);

        // The second prompt fits the whole pool, but cannot reserve its prompt
        // plus headroom while the first request owns all four pages. It never
        // becomes a second partially-filled live slot.
        auto later = admit(mgr, 2, prompt_tokens(32), greedy_sampler());
        CHECK(!is_admitted(later) && is_busy(later));
        CHECK(pool.active_sequence_count() == 1);

        auto first_chunk = mgr.append_prefill(a.slot, 16);
        CHECK(first_chunk.ok);
        CHECK(pool.free_block_count() == 0);
        // Consuming a reserved page does not make it available to another
        // admission, and appending past the admitted prompt is a hard error.
        later = admit(mgr, 2, prompt_tokens(32), greedy_sampler());
        CHECK(!is_admitted(later) && is_busy(later));
        auto too_much = mgr.append_prefill(a.slot, 33);
        CHECK(!too_much.ok);
        auto final_chunk = mgr.append_prefill(a.slot, 32);
        CHECK(final_chunk.ok);
        mgr.commit_prefill(a.slot);

        mgr.retire(a.slot);
        CHECK(pool.free_block_count() == 4);
        later = admit(mgr, 2, prompt_tokens(32), greedy_sampler());
        CHECK(is_admitted(later));
        mgr.retire(later.slot);
    }

    // When the entire physical pool cannot hold one prompt page plus one decode
    // page, admission falls back to prompt-only and exhaustion stays retryable.
    {
        PagedKvPool pool(/*physical_block_count=*/1,
                         /*max_sequences=*/1, /*block_size=*/16);
        Qwen35SlotManager mgr(pool, /*max_ctx=*/32);
        auto a = admit(mgr, 1, prompt_tokens(16), greedy_sampler());
        CHECK(is_admitted(a));
        CHECK(mgr.append_prefill(a.slot, 16).ok);
        mgr.commit_prefill(a.slot);
        auto decode_blocked = mgr.append_token(a.slot, 77);
        CHECK(!decode_blocked.ok && decode_blocked.busy);
        CHECK(mgr.slot(a.slot).sample_history == prompt_tokens(16));
        CHECK(mgr.slot(a.slot).cur_pos == 16);
    }

    // Rolling headroom has priority over younger admission. Even when a
    // decoder consumes its reserved page while the pool is full, blocks freed
    // later are topped up for that decoder before a new prompt can claim them.
    {
        PagedKvPool pool(/*physical_block_count=*/4,
                         /*max_sequences=*/2, /*block_size=*/16);
        Qwen35SlotManager mgr(pool, /*max_ctx=*/48);
        auto older = admit(mgr, 1, prompt_tokens(16), greedy_sampler());
        auto peer = admit(mgr, 2, prompt_tokens(16), greedy_sampler());
        CHECK(is_admitted(older) && is_admitted(peer));
        CHECK(pool.free_block_count() == 0);
        CHECK(mgr.append_prefill(older.slot, 16).ok);
        CHECK(mgr.append_prefill(peer.slot, 16).ok);
        mgr.commit_prefill(older.slot);
        mgr.commit_prefill(peer.slot);

        // Enter the initially reserved next page. No block is free yet to
        // replenish a third page, but this decode token still succeeds.
        auto enter_second = mgr.append_token(older.slot, 70);
        CHECK(enter_second.ok && enter_second.new_block >= 0);
        mgr.commit_step(older.slot);
        PagedKvSequenceSnapshot snapshot;
        CHECK(pool.sequence(mgr.slot(older.slot).handle, snapshot) ==
              PagedKvStatus::Ok);
        CHECK(snapshot.block_table.size() == 2);
        CHECK(snapshot.reserved_block_count == 0);

        // Retirement frees two pages. A younger admission first restores the
        // older decoder's third-page reserve, then reports busy because only
        // one page remains for its own two-page admission.
        mgr.retire(peer.slot);
        CHECK(pool.free_block_count() == 2);
        auto younger = admit(mgr, 3, prompt_tokens(16), greedy_sampler());
        CHECK(!is_admitted(younger) && is_busy(younger));
        CHECK(pool.sequence(mgr.slot(older.slot).handle, snapshot) ==
              PagedKvStatus::Ok);
        CHECK(snapshot.reserved_block_count == 1);
        CHECK(pool.free_block_count() == 1);

        // The protected third page remains consumable at the next boundary.
        for (int i = 0; i < 15; ++i) {
            CHECK(mgr.append_token(older.slot, 71 + i).ok);
            mgr.commit_step(older.slot);
        }
        auto enter_third = mgr.append_token(older.slot, 99);
        CHECK(enter_third.ok && enter_third.new_block >= 0);
        mgr.commit_step(older.slot);

        mgr.retire(older.slot);
        younger = admit(mgr, 3, prompt_tokens(16), greedy_sampler());
        CHECK(is_admitted(younger));
    }

    // A row whose current append fits its existing page must not consume the
    // last free block as speculative future headroom before a later row that
    // needs that block for its current append. Rolling top-up is therefore an
    // admission-wide operation, never a side effect of append_token().
    {
        PagedKvPool pool(/*physical_block_count=*/5,
                         /*max_sequences=*/3, /*block_size=*/4);
        Qwen35SlotManager mgr(pool, /*max_ctx=*/16);
        auto first = admit(mgr, 1, prompt_tokens(4), greedy_sampler());
        auto boundary = admit(mgr, 2, prompt_tokens(4), greedy_sampler());
        CHECK(is_admitted(first) && is_admitted(boundary));

        PagedKvSequenceHandle blocker;
        CHECK(pool.acquire_reserved(99, /*token_capacity=*/4, blocker) ==
              PagedKvStatus::Ok);
        CHECK(pool.free_block_count() == 0);
        CHECK(mgr.append_prefill(first.slot, 4).ok);
        CHECK(mgr.append_prefill(boundary.slot, 4).ok);
        mgr.commit_prefill(first.slot);
        mgr.commit_prefill(boundary.slot);

        auto first_second_page = mgr.append_token(first.slot, 10);
        CHECK(first_second_page.ok && first_second_page.new_block_index == 1);
        mgr.commit_step(first.slot);  // position 5, inside its second page
        for (int i = 0; i < 4; ++i) {
            CHECK(mgr.append_token(boundary.slot, 20 + i).ok);
            mgr.commit_step(boundary.slot);
        }
        CHECK(mgr.slot(boundary.slot).cur_pos == 8);  // needs page 3 next

        CHECK(pool.release(blocker) == PagedKvStatus::Ok);
        CHECK(pool.free_block_count() == 1);
        CHECK(mgr.append_token(first.slot, 30).ok);
        CHECK(pool.free_block_count() == 1);
        auto boundary_append = mgr.append_token(boundary.slot, 31);
        CHECK(boundary_append.ok && boundary_append.new_block_index == 2);
        CHECK(pool.free_block_count() == 0);
    }

    {
        PagedKvPool pool(8, 1, /*block_size=*/4);
        Qwen35SlotManager mgr(pool, /*max_ctx=*/32);
        auto a = admit(mgr, 1, prompt_tokens(3), greedy_sampler());
        CHECK(is_admitted(a));
        CHECK(mgr.append_prefill(a.slot, 3).ok);
        mgr.commit_prefill(a.slot);

        const int32_t accepted[] = {41, 42, 43, 44, 45, 46};
        auto staged = mgr.append_tokens(a.slot, accepted, 6);
        CHECK(staged.ok && staged.count == 6);
        CHECK(staged.position == 3 && staged.physical_rows.size() == 6);
        CHECK(staged.first_new_block == 1 && staged.new_blocks.size() == 2);
        CHECK(mgr.slot(a.slot).cur_pos == 3);
        CHECK(mgr.slot(a.slot).sample_history.size() == 3);
        CHECK(mgr.slot(a.slot).staged_tokens ==
              std::vector<int32_t>(accepted, accepted + 6));
        CHECK(!mgr.append_token(a.slot, 99).ok);

        const uint32_t free_while_staged = pool.free_block_count();
        mgr.retire(a.slot);
        CHECK(!mgr.is_active(a.slot));
        CHECK(pool.free_block_count() > free_while_staged);

        a = admit(mgr, 2, prompt_tokens(3), greedy_sampler());
        CHECK(is_admitted(a));
        CHECK(mgr.append_prefill(a.slot, 3).ok);
        mgr.commit_prefill(a.slot);
        staged = mgr.append_tokens(a.slot, accepted, 6);
        CHECK(staged.ok);
        mgr.commit_step(a.slot);
        CHECK(mgr.slot(a.slot).cur_pos == 9);
        CHECK(mgr.slot(a.slot).staged_tokens.empty());
        CHECK(mgr.slot(a.slot).sample_history.size() == 9);
        CHECK(std::equal(
            accepted, accepted + 6,
            mgr.slot(a.slot).sample_history.end() - 6));
    }

    {
        PagedKvPool pool(4, 1, 16);
        Qwen35SlotManager mgr(pool, 64);
        auto a = admit(mgr, 1, prompt_tokens(15), greedy_sampler());
        CHECK(is_admitted(a));
        CHECK(mgr.append_prefill(a.slot, 15).ok);
        mgr.commit_prefill(a.slot);

        PagedKvSequenceSnapshot before;
        CHECK(pool.sequence(mgr.slot(a.slot).handle, before) ==
              PagedKvStatus::Ok);
        const uint32_t free_before = pool.free_block_count();
        const int32_t accepted[] = {41, 42, 43, 44, 45, 46, 47, 48};
        const auto staged = mgr.append_tokens(a.slot, accepted, 8);
        CHECK(staged.ok && staged.new_blocks.size() == 1);
        CHECK(mgr.rollback_step(a.slot));
        CHECK(mgr.slot(a.slot).cur_pos == 15);
        CHECK(mgr.slot(a.slot).sample_history == prompt_tokens(15));
        CHECK(mgr.slot(a.slot).staged_tokens.empty());

        PagedKvSequenceSnapshot after;
        CHECK(pool.sequence(mgr.slot(a.slot).handle, after) ==
              PagedKvStatus::Ok);
        CHECK(after.kv_seq_len == before.kv_seq_len);
        CHECK(after.block_table == before.block_table);
        CHECK(after.reserved_block_count == before.reserved_block_count);
        CHECK(pool.free_block_count() == free_before);

        const auto restaged = mgr.append_tokens(a.slot, accepted, 8);
        CHECK(restaged.ok);
        CHECK(restaged.physical_rows == staged.physical_rows);
        mgr.commit_step(a.slot);
        CHECK(mgr.slot(a.slot).cur_pos == 23);
    }

    // Context exhaustion: append_token refuses past max_ctx.
    {
        PagedKvPool pool(4, 1, /*block_size=*/16);
        Qwen35SlotManager mgr(pool, /*max_ctx=*/17);
        auto a = admit(mgr, 1, prompt_tokens(16), greedy_sampler());
        CHECK(is_admitted(a));
        CHECK(mgr.append_prefill(a.slot, 16).ok);
        mgr.commit_prefill(0);
        auto s1 = mgr.append_token(0, 7);   // position 16 (== max_ctx-1)
        CHECK(s1.ok && s1.position == 16);
        CHECK(s1.new_block == 1 && s1.new_block_index == 1);
        mgr.commit_step(0);
        auto s2 = mgr.append_token(0, 8);   // cur_pos == max_ctx -> refuse
        CHECK(!s2.ok);
    }

    // Prefilling lifecycle: an admitted slot stays out of the decode batch
    // until commit_prefill() makes its first sampled token available.
    {
        PagedKvPool pool(8, 2, /*block_size=*/16);
        Qwen35SlotManager mgr(pool, 64);
        auto a = admit(mgr, 1, prompt_tokens(20), greedy_sampler());
        CHECK(is_admitted(a));
        CHECK(mgr.is_prefilling(a.slot));
        CHECK(mgr.is_active(a.slot));
        CHECK(mgr.decoding_count() == 0);
        CHECK(!mgr.append_token(a.slot, 42).ok);

        CHECK(mgr.append_prefill(a.slot, 20).ok);
        mgr.commit_prefill(a.slot);
        CHECK(!mgr.is_prefilling(a.slot));
        CHECK(mgr.decoding_count() == 1);
        CHECK(mgr.append_token(a.slot, 42).ok);
        CHECK(!mgr.append_prefill(a.slot, 1).ok);

        // A second admission can prefill while the first slot decodes.
        auto b = admit(mgr, 2, prompt_tokens(20), greedy_sampler());
        CHECK(is_admitted(b));
        CHECK(mgr.is_active(a.slot) && mgr.is_active(b.slot));
        CHECK(mgr.decoding_count() == 1);

        // Retiring during prefill clears the state before slot reuse.
        mgr.retire(b.slot);
        CHECK(!mgr.is_prefilling(b.slot));
        auto c = admit(mgr, 3, prompt_tokens(8), greedy_sampler());
        CHECK(is_admitted(c) && c.slot == b.slot);
        CHECK(mgr.is_prefilling(c.slot));
    }

    // Seeded sampling RNG is deterministic per admission. The sampler alone
    // decides: a seed is honoured exactly when needs_logit_processing() says
    // the slot actually draws, so there is no way to ask for seeded sampling
    // and be given argmax (or the reverse).
    {
        PagedKvPool pool(4, 1, /*block_size=*/16);
        Qwen35SlotManager mgr(pool, 64);
        SamplerCfg cfg = greedy_sampler();
        cfg.temp = 0.7f;            // needs_logit_processing() -> true
        cfg.seed = 1234;
        CHECK(cfg.needs_logit_processing());
        auto a = admit(mgr, 1, prompt_tokens(4), cfg);
        CHECK(is_admitted(a));
        const uint64_t first = mgr.slot(0).rng();
        mgr.retire(0);
        auto b = admit(mgr, 2, prompt_tokens(4), cfg);
        CHECK(is_admitted(b));
        CHECK(mgr.slot(0).rng() == first);

        // A different seed is a different stream.
        mgr.retire(0);
        cfg.seed = 5678;
        auto c = admit(mgr, 3, prompt_tokens(4), cfg);
        CHECK(is_admitted(c));
        CHECK(mgr.slot(0).rng() != first);

        // An explicit zero is a valid deterministic seed, not a request for
        // entropy.
        mgr.retire(0);
        cfg.seed = 0;
        cfg.has_seed = true;
        auto zero_a = admit(mgr, 4, prompt_tokens(4), cfg);
        CHECK(is_admitted(zero_a));
        const uint64_t zero_first = mgr.slot(0).rng();
        mgr.retire(0);
        auto zero_b = admit(mgr, 5, prompt_tokens(4), cfg);
        CHECK(is_admitted(zero_b));
        CHECK(mgr.slot(0).rng() == zero_first);
    }

    // A sampled request without a seed draws a fresh stream per admission,
    // like the single-lane backends: concurrent requests differ, and so does
    // the next request in a reused slot. Before this, every unseeded request
    // started from seed 0, so one prompt sampled N times gave one answer.
    {
        PagedKvPool pool(4, 2, /*block_size=*/16);
        Qwen35SlotManager mgr(pool, 64);
        SamplerCfg cfg = greedy_sampler();
        cfg.temp = 1.0f;            // sampled, no seed field in the request
        CHECK(cfg.needs_logit_processing());
        auto a = admit(mgr, 1, prompt_tokens(4), cfg);
        auto b = admit(mgr, 2, prompt_tokens(4), cfg);
        CHECK(is_admitted(a) && is_admitted(b));
        const uint64_t a_first = mgr.slot(a.slot).rng();
        CHECK(a_first != mgr.slot(b.slot).rng());
        mgr.retire(a.slot);
        auto c = admit(mgr, 3, prompt_tokens(4), cfg);
        CHECK(is_admitted(c) && c.slot == a.slot);
        CHECK(mgr.slot(c.slot).rng() != a_first);
    }

    // A greedy sampler never draws, so its seed is irrelevant and admission
    // must not depend on one being present.
    {
        PagedKvPool pool(4, 1, /*block_size=*/16);
        Qwen35SlotManager mgr(pool, 64);
        SamplerCfg cfg = greedy_sampler();
        cfg.seed = 1234;
        CHECK(!cfg.needs_logit_processing());
        auto a = admit(mgr, 1, prompt_tokens(4), cfg);
        CHECK(is_admitted(a));
        CHECK(!mgr.slot(0).sampler.needs_logit_processing());
    }

    // Long-prefill policy follows active request length and clears on retire.
    {
        PagedKvPool pool(128, 2, /*block_size=*/16);
        Qwen35SlotManager mgr(pool, 2048);
        CHECK(!mgr.has_prefill_prompt_at_least(768));
        auto short_req =
            admit(mgr, 201, prompt_tokens(512), greedy_sampler());
        CHECK(is_admitted(short_req));
        CHECK(!mgr.has_prefill_prompt_at_least(768));
        auto long_req =
            admit(mgr, 202, prompt_tokens(800), greedy_sampler());
        CHECK(is_admitted(long_req));
        CHECK(mgr.has_prefill_prompt_at_least(768));
        mgr.retire(long_req.slot);
        CHECK(!mgr.has_prefill_prompt_at_least(768));
    }

    // A decode round either reserves every lane or moves no capacity. This
    // protects the pre-compute suspension boundary, including chain growth.
    {
        PagedKvPool pool(6, 2, 4);
        Qwen35SlotManager mgr(pool, 32);
        auto a = admit(mgr, 1, prompt_tokens(4), greedy_sampler());
        auto b = admit(mgr, 2, prompt_tokens(4), greedy_sampler());
        CHECK(is_admitted(a) && is_admitted(b));
        CHECK(mgr.append_prefill(a.slot, 4).ok);
        CHECK(mgr.append_prefill(b.slot, 4).ok);
        mgr.commit_prefill(a.slot);
        mgr.commit_prefill(b.slot);
        CHECK(pool.free_block_count() == 2);
        CHECK(!mgr.reserve_decode({9, 9})); // each would need two more pages
        CHECK(pool.free_block_count() == 2);
        CHECK(mgr.slot(a.slot).cur_pos == 4 && mgr.slot(b.slot).cur_pos == 4);
        CHECK(mgr.reserve_decode({5, 5}));
        CHECK(pool.free_block_count() == 0);
        const auto saved_rng = mgr.slot(b.slot).rng;
        CHECK(mgr.detach_kv(b.slot));
        CHECK(pool.free_block_count() == 3 && pool.active_sequence_count() == 2);
        CHECK(mgr.slot(b.slot).suspended());
        CHECK(!mgr.reserve_decode({1, 1})); // suspended rows cannot execute
        CHECK(mgr.reserve_decode({1, 0}));
        CHECK(mgr.attach_kv(b.slot));
        CHECK(mgr.slot(b.slot).decoding() && mgr.slot(b.slot).cur_pos == 4);
        CHECK(mgr.slot(b.slot).rng == saved_rng);
    }

    // Eviction without a checkpoint parks the slot like a suspension but
    // frees every block; resume replays the folded history through prefill.
    {
        PagedKvPool pool(6, 2, 4);
        Qwen35SlotManager mgr(pool, 32);
        auto a = admit(mgr, 1, prompt_tokens(4), greedy_sampler());
        auto b = admit(mgr, 2, prompt_tokens(4), greedy_sampler());
        CHECK(is_admitted(a) && is_admitted(b));
        CHECK(mgr.append_prefill(a.slot, 4).ok);
        CHECK(mgr.append_prefill(b.slot, 4).ok);
        mgr.commit_prefill(a.slot);
        mgr.commit_prefill(b.slot);
        CHECK(mgr.append_token(b.slot, 41).ok);
        mgr.commit_step(b.slot);
        // Preserve an advanced RNG, not merely its initial seed.
        mgr.slot(b.slot).rng.discard(17);
        const auto saved_rng = mgr.slot(b.slot).rng;

        // A staged step boundary forbids eviction, as suspension does.
        CHECK(mgr.append_token(a.slot, 7).ok);
        CHECK(!mgr.evict_for_recompute(a.slot, -1));
        CHECK(mgr.rollback_step(a.slot));

        CHECK(mgr.evict_for_recompute(b.slot, /*pending_token=*/42));
        CHECK(mgr.slot(b.slot).recomputing() && mgr.slot(b.slot).parked());
        CHECK(pool.free_block_count() == 4 && pool.active_sequence_count() == 2);
        CHECK(mgr.slot(b.slot).prompt_len == 6 && mgr.slot(b.slot).cur_pos == 0);
        CHECK((mgr.slot(b.slot).sample_history ==
               std::vector<int32_t>{1, 1, 1, 1, 41, 42}));
        CHECK(mgr.slot(b.slot).rng == saved_rng);
        CHECK(!mgr.evict_for_recompute(b.slot, -1)); // already parked

        // Parked slots keep admission exclusion and stay out of decode.
        CHECK(is_busy(admit(mgr, 3, prompt_tokens(4), greedy_sampler())));
        CHECK(mgr.reserve_decode({1, 0}));
        CHECK(!mgr.reserve_decode({1, 1}));

        // Resume needs the folded history plus one growth block per resident:
        // 3 blocks (10 tokens) + 1 (A) + 1 (itself) > 4 free.
        CHECK(!mgr.kv_restore_feasible(b.slot));
        mgr.retire(a.slot);
        CHECK(mgr.kv_restore_feasible(b.slot));
        CHECK(mgr.resume_recompute(b.slot));
        CHECK(mgr.slot(b.slot).prefilling());
        CHECK(mgr.append_prefill(b.slot, 6).ok);
        mgr.commit_prefill(b.slot);
        CHECK(mgr.slot(b.slot).decoding() && mgr.slot(b.slot).cur_pos == 6);
        CHECK(mgr.slot(b.slot).generated_tokens() == 2);
        CHECK(mgr.append_token(b.slot, 50).ok);
        mgr.commit_step(b.slot);
        CHECK(mgr.slot(b.slot).generated_tokens() == 3);
        // A second replay must still count from the original prompt, including
        // the newly folded pending token, even while prefill is incomplete.
        CHECK(mgr.evict_for_recompute(b.slot, 51));
        CHECK(mgr.slot(b.slot).generated_tokens() == 4);
        CHECK(mgr.resume_recompute(b.slot));
        CHECK(mgr.append_prefill(b.slot, 4).ok);
        CHECK(mgr.slot(b.slot).generated_tokens() == 4);
        CHECK(mgr.append_prefill(b.slot, 4).ok);
        mgr.commit_prefill(b.slot);
        CHECK(mgr.slot(b.slot).generated_tokens() == 4);
        CHECK(mgr.slot(b.slot).rng == saved_rng);
        CHECK((mgr.slot(b.slot).sample_history ==
               std::vector<int32_t>{1, 1, 1, 1, 41, 42, 50, 51}));
        mgr.retire(b.slot);
        auto c = admit(mgr, 3, prompt_tokens(2), greedy_sampler());
        CHECK(is_admitted(c));
        CHECK(mgr.slot(c.slot).generated_tokens() == 0);
        CHECK(mgr.append_prefill(c.slot, 2).ok);
        mgr.commit_prefill(c.slot);
        CHECK(mgr.append_token(c.slot, 60).ok);
        mgr.commit_step(c.slot);
        CHECK(mgr.slot(c.slot).generated_tokens() == 1);
    }

    // A checkpointed suspension still converts to recompute (e.g. after a
    // failed copy-back): the history fold is identical.
    {
        PagedKvPool pool(6, 2, 4);
        Qwen35SlotManager mgr(pool, 32);
        auto a = admit(mgr, 1, prompt_tokens(4), greedy_sampler());
        CHECK(is_admitted(a));
        CHECK(mgr.append_prefill(a.slot, 4).ok);
        mgr.commit_prefill(a.slot);
        CHECK(mgr.detach_kv(a.slot));
        CHECK(mgr.slot(a.slot).suspended());
        CHECK(mgr.evict_for_recompute(a.slot, 42));
        CHECK(mgr.slot(a.slot).recomputing());
        CHECK(mgr.slot(a.slot).prompt_len == 5);
        CHECK(mgr.resume_recompute(a.slot));
        CHECK(mgr.append_prefill(a.slot, 5).ok);
        mgr.commit_prefill(a.slot);
        CHECK(mgr.slot(a.slot).decoding() && mgr.slot(a.slot).cur_pos == 5);
        CHECK(mgr.slot(a.slot).generated_tokens() == 1);
    }

    // A history that can never fit the pool alone refuses eviction, so the
    // caller terminates it instead of parking a request that cannot resume.
    {
        PagedKvPool pool(8, 1, 4);
        Qwen35SlotManager mgr(pool, 32);
        auto a = admit(mgr, 1, prompt_tokens(32), greedy_sampler());
        CHECK(is_admitted(a));
        CHECK(mgr.append_prefill(a.slot, 32).ok);
        mgr.commit_prefill(a.slot);
        CHECK(!mgr.evict_for_recompute(a.slot, 42)); // 33 > max_ctx
        CHECK(mgr.evict_for_recompute(a.slot, -1));  // exactly max_ctx
        CHECK(mgr.slot(a.slot).recomputing());
        CHECK(mgr.resume_recompute(a.slot));         // headroom clamps to 32
        CHECK(mgr.slot(a.slot).prefilling());
    }

    // Hysteresis margin for kv_restore_feasible(), kv_offload_footprint() with
    // shared blocks, rollback_prefill() recovery, and StagedAppends RAII guard.
    {
        PagedKvPool pool(20, 3, /*block_size=*/4);
        BatchSlotManager mgr(pool, 64);
        auto a = admit(mgr, 1, prompt_tokens(12), greedy_sampler());  // reserves 4 blocks (12 + 4 headroom)
        CHECK(is_admitted(a));
        CHECK(mgr.append_prefill(a.slot, 12).ok);  // 3 blocks: 0, 1, 2
        // Pin first 2 blocks (8 tokens) and seed slot `b` zero-copy.
        std::vector<uint32_t> pinned;
        CHECK(pool.pin_prefix_blocks(mgr.slot(a.slot).handle, 2, pinned) == PagedKvStatus::Ok);
        mgr.commit_prefill(a.slot);

        auto b = mgr.admit(2, prompt_tokens(12), greedy_sampler(), /*pre_shared_blocks=*/2);
        CHECK(is_admitted(b));
        CHECK(mgr.seed_shared_prefix(b.slot, pinned.data(), 2, 8).ok);
        CHECK(mgr.append_prefill(b.slot, 4).ok);
        // Test rollback_prefill rewinds cur_pos and keeps blocks reusable on retry.
        CHECK(mgr.rollback_prefill(b.slot, 4));
        CHECK(mgr.slot(b.slot).cur_pos == 8);
        // Test StagedAppends RAII rollback across decode + prefill slots.
        {
            BatchSlotManager::StagedAppends staged(mgr, 1, 1);
            CHECK(mgr.append_token(a.slot, 77).ok);
            staged.decode(a.slot);
            CHECK(mgr.append_prefill(b.slot, 4).ok);
            staged.prefill(b.slot, 4);
        }
        CHECK(mgr.slot(a.slot).cur_pos == 12);
        CHECK(mgr.slot(a.slot).staged_tokens.empty());
        CHECK(mgr.slot(b.slot).cur_pos == 8);
        CHECK(mgr.append_prefill(b.slot, 4).ok);
        mgr.commit_prefill(b.slot);

        // Slot `a` owns 4 blocks (2 pinned + 1 private + 1 reserved) -> 2 exclusive = 8 tokens.
        const auto fp_a = mgr.kv_offload_footprint(a.slot);
        CHECK(fp_a.total_tokens == 16 && fp_a.reclaimable_tokens == 8);
        // Slot `b` owns 4 blocks (2 pinned + 1 private + 1 reserved) -> 2 exclusive = 8 tokens.
        const auto fp_b = mgr.kv_offload_footprint(b.slot);
        CHECK(fp_b.total_tokens == 16 && fp_b.reclaimable_tokens == 8);

        // Unpin prefix; suspend `b` and check hysteresis margin while `a` is resident.
        CHECK(pool.unpin_prefix_blocks(pinned) == PagedKvStatus::Ok);
        CHECK(mgr.detach_kv(b.slot));
        // `b` needs resume_token_capacity(13) = 4 blocks; with 1 active resident,
        // hysteresis margin = 2 * (1 + 1) = 4 blocks -> requires >= 8 free blocks.
        // Currently `a` holds 4 blocks out of 20 -> 16 free -> feasible!
        CHECK(mgr.kv_restore_feasible(b.slot));
        // Consume 10 more blocks on `a` (13 blocks total out of 20) so only
        // 7 free blocks remain (< 4 + 4 hysteresis).
        std::vector<int32_t> grow(40, 9);
        CHECK(mgr.append_tokens(a.slot, grow.data(), (int)grow.size()).ok);
        mgr.commit_step(a.slot);
        CHECK(pool.free_block_count() == 7);
        CHECK(!mgr.kv_restore_feasible(b.slot));  // hysteresis blocks ping-pong
        mgr.retire(a.slot);
        CHECK(mgr.kv_restore_feasible(b.slot));   // alone: resumes immediately
    }

    // Zero-alloc append_prefill_into() parity and vector capacity preservation.
    {
        PagedKvPool ref_pool(16, 2, /*block_size=*/16);
        PagedKvPool fast_pool(16, 2, /*block_size=*/16);
        BatchSlotManager ref_mgr(ref_pool, 64);
        BatchSlotManager fast_mgr(fast_pool, 64);

        const std::vector<int32_t> prompt = prompt_tokens(34);
        auto ref_a = ref_mgr.admit(1, prompt, greedy_sampler());
        auto fast_a = fast_mgr.admit(1, prompt, greedy_sampler());
        CHECK(is_admitted(ref_a) && is_admitted(fast_a));

        std::vector<int64_t> rows;
        std::vector<int32_t> new_blocks;
        rows.reserve(64);
        new_blocks.reserve(8);
        const int64_t * rows_ptr = rows.data();
        const size_t rows_cap = rows.capacity();
        const int32_t * blocks_ptr = new_blocks.data();
        const size_t blocks_cap = new_blocks.capacity();

        for (int take : {10, 6, 18}) {
            const auto ref_chunk = ref_mgr.append_prefill(ref_a.slot, take);
            int first_new_block = 999;
            const bool ok = fast_mgr.append_prefill_into(
                fast_a.slot, take, rows, new_blocks, first_new_block);
            CHECK(ref_chunk.ok && ok);
            CHECK(rows == ref_chunk.rows);
            CHECK(new_blocks == ref_chunk.new_blocks);
            CHECK(first_new_block == ref_chunk.first_new_block);
            CHECK(rows.data() == rows_ptr && rows.capacity() == rows_cap);
            CHECK(new_blocks.data() == blocks_ptr && new_blocks.capacity() == blocks_cap);
        }

        // Over-budget or inactive slot returns false cleanly.
        int dummy_first = -1;
        CHECK(!fast_mgr.append_prefill_into(fast_a.slot, 1, rows, new_blocks, dummy_first));
        CHECK(!fast_mgr.append_prefill_into(1, 1, rows, new_blocks, dummy_first));
        fast_mgr.commit_prefill(fast_a.slot);
        CHECK(!fast_mgr.append_prefill_into(fast_a.slot, 1, rows, new_blocks, dummy_first));
    }

    // preferred_slot routes admission to a specific idle slot for L1 KV
    // affinity, falling back to the lowest free slot when busy or out of range.
    {
        PagedKvPool pool(8, 3, /*block_size=*/16);
        BatchSlotManager mgr(pool, 64);
        auto a = mgr.admit(1, prompt_tokens(16), greedy_sampler(), 0, /*preferred_slot=*/2);
        CHECK(is_admitted(a) && a.slot == 2);
        // Preferred slot 2 is busy -> falls back to lowest free slot (0).
        auto b = mgr.admit(2, prompt_tokens(16), greedy_sampler(), 0, /*preferred_slot=*/2);
        CHECK(is_admitted(b) && b.slot == 0);
        // Out-of-range preferred_slot -> falls back to remaining free slot (1).
        auto c = mgr.admit(3, prompt_tokens(16), greedy_sampler(), 0, /*preferred_slot=*/99);
        CHECK(is_admitted(c) && c.slot == 1);
        mgr.retire(0);
        mgr.retire(1);
        mgr.retire(2);
    }

    // select_idle_slot policy: exact continuation > KV-skip > empty > LRU,
    // refusing live reuse unless restore_tokens > 0 covers the prompt prefix.
    {
        const std::vector<int32_t> empty_tok;
        const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};

        // Invalid input and all-occupied return -1.
        CHECK(select_idle_slot(nullptr, 2, prompt, 4) == -1);
        CHECK(select_idle_slot(nullptr, 0, prompt, 0) == -1);
        {
            const IdleSlotCandidate occ[] = {
                {true, &empty_tok, 1},
                {true, &prompt, 2},
            };
            CHECK(select_idle_slot(occ, 2, prompt, 4) == -1);
        }

        // (a) BOS-only / short shared prefix with restore_tokens == 0 picks empty slot.
        {
            const std::vector<int32_t> warm = {1, 2, 3, 4};
            const IdleSlotCandidate cands[] = {
                {false, &warm, 10},
                {false, &empty_tok, 20},
                {false, nullptr, 30},
            };
            CHECK(select_idle_slot(cands, 3, prompt, /*restore_tokens=*/0) == 1);
            CHECK(select_idle_slot(cands, 3, prompt, /*restore_tokens=*/-1) == 1);
            // restore_tokens >= prompt.size() cannot reuse live VRAM either.
            CHECK(select_idle_slot(cands, 3, prompt, /*restore_tokens=*/(int)prompt.size()) == 1);
        }

        // (b) Short shared prefix (< restore_tokens) with restore_tokens > 0 picks empty slot.
        {
            const std::vector<int32_t> short_match = {1, 2, 3, 99, 100};
            const IdleSlotCandidate cands[] = {
                {false, &short_match, 5},
                {false, &empty_tok, 50},
            };
            CHECK(select_idle_slot(cands, 2, prompt, /*restore_tokens=*/4) == 1);
        }

        // (c) Equal Tier 1 / Tier 2 matches tie-break to LRU (lower last_used_seq).
        {
            const std::vector<int32_t> exact = {1, 2, 3, 4};
            const IdleSlotCandidate t1[] = {
                {false, &exact, 30},
                {false, &exact, 10},
                {false, &exact, 20},
            };
            CHECK(select_idle_slot(t1, 3, prompt, /*restore_tokens=*/4) == 1);

            const std::vector<int32_t> kv_skip = {1, 2, 3, 4, 5, 99};
            const IdleSlotCandidate t2[] = {
                {false, &kv_skip, 40},
                {false, &kv_skip, 15},
                {false, &kv_skip, 25},
            };
            CHECK(select_idle_slot(t2, 3, prompt, /*restore_tokens=*/4) == 1);
        }

        // (d) Tier 1 exact continuation beats Tier 2 deeper overshoot.
        {
            const std::vector<int32_t> deeper = {1, 2, 3, 4, 5, 6, 7};
            const std::vector<int32_t> exact = {1, 2, 3, 4};
            const IdleSlotCandidate cands[] = {
                {false, &deeper, 1},
                {false, &exact, 100},
                {false, &empty_tok, 0},
            };
            CHECK(select_idle_slot(cands, 3, prompt, /*restore_tokens=*/4) == 1);
        }

        // (e) Tier 2 KV-skip (lcp >= restore_tokens) beats empty slot; longer LCP wins.
        {
            const std::vector<int32_t> kv4 = {1, 2, 3, 4, 90};
            const std::vector<int32_t> kv6 = {1, 2, 3, 4, 5, 6, 90};
            const IdleSlotCandidate cands[] = {
                {false, &empty_tok, 1},
                {false, &kv4, 2},
                {false, &kv6, 50},
            };
            CHECK(select_idle_slot(cands, 3, prompt, /*restore_tokens=*/4) == 2);
        }

        // (f) All idle slots warm and none covers restore_tokens -> picks LRU idle slot.
        {
            const std::vector<int32_t> w1 = {1, 2, 99};
            const std::vector<int32_t> w2 = {1, 2, 3, 99};
            const std::vector<int32_t> w3 = {1, 99};
            const IdleSlotCandidate cands[] = {
                {false, &w1, 30},
                {false, &w2, 10},
                {true,  &w3, 1},   // occupied, must be skipped
                {false, &w3, 20},
            };
            CHECK(select_idle_slot(cands, 4, prompt, /*restore_tokens=*/4) == 1);
        }
    }

    std::printf("OK test_batch_slot_manager (%d checks)\n", g_checks);
    return 0;
}
