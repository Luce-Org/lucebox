// Unit tests for MuseGlimmerBackend & MuseGlimmerBatchEngine residency
// (--swap-group / /v1/residency): GPU accounting across single-GPU,
// multi-GPU layer-split, dual-GPU draft, and separate mmproj_gpu; frozen
// layout invariance of byte estimates across release; CPU-backend
// MuseGlimmerBatchEngine + PagedKvPool + PrefixStore release/reinstate
// lifecycle; and CPU-backend serial MuseGlimmerSnapshot deferred-flush
// release/restore round-trip.

#include "CppUnitTestFramework.hpp"
#include "../../src/muse_glimmer/muse_glimmer_backend.h"
#include "../../src/muse_glimmer/muse_glimmer_batch_engine.h"
#include "../../src/common/batching/paged_kv_offload.h"
#include "../../src/common/batching/paged_kv_pool.h"
#include "../../src/common/paged_attention_config.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace luce::common {

struct MuseGlimmerResidencyTestAccess {
    static void add_shard(MuseGlimmerBackend & b, int gpu, int begin, int end, ggml_backend_t be) {
        b.add_shard_for_test(gpu, begin, end, be);
    }
    static void set_snap_backend(MuseGlimmerBackend & b, ggml_backend_t be) {
        b.snap_backend_ = be;
    }
    static void set_parked(MuseGlimmerBackend & b, bool v) { b.parked_ = v; }
    static void set_released(MuseGlimmerBackend & b, bool v) { b.released_ = v; }
    static bool is_released(const MuseGlimmerBackend & b) { return b.released_; }
    static MuseGlimmerWeights & weights(MuseGlimmerBackend & b) { return b.w_; }
    static MuseGlimmerCache & cache(MuseGlimmerBackend & b) { return b.cache_; }
    static MuseGlimmerPagedCache & paged_cache(MuseGlimmerBackend & b) { return b.paged_cache_; }
    static MuseGlimmerBackend::FrozenLayout & frozen(MuseGlimmerBackend & b) { return b.frozen_; }
    static std::unique_ptr<PagedKvPool> & paged_pool(MuseGlimmerBackend & b) { return b.paged_pool_; }
    static std::unique_ptr<MuseGlimmerBatchEngine> & batch_engine(MuseGlimmerBackend & b) {
        return b.batch_engine_;
    }
    static void record_frozen(MuseGlimmerBackend & b) { b.record_frozen_layout(); }
    static std::vector<PagedKvTensor> build_offload(const MuseGlimmerBackend & b) {
        return b.build_paged_offload_tensors();
    }
    static MuseGlimmerSnapshot & snapshot(MuseGlimmerBackend & b, int slot) {
        return b.snapshots_[slot];
    }
    static int live_slot(const MuseGlimmerBackend & b) { return b.live_slot_; }
    static void set_live_slot(MuseGlimmerBackend & b, int slot) { b.live_slot_ = slot; }
    static void set_live_kv(MuseGlimmerBackend & b, std::vector<int32_t> toks, bool valid) {
        b.live_kv_tokens_ = std::move(toks);
        b.live_kv_valid_ = valid;
    }

    // Batch engine internals
    static BatchSlotManager & slots(MuseGlimmerBatchEngine & e) { return e.slots_; }
    static std::vector<std::unique_ptr<DraftKvState>> & slot_draft_kv(MuseGlimmerBatchEngine & e) {
        return e.slot_draft_kv_;
    }
    static size_t full_planes_count(const MuseGlimmerBatchEngine & e) { return e.full_planes_.size(); }
    static size_t swa_planes_count(const MuseGlimmerBatchEngine & e) { return e.swa_planes_.size(); }
    static const std::vector<void *> & full_planes(const MuseGlimmerBatchEngine & e) {
        return e.full_planes_;
    }
    static const std::vector<void *> & swa_planes(const MuseGlimmerBatchEngine & e) {
        return e.swa_planes_;
    }
    static bool has_valid_prefix_snap(const MuseGlimmerBatchEngine & e, int idx) {
        const auto & s = e.b_.snapshots_[idx];
        return s.ctx != nullptr && s.buf != nullptr && s.paged_layout && s.cur_pos > 0;
    }
    static int prefix_snap_pos(const MuseGlimmerBatchEngine & e, int idx) {
        return e.b_.snapshots_[idx].cur_pos;
    }
};

}  // namespace luce::common

namespace {

using namespace luce::common;
using Access = MuseGlimmerResidencyTestAccess;

struct MuseResidencyFixture {};

MuseGlimmerBackendConfig make_cfg(int gpu = 0, bool paged = false, int max_ctx = 64) {
    MuseGlimmerBackendConfig cfg;
    cfg.device.gpu = gpu;
    cfg.device.max_ctx = max_ctx;
    cfg.paged_attention = paged;
    cfg.max_concurrency = 2;
    cfg.chunk = 16;
    return cfg;
}

void init_tiny_weights(MuseGlimmerWeights & w, int n_layer = 4, int n_head = 4,
                       int n_head_kv = 2, int head_dim = 16, int n_embd = 32,
                       int swa_window = 32, ggml_type compute_type = GGML_TYPE_F16) {
    w.n_layer = n_layer;
    w.n_head = n_head;
    w.n_head_kv = n_head_kv;
    w.head_dim = head_dim;
    w.n_embd = n_embd;
    w.swa_window = swa_window;
    w.swa_pattern = 4;
    w.compute_type = compute_type;
    w.layers.assign((size_t)n_layer, MuseGlimmerLayer{});
    for (int il = 0; il < n_layer; ++il) {
        w.layers[(size_t)il].is_swa = (il % 4 != 3);
    }
}

void alloc_tiny_paged_cache(MuseGlimmerBackend & b, ggml_backend_t cpu,
                            int n_slots, int max_ctx, int pool_tokens,
                            int swa_ring_blocks, ggml_type full_type,
                            ggml_type swa_type, int tree_stride = 0) {
    auto & pc = Access::paged_cache(b);
    const auto & w = Access::weights(b);
    const int n_layer = w.n_layer;
    const int D = w.head_dim;
    const int Hk = w.n_head_kv;
    const int max_blocks = paged_block_count(max_ctx);
    const int swa_ring_tokens = swa_ring_blocks * PAGED_BLOCK_SIZE;
    const int64_t swa_prefix_rows = (int64_t)n_slots * swa_ring_tokens;
    const int64_t swa_total_rows = swa_prefix_rows + (int64_t)n_slots * tree_stride + PAGED_BLOCK_SIZE;
    const int64_t full_total_rows = (int64_t)pool_tokens + (int64_t)n_slots * tree_stride + PAGED_BLOCK_SIZE;

    pc.ctx = ggml_init({ggml_tensor_overhead() * (size_t)(n_layer * 2 + 8) + 8192, nullptr, true});
    pc.n_slots = n_slots;
    pc.max_ctx = max_ctx;
    pc.n_layer = n_layer;
    pc.max_blocks_per_seq = max_blocks;
    pc.swa_ring_blocks = swa_ring_blocks;
    pc.swa_ring_tokens = swa_ring_tokens;
    pc.pool_tokens = pool_tokens;
    pc.full_tree_scratch_base = pool_tokens;
    pc.swa_tree_scratch_base = (int)swa_prefix_rows;
    pc.tree_scratch_stride = tree_stride;
    pc.full_scratch_row = full_total_rows - PAGED_BLOCK_SIZE;
    pc.swa_scratch_row = swa_total_rows - PAGED_BLOCK_SIZE;
    pc.type_k_full = pc.type_v_full = full_type;
    pc.type_k_swa = pc.type_v_swa = swa_type;
    pc.k.assign((size_t)n_layer, nullptr);
    pc.v.assign((size_t)n_layer, nullptr);
    for (int il = 0; il < n_layer; ++il) {
        const bool is_swa = w.layers[(size_t)il].is_swa;
        pc.k[(size_t)il] = ggml_new_tensor_3d(
            pc.ctx, is_swa ? swa_type : full_type, D,
            is_swa ? swa_total_rows : full_total_rows, Hk);
        pc.v[(size_t)il] = ggml_new_tensor_3d(
            pc.ctx, is_swa ? swa_type : full_type, D,
            is_swa ? swa_total_rows : full_total_rows, Hk);
    }
    pc.full_block_table = ggml_new_tensor_2d(pc.ctx, GGML_TYPE_I32, max_blocks, n_slots);
    pc.swa_block_table = ggml_new_tensor_2d(pc.ctx, GGML_TYPE_I32, swa_ring_blocks, n_slots);
    pc.kv_seq_lens = ggml_new_tensor_1d(pc.ctx, GGML_TYPE_I32, n_slots);
    pc.buf = ggml_backend_alloc_ctx_tensors(pc.ctx, cpu);
    if (pc.buf) ggml_backend_buffer_clear(pc.buf, 0);
    pc.active = (pc.buf != nullptr);
}

void fill_pattern(ggml_tensor * t, uint8_t seed) {
    const size_t n = ggml_nbytes(t);
    auto * p = static_cast<uint8_t *>(t->data);
    for (size_t i = 0; i < n; ++i) {
        p[i] = static_cast<uint8_t>((seed + i * 31u) & 0xFFu);
    }
}

void fill_rows_pattern(ggml_tensor * t, int64_t head, int64_t start_row, int64_t nrows, uint8_t seed) {
    const size_t rb = t->nb[1];
    const size_t h_off = (size_t)head * t->nb[2];
    auto * base = static_cast<uint8_t *>(t->data) + h_off;
    for (int64_t r = 0; r < nrows; ++r) {
        uint8_t * row = base + (size_t)(start_row + r) * rb;
        for (size_t j = 0; j < rb; ++j) {
            row[j] = static_cast<uint8_t>((seed + (uint64_t)(start_row + r) * 17u + j * 13u) & 0xFFu);
        }
    }
}

}  // namespace

TEST_CASE(MuseResidencyFixture, refuses_when_uninitialized_or_parked) {
    MuseGlimmerBackend b(make_cfg(/*gpu=*/0));
    const auto r_uninit = b.residency();
    CHECK(!r_uninit.supported);
    CHECK(r_uninit.reason.find("not initialized") != std::string::npos);
    std::string err;
    CHECK(!b.release_gpus({0}, err));
    CHECK(err.find("not initialized") != std::string::npos);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu != nullptr);
    Access::add_shard(b, 0, 0, 4, cpu);
    Access::set_snap_backend(b, cpu);
    init_tiny_weights(Access::weights(b));
    Access::record_frozen(b);

    const auto r_ok = b.residency();
    CHECK(r_ok.supported);
    CHECK((r_ok.gpus == std::vector<int>{0}));
    CHECK(r_ok.keepable.empty());
    CHECK(r_ok.released.empty());
    CHECK(r_ok.bytes.size() == 1);

    // Parked backend refuses release_gpus().
    Access::set_parked(b, true);
    err.clear();
    CHECK(!b.release_gpus({0}, err));
    CHECK(err.find("parked") != std::string::npos);
    Access::set_parked(b, false);

    // Unrelated GPU release is a no-op.
    err.clear();
    CHECK(b.release_gpus({99}, err));
    CHECK(!Access::is_released(b));

    // Paged mode without batch engine is refused.
    MuseGlimmerBackend bp(make_cfg(/*gpu=*/0, /*paged=*/true));
    ggml_backend_t cpu2 = ggml_backend_cpu_init();
    Access::add_shard(bp, 0, 0, 4, cpu2);
    Access::set_snap_backend(bp, cpu2);
    const auto r_paged_no_eng = bp.residency();
    CHECK(!r_paged_no_eng.supported);
    CHECK(r_paged_no_eng.reason.find("batch engine") != std::string::npos);
}

TEST_CASE(MuseResidencyFixture, gpu_list_dedup_multi_gpu_draft_and_vision) {
    // Multi-GPU layer split {0, 1} + dual-GPU draft on 2 + separate vision on 3.
    ggml_backend_t cpu0 = ggml_backend_cpu_init();
    ggml_backend_t cpu1 = ggml_backend_cpu_init();
    REQUIRE(cpu0 && cpu1);
    MuseGlimmerBackendConfig cfg = make_cfg(0);
    cfg.device.layer_split_gpus = {0, 1};
    cfg.draft_gpu = 2;
    cfg.mmproj_gpu = 3;
    MuseGlimmerBackend b(cfg);
    Access::add_shard(b, 0, 0, 2, cpu0);
    Access::add_shard(b, 1, 2, 4, cpu1);
    Access::set_snap_backend(b, cpu1);
    init_tiny_weights(Access::weights(b));
    Access::record_frozen(b);

    auto & f = Access::frozen(b);
    f.has_draft = true;
    f.draft_gpu = 2;
    f.has_vision = true;
    f.vision_gpu = 3;

    const auto r = b.residency();
    CHECK(r.supported);
    CHECK((r.gpus == std::vector<int>{0, 1, 2, 3}));
    CHECK(r.keepable.empty());
    CHECK(r.bytes.size() == 4);

    // Deduplicates when draft and vision share shard GPUs.
    f.draft_gpu = 1;
    f.vision_gpu = 0;
    const auto r_dedup = b.residency();
    CHECK((r_dedup.gpus == std::vector<int>{0, 1}));
    CHECK(r_dedup.bytes.size() == 2);

    // Overlapping request on any owned GPU releases all owned GPUs.
    std::string err;
    CHECK(b.release_gpus({1}, err));
    CHECK(Access::is_released(b));
    const auto r_rel = b.residency();
    CHECK((r_rel.released == std::vector<int>{0, 1}));
    CHECK((r_rel.bytes == std::vector<size_t>{0, 0}));

    // Double release is an idempotent no-op.
    CHECK(b.release_gpus({0}, err));
    CHECK(Access::is_released(b));

    // Releasing/unparking/generating while released fails cleanly.
    CHECK(!b.park(ParkTarget::TargetModel));
    CHECK(!b.unpark(ParkTarget::TargetModel));
    CHECK(!b.snapshot_save(0));
    CHECK(!b.snapshot_save_deferred(0));
    GenerateRequest req;
    req.prompt = {1, 2, 3};
    DaemonIO io;
    const auto gres = b.generate_impl(req, io);
    CHECK(!gres.ok());
    CHECK(gres.error && gres.error->code == GenerateErrorCode::ModelParked);
    const auto rres = b.restore_and_generate_impl(0, req, io);
    CHECK(!rres.ok());
    CHECK(rres.error && rres.error->code == GenerateErrorCode::ModelParked);

    // Reinstate idempotency when not released.
    Access::set_released(b, false);
    CHECK(b.reinstate(err));
}

TEST_CASE(MuseResidencyFixture, serial_snapshot_estimate_invariant_and_deferred_flush) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu != nullptr);
    MuseGlimmerBackend b(make_cfg(/*gpu=*/0, /*paged=*/false, /*max_ctx=*/64));
    Access::add_shard(b, 0, 0, 4, cpu);
    Access::set_snap_backend(b, cpu);
    init_tiny_weights(Access::weights(b), /*n_layer=*/4, /*n_head=*/4,
                      /*n_head_kv=*/2, /*head_dim=*/16, /*n_embd=*/32,
                      /*swa_window=*/32, /*compute_type=*/GGML_TYPE_Q8_0);

    auto & cache = Access::cache(b);
    REQUIRE(create_muse_glimmer_cache(cpu, Access::weights(b), /*max_ctx=*/64, cache,
                                      /*min_swa_headroom=*/16));
    REQUIRE(create_muse_glimmer_target_feat(cpu, cache, /*n_capture_layers=*/2,
                                            /*hidden_size=*/32, /*cap=*/32, GGML_TYPE_BF16));
    // Populate distinct byte patterns in K, V, and target_feat for cur_pos = 12.
    const int cur_pos = 12;
    cache.cur_pos = cur_pos;
    for (int il = 0; il < 4; ++il) {
        fill_pattern(cache.k[(size_t)il], (uint8_t)(10 + il));
        fill_pattern(cache.v[(size_t)il], (uint8_t)(50 + il));
    }
    fill_pattern(cache.target_feat, 99);
    std::vector<int32_t> tokens(cur_pos);
    for (int i = 0; i < cur_pos; ++i) tokens[(size_t)i] = 100 + i;
    Access::set_live_kv(b, tokens, true);

    // Record frozen layout with draft feature metadata matching cache_.
    Access::record_frozen(b);
    auto & f = Access::frozen(b);
    f.has_draft = true;
    f.draft_gpu = 0;
    f.serial_feat_cap = cache.target_feat_cap;
    f.n_capture_layers = cache.n_capture_layers;
    f.feat_type = cache.target_feat->type;

    const size_t est_before_12 = b.snapshot_bytes_estimate(12);
    const size_t est_before_48 = b.snapshot_bytes_estimate(48);
    CHECK(est_before_12 > 0);
    CHECK(est_before_48 > est_before_12);

    // Deferred save keeps slot live until release_gpus() flushes it into host RAM.
    CHECK(b.snapshot_save_deferred(2));
    CHECK(Access::live_slot(b) == 2);

    std::string err;
    CHECK(b.release_gpus({0}, err));
    CHECK(Access::is_released(b));
    CHECK(Access::live_slot(b) == -1);
    CHECK(b.snapshot_used(2));
    CHECK(b.snapshot_cur_pos(2) == cur_pos);
    CHECK(Access::cache(b).buf == nullptr);
    CHECK(Access::weights(b).layers.empty());

    // Byte estimate while released matches pre-release byte-for-byte.
    CHECK(b.snapshot_bytes_estimate(12) == est_before_12);
    CHECK(b.snapshot_bytes_estimate(48) == est_before_48);

    // memory_report() reports live cache unavailable while still reporting surviving snapshot.
    const auto rep = b.memory_report();
    CHECK(!rep.available);
    REQUIRE(rep.snapshots.size() == 1);
    CHECK(rep.snapshots[0].slot == 2);
    CHECK(rep.snapshots[0].tokens == cur_pos);
    CHECK(rep.snapshots[0].host);

    // Snapshot holds exact K/V/feat bytes and matches a freshly recreated frozen-layout cache.
    const auto & snap = Access::snapshot(b, 2);
    REQUIRE(snap.ctx != nullptr && snap.buf != nullptr);
    CHECK(snap.tokens == tokens);
    init_tiny_weights(Access::weights(b), 4, 4, 2, 16, 32, 32, GGML_TYPE_Q8_0);
    MuseGlimmerCache fresh;
    REQUIRE(create_muse_glimmer_cache_sharded(
        {{cpu, 0, 4}}, Access::weights(b), f.max_ctx, fresh, 16,
        f.swa_cap, f.serial_type_swa, f.serial_type_global));
    REQUIRE(create_muse_glimmer_target_feat(
        cpu, fresh, f.n_capture_layers, f.n_embd, f.serial_feat_cap, f.feat_type));

    for (int il = 0; il < 4; ++il) {
        CHECK(fresh.k[(size_t)il]->type == snap.k_snap[(size_t)il]->type);
        CHECK(fresh.k[(size_t)il]->nb[1] == snap.k_snap[(size_t)il]->nb[1]);
        const size_t nbytes = (size_t)snap.k_snap[(size_t)il]->ne[1] * fresh.k[(size_t)il]->nb[1];
        std::vector<uint8_t> expected_k(nbytes), expected_v(nbytes);
        for (size_t i = 0; i < nbytes; ++i) {
            expected_k[i] = static_cast<uint8_t>(((10 + il) + i * 31u) & 0xFFu);
            expected_v[i] = static_cast<uint8_t>(((50 + il) + i * 31u) & 0xFFu);
        }
        CHECK(std::memcmp(snap.k_snap[(size_t)il]->data, expected_k.data(), nbytes) == 0);
        CHECK(std::memcmp(snap.v_snap[(size_t)il]->data, expected_v.data(), nbytes) == 0);
    }
    CHECK(fresh.target_feat->type == snap.feat_snap->type);
    CHECK(fresh.target_feat->nb[1] == snap.feat_snap->nb[1]);
    const size_t fbytes = (size_t)snap.feat_rows * fresh.target_feat->nb[1];
    std::vector<uint8_t> expected_f(fbytes);
    for (size_t i = 0; i < fbytes; ++i) {
        expected_f[i] = static_cast<uint8_t>((99 + i * 31u) & 0xFFu);
    }
    CHECK(std::memcmp(snap.feat_snap->data, expected_f.data(), fbytes) == 0);

    free_muse_glimmer_cache(fresh);
}

TEST_CASE(MuseResidencyFixture, paged_batch_engine_release_reinstate_prefix_roundtrip) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu != nullptr);
    const int n_slots = 2;
    const int max_ctx = 64;
    const int pool_tokens = 4 * PAGED_BLOCK_SIZE;  // 64 tokens across 4 blocks
    const int swa_ring_blocks = 2;                 // 32 tokens per slot

    MuseGlimmerBackend b(make_cfg(/*gpu=*/0, /*paged=*/true, max_ctx));
    Access::add_shard(b, 0, 0, 4, cpu);
    Access::set_snap_backend(b, cpu);
    init_tiny_weights(Access::weights(b), /*n_layer=*/4, /*n_head=*/4,
                      /*n_head_kv=*/2, /*head_dim=*/16, /*n_embd=*/32,
                      /*swa_window=*/32, /*compute_type=*/GGML_TYPE_F16);
    alloc_tiny_paged_cache(b, cpu, n_slots, max_ctx, pool_tokens, swa_ring_blocks,
                           GGML_TYPE_F16, GGML_TYPE_F16, /*tree_stride=*/0);
    Access::paged_pool(b) = std::make_unique<PagedKvPool>(
        (uint32_t)(pool_tokens / PAGED_BLOCK_SIZE), (uint32_t)n_slots, PAGED_BLOCK_SIZE);
    Access::batch_engine(b) = std::make_unique<MuseGlimmerBatchEngine>(
        b, *Access::paged_pool(b), max_ctx, Access::build_offload(b), /*target_is_uma=*/true);
    Access::record_frozen(b);

    auto & eng = *Access::batch_engine(b);
    auto & pool = *Access::paged_pool(b);
    auto & pc = Access::paged_cache(b);

    const size_t est_before_16 = eng.estimate_prefix_store_bytes(16);
    const size_t est_before_48 = eng.estimate_prefix_store_bytes(48);
    CHECK(est_before_16 > 0);
    CHECK(est_before_48 > est_before_16);
    CHECK(Access::full_planes_count(eng) == (size_t)(1 * 2 * 2));  // 1 full layer * K/V * 2 heads
    CHECK(Access::swa_planes_count(eng) == (size_t)(3 * 2 * 2));   // 3 SWA layers * K/V * 2 heads

    // Admit slot 0 and append 20 prompt tokens (spans 2 physical blocks).
    std::vector<int32_t> prompt(24, 7);
    SamplerCfg scfg;
    const auto adm = eng.admit(1, prompt, scfg);
    REQUIRE(adm.status == BatchEngine::AdmitResult::Status::admitted);
    const int slot = adm.slot;
    const int cap_pos = 20;
    auto chunk = Access::slots(eng).append_prefill(slot, cap_pos);
    REQUIRE(chunk.ok);
    Access::slots(eng).commit_prefill(slot);

    // Fill distinct byte patterns for full layer 3 and SWA layers 0..2.
    PagedKvSequenceSnapshot seq;
    REQUIRE(pool.sequence(Access::slots(eng).slot(slot).handle, seq) == PagedKvStatus::Ok);
    REQUIRE(seq.block_table.size() >= 2);
    for (int h = 0; h < 2; ++h) {
        const int r0 = std::min(PAGED_BLOCK_SIZE, cap_pos);
        const int r1 = cap_pos - r0;
        fill_rows_pattern(pc.k[3], h, (int64_t)seq.block_table[0] * PAGED_BLOCK_SIZE, r0, (uint8_t)(1 + h * 10));
        fill_rows_pattern(pc.v[3], h, (int64_t)seq.block_table[0] * PAGED_BLOCK_SIZE, r0, (uint8_t)(2 + h * 10));
        fill_rows_pattern(pc.k[3], h, (int64_t)seq.block_table[1] * PAGED_BLOCK_SIZE, r1, (uint8_t)(3 + h * 10));
        fill_rows_pattern(pc.v[3], h, (int64_t)seq.block_table[1] * PAGED_BLOCK_SIZE, r1, (uint8_t)(4 + h * 10));
        for (int il = 0; il < 3; ++il) {
            fill_rows_pattern(pc.k[(size_t)il], h, (int64_t)slot * pc.swa_ring_tokens, cap_pos, (uint8_t)(20 + il * 5 + h));
            fill_rows_pattern(pc.v[(size_t)il], h, (int64_t)slot * pc.swa_ring_tokens, cap_pos, (uint8_t)(60 + il * 5 + h));
        }
    }
    const size_t full_rb = pc.k[3]->nb[1];
    std::vector<uint8_t> saved_full_k0((size_t)PAGED_BLOCK_SIZE * full_rb);
    std::vector<uint8_t> saved_full_k1((size_t)(cap_pos - PAGED_BLOCK_SIZE) * full_rb);
    std::memcpy(saved_full_k0.data(),
                static_cast<const uint8_t *>(pc.k[3]->data) + (size_t)seq.block_table[0] * PAGED_BLOCK_SIZE * full_rb,
                saved_full_k0.size());
    std::memcpy(saved_full_k1.data(),
                static_cast<const uint8_t *>(pc.k[3]->data) + (size_t)seq.block_table[1] * PAGED_BLOCK_SIZE * full_rb,
                saved_full_k1.size());
    std::vector<uint8_t> saved_swa_k0((size_t)cap_pos * pc.k[0]->nb[1]);
    std::memcpy(saved_swa_k0.data(),
                static_cast<const uint8_t *>(pc.k[0]->data) + (size_t)slot * pc.swa_ring_tokens * pc.k[0]->nb[1],
                saved_swa_k0.size());

    PrefixCaptureTicket ticket;
    ticket.id = 42;
    ticket.checkpoint = {1, cap_pos};
    const auto ev = eng.capture_slot_prefix(slot, ticket);
    CHECK(ev.status == PrefixStoreEvent::Status::saved);
    CHECK(Access::has_valid_prefix_snap(eng, 0));
    CHECK(Access::prefix_snap_pos(eng, 0) == cap_pos);

    // Public release_gpus() MUST refuse while a slot is active.
    std::string err;
    CHECK(!b.release_gpus({0}, err));
    CHECK(!Access::is_released(b));
    CHECK(err.find("active") != std::string::npos);

    // Retire slot -> prefix block remains pinned until release_device_state().
    eng.retire(slot);
    CHECK(pool.free_block_count() < pool.physical_block_count());

    // Release device state: unpins all GPU prefix blocks, clears plane vectors, preserves host snapshot.
    err.clear();
    CHECK(b.release_gpus({0}, err));
    CHECK(Access::is_released(b));
    CHECK(pool.free_block_count() == pool.physical_block_count());
    CHECK(Access::full_planes_count(eng) == 0);
    CHECK(Access::swa_planes_count(eng) == 0);
    CHECK(!Access::paged_cache(b).active);
    CHECK(Access::weights(b).layers.empty());
    CHECK(Access::has_valid_prefix_snap(eng, 0));

    // Byte estimates remain identical while released.
    CHECK(eng.estimate_prefix_store_bytes(16) == est_before_16);
    CHECK(eng.estimate_prefix_store_bytes(48) == est_before_48);

    // While released, admit(), admit_with_prefix(), and step() reject cleanly without dereferencing null caches.
    {
        const auto bad_admit = eng.admit(99, prompt, scfg);
        CHECK(bad_admit.status == BatchEngine::AdmitResult::Status::failed);
        PrefixStorePlan p;
        p.restore = {1, cap_pos};
        const auto bad_prefix = eng.admit_with_prefix(100, prompt, scfg, p);
        CHECK(bad_prefix.status == BatchEngine::AdmitResult::Status::failed);
        BatchEngine::StepPlan sp;
        const auto sres = eng.step(sp);
        CHECK(!sres.error.empty());
        CHECK(sres.state_clean);
    }

    // memory_report() reports live cache unavailable and surviving PrefixStore checkpoint.
    const auto rep = b.memory_report();
    CHECK(!rep.available);
    REQUIRE(rep.snapshots.size() == 1);
    CHECK(rep.snapshots[0].slot == 0);
    CHECK(rep.snapshots[0].tokens == cap_pos);
    CHECK(rep.snapshots[0].host);

    // Reallocate paged_cache_ at fresh buffer addresses and reinstate engine.
    init_tiny_weights(Access::weights(b), 4, 4, 2, 16, 32, 32, GGML_TYPE_F16);
    alloc_tiny_paged_cache(b, cpu, n_slots, max_ctx, pool_tokens, swa_ring_blocks,
                           GGML_TYPE_F16, GGML_TYPE_F16, /*tree_stride=*/0);
    err.clear();
    CHECK(eng.reinstate_device_state(err));
    Access::set_released(b, false);
    CHECK(Access::full_planes_count(eng) == 4);
    CHECK(Access::swa_planes_count(eng) == 12);
    CHECK(Access::full_planes(eng)[0] == pc.k[3]->data);
    CHECK(Access::swa_planes(eng)[0] == pc.k[0]->data);
    CHECK(eng.estimate_prefix_store_bytes(16) == est_before_16);
    CHECK(eng.estimate_prefix_store_bytes(48) == est_before_48);

    // Restore from host PrefixStore snapshot via admit_with_prefix() into the fresh cache.
    PrefixStorePlan plan;
    plan.restore = {1, cap_pos};
    const auto radm = eng.admit_with_prefix(2, prompt, scfg, plan);
    REQUIRE(radm.status == BatchEngine::AdmitResult::Status::admitted);
    CHECK((radm.prefix_store.restored == PrefixStoreRef{1, cap_pos}));
    PagedKvSequenceSnapshot rseq;
    REQUIRE(pool.sequence(Access::slots(eng).slot(radm.slot).handle, rseq) == PagedKvStatus::Ok);
    REQUIRE(rseq.block_table.size() >= 2);
    CHECK(std::memcmp(
        static_cast<const uint8_t *>(pc.k[3]->data) + (size_t)rseq.block_table[0] * PAGED_BLOCK_SIZE * full_rb,
        saved_full_k0.data(), saved_full_k0.size()) == 0);
    CHECK(std::memcmp(
        static_cast<const uint8_t *>(pc.k[3]->data) + (size_t)rseq.block_table[1] * PAGED_BLOCK_SIZE * full_rb,
        saved_full_k1.data(), saved_full_k1.size()) == 0);
    CHECK(std::memcmp(
        static_cast<const uint8_t *>(pc.k[0]->data) + (size_t)radm.slot * pc.swa_ring_tokens * pc.k[0]->nb[1],
        saved_swa_k0.data(), saved_swa_k0.size()) == 0);

    eng.retire(radm.slot);
}

TEST_CASE(MuseResidencyFixture, draft_kv_free_then_reset_is_safe) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu != nullptr);
    DraftKvState st;
    st.cap = 16;
    st.q_len = 4;
    st.kv_total = 32;
    st.a_step = 4;
    st.trash_slot = 20;
    st.fc_in = 64;
    st.any_full = true;
    st.any_swa = true;
    st.cache.kv_total = 32;
    st.mem_ctx = ggml_init({ggml_tensor_overhead() * 4 + 4096, nullptr, true});
    REQUIRE(st.mem_ctx != nullptr);
    st.mask_full = ggml_new_tensor_2d(st.mem_ctx, GGML_TYPE_F16, st.kv_total, st.q_len);
    st.mask_swa = ggml_new_tensor_2d(st.mem_ctx, GGML_TYPE_F16, st.kv_total, st.q_len);
    st.mem_buf = ggml_backend_alloc_ctx_tensors(st.mem_ctx, cpu);
    REQUIRE(st.mem_buf != nullptr);

    draft_kv_free(st);
    CHECK(st.mem_buf == nullptr);
    CHECK(st.mem_ctx == nullptr);
    CHECK(st.mask_full == nullptr);
    CHECK(st.mask_swa == nullptr);
    CHECK(st.kv_total == 0);
    CHECK(st.q_len == 0);
    CHECK(st.cap == 0);
    CHECK(st.cache.kv_total == 0);

    // Guards draft_kv_free() zeroing dangling mask pointers and geometry scalars
    // so subsequent draft_kv_reset() calls after release/reinstate never touch freed tensors.
    draft_kv_reset(st);
    ggml_backend_free(cpu);
}

TEST_CASE(MuseResidencyFixture, snapshot_adopt_validates_and_rebinds_tensors) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu != nullptr);
    MuseGlimmerBackend b(make_cfg(/*gpu=*/0, /*paged=*/false, /*max_ctx=*/64));
    Access::add_shard(b, 0, 0, 4, cpu);
    Access::set_snap_backend(b, cpu);
    init_tiny_weights(Access::weights(b), 4, 4, 2, 16, 32, 32, GGML_TYPE_F16);

    auto & cache = Access::cache(b);
    REQUIRE(create_muse_glimmer_cache(cpu, Access::weights(b), 64, cache, 16));
    cache.cur_pos = 10;
    cache.last_tok = 77;
    for (int il = 0; il < 4; ++il) {
        fill_pattern(cache.k[(size_t)il], (uint8_t)(20 + il));
        fill_pattern(cache.v[(size_t)il], (uint8_t)(40 + il));
    }
    REQUIRE(b.snapshot_save(1));
    auto & src = Access::snapshot(b, 1);
    ggml_context * raw_ctx = src.ctx;
    ggml_backend_buffer_t raw_buf = src.buf;
    src.ctx = nullptr;
    src.buf = nullptr;
    free_muse_glimmer_snapshot(src);

    // Rejects mismatched cur_pos without freeing raw_ctx/raw_buf.
    CHECK(!b.snapshot_adopt(3, raw_ctx, raw_buf, 12, 77));
    CHECK(!b.snapshot_used(3));

    // Rejects empty/unpopulated context without freeing it.
    ggml_context * empty_ctx = ggml_init({ggml_tensor_overhead() * 4 + 1024, nullptr, true});
    REQUIRE(empty_ctx != nullptr);
    ggml_tensor * dummy = ggml_new_tensor_1d(empty_ctx, GGML_TYPE_F16, 16);
    ggml_backend_buffer_t empty_buf = ggml_backend_alloc_ctx_tensors(empty_ctx, cpu);
    REQUIRE(dummy && empty_buf);
    CHECK(!b.snapshot_adopt(3, empty_ctx, empty_buf, 10, 77));
    ggml_backend_buffer_free(empty_buf);
    ggml_free(empty_ctx);

    // Rejects K/V-only snapshot when live cache requires DFlash target features.
    REQUIRE(create_muse_glimmer_target_feat(cpu, cache, 2, 32, 32, GGML_TYPE_BF16));
    CHECK(!b.snapshot_adopt(3, raw_ctx, raw_buf, 10, 77));
    CHECK(!b.snapshot_used(3));
    ggml_backend_buffer_free(cache.feat_buf);
    cache.feat_buf = nullptr;
    ggml_free(cache.feat_ctx);
    cache.feat_ctx = nullptr;
    cache.target_feat = nullptr;
    cache.target_feat_cap = 0;

    // Valid adoption rebinds every layer's k_snap and v_snap with non-null data.
    REQUIRE(b.snapshot_adopt(3, raw_ctx, raw_buf, 10, 77));
    CHECK(b.snapshot_used(3));
    CHECK(b.snapshot_cur_pos(3) == 10);
    const auto & adopted = Access::snapshot(b, 3);
    REQUIRE(adopted.k_snap.size() == 4);
    REQUIRE(adopted.v_snap.size() == 4);
    for (int il = 0; il < 4; ++il) {
        CHECK(adopted.k_snap[(size_t)il] != nullptr);
        CHECK(adopted.v_snap[(size_t)il] != nullptr);
        CHECK(adopted.k_snap[(size_t)il]->data != nullptr);
        CHECK(adopted.v_snap[(size_t)il]->data != nullptr);
    }
    CHECK(adopted.last_tok == 77);
}

TEST_CASE(MuseResidencyFixture, deferred_flush_failure_aborts_release_and_keeps_live_slot) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu != nullptr);
    MuseGlimmerBackend b(make_cfg(/*gpu=*/0, /*paged=*/false, /*max_ctx=*/64));
    Access::add_shard(b, 0, 0, 4, cpu);
    Access::set_snap_backend(b, cpu);
    init_tiny_weights(Access::weights(b), 4, 4, 2, 16, 32, 32, GGML_TYPE_F16);
    REQUIRE(create_muse_glimmer_cache(cpu, Access::weights(b), 64, Access::cache(b), 16));
    Access::record_frozen(b);

    // Simulate a deferred snapshot whose save fails (cur_pos == 0 makes snapshot_save return false).
    Access::cache(b).cur_pos = 0;
    Access::set_live_slot(b, 4);
    std::string err;
    CHECK(!b.release_gpus({0}, err));
    CHECK(!err.empty());
    CHECK(!Access::is_released(b));
    CHECK(Access::live_slot(b) == 4);
    CHECK(Access::cache(b).buf != nullptr);
}

TEST_CASE(MuseResidencyFixture, release_scratch_preserves_persistent_slot_draft_kv) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu != nullptr);
    MuseGlimmerBackend b(make_cfg(/*gpu=*/0, /*paged=*/true, /*max_ctx=*/64));
    Access::add_shard(b, 0, 0, 4, cpu);
    Access::set_snap_backend(b, cpu);
    init_tiny_weights(Access::weights(b), 4, 4, 2, 16, 32, 32, GGML_TYPE_F16);
    alloc_tiny_paged_cache(b, cpu, 2, 64, 4 * PAGED_BLOCK_SIZE, 2, GGML_TYPE_F16, GGML_TYPE_F16, 0);
    Access::paged_pool(b) = std::make_unique<PagedKvPool>(4u, 2u, PAGED_BLOCK_SIZE);
    Access::batch_engine(b) = std::make_unique<MuseGlimmerBatchEngine>(
        b, *Access::paged_pool(b), 64, Access::build_offload(b), true);
    Access::record_frozen(b);

    auto & eng = *Access::batch_engine(b);
    auto & slot_dkv = Access::slot_draft_kv(eng);
    REQUIRE(!slot_dkv.empty());
    slot_dkv[0] = std::make_unique<DraftKvState>();
    slot_dkv[0]->mem_ctx = ggml_init({ggml_tensor_overhead() * 2 + 1024, nullptr, true});
    ggml_tensor * t = ggml_new_tensor_1d(slot_dkv[0]->mem_ctx, GGML_TYPE_F16, 16);
    slot_dkv[0]->mem_buf = ggml_backend_alloc_ctx_tensors(slot_dkv[0]->mem_ctx, cpu);
    REQUIRE(t && slot_dkv[0]->mem_buf);

    // Idle release_scratch() must keep persistent slot_draft_kv intact.
    b.release_scratch();
    CHECK(slot_dkv[0] != nullptr);
    CHECK(slot_dkv[0]->mem_buf != nullptr);

    // Full release_gpus() must tear down slot_draft_kv.
    std::string err;
    CHECK(b.release_gpus({0}, err));
    CHECK(slot_dkv[0] == nullptr);
}
