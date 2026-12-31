#pragma once

#include "common/batching/paged_kv_offload.h"
#include "common/batching/paged_kv_pool.h"
#include "common/kvflash_fused_mass_cuda.h"
#include "common/kvflash_paged_transfer_cuda.h"
#include "common/kvflash_pager.h"
#include "common/kvflash_prefill_reselect.h"
#include "common/pinned_transfer.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace luce::common {

// Per-slot KVFlash 2.0 bounded residency manager composed cleanly over
// PagedKvPool + PinnedTransfer. Splits each sequence into 64-token logical
// chunks (4 x B=16 paged blocks) with a hard per-slot GPU resident budget,
// pinned preamble + sink + tail protection, host-RAM paged archive with
// clean-chunk D2H skip & #1079 pinned-shared zero-copy preservation, and a
// dense O(budget) active block-table builder requiring zero kernel changes.
// (kvflash_host_cap_bytes lives in common/kvflash_pager.h.)

class KvSlotResidency {
public:
    enum class ArchiveFormat : uint8_t {
        K2_TF_REWIND = 0,
        DCBOX256     = 1,
    };

    struct Config {
        int    per_slot_tokens         = 16384;
        int    chunk_tokens            = 64;
        int    preamble_reserve_tokens = 1152;
        int    recall_chunks           = 64;
        int    tail_window_chunks      = 4;
        size_t max_host_bytes              = 0;            // 0 = unlimited
        size_t snapshot_host_reserve_bytes = 0;            // headroom kept exclusively for live-slot evictions
        size_t max_k2_device_bytes     = 1536ULL << 20; // Upgrade A1: capped GPU K2 archive for TR64 scoring (0 = off)
        bool   force_halo_mapped       = false;         // Use HaloSlabPool mapped/pinned host chunks when supported
        ArchiveFormat archive_format   = ArchiveFormat::K2_TF_REWIND;
    };

    struct Stats {
        uint64_t evictions      = 0;
        uint64_t d2h_skipped    = 0;
        uint64_t recalls        = 0;
    };

    // Fixed-size 128 MiB slab freelist for zero-copy mapped/pinned host chunks,
    // eliminating per-chunk KFD map/unmap ioctls across evictions/snapshots.
    struct HaloSlabPool {
        struct Slab {
            uint8_t * host_base = nullptr;
            const uint8_t * dev_base = nullptr;
            size_t bytes = 0;
            std::shared_ptr<std::atomic<size_t>> pool_allocated_bytes;
            Slab() = default;
            Slab(const Slab &) = delete;
            Slab & operator=(const Slab &) = delete;
            ~Slab();
        };
        struct FreeEntry {
            std::shared_ptr<Slab> slab;
            size_t offset = 0;
        };

        static constexpr size_t kTargetSlabBytes = size_t(128) << 20;

        mutable std::mutex mu;
        size_t chunk_bytes = 0;
        uint64_t generation = 1;
        std::shared_ptr<std::atomic<size_t>> allocated_bytes =
            std::make_shared<std::atomic<size_t>>(0);
        std::vector<FreeEntry> free_chunks;

        void reset(size_t new_chunk_bytes);
        size_t free_bytes() const {
            std::lock_guard<std::mutex> lock(mu);
            return free_chunks.size() * chunk_bytes;
        }
        bool alloc(size_t req_chunk_bytes, size_t mapped_cap,
                   std::shared_ptr<Slab> & out_slab, size_t & out_offset,
                   uint64_t & out_gen);
    };

    // Uninitialized host byte buffer for archived KV chunks: avoids zero-filling
    // hundreds of MB of fresh pages immediately before D2H overwrites every byte.
    struct HostChunkBuf {
        std::unique_ptr<uint8_t[]> ptr;
        std::shared_ptr<HaloSlabPool::Slab> halo_slab;
        uint8_t * halo_host_ptr = nullptr;
        const uint8_t * halo_dev_ptr = nullptr;
        size_t nbytes = 0;
        uint8_t * data() { return halo_host_ptr ? halo_host_ptr : ptr.get(); }
        const uint8_t * data() const { return halo_host_ptr ? halo_host_ptr : ptr.get(); }
        size_t size() const { return nbytes; }
        bool empty() const { return nbytes == 0 || (!halo_host_ptr && !ptr); }
    };

    // CoW chunk archive for KVFlash-backed prefix cache checkpoints > per_slot_tokens.
    // Ancestor chunks are shared zero-copy via shared_ptr across multi-turn snapshots.
    struct Snapshot {
        int tokens = 0;
        uint64_t generation = 0;
        int pinned_chunks = 0;
        std::vector<std::shared_ptr<HostChunkBuf>> chunks;
        std::vector<uint8_t> resident;
        std::vector<float> scores;
        std::vector<uint8_t> has_score;
        std::vector<uint8_t> recalled;
        bool valid() const { return tokens > 0 && !chunks.empty(); }
        size_t total_bytes() const {
            size_t n = 0;
            for (const auto & p : chunks) if (p) n += p->size();
            return n;
        }
    };

    KvSlotResidency(PagedKvPool & pool, ggml_backend_t backend,
                    std::vector<PagedKvTensor> tensors, Config cfg);
    ~KvSlotResidency();
    KvSlotResidency(const KvSlotResidency &) = delete;
    KvSlotResidency & operator=(const KvSlotResidency &) = delete;

    const Config & config() const { return cfg_; }
    int chunk_tokens() const { return cfg_.chunk_tokens; }
    int blocks_per_chunk() const { return blocks_per_chunk_; }
    int budget_chunks() const { return budget_chunks_; }
    size_t chunk_host_bytes() const { return chunk_bytes_; }
    size_t host_bytes_used() const {
        return (live_host_bytes_ ? live_host_bytes_->load(std::memory_order_relaxed) : 0) +
               live_halo_mapped_bytes() +
               dcbox_alloc_bytes_.load(std::memory_order_relaxed);
    }
    // Host bytes held exclusively by active live slots (excludes any CoW chunk
    // also referenced by a snapshot so callers never double-count snapshots).
    size_t live_only_host_bytes() const;
    uint64_t pinned_transfer_bytes() const { return transfer_.allocated_bytes(); }

    void init_slot(int slot, PagedKvSequenceHandle handle, int preamble_tokens,
                   int shared_tokens = 0);

    void on_tokens_written(int slot, int old_pos, int new_pos);

    bool would_evict(int slot, int cur_pos, int add_tokens) const;

    bool ensure_capacity(int slot, int cur_pos, int add_tokens,
                         std::string & error, int decode_start_pos = -1,
                         int protected_chunk = -1);

    // Optional K2 geometry hint for TF-Rewind GPU scoring. Lazily allocates
    // the device K2 archive on the first eviction (zero VRAM if unused).
    void configure_k2(int n_layers, int n_kv_heads, int head_dim);
    bool k2_ws_healthy() const { return !k2_ws_poisoned_; }
    void quarantine_external_failure();

    bool apply_recall(int slot, int r_pos, int prompt_end,
                      const std::vector<float> & chunk_scores,
                      int recall_unit, std::vector<int> * picked_out,
                      std::string & error,
                      const std::vector<int> * forced_units = nullptr,
                      size_t * restored_chunks_out = nullptr);

    // Upgrade A1: score chunks [0, sealed) directly on GPU using resident paged
    // Q8_0 K blocks + 2-bit compressed device K2 archive for evicted chunks.
    // Returns false when GPU fused scoring is unavailable (non-Q8_0 or CPU test).
    bool score_exact_mass_gpu(int slot, int sealed,
                              int n_layers, int n_q_heads, int n_kv_heads, int head_dim,
                              const std::vector<const float *> & qs,
                              std::vector<float> & out_top_scores,
                              KvFlashFusedTiming * tm = nullptr,
                              std::string * error = nullptr);
    size_t k2_device_bytes_allocated() const;
    int    k2_slots_used() const { return k2_cap_slots_ - (int)k2_free_slots_.size(); }

    bool build_active_block_table(int slot, int cur_pos,
                                  std::vector<int32_t> & out_blocks,
                                  int & out_res_tokens,
                                  int & out_prefix_res_tokens,
                                  int chunk_start_pos = -1) const;

    bool capture_snapshot(int slot, int tokens, Snapshot & out, std::string & error);
    void build_restore_resident_mask(const Snapshot & snap, int preamble_tokens,
                                     std::vector<uint8_t> & out_block_mask,
                                     std::vector<uint8_t> & out_chunk_mask) const;
    bool restore_snapshot(int slot, PagedKvSequenceHandle handle,
                          const Snapshot & snap, int preamble_tokens,
                          const std::vector<uint8_t> & chunk_mask,
                          const std::vector<uint32_t> & block_table,
                          std::string & error);

    bool truncate(int slot, int new_pos, bool truncate_pool = true);
    void clear(int slot);
    // Detach bound device tensors after draining the K2 workspace. Returns false
    // if K2 drain fails and the workspace remains poisoned, so callers must not
    // free the underlying target KV cache while GPU work may still reference it.
    bool detach_tensors();
    void rebind_tensors(ggml_backend_t backend, std::vector<PagedKvTensor> tensors);

    uint64_t epoch(int slot) const;
    int resident_chunks(int slot) const;
    int pinned_chunks(int slot) const;
    int effective_pin_reserve_chunks(int slot) const;
    int total_chunks(int slot) const;
    bool is_chunk_resident(int slot, int chunk) const;
    bool is_unit_evicted(int slot, int unit_id, int chunks_per_unit) const;
    const uint8_t * host_chunk_data(int slot, int chunk) const;
    bool halo_mapped_requested() const { return cfg_.force_halo_mapped; }
    int count_evicted_halo_chunks(int slot) const;
    size_t live_halo_mapped_bytes() const {
        return halo_slab_pool_ && halo_slab_pool_->allocated_bytes
            ? halo_slab_pool_->allocated_bytes->load(std::memory_order_relaxed) : 0;
    }
    bool collect_evicted_halo_chunks(
        int slot,
        std::vector<const uint8_t *> & out_raw_q8,
        std::vector<const void *> & out_dcbox,
        std::string & error) const;
    const Stats & stats(int slot) const;

private:
    bool is_dcbox() const { return cfg_.archive_format == ArchiveFormat::DCBOX256; }
    struct Chunk {
        bool resident = false;
        bool dirty    = false;
        bool pinned   = false;
        bool recalled = false;
        int32_t k2_slot = -1;
        uint64_t last_use = 0;
        float score = -1e30f;
        bool has_score = false;
        std::shared_ptr<HostChunkBuf> host;
    };

    struct SlotState {
        bool active = false;
        PagedKvSequenceHandle handle;
        int pinned_chunks = 0;
        int resident_chunks = 0;
        uint64_t epoch = 0;
        std::vector<Chunk> chunks;
        Stats stats;
    };

    int compute_pinned_chunks(int preamble_tokens) const;
    template <typename T>
    void quarantine_blocks(const std::vector<T> & blocks);
    bool evict_chunks(int slot, SlotState & st, const std::vector<int> & chunk_indices,
                      const std::vector<uint32_t> & block_table,
                      std::string & error);
    bool restore_chunks(SlotState & st, const std::vector<int> & chunk_indices,
                        std::string & error);
    bool transfer_chunks(const std::vector<uint32_t> & phys_blocks,
                         const std::vector<uint8_t *> & host_chunks,
                         bool is_d2h, std::string & error,
                         const uint8_t * host_is_pinned = nullptr,
                         bool * out_synced = nullptr);
    bool try_gpu_paged_transfer(const std::vector<uint32_t> & phys_blocks,
                                const std::vector<uint8_t *> & host_chunks,
                                bool is_d2h, bool & out_fallback,
                                std::string & error,
                                const uint8_t * host_is_pinned = nullptr,
                                bool * out_synced = nullptr);
    void rebuild_plane_cache();
    std::shared_ptr<HostChunkBuf> alloc_host_chunk(size_t bytes, bool zero_init = false);
    bool ensure_k2_ready(int n_layers, int n_kv_heads, int head_dim,
                         std::string * error = nullptr);
    int32_t alloc_k2_slot(int owner_slot);
    void free_k2_device();
    bool release_chunk_k2(Chunk & ch);
    bool release_slot_k2(SlotState & st);

    PagedKvPool & pool_;
    ggml_backend_t backend_ = nullptr;
    std::vector<PagedKvTensor> tensors_;
    Config cfg_;
    int blocks_per_chunk_ = 4;
    int budget_chunks_ = 0;
    int pin_reserve_chunks_ = 0;
    size_t chunk_bytes_ = 0;
    uint64_t global_clock_ = 0;
    // Upgrade A1: capped GPU 2-bit K2 archive shared across all live slots.
    KvFlashFusedWs * k2_ws_ = nullptr;
    void * k2_dev_ = nullptr;
    uint8_t * dcbox_host_ = nullptr;
    const uint8_t * dcbox_halo_dev_ = nullptr;
    std::atomic<size_t> dcbox_alloc_bytes_{0};
    bool dcbox_is_halo_ = false;
    size_t k2_alloc_bytes_ = 0;
    size_t k2_chunk_bytes_ = 0;
    int k2_cap_slots_ = 0;
    int k2_overflow_count_ = 0;           // dedicated TF-Rewind scratch slots [k2_cap_slots_, +count)
    int k2_layers_ = 0;
    int k2_kv_heads_ = 0;
    int k2_head_dim_ = 0;
    int k2_cfg_layers_ = 0;
    int k2_cfg_kv_heads_ = 0;
    int k2_cfg_head_dim_ = 0;
    size_t k2_pool_nb2_ = 0;
    std::vector<const uint8_t *> k2_pool_ptrs_;
    std::vector<const uint8_t *> dcbox_pool_v_ptrs_;
    std::vector<int32_t> k2_free_slots_;
    bool k2_init_failed_ = false;
    // Fail closed: a stream that did not drain may still write pinned pages, and CUDA
    // errors are sticky, so every later step errors until the process restarts.
    bool k2_ws_poisoned_ = false;  // set if K2 GPU quant/scoring stream drain fails
    std::vector<std::vector<uint32_t>> quarantined_pool_pins_;  // pages pinned after failed stream drain
    std::vector<std::shared_ptr<HostChunkBuf>> quarantined_dma_bufs_;  // host/slab chunks kept alive after failed DMA drain
    // Non-mapped heap host bytes across all live slots AND CoW snapshots;
    // mapped slab bytes are tracked physically by halo_slab_pool_->allocated_bytes.
    std::shared_ptr<std::atomic<size_t>> live_host_bytes_ =
        std::make_shared<std::atomic<size_t>>(0);
    std::vector<KvFlashPlaneDesc> cached_planes_;
    int cached_target_dev_ = -1;
    std::shared_ptr<HaloSlabPool> halo_slab_pool_ = std::make_shared<HaloSlabPool>();
    std::vector<SlotState> slots_;
    PinnedTransfer transfer_;
};

}  // namespace luce::common
