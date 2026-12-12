// Loads model weights from one or more files into backend tensors (or raw host
// buffers via `host_dst`).
//
// Single-file callers use TensorFileReader or load_tensor_spans(); multi-shard
// loaders use load_sharded_tensor_spans().
// - Non-managed CUDA/HIP devices (both discrete GPUs and integrated non-UMA
//   devices) stream coalesced direct-aligned batches through
//   PinnedUploadPipeline's per-device pinned slab ring and dedicated H2D
//   stream, with no per-tensor stream syncs or mmap page-fault stalls.
// - Host, raw `host_dst`, and managed/UMA buffers read into aligned scratch
//   memory and copy directly across worker threads.
// - In Mode::Auto, O_DIRECT is chosen per destination: host/managed and
//   integrated-GPU destinations use O_DIRECT (with a zero-readahead
//   cachestat(2) shortcut when >=90% of a batch is already resident); discrete
//   GPUs stay buffered while planned unique read windows fit within host RAM
//   headroom (keeping swap reinstates warm) and switch to O_DIRECT under
//   memory pressure.

#pragma once

#include "platform_io.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct ggml_tensor;

namespace luce::common {

struct TensorFileSpan {
    ggml_tensor * tensor        = nullptr;
    size_t        tensor_offset = 0;        // byte offset inside the tensor
    uint64_t      file_offset   = 0;
    size_t        size          = 0;
    void *        host_dst      = nullptr;  // optional raw host destination (when tensor == nullptr)
};

struct TensorFileSource {
    std::string  path;
    const void * mapping           = nullptr;  // optional fallback mmap when LUCE_NO_PREAD=1 (nullptr if none)
    size_t       mapping_size      = 0;        // required when mapping != nullptr
    FileIdentity expected_identity{};          // optional identity (dev/ino/size/mtime) to detect file replacement
};

struct ShardedTensorSpan {
    size_t        source_index  = 0;
    ggml_tensor * tensor        = nullptr;
    size_t        tensor_offset = 0;        // byte offset inside the tensor
    uint64_t      file_offset   = 0;
    size_t        size          = 0;
    void *        host_dst      = nullptr;  // optional raw host destination (when tensor == nullptr)
};

class TensorFileReader {
public:
    // Auto: per-destination O_DIRECT policy (host/managed & integrated GPU
    // prefer O_DIRECT with cachestat(2) shortcut; discrete GPU stays buffered
    // while planned discrete read-window bytes fit within host RAM headroom).
    // Buffered / Direct force the choice (tests); Direct fails to open where
    // direct reads are unavailable.
    enum class Mode { Auto, Buffered, Direct };

    bool open(const std::string & path, std::string * err = nullptr, Mode mode = Mode::Auto);
    bool is_open() const { return buffered_.is_open(); }
    // True when an O_DIRECT descriptor is open (may still read buffered per
    // destination policy in Mode::Auto; see used_direct() / reads_bypassed_cache()).
    bool direct() const { return direct_.is_open(); }
    // True when at least one read completed via O_DIRECT and no read touched
    // the buffered descriptor (buffered policy, cachestat hit, or fallback).
    bool reads_bypassed_cache() const {
        return direct() &&
               direct_bytes_.load(std::memory_order_relaxed) > 0 &&
               cache_touched_.load(std::memory_order_relaxed) == 0;
    }
    uint64_t size() const { return buffered_.size(); }
    const FileIdentity & identity() const { return buffered_.identity(); }

    // Copies every span into its tensor (or host_dst); false with *err on a
    // read error or a span outside the file or its tensor (including
    // non-contiguous stride gaps and overlapping destination spans). Meta
    // (tensor-parallel) and CUDA split buffers are written whole; other buffers
    // take spans in pieces.
    bool load(const std::vector<TensorFileSpan> & spans, std::string * err = nullptr) const;

    // Telemetry across load() calls on this reader.
    uint64_t cached_bytes() const { return cached_bytes_.load(std::memory_order_relaxed); }
    uint64_t window_bytes() const {
        return direct_bytes_.load(std::memory_order_relaxed) +
               buffered_bytes_.load(std::memory_order_relaxed);
    }
    bool used_direct() const { return direct_bytes_.load(std::memory_order_relaxed) > 0; }
    bool used_buffered() const { return buffered_bytes_.load(std::memory_order_relaxed) > 0; }
    bool cachestat_available() const { return cachestat_seen_.load(std::memory_order_relaxed); }

    // Shared multi-source loader used by load() and load_sharded_tensor_spans().
    static bool load_sources(const std::vector<const TensorFileReader *> & sources,
                             const std::vector<ShardedTensorSpan> & spans,
                             std::string * err = nullptr);

    // Discrete-GPU Mode::Auto O_DIRECT policy: uses MemAvailable (and cgroup
    // limit via query_host_available_bytes()) rather than MemFree so warm clean
    // page-cache pages do not falsely force O_DIRECT.
    static bool discrete_gpu_auto_direct(uint64_t discrete_bytes,
                                         bool have_avail,
                                         uint64_t avail_bytes);

private:
    bool read_window(uint64_t aligned_lo, uint64_t aligned_hi, uint64_t raw_end,
                     bool auto_direct, uint8_t * slab, bool allow_direct_buf, int & out_errno) const;

    ReadOnlyFile buffered_;  // always open; also the fallback of a failed direct read
    ReadOnlyFile direct_;    // open when direct reads are permitted and supported
    Mode         mode_ = Mode::Auto;
    mutable std::atomic<size_t>   cache_touched_{0};   // batches that read through buffered_
    mutable std::atomic<uint64_t> cached_bytes_{0};    // resident page-cache bytes seen via cachestat
    mutable std::atomic<uint64_t> direct_bytes_{0};    // bytes read via O_DIRECT
    mutable std::atomic<uint64_t> buffered_bytes_{0};  // bytes read via buffered pread
    mutable std::atomic<bool>     cachestat_seen_{false};
};

// Loads `spans` across one or more shard files in `sources`. Each source's
// `mapping` is optional: when non-null, it serves as the fallback if threaded
// file I/O is disabled (LUCE_NO_PREAD=1) or unavailable. Spans are sorted by
// (source_index, file_offset) and coalesced within each shard only, streaming
// concurrently across destination devices under a shared reader thread budget.
bool load_sharded_tensor_spans(const std::vector<TensorFileSource> & sources,
                               const std::vector<ShardedTensorSpan> & spans,
                               std::string * err = nullptr);

// True when LUCE_NO_PREAD is set to a non-empty value other than "0".
bool pread_disabled();

// Convenience single-file wrapper around load_sharded_tensor_spans().
// `mapping` is optional (may be nullptr if mapping_size == 0).
bool load_tensor_spans(const std::string & path, const void * mapping, size_t mapping_size,
                       const std::vector<TensorFileSpan> & spans, std::string * err = nullptr,
                       const FileIdentity * expected_identity = nullptr);

}  // namespace luce::common
