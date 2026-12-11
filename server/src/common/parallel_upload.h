// Weight upload on several threads and a persistent per-device pinned-slab H2D
// pipeline.
//
// A loader that copies each tensor from a read-only file mapping with one
// ggml_backend_tensor_set call after another is bound by per-tensor stream
// synchronizations, pageable KFD userptr pins on small (< 1 MiB) tensors, and
// ephemeral thread_local staging allocations.
//
// For single-device non-managed CUDA/HIP buffers (both discrete GPUs like the
// R9700 on PCIe Gen3/Gen4 x4 and integrated non-UMA GPUs like Strix Halo GTT),
// PinnedUploadPipeline maintains a persistent per-device ring of 4 KiB-aligned
// pinned host slabs feeding one dedicated non-blocking H2D stream and H2D
// thread per device, with recycled per-slab events, per-caller error
// attribution, and one final synchronize. Host/managed (UMA) buffers copy
// directly across worker threads without nested thread spawning.

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace luce::common {

enum class UploadTargetKind {
    DeviceGpu,   // single-device CUDA/HIP buffer (!is_managed), flat tensor->data
    HostDirect,  // CPU/host buffer or managed/UMA GPU buffer, directly CPU-writable
    Fallback,    // meta / split / unknown buffer -> ggml_backend_tensor_set
};

struct UploadTargetInfo {
    UploadTargetKind kind       = UploadTargetKind::Fallback;
    int              device     = -1;
    bool             integrated = false;
};

// Classifies `tensor`'s backing buffer for pipelined upload. Shared by both
// upload_pieces() and TensorFileReader / load_sharded_tensor_spans().
UploadTargetInfo inspect_upload_target(const ggml_tensor * tensor);

// Mirrors ggml_backend_tensor_check_raw_span(): true when [offset, offset + size)
// stays within `tensor` and does not cross a non-contiguous stride gap.
bool tensor_raw_span_valid(const ggml_tensor * tensor, size_t offset, size_t size);

// One contiguous host->device copy from a pinned slab into a GPU device address.
struct PinnedSlabCopy {
    size_t slab_offset = 0;
    void * dst         = nullptr;
    size_t size        = 0;
};

// Per-caller upload session state for a single GPU device: tracks pending
// submitted slabs, owns a per-session completion fence event, and isolates
// CUDA/HIP errors to the caller that submitted them.
struct PinnedUploadSession {
    std::mutex              mu;
    std::condition_variable cv;
    int                     device        = -1;
    void *                  done_event    = nullptr;  // cudaEvent_t / hipEvent_t
    size_t                  pending            = 0;
    bool                    has_submitted      = false;
    bool                    done_covers_latest = false;
    bool                    failed             = false;
    std::string             error;

    PinnedUploadSession() = default;
    ~PinnedUploadSession();
    PinnedUploadSession(const PinnedUploadSession &) = delete;
    PinnedUploadSession & operator=(const PinnedUploadSession &) = delete;
};

// Persistent per-device pinned-slab rings + one dedicated non-blocking H2D
// stream & submitter thread per active GPU device. Slabs are 4 KiB-aligned
// anonymous pages registered via cudaHostRegister (MADV_DONTFORK +
// MADV_HUGEPAGE on Linux; cudaMallocHost elsewhere) so both O_DIRECT preads
// and CPU memcpys land directly in DMA-ready memory without VM_PFNMAP failures
// or per-load hipHostMalloc/hipHostFree churn.
class PinnedUploadPipeline {
public:
    static PinnedUploadPipeline & instance();

    // True when the pinned ring is enabled and initialized for `device`.
    // Lazily allocates `device`'s ring, stream, events, and H2D thread once.
    bool available(int device, std::string * err = nullptr);

    // Logical payload size per slab (16 MiB) and full direct-aligned slab
    // capacity (payload + 2 * direct_align for unaligned O_DIRECT head/tail blocks).
    size_t slab_payload_bytes() const;
    size_t slab_capacity_bytes() const;

    // Move-only RAII lease on a pinned slab for `device`. Automatically returns
    // the slot to `device`'s ring on destruction unless moved or passed to submit().
    struct Slab {
        int       device   = -1;
        int       index    = -1;
        uint8_t * ptr      = nullptr;
        size_t    capacity = 0;

        Slab() = default;
        Slab(int dev, int idx, uint8_t * p, size_t cap) noexcept
            : device(dev), index(idx), ptr(p), capacity(cap) {}
        ~Slab() { reset(); }

        Slab(const Slab &) = delete;
        Slab & operator=(const Slab &) = delete;

        Slab(Slab && o) noexcept
            : device(o.device), index(o.index), ptr(o.ptr), capacity(o.capacity) {
            o.clear_handle();
        }
        Slab & operator=(Slab && o) noexcept {
            if (this != &o) {
                reset();
                device = o.device;
                index = o.index;
                ptr = o.ptr;
                capacity = o.capacity;
                o.clear_handle();
            }
            return *this;
        }

        explicit operator bool() const noexcept { return index >= 0; }
        void reset() noexcept;

    private:
        friend class PinnedUploadPipeline;
        void clear_handle() noexcept {
            device = -1;
            index = -1;
            ptr = nullptr;
            capacity = 0;
        }
    };

    // Creates a per-caller upload session with its own completion fence event
    // for `device`. Returns nullptr and sets *err on ring/event init failure.
    std::shared_ptr<PinnedUploadSession> create_session(int device, std::string * err = nullptr);

    // Acquires the oldest free slab (FIFO) from `device`'s own ring.
    // When `busy_out == nullptr` (blocking), waits on the ring and its prior
    // completion event. When `busy_out != nullptr` (non-blocking), sets
    // *busy_out = true and returns an empty Slab if no slab is immediately ready.
    Slab acquire_slab(int device, std::string * err = nullptr, bool * busy_out = nullptr);

    // Returns an unused slab (e.g. on producer read error) without queuing DMA.
    void release_slab(Slab & slab);

    // Enqueues `copies` from `slab` onto `slab.device`'s dedicated H2D stream,
    // records the slab's recycled completion event and `session`'s completion
    // fence, attributes any GPU error to `session`, and returns the slab to
    // `slab.device`'s FIFO ring only once completion is tracked. Requires a
    // non-null `session`. Invalidates `slab`.
    bool submit(Slab & slab, const std::shared_ptr<PinnedUploadSession> & session,
                std::vector<PinnedSlabCopy> && copies, std::string * err = nullptr);

    // Waits until every slab previously submitted with `session` on `device`
    // has been enqueued and transferred to VRAM. Requires a non-null `session`.
    // Returns false with *err if any slab in `session` or the fence sync failed.
    bool synchronize(int device, const std::shared_ptr<PinnedUploadSession> & session,
                     std::string * err = nullptr);

    // Runs `fn(worker_idx)` on up to `workers` threads (clamped to [1, 16]).
    void run_workers(int workers, const std::function<void(int)> & fn);

private:
    PinnedUploadPipeline();
    ~PinnedUploadPipeline() = delete;  // process-lifetime singleton (avoids atexit GPU teardown races)

    struct Impl;
    Impl * impl_;
};

struct UploadPiece {
    ggml_tensor *   tensor = nullptr;
    const uint8_t * src    = nullptr;   // the bytes for [offset, offset + size) of the tensor
    size_t          offset = 0;
    size_t          size   = 0;
};

// Appends `tensor`'s bytes [0, size) from `src` as pieces of at most `piece` bytes.
void append_upload_pieces(std::vector<UploadPiece> & pieces, ggml_tensor * tensor,
                          const uint8_t * src, size_t size, size_t piece = (size_t) 64 << 20);

// Uploads every piece, then returns once all are on their devices. Non-managed
// CUDA/HIP devices stream through PinnedUploadPipeline (one dedicated H2D
// stream & slab ring per device); host/managed buffers copy directly in
// parallel; fallback buffers use per-buft thread pools. Returns bytes uploaded;
// on an unrecovered GPU upload failure, sets *ok_out = false and returns 0 when
// `ok_out` is non-null, or throws std::runtime_error when `ok_out` is null.
size_t upload_pieces(const std::vector<UploadPiece> & pieces, int threads = 0, bool * ok_out = nullptr);

// LUCE_LOAD_THREADS, else min(16, hardware threads).
int upload_threads();

// Allocates a backend buffer (or all tensors in `ctx`), trimming the CUDA/HIP
// pool first and retrying briefly on Linux HIP while AMDGPU KFD drains
// asynchronous BO unmaps from a recently-evicted swap peer.
ggml_backend_buffer_t alloc_backend_buffer_with_kfd_retry(
    ggml_backend_t backend, size_t size, int device_id = -1);
ggml_backend_buffer_t alloc_ctx_tensors_with_kfd_retry(
    ggml_context * ctx, ggml_backend_t backend, size_t min_bytes = 0);

// Batches cudaMemsetAsync + one cudaStreamSynchronize on `backend`'s stream
// (falling back to synchronous ggml_backend_tensor_memset on non-GPU backends
// or async memset failure).
bool zero_backend_tensors_async(ggml_backend_t backend, const std::vector<ggml_tensor *> & tensors);

// Clears an entire backend buffer asynchronously on CUDA/HIP (returning false
// on GPU error) or via ggml_backend_buffer_clear on non-GPU backends.
bool clear_backend_buffer_async(ggml_backend_t backend, ggml_backend_buffer_t buf);

}  // namespace luce::common
