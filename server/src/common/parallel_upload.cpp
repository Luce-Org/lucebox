#include "parallel_upload.h"

#include "common/gpu_runtime_compat.h"
#include "common/platform_io.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace luce::common {

namespace {

constexpr size_t kSlabCount      = 8;
constexpr size_t kSlabPayload    = (size_t) 16 << 20;
constexpr int    kDefaultPackers = 4;

// Runs `task(0..n-1)` across `n - 1` local threads plus the caller thread,
// joining all launched threads on any exception and rethrowing deterministically.
template <typename Fn>
void run_local_threads(int n, Fn && task) {
    if (n <= 0) return;
    if (n == 1) {
        task(0);
        return;
    }
    std::mutex exc_mu;
    std::exception_ptr worker_exc;
    int worker_exc_tid = INT_MAX;
    std::vector<std::thread> local;
    local.reserve((size_t) n - 1);
    struct JoinGuard {
        std::vector<std::thread> & list;
        ~JoinGuard() {
            for (std::thread & th : list) {
                if (th.joinable()) th.join();
            }
        }
    } guard{local};

    std::exception_ptr launch_exc;
    for (int t = 1; t < n; ++t) {
        try {
            local.emplace_back([&task, &exc_mu, &worker_exc, &worker_exc_tid, t]() {
                try {
                    task(t);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(exc_mu);
                    if (!worker_exc || t < worker_exc_tid) {
                        worker_exc = std::current_exception();
                        worker_exc_tid = t;
                    }
                }
            });
        } catch (...) {
            launch_exc = std::current_exception();
            break;
        }
    }
    std::exception_ptr caller_exc;
    if (!launch_exc) {
        try {
            task(0);
        } catch (...) {
            caller_exc = std::current_exception();
        }
    }
    for (std::thread & th : local) {
        if (th.joinable()) th.join();
    }
    if (launch_exc) std::rethrow_exception(launch_exc);
    if (caller_exc) std::rethrow_exception(caller_exc);
    if (worker_exc) std::rethrow_exception(worker_exc);
}

bool device_is_integrated(int device) {
    if (device < 0) return false;
    static std::mutex mu;
    static std::unordered_map<int, bool> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(device);
    if (it != cache.end()) return it->second;
    cudaDeviceProp prop{};
    bool integrated = false;
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
        integrated = prop.integrated != 0;
    } else {
        (void) cudaGetLastError();
    }
    cache[device] = integrated;
    return integrated;
}

std::string cuda_err_text(const char * op, cudaError_t err) {
    const char * s = cudaGetErrorString(err);
    return std::string(op) + ": " + (s ? s : "unknown GPU error");
}

// Coalesced MADV_WILLNEED over sorted source byte ranges so the kernel issues
// long sequential read-ahead instead of one madvise per tiny tensor.
void prefetch_sorted_ranges(const std::vector<std::pair<const uint8_t *, size_t>> & ranges) {
#if defined(_WIN32)
    (void) ranges;
#else
    if (ranges.empty()) return;
    static const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    constexpr size_t kMergeGap = 256u << 10;
    uintptr_t lo = (uintptr_t) ranges[0].first & ~(uintptr_t) (page - 1);
    uintptr_t hi = (uintptr_t) ranges[0].first + ranges[0].second;
    for (size_t i = 1; i < ranges.size(); ++i) {
        const uintptr_t s_lo = (uintptr_t) ranges[i].first & ~(uintptr_t) (page - 1);
        const uintptr_t s_hi = (uintptr_t) ranges[i].first + ranges[i].second;
        if (s_lo <= hi + kMergeGap) {
            hi = std::max(hi, s_hi);
        } else {
            (void) madvise((void *) lo, hi - lo, MADV_WILLNEED);
            lo = s_lo;
            hi = s_hi;
        }
    }
    (void) madvise((void *) lo, hi - lo, MADV_WILLNEED);
#endif
}

}  // namespace

bool tensor_raw_span_valid(const ggml_tensor * tensor, size_t offset, size_t size) {
    if (!tensor) return false;
    if (size == 0) return offset <= ggml_nbytes(tensor);
    if (!tensor->data) return false;
    const size_t nbytes = ggml_nbytes(tensor);
    if (offset > nbytes || size > nbytes - offset) return false;
    if (ggml_is_contiguous(tensor)) return true;
    if (tensor->nb[0] != ggml_type_size(tensor->type)) return false;
    size_t run = ggml_row_size(tensor->type, tensor->ne[0]);
    int d = 1;
    for (; d < GGML_MAX_DIMS; ++d) {
        if (tensor->ne[d] == 1) continue;
        if (tensor->nb[d] != run) break;
        run *= (size_t) tensor->ne[d];
    }
    if (d == GGML_MAX_DIMS) return true;
    const size_t within = offset % tensor->nb[d];
    return within + size <= run;
}

PinnedUploadSession::~PinnedUploadSession() {
    if (done_event) {
        if (device >= 0) (void) cudaSetDevice(device);
        (void) cudaEventDestroy(static_cast<cudaEvent_t>(done_event));
        done_event = nullptr;
    }
}

UploadTargetInfo inspect_upload_target(const ggml_tensor * tensor) {
    UploadTargetInfo info;
    if (!tensor || !tensor->data) return info;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (!buf) return info;
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    if (buft && ggml_backend_buft_is_meta(buft)) return info;

    int device = -1;
    bool is_managed = false;
    if (ggml_backend_cuda_buffer_inspect(buf, &device, &is_managed)) {
        info.device = device;
        info.integrated = device_is_integrated(device);
        info.kind = is_managed ? UploadTargetKind::HostDirect : UploadTargetKind::DeviceGpu;
        return info;
    }
    if (ggml_backend_buffer_is_host(buf)) {
        info.kind = UploadTargetKind::HostDirect;
        return info;
    }
    return info;
}

// ── PinnedUploadPipeline ──────────────────────────────────────────────────

struct PinnedUploadPipeline::Impl {
    struct FreeSlot {
        int         index         = -1;
        cudaEvent_t pending_event = nullptr;
    };

    struct ReadyJob {
        int                                  slab_index = -1;
        std::shared_ptr<PinnedUploadSession> session;
        std::vector<PinnedSlabCopy>          copies;
    };

    // Independent pinned slab ring, stream, events, and H2D submitter thread
    // owned by a single GPU device so multi-GPU loads (e.g. R9700 hip:0 +
    // Strix Halo hip:1) never block on each other's events or streams.
    struct DeviceRing {
        int       device        = -1;
        size_t    slab_count    = 0;
        size_t    slab_capacity = 0;
        uint8_t * slab_base     = nullptr;

        cudaStream_t             stream = nullptr;
        std::vector<cudaEvent_t> slab_events;

        bool              init_attempted = false;
        bool              ready          = false;
        std::atomic<bool> faulted{false};
        std::string       init_error;
        std::string       fault_error;

        std::mutex              free_mu;
        std::condition_variable free_cv;
        // Pre-allocated fixed-capacity FIFO ring so returning slabs from
        // h2d_loop() or release_slab() never allocates on the heap.
        std::vector<FreeSlot>   free_slots;
        size_t                  free_head  = 0;
        size_t                  free_tail  = 0;
        size_t                  free_count = 0;

        bool free_empty() const { return free_count == 0; }
        void free_push_back(FreeSlot s) {
            if (free_slots.empty() || free_count >= free_slots.size()) return;
            free_slots[free_tail] = s;
            free_tail = (free_tail + 1) % free_slots.size();
            ++free_count;
        }
        void free_push_front(FreeSlot s) {
            if (free_slots.empty() || free_count >= free_slots.size()) return;
            free_head = (free_head + free_slots.size() - 1) % free_slots.size();
            free_slots[free_head] = s;
            ++free_count;
        }
        FreeSlot free_pop_front() {
            FreeSlot s = free_slots[free_head];
            free_head = (free_head + 1) % free_slots.size();
            --free_count;
            return s;
        }

        std::mutex              ready_mu;
        std::condition_variable ready_cv;
        std::deque<ReadyJob>    ready_q;
        std::thread             h2d_thread;

        void mark_faulted(const std::string & msg) {
            {
                std::lock_guard<std::mutex> lk(free_mu);
                if (fault_error.empty()) {
                    fault_error = msg.empty() ? "pinned upload ring faulted" : msg;
                }
                faulted.store(true, std::memory_order_release);
            }
            free_cv.notify_all();
        }

        std::string current_fault_error() {
            std::lock_guard<std::mutex> lk(free_mu);
            return fault_error.empty() ? "pinned upload ring faulted" : fault_error;
        }

        bool init(int dev, size_t n_slabs, size_t cap) {
            if (init_attempted) return ready && !faulted.load(std::memory_order_acquire);
            init_attempted = true;
            device = dev;
            slab_count = n_slabs;
            slab_capacity = cap;

            int dev_count = 0;
            if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev < 0 || dev >= dev_count) {
                (void) cudaGetLastError();
                init_error = "invalid CUDA/HIP device " + std::to_string(dev);
                return false;
            }

            cudaError_t ce = cudaSetDevice(dev);
            if (ce != cudaSuccess) {
                init_error = cuda_err_text("cudaSetDevice", ce);
                return false;
            }

            ce = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
            if (ce != cudaSuccess) {
                stream = nullptr;
                init_error = cuda_err_text("cudaStreamCreateWithFlags", ce);
                return false;
            }

            const unsigned ev_flags = cudaEventDisableTiming | cudaEventBlockingSync;
            try {
                slab_events.resize(slab_count, nullptr);
                free_slots.resize(slab_count);
            } catch (...) {
                init_error = "out of memory allocating pinned ring metadata";
                cleanup_gpu_resources();
                return false;
            }
            for (size_t i = 0; i < slab_count; ++i) {
                ce = cudaEventCreateWithFlags(&slab_events[i], ev_flags);
                if (ce != cudaSuccess) {
                    init_error = cuda_err_text("cudaEventCreateWithFlags", ce);
                    cleanup_gpu_resources();
                    return false;
                }
            }

            const size_t total = slab_count * slab_capacity;
            void * mem = nullptr;
            bool registered_mmap = false;
#if defined(__linux__)
            // Anonymous mmap + MADV_HUGEPAGE + verified MADV_DONTFORK + memset
            // + cudaHostRegister: guarantees struct-page-backed VM_ANON memory
            // (no VM_IO/VM_PFNMAP) so O_DIRECT pin_user_pages_fast succeeds on
            // ROCm/AMDGPU without -EFAULT, and MADV_DONTFORK prevents fork()
            // CoW from corrupting O_DIRECT reads or KFD GPUVM pins.
            mem = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mem == MAP_FAILED) {
                mem = nullptr;
                init_error = "mmap failed for pinned upload slabs";
            } else {
#if defined(MADV_HUGEPAGE)
                (void) ::madvise(mem, total, MADV_HUGEPAGE);
#endif
#if defined(MADV_DONTFORK)
                if (::madvise(mem, total, MADV_DONTFORK) != 0) {
                    init_error = "madvise(MADV_DONTFORK) failed for pinned upload slabs";
                    ::munmap(mem, total);
                    mem = nullptr;
                }
#endif
                if (mem) {
                    std::memset(mem, 0, total);
                    ce = cudaHostRegister(mem, total, cudaHostRegisterDefault);
                    if (ce != cudaSuccess) {
                        init_error = cuda_err_text("cudaHostRegister", ce);
                        (void) cudaGetLastError();
                        ::munmap(mem, total);
                        mem = nullptr;
                    } else {
                        registered_mmap = true;
                    }
                }
            }
#else
            ce = cudaMallocHost(&mem, total);
            if (ce != cudaSuccess) {
                init_error = cuda_err_text("cudaMallocHost", ce);
                (void) cudaGetLastError();
                mem = nullptr;
            }
#endif
            if (!mem) {
                cleanup_gpu_resources();
                return false;
            }

            slab_base = static_cast<uint8_t *>(mem);
            free_head = free_tail = free_count = 0;
            for (size_t i = 0; i < slab_count; ++i) {
                free_push_back(FreeSlot{(int) i, nullptr});
            }
            auto cleanup_slab_mem = [&]() {
                free_slots.clear();
                free_head = free_tail = free_count = 0;
                slab_base = nullptr;
                if (registered_mmap) {
                    (void) cudaHostUnregister(mem);
#if defined(__linux__)
                    ::munmap(mem, total);
#endif
                } else {
                    (void) cudaFreeHost(mem);
                }
                cleanup_gpu_resources();
            };
            try {
                h2d_thread = std::thread([this]() { h2d_loop(); });
            } catch (const std::exception & e) {
                init_error = std::string("failed to start H2D thread: ") + e.what();
                cleanup_slab_mem();
                return false;
            } catch (...) {
                init_error = "failed to start H2D thread";
                cleanup_slab_mem();
                return false;
            }
            ready = true;
            return true;
        }

        void cleanup_gpu_resources() {
            for (cudaEvent_t ev : slab_events) {
                if (ev) (void) cudaEventDestroy(ev);
            }
            slab_events.clear();
            if (stream) {
                (void) cudaStreamDestroy(stream);
                stream = nullptr;
            }
        }

        void h2d_loop() {
            for (;;) {
                ReadyJob job;
                {
                    std::unique_lock<std::mutex> lk(ready_mu);
                    ready_cv.wait(lk, [&] { return !ready_q.empty(); });
                    job = std::move(ready_q.front());
                    ready_q.pop_front();
                }

                cudaEvent_t recorded = nullptr;
                bool slab_safe_to_recycle = true;
                bool session_done_recorded = false;
                std::string op_err;
                bool any_copy_issued = false;

                if (faulted.load(std::memory_order_acquire)) {
                    op_err = current_fault_error();
                } else {
                    cudaError_t ce = cudaSetDevice(device);
                    uint8_t * base = slab_base + (size_t) job.slab_index * slab_capacity;
                    for (const PinnedSlabCopy & c : job.copies) {
                        if (ce != cudaSuccess) break;
                        if (c.size == 0) continue;
                        ce = cudaMemcpyAsync(c.dst, base + c.slab_offset, c.size,
                                             cudaMemcpyHostToDevice, stream);
                        if (ce == cudaSuccess) any_copy_issued = true;
                    }
                    cudaEvent_t ev = slab_events[(size_t) job.slab_index];
                    if (ce == cudaSuccess) {
                        ce = cudaEventRecord(ev, stream);
                        if (ce == cudaSuccess) recorded = ev;
                    }
                    if (ce == cudaSuccess && job.session && job.session->done_event) {
                        ce = cudaEventRecord(static_cast<cudaEvent_t>(job.session->done_event), stream);
                        if (ce == cudaSuccess) session_done_recorded = true;
                    }
                    if (ce != cudaSuccess) {
                        op_err = cuda_err_text("cudaMemcpyAsync/EventRecord", ce);
                        (void) cudaGetLastError();
                        // Never recycle a slab while previously issued async DMA
                        // may still be reading from it.
                        if (any_copy_issued && recorded == nullptr) {
                            if (cudaEventRecord(ev, stream) == cudaSuccess) {
                                recorded = ev;
                            } else if (cudaStreamSynchronize(stream) != cudaSuccess) {
                                (void) cudaGetLastError();
                                slab_safe_to_recycle = false;
                            }
                        }
                        if (any_copy_issued && !session_done_recorded && job.session && job.session->done_event) {
                            if (cudaEventRecord(static_cast<cudaEvent_t>(job.session->done_event), stream) == cudaSuccess) {
                                session_done_recorded = true;
                            }
                        }
                        mark_faulted(op_err);
                    }
                }

                if (slab_safe_to_recycle) {
                    {
                        std::lock_guard<std::mutex> lk(free_mu);
                        free_push_back(FreeSlot{job.slab_index, recorded});
                    }
                    free_cv.notify_one();
                }

                if (job.session) {
                    std::lock_guard<std::mutex> lk(job.session->mu);
                    if (any_copy_issued) {
                        // Record whether the session's completion event covers
                        // the latest copies issued on the stream; if not,
                        // synchronize() falls back to stream-wide drain.
                        job.session->done_covers_latest = session_done_recorded;
                    }
                    if (!op_err.empty() && !job.session->failed) {
                        job.session->failed = true;
                        job.session->error = std::move(op_err);
                    }
                    if (job.session->pending > 0) --job.session->pending;
                    if (job.session->pending == 0) job.session->cv.notify_all();
                }
            }
        }
    };

    // Persistent worker pool for reader/packer threads. Re-entrant callers
    // (e.g. a second device group running in parallel) cleanly spawn local
    // threads without blocking on the pool. Both paths enforce the same cap
    // and propagate worker exceptions without terminating the process.
    struct WorkerPool {
        static constexpr int kMaxPoolThreads = 15;  // + calling thread = 16
        std::mutex                       mu;
        std::condition_variable          work_cv;
        std::condition_variable          done_cv;
        std::vector<std::thread>         threads;
        bool                             busy       = false;
        uint64_t                         generation = 0;
        int                              active     = 0;
        int                              remaining  = 0;
        const std::function<void(int)> * fn            = nullptr;
        std::exception_ptr               first_exc;
        int                              first_exc_tid = INT_MAX;

        void ensure_threads(int need) {
            need = std::min(need, kMaxPoolThreads);
            while ((int) threads.size() < need) {
                const int tid = (int) threads.size() + 1;  // worker 0 is the caller
                threads.emplace_back([this, tid]() {
                    uint64_t seen = 0;
                    for (;;) {
                        const std::function<void(int)> * task = nullptr;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            work_cv.wait(lk, [&] { return generation != seen; });
                            seen = generation;
                            if (tid < active) task = fn;
                        }
                        if (task) {
                            std::exception_ptr caught;
                            try {
                                (*task)(tid);
                            } catch (...) {
                                caught = std::current_exception();
                            }
                            std::lock_guard<std::mutex> lk(mu);
                            if (caught && (!first_exc || tid < first_exc_tid)) {
                                first_exc = caught;
                                first_exc_tid = tid;
                            }
                            if (--remaining == 0) done_cv.notify_one();
                        }
                    }
                });
            }
        }

        void run(int workers, const std::function<void(int)> & task) {
            const int clamped = std::clamp(workers, 1, kMaxPoolThreads + 1);
            if (clamped <= 1) {
                task(0);
                return;
            }
            bool use_pool = false;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (!busy) {
                    try {
                        ensure_threads(clamped - 1);
                        busy = true;
                        use_pool = true;
                        active = clamped;
                        remaining = clamped - 1;
                        fn = &task;
                        first_exc = nullptr;
                        first_exc_tid = INT_MAX;
                        ++generation;
                    } catch (...) {
                        // Fall through to local-thread path if pool growth fails.
                        use_pool = false;
                    }
                }
            }
            if (use_pool) {
                work_cv.notify_all();
                std::exception_ptr caller_exc;
                try {
                    task(0);
                } catch (...) {
                    caller_exc = std::current_exception();
                }
                std::exception_ptr worker_exc;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    done_cv.wait(lk, [&] { return remaining == 0; });
                    worker_exc = first_exc;
                    first_exc = nullptr;
                    first_exc_tid = INT_MAX;
                    fn = nullptr;
                    active = 0;
                    busy = false;
                }
                if (caller_exc) std::rethrow_exception(caller_exc);
                if (worker_exc) std::rethrow_exception(worker_exc);
                return;
            }

            run_local_threads(clamped, task);
        }
    };

    // 8 slabs x (16 MiB + 2 * direct_align) = ~128 MiB per active GPU device.
    // Keeps 8 concurrent NVMe reader threads fed without stalling on slab reuse
    // or cross-device contention.
    size_t slab_count    = kSlabCount;
    size_t slab_payload  = kSlabPayload;
    size_t slab_capacity = kSlabPayload + 2 * ReadOnlyFile::direct_align();

    std::mutex                                    rings_mu;
    std::unordered_map<int, std::unique_ptr<DeviceRing>> rings;
    WorkerPool                                    pool;

    DeviceRing * get_or_init_ring(int device, std::string * err) {
        if (std::getenv("GGML_CUDA_NO_PINNED") != nullptr) {
            if (err) *err = "pinned upload pipeline disabled (GGML_CUDA_NO_PINNED)";
            return nullptr;
        }
        DeviceRing * ring = nullptr;
        {
            std::lock_guard<std::mutex> lk(rings_mu);
            auto & slot = rings[device];
            if (!slot) slot = std::make_unique<DeviceRing>();
            ring = slot.get();
            if (!ring->init(device, slab_count, slab_capacity)) {
                if (err) {
                    if (ring->faulted.load(std::memory_order_acquire)) {
                        *err = ring->current_fault_error();
                    } else {
                        *err = ring->init_error.empty() ? "pinned ring init failed" : ring->init_error;
                    }
                }
                return nullptr;
            }
        }
        return ring;
    }

    DeviceRing * find_ring(int device) {
        std::lock_guard<std::mutex> lk(rings_mu);
        auto it = rings.find(device);
        return (it != rings.end() && it->second && it->second->ready) ? it->second.get() : nullptr;
    }
};

PinnedUploadPipeline::PinnedUploadPipeline() : impl_(new Impl()) {}

PinnedUploadPipeline & PinnedUploadPipeline::instance() {
    // Process-lifetime singleton so GPU streams/events/registrations are never
    // torn down during static destruction after the CUDA/HIP runtime exits.
    static PinnedUploadPipeline * inst = new PinnedUploadPipeline();
    return *inst;
}

bool PinnedUploadPipeline::available(int device, std::string * err) {
    return impl_->get_or_init_ring(device, err) != nullptr;
}

size_t PinnedUploadPipeline::slab_payload_bytes() const { return impl_->slab_payload; }
size_t PinnedUploadPipeline::slab_capacity_bytes() const { return impl_->slab_capacity; }

std::shared_ptr<PinnedUploadSession> PinnedUploadPipeline::create_session(int device, std::string * err) {
    Impl::DeviceRing * ring = impl_->get_or_init_ring(device, err);
    if (!ring) return nullptr;
    auto session = std::make_shared<PinnedUploadSession>();
    session->device = device;
    cudaError_t ce = cudaSetDevice(device);
    cudaEvent_t ev = nullptr;
    if (ce == cudaSuccess) {
        ce = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming | cudaEventBlockingSync);
    }
    if (ce != cudaSuccess) {
        (void) cudaGetLastError();
        if (err) *err = cuda_err_text("cudaEventCreateWithFlags(session)", ce);
        return nullptr;
    }
    session->done_event = static_cast<void *>(ev);
    return session;
}

PinnedUploadPipeline::Slab PinnedUploadPipeline::acquire_slab(int device, std::string * err) {
    Impl::DeviceRing * ring = impl_->get_or_init_ring(device, err);
    if (!ring) return {};

    Impl::FreeSlot slot;
    {
        std::unique_lock<std::mutex> lk(ring->free_mu);
        ring->free_cv.wait(lk, [&] {
            return !ring->free_empty() || ring->faulted.load(std::memory_order_acquire);
        });
        if (ring->faulted.load(std::memory_order_acquire)) {
            if (err) *err = ring->fault_error.empty() ? "pinned upload ring faulted" : ring->fault_error;
            return {};
        }
        slot = ring->free_pop_front();
    }
    if (slot.pending_event) {
        cudaError_t ce = cudaSetDevice(device);
        if (ce == cudaSuccess) ce = cudaEventSynchronize(slot.pending_event);
        if (ce != cudaSuccess) {
            (void) cudaGetLastError();
            // Do not recycle a slab whose prior DMA completion could not be
            // confirmed; quarantine it and fault the ring so waiters wake.
            const std::string msg = cuda_err_text("cudaEventSynchronize", ce);
            ring->mark_faulted(msg);
            if (err) *err = msg;
            return {};
        }
    }
    return Slab{device, slot.index,
                ring->slab_base + (size_t) slot.index * ring->slab_capacity,
                ring->slab_capacity};
}

PinnedUploadPipeline::Slab PinnedUploadPipeline::try_acquire_slab(int device, bool & busy_out, std::string * err) {
    busy_out = false;
    Impl::DeviceRing * ring = impl_->get_or_init_ring(device, err);
    if (!ring) return {};

    Impl::FreeSlot slot;
    {
        std::lock_guard<std::mutex> lk(ring->free_mu);
        if (ring->faulted.load(std::memory_order_acquire)) {
            if (err) *err = ring->fault_error.empty() ? "pinned upload ring faulted" : ring->fault_error;
            return {};
        }
        if (ring->free_empty()) {
            busy_out = true;
            return {};
        }
        slot = ring->free_pop_front();
    }
    if (slot.pending_event) {
        cudaError_t ce = cudaSetDevice(device);
        if (ce == cudaSuccess) ce = cudaEventQuery(slot.pending_event);
        if (ce == cudaErrorNotReady) {
            (void) cudaGetLastError();
            {
                std::lock_guard<std::mutex> lk(ring->free_mu);
                ring->free_push_front(slot);
            }
            ring->free_cv.notify_one();
            busy_out = true;
            return {};
        }
        if (ce != cudaSuccess) {
            (void) cudaGetLastError();
            const std::string msg = cuda_err_text("cudaEventQuery", ce);
            ring->mark_faulted(msg);
            if (err) *err = msg;
            return {};
        }
    }
    return Slab{device, slot.index,
                ring->slab_base + (size_t) slot.index * ring->slab_capacity,
                ring->slab_capacity};
}

void PinnedUploadPipeline::release_slab(Slab & slab) {
    if (slab.index < 0 || slab.device < 0) return;
    if (Impl::DeviceRing * ring = impl_->find_ring(slab.device)) {
        {
            std::lock_guard<std::mutex> lk(ring->free_mu);
            ring->free_push_back(Impl::FreeSlot{slab.index, nullptr});
        }
        ring->free_cv.notify_one();
    }
    slab = {};
}

bool PinnedUploadPipeline::submit(Slab & slab, const std::shared_ptr<PinnedUploadSession> & session,
                                  std::vector<PinnedSlabCopy> && copies, std::string * err) {
    if (slab.index < 0 || slab.device < 0) {
        if (err) *err = "invalid pinned slab";
        return false;
    }
    if (!session) {
        release_slab(slab);
        if (err) *err = "missing pinned upload session";
        return false;
    }
    if (copies.empty()) {
        release_slab(slab);
        return true;
    }
    Impl::DeviceRing * ring = impl_->find_ring(slab.device);
    if (!ring) {
        if (err) *err = "pinned ring not initialized for device " + std::to_string(slab.device);
        slab = {};
        return false;
    }
    if (ring->faulted.load(std::memory_order_acquire)) {
        release_slab(slab);
        if (err) *err = ring->current_fault_error();
        return false;
    }

    Impl::ReadyJob job;
    job.slab_index = slab.index;
    job.session = session;
    job.copies = std::move(copies);
    {
        std::lock_guard<std::mutex> lk(session->mu);
        ++session->pending;
    }
    try {
        std::lock_guard<std::mutex> lk(ring->ready_mu);
        ring->ready_q.push_back(std::move(job));
    } catch (...) {
        {
            std::lock_guard<std::mutex> lk(session->mu);
            if (session->pending > 0) --session->pending;
            if (session->pending == 0) session->cv.notify_all();
        }
        release_slab(slab);
        throw;
    }
    {
        std::lock_guard<std::mutex> lk(session->mu);
        session->has_submitted = true;
    }
    ring->ready_cv.notify_one();
    slab = {};
    return true;
}

bool PinnedUploadPipeline::synchronize(int device, const std::shared_ptr<PinnedUploadSession> & session,
                                       std::string * err) {
    if (!session) {
        if (err) *err = "missing pinned upload session";
        return false;
    }
    bool sub_failed = false;
    bool has_submitted = false;
    bool done_covers_latest = false;
    std::string sub_err;
    {
        std::unique_lock<std::mutex> lk(session->mu);
        session->cv.wait(lk, [&] { return session->pending == 0; });
        sub_failed = session->failed;
        has_submitted = session->has_submitted;
        done_covers_latest = session->done_covers_latest;
        sub_err = session->error;
    }
    Impl::DeviceRing * ring = impl_->find_ring(device);
    auto wait_session_fence = [&]() -> cudaError_t {
        cudaError_t ce = cudaSetDevice(device);
        if (ce != cudaSuccess) return ce;
        if (done_covers_latest && session->done_event) {
            return cudaEventSynchronize(static_cast<cudaEvent_t>(session->done_event));
        }
        if (ring && ring->stream) {
            return cudaStreamSynchronize(ring->stream);
        }
        return cudaSuccess;
    };

    if (sub_failed) {
        if (has_submitted) (void) wait_session_fence();
        if (err) *err = sub_err.empty() ? "GPU weight upload failed" : sub_err;
        return false;
    }
    if (!has_submitted) return true;
    cudaError_t ce = wait_session_fence();
    if (ce != cudaSuccess) {
        (void) cudaGetLastError();
        const std::string msg = cuda_err_text("cudaEventSynchronize(session)", ce);
        if (ring) ring->mark_faulted(msg);
        if (err) *err = msg;
        return false;
    }
    return true;
}

void PinnedUploadPipeline::run_workers(int workers, const std::function<void(int)> & fn) {
    impl_->pool.run(workers, fn);
}

// ── upload_pieces ─────────────────────────────────────────────────────────

void append_upload_pieces(std::vector<UploadPiece> & pieces, ggml_tensor * tensor,
                          const uint8_t * src, size_t size, size_t piece) {
    if (!tensor || !src || size == 0) return;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buf) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
        if ((buft && ggml_backend_buft_is_meta(buft)) || ggml_backend_buffer_is_cuda_split(buf)) {
            pieces.push_back(UploadPiece{tensor, src, 0, size});
            return;
        }
    }
    piece = std::max<size_t>(piece, 1);
    for (size_t at = 0; at < size; at += piece) {
        pieces.push_back(UploadPiece{tensor, src + at, at, std::min(piece, size - at)});
    }
}

static int env_threads(const char * name, int fallback) {
    const char * env = std::getenv(name);
    if (!env || !*env) return fallback;
    errno = 0;
    char * end = nullptr;
    const long long val = std::strtoll(env, &end, 10);
    if (errno != 0 || end == env || *end != '\0' || val < 1) return fallback;
    return (int) std::clamp<long long>(val, 1, 64);
}

int upload_threads() {
    const unsigned hw = std::thread::hardware_concurrency();
    return env_threads("LUCE_LOAD_THREADS", (int) std::clamp<unsigned>(hw ? hw : 4, 1, 16));
}

static int threads_for(ggml_backend_buffer_type_t buft) {
    int device = -1;
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess) {
        for (int d = 0; d < count && device < 0; ++d) {
            if (ggml_backend_cuda_buffer_type(d) == buft) device = d;
        }
    } else {
        (void) cudaGetLastError();
    }
    const bool integrated = device >= 0 && device_is_integrated(device);
    if (device >= 0 && !integrated) return env_threads("LUCE_LOAD_THREADS_DISCRETE", std::min(4, upload_threads()));
    return upload_threads();
}

static void prefetch(const std::vector<const UploadPiece *> & pieces) {
    std::vector<std::pair<const uint8_t *, size_t>> ranges;
    ranges.reserve(pieces.size());
    for (const UploadPiece * p : pieces) ranges.emplace_back(p->src, p->size);
    std::sort(ranges.begin(), ranges.end());
    prefetch_sorted_ranges(ranges);
}

static void run_group(std::vector<const UploadPiece *> order, int threads, bool preserve_order = false) {
    if (preserve_order) {
        for (const UploadPiece * p : order) {
            ggml_backend_tensor_set(p->tensor, p->src, p->offset, p->size);
        }
        return;
    }
    // Largest first, so the long copies start early and the tail is short.
    std::stable_sort(order.begin(), order.end(),
                     [](const UploadPiece * a, const UploadPiece * b) { return a->size > b->size; });
    std::atomic<size_t> next{0};
    auto work = [&]() {
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < order.size();) {
            const UploadPiece & p = *order[i];
            ggml_backend_tensor_set(p.tensor, p.src, p.offset, p.size);
        }
    };
    threads = std::max(1, std::min<int>(threads, (int) order.size()));
    PinnedUploadPipeline::instance().run_workers(threads, [&](int) { work(); });
}

static bool has_overlapping_destinations(const std::vector<const UploadPiece *> & pieces) {
    if (pieces.size() <= 1) return false;
    std::vector<std::pair<uintptr_t, uintptr_t>> dsts;
    dsts.reserve(pieces.size());
    for (const UploadPiece * p : pieces) {
        const uintptr_t lo = (uintptr_t) p->tensor->data + p->offset;
        dsts.emplace_back(lo, lo + p->size);
    }
    std::sort(dsts.begin(), dsts.end());
    for (size_t i = 1; i < dsts.size(); ++i) {
        if (dsts[i].first < dsts[i - 1].second) return true;
    }
    return false;
}

static void run_host_direct_group(std::vector<const UploadPiece *> order, int threads) {
    if (has_overlapping_destinations(order)) {
        // Preserve caller submission order when destination byte ranges overlap.
        for (const UploadPiece * p : order) {
            std::memcpy(static_cast<uint8_t *>(p->tensor->data) + p->offset, p->src, p->size);
        }
        return;
    }
    prefetch(order);

    std::stable_sort(order.begin(), order.end(),
                     [](const UploadPiece * a, const UploadPiece * b) { return a->size > b->size; });
    std::atomic<size_t> next{0};
    threads = std::max(1, std::min<int>(threads, (int) order.size()));
    PinnedUploadPipeline::instance().run_workers(threads, [&](int) {
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < order.size();) {
            const UploadPiece & p = *order[i];
            std::memcpy(static_cast<uint8_t *>(p.tensor->data) + p.offset, p.src, p.size);
        }
    });
}

// Streams pieces targeting one non-managed CUDA/HIP device through its
// dedicated PinnedUploadPipeline ring: sorts by source address, packs many
// small/medium tensors into 16 MiB pinned slabs, merges contiguous (src, dst)
// runs, and pushes onto that device's dedicated H2D stream.
static bool run_device_pipelined(int device, std::vector<const UploadPiece *> pieces, int threads,
                                 bool & safe_for_fallback) {
    safe_for_fallback = true;
    if (has_overlapping_destinations(pieces)) return false;

    PinnedUploadPipeline & pipe = PinnedUploadPipeline::instance();
    const size_t max_slab = pipe.slab_payload_bytes();

    struct FlatPiece {
        const uint8_t * src;
        uint8_t *       dst;
        size_t          size;
    };
    std::vector<FlatPiece> flat;
    flat.reserve(pieces.size());
    for (const UploadPiece * p : pieces) {
        uint8_t * dst_base = static_cast<uint8_t *>(p->tensor->data) + p->offset;
        for (size_t at = 0; at < p->size; at += max_slab) {
            flat.push_back(FlatPiece{p->src + at, dst_base + at, std::min(max_slab, p->size - at)});
        }
    }
    if (flat.empty()) return true;

    std::sort(flat.begin(), flat.end(),
              [](const FlatPiece & a, const FlatPiece & b) { return a.src < b.src; });

    // Coalesce immediately adjacent (src, dst) runs in place before packing into slabs.
    size_t out_n = 0;
    for (const FlatPiece & f : flat) {
        if (out_n > 0 &&
            flat[out_n - 1].src + flat[out_n - 1].size == f.src &&
            flat[out_n - 1].dst + flat[out_n - 1].size == f.dst &&
            flat[out_n - 1].size + f.size <= max_slab) {
            flat[out_n - 1].size += f.size;
        } else {
            flat[out_n++] = f;
        }
    }
    flat.resize(out_n);

    std::vector<std::pair<const uint8_t *, size_t>> ranges;
    ranges.reserve(flat.size());
    for (const FlatPiece & m : flat) ranges.emplace_back(m.src, m.size);
    prefetch_sorted_ranges(ranges);

    struct PackBatch {
        size_t begin = 0;
        size_t end   = 0;
    };
    std::vector<PackBatch> batches;
    for (size_t i = 0; i < flat.size();) {
        const size_t begin = i;
        size_t used = 0;
        while (i < flat.size() && used + flat[i].size <= max_slab) {
            used += flat[i].size;
            ++i;
        }
        if (i == begin) ++i;
        batches.push_back(PackBatch{begin, i});
    }

    auto session = pipe.create_session(device);
    if (!session) return false;
    const int n_workers = std::max(1, std::min<int>(threads > 0 ? threads : kDefaultPackers, (int) batches.size()));
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};

    struct SyncGuard {
        PinnedUploadPipeline & pipe;
        int device;
        std::shared_ptr<PinnedUploadSession> session;
        bool synced = false;
        ~SyncGuard() {
            if (!synced && session) (void) pipe.synchronize(device, session);
        }
    } sync_guard{pipe, device, session, false};

    pipe.run_workers(n_workers, [&](int) {
        for (size_t bi; !failed.load(std::memory_order_relaxed) &&
                        (bi = next.fetch_add(1, std::memory_order_relaxed)) < batches.size();) {
            const PackBatch & b = batches[bi];
            std::vector<PinnedSlabCopy> copies;
            copies.reserve(b.end - b.begin);
            PinnedUploadPipeline::Slab slab = pipe.acquire_slab(device);
            if (slab.index < 0) {
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            struct SlabGuard {
                PinnedUploadPipeline & p;
                PinnedUploadPipeline::Slab & s;
                ~SlabGuard() { if (s.index >= 0) p.release_slab(s); }
            } slab_guard{pipe, slab};
            size_t pos = 0;
            for (size_t k = b.begin; k < b.end; ++k) {
                const FlatPiece & m = flat[k];
                std::memcpy(slab.ptr + pos, m.src, m.size);
                if (!copies.empty() &&
                    copies.back().slab_offset + copies.back().size == pos &&
                    static_cast<uint8_t *>(copies.back().dst) + copies.back().size == m.dst) {
                    copies.back().size += m.size;
                } else {
                    copies.push_back(PinnedSlabCopy{pos, m.dst, m.size});
                }
                pos += m.size;
            }
            if (!pipe.submit(slab, session, std::move(copies))) {
                failed.store(true, std::memory_order_relaxed);
                return;
            }
        }
    });

    const bool synced = pipe.synchronize(device, session);
    sync_guard.synced = true;
    if (!synced) {
        failed.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(session->mu);
        // Only fall back to ggml_backend_tensor_set if no async DMA from this
        // session could still be in flight.
        safe_for_fallback = !session->has_submitted;
    }
    return !failed.load();
}

size_t upload_pieces(const std::vector<UploadPiece> & pieces, int threads, bool * ok_out) {
    if (ok_out) *ok_out = true;
    if (pieces.empty()) return 0;

    std::map<int, std::vector<const UploadPiece *>> device_groups;
    std::vector<const UploadPiece *> host_group;
    std::map<ggml_backend_buffer_type_t, std::vector<const UploadPiece *>> fallback_groups;
    std::unordered_map<int, bool> pipe_avail;
    size_t total = 0;

    auto device_pipe_ok = [&](int dev) {
        auto it = pipe_avail.find(dev);
        if (it != pipe_avail.end()) return it->second;
        const bool ok = PinnedUploadPipeline::instance().available(dev);
        pipe_avail[dev] = ok;
        return ok;
    };

    for (const UploadPiece & p : pieces) {
        if (!p.tensor || p.size == 0) continue;
        ggml_backend_buffer_t buf = p.tensor->view_src ? p.tensor->view_src->buffer : p.tensor->buffer;
        if (!buf) continue;
        total += p.size;
        if (tensor_raw_span_valid(p.tensor, p.offset, p.size)) {
            const UploadTargetInfo info = inspect_upload_target(p.tensor);
            if (info.kind == UploadTargetKind::DeviceGpu && device_pipe_ok(info.device)) {
                device_groups[info.device].push_back(&p);
                continue;
            }
            if (info.kind == UploadTargetKind::HostDirect) {
                host_group.push_back(&p);
                continue;
            }
        }
        fallback_groups[ggml_backend_buffer_get_type(buf)].push_back(&p);
    }

    std::atomic<bool> any_failed{false};
    std::vector<std::function<void()>> group_tasks;
    group_tasks.reserve(device_groups.size() + (host_group.empty() ? 0 : 1) + fallback_groups.size());

    for (auto & entry : device_groups) {
        const int dev = entry.first;
        auto g = std::move(entry.second);
        group_tasks.emplace_back([dev, g = std::move(g), threads, &any_failed]() mutable {
            bool safe_for_fallback = false;
            if (!run_device_pipelined(dev, g, threads, safe_for_fallback)) {
                if (safe_for_fallback) {
                    const bool overlaps = has_overlapping_destinations(g);
                    run_group(std::move(g), overlaps ? 1 : (threads > 0 ? threads : 4), overlaps);
                } else {
                    any_failed.store(true, std::memory_order_relaxed);
                    std::fprintf(stderr, "[loader] pinned H2D upload failed on device %d\n", dev);
                }
            }
        });
    }
    if (!host_group.empty()) {
        const int n = threads > 0 ? threads : upload_threads();
        group_tasks.emplace_back([g = std::move(host_group), n]() mutable {
            run_host_direct_group(std::move(g), n);
        });
    }
    for (auto & entry : fallback_groups) {
        ggml_backend_buffer_type_t buft = entry.first;
        const bool overlaps = has_overlapping_destinations(entry.second);
        const int n = overlaps ? 1 : (threads > 0 ? threads : threads_for(buft));
        if (n < 8) prefetch(entry.second);
        auto g = std::move(entry.second);
        group_tasks.emplace_back([g = std::move(g), n, overlaps]() mutable {
            run_group(std::move(g), n, overlaps);
        });
    }
    run_local_threads((int) group_tasks.size(), [&](int idx) { group_tasks[(size_t) idx](); });

    if (any_failed.load(std::memory_order_relaxed)) {
        if (ok_out) {
            *ok_out = false;
            return 0;
        }
        throw std::runtime_error("GPU weight upload failed");
    }
    return total;
}

}  // namespace luce::common
