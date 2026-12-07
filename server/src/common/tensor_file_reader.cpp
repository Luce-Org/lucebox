#include "tensor_file_reader.h"
#include "parallel_upload.h"

#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace luce::common {

namespace {

constexpr size_t kFallbackPieceBytes = (size_t) 64 << 20;
constexpr size_t kCoalesceGapBytes   = (size_t) 256 << 10;
constexpr int    kDefaultReaders     = 8;
constexpr int    kFallbackWriters    = 4;

// Meta (tensor-parallel) and CUDA row-split buffers split tensors across
// devices, so they take a tensor only whole.
bool whole_writes_only(const ggml_tensor * t) {
    if (!t) return false;
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    if (!buf) return false;
    return ggml_backend_buft_is_meta(ggml_backend_buffer_get_type(buf)) ||
           ggml_backend_buffer_is_cuda_split(buf);
}

// Direct-aligned bounce buffer for HostDirect (CPU / managed UMA) readers.
// On Linux uses shared anonymous mmap + MADV_DONTFORK so O_DIRECT reads are
// safe even if another thread calls fork() concurrently (IPC daemon launch).
struct AlignedScratch {
    uint8_t * ptr         = nullptr;
    size_t    size        = 0;
    bool      mmapped     = false;
    bool      direct_safe = false;
    std::vector<uint8_t> vec;

    ~AlignedScratch() { release(); }

    void release() {
#if defined(__linux__)
        if (mmapped && ptr) ::munmap(ptr, size);
#endif
        ptr = nullptr;
        size = 0;
        mmapped = false;
        direct_safe = false;
        vec.clear();
    }

    uint8_t * ensure(size_t need) {
        if (ptr && size >= need) return ptr;
        release();
        const size_t align = ReadOnlyFile::direct_align();
#if defined(__linux__)
        const size_t rounded = (need + align - 1) & ~(align - 1);
        void * p = ::mmap(nullptr, rounded, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            ptr = static_cast<uint8_t *>(p);
            size = rounded;
            mmapped = true;
            direct_safe = true;
#if defined(MADV_DONTFORK)
            (void) ::madvise(p, rounded, MADV_DONTFORK);
#endif
            return ptr;
        }
#endif
        vec.resize(need + align);
        const uintptr_t aligned = ((uintptr_t) vec.data() + align - 1) & ~(uintptr_t) (align - 1);
        ptr = reinterpret_cast<uint8_t *>(aligned);
        size = need;
        mmapped = false;
        direct_safe = false;
        return ptr;
    }
};

struct SubSpan {
    size_t       source_index = 0;
    uint64_t     file_offset  = 0;
    uint8_t *    dst          = nullptr;
    size_t       size         = 0;
    const char * name         = "";
};

struct ReadBatch {
    size_t                      source_index = 0;
    uint64_t                    aligned_lo   = 0;
    uint64_t                    aligned_hi   = 0;
    uint64_t                    raw_end      = 0;
    const char *                first_name   = "";
    std::vector<PinnedSlabCopy> copies;
};

// Sorts spans by (source_index, file_offset), pre-splits spans larger than
// `max_payload`, applies a post-sort 4 MiB first-slab ramp on the first two
// batches when `max_payload == 16 MiB`, and coalesces nearby spans within the
// same shard (gap <= kCoalesceGapBytes) into direct-aligned read batches whose
// total aligned window fits inside `max_window`. Adjacent (slab_offset, dst)
// copies merge.
std::vector<ReadBatch> plan_read_batches(const std::vector<const ShardedTensorSpan *> & spans,
                                         size_t max_payload,
                                         size_t max_window) {
    if (spans.empty() || max_payload == 0 || max_window == 0) return {};
    const size_t align = ReadOnlyFile::direct_align();
    std::vector<SubSpan> subs;
    subs.reserve(spans.size());
    for (const ShardedTensorSpan * s : spans) {
        if (!s || s->size == 0 || (!s->tensor && !s->host_dst)) continue;
        uint8_t * base = s->tensor
            ? (static_cast<uint8_t *>(s->tensor->data) + s->tensor_offset)
            : static_cast<uint8_t *>(s->host_dst);
        const char * nm = s->tensor ? ggml_get_name(s->tensor) : "host_dst";
        for (size_t at = 0; at < s->size; at += max_payload) {
            subs.push_back(SubSpan{
                s->source_index,
                s->file_offset + at,
                base + at,
                std::min(max_payload, s->size - at),
                nm ? nm : "",
            });
        }
    }
    if (subs.empty()) return {};

    std::sort(subs.begin(), subs.end(), [](const SubSpan & a, const SubSpan & b) {
        if (a.source_index != b.source_index) return a.source_index < b.source_index;
        if (a.file_offset != b.file_offset) return a.file_offset < b.file_offset;
        return a.dst < b.dst;
    });

    constexpr size_t kSixteenMiB    = (size_t) 16 << 20;
    constexpr size_t kRampPayload   = (size_t) 4 << 20;
    constexpr size_t kRampBatches   = 2;
    const size_t ramp_window = kRampPayload + 2 * align;
    const bool ramp_enabled  = (max_payload == kSixteenMiB) && (max_window >= ramp_window);

    std::vector<ReadBatch> batches;
    size_t i = 0;
    while (i < subs.size()) {
        const bool in_ramp = ramp_enabled && batches.size() < kRampBatches;
        const size_t batch_max_payload = in_ramp ? kRampPayload : max_payload;
        const size_t batch_max_window  = in_ramp ? ramp_window  : max_window;

        if (subs[i].size > batch_max_payload) {
            const size_t take = batch_max_payload;
            SubSpan rem = subs[i];
            rem.file_offset += take;
            rem.dst         += take;
            rem.size        -= take;
            subs[i].size     = take;

            // Keep `subs` sorted by (source_index, file_offset, dst) when
            // overlapping spans share the original file_offset.
            subs.insert(subs.begin() + (ptrdiff_t) (i + 1), rem);
            for (size_t j = i + 1; j + 1 < subs.size(); ++j) {
                if (subs[j].source_index != subs[j + 1].source_index) break;
                if (subs[j].file_offset < subs[j + 1].file_offset) break;
                if (subs[j].file_offset == subs[j + 1].file_offset && subs[j].dst <= subs[j + 1].dst) break;
                std::swap(subs[j], subs[j + 1]);
            }
        }

        const size_t begin = i;
        const size_t src_idx = subs[i].source_index;
        const uint64_t lo = subs[i].file_offset & ~(uint64_t) (align - 1);
        uint64_t raw_end = subs[i].file_offset + subs[i].size;
        size_t payload_bytes = subs[i].size;
        ++i;
        while (i < subs.size()) {
            if (subs[i].source_index != src_idx) break;  // never coalesce across shards
            if (in_ramp && payload_bytes + subs[i].size > batch_max_payload) break;
            const uint64_t gap = subs[i].file_offset > raw_end ? subs[i].file_offset - raw_end : 0;
            if (gap > kCoalesceGapBytes) break;
            const uint64_t cand_end = std::max(raw_end, subs[i].file_offset + subs[i].size);
            const uint64_t cand_hi = (cand_end + align - 1) & ~(uint64_t) (align - 1);
            if (cand_hi - lo > batch_max_window) break;
            raw_end = cand_end;
            payload_bytes += subs[i].size;
            ++i;
        }
        ReadBatch b;
        b.source_index = src_idx;
        b.aligned_lo = lo;
        b.raw_end = raw_end;
        b.aligned_hi = (raw_end + align - 1) & ~(uint64_t) (align - 1);
        b.first_name = subs[begin].name;
        b.copies.reserve(i - begin);
        for (size_t k = begin; k < i; ++k) {
            const size_t slab_off = (size_t) (subs[k].file_offset - lo);
            if (!b.copies.empty() &&
                b.copies.back().slab_offset + b.copies.back().size == slab_off &&
                static_cast<uint8_t *>(b.copies.back().dst) + b.copies.back().size == subs[k].dst) {
                b.copies.back().size += subs[k].size;
            } else {
                b.copies.push_back(PinnedSlabCopy{slab_off, subs[k].dst, subs[k].size});
            }
        }
        batches.push_back(std::move(b));
    }
    return batches;
}

uint64_t unique_batch_window_bytes(const std::vector<const std::vector<ReadBatch> *> & batch_lists) {
    std::vector<std::tuple<size_t, uint64_t, uint64_t>> ranges;
    for (const auto * list : batch_lists) {
        for (const ReadBatch & b : *list) {
            ranges.emplace_back(b.source_index, b.aligned_lo, b.raw_end);
        }
    }
    if (ranges.empty()) return 0;
    std::sort(ranges.begin(), ranges.end());
    uint64_t total = 0;
    for (size_t i = 0; i < ranges.size();) {
        const size_t src = std::get<0>(ranges[i]);
        uint64_t lo = std::get<1>(ranges[i]);
        uint64_t hi = std::get<2>(ranges[i]);
        for (++i; i < ranges.size() && std::get<0>(ranges[i]) == src && std::get<1>(ranges[i]) <= hi; ++i) {
            hi = std::max(hi, std::get<2>(ranges[i]));
        }
        total += hi - lo;
    }
    return total;
}

// Validates destination invariants shared across all read paths: raw-span
// bounds and stride contiguity, whole-tensor write requirements (meta & CUDA
// split buffers), and non-overlapping destination byte ranges.
bool validate_destination_spans(const std::vector<ShardedTensorSpan> & spans, std::string * err) {
    std::vector<std::tuple<ggml_backend_buffer_t, uintptr_t, uintptr_t>> dst_ranges;
    dst_ranges.reserve(spans.size());
    std::unordered_set<const ggml_tensor *> seen_whole;
    for (const ShardedTensorSpan & s : spans) {
        if (s.size == 0 || (!s.tensor && !s.host_dst)) continue;
        if (s.tensor && s.host_dst) {
            if (err) *err = "weight span cannot set both tensor and host_dst";
            return false;
        }
        if (!s.tensor) {
            const uintptr_t lo = (uintptr_t) s.host_dst;
            dst_ranges.emplace_back(nullptr, lo, lo + s.size);
            continue;
        }
        if (!tensor_raw_span_valid(s.tensor, s.tensor_offset, s.size)) {
            if (err) *err = std::string("weight span out of range for tensor ") + ggml_get_name(s.tensor);
            return false;
        }
        ggml_backend_buffer_t buf = s.tensor->view_src ? s.tensor->view_src->buffer : s.tensor->buffer;
        if (whole_writes_only(s.tensor)) {
            if (s.tensor_offset != 0 || s.size != ggml_nbytes(s.tensor)) {
                if (err) *err = std::string("partial span unsupported for whole-write tensor ") + ggml_get_name(s.tensor);
                return false;
            }
            const ggml_tensor * backing = s.tensor->view_src ? s.tensor->view_src : s.tensor;
            if (!seen_whole.insert(backing).second) {
                if (err) *err = "overlapping destination tensor spans";
                return false;
            }
            // Meta (tensor-parallel) buffers assign all tensors the same
            // placeholder `tensor->data` address, so overlap is tracked by
            // backing tensor identity rather than raw address range.
            continue;
        }
        if (buf && s.tensor->data) {
            const uintptr_t lo = (uintptr_t) s.tensor->data + s.tensor_offset;
            dst_ranges.emplace_back(buf, lo, lo + s.size);
        }
    }
    if (dst_ranges.size() > 1) {
        std::sort(dst_ranges.begin(), dst_ranges.end());
        for (size_t i = 1; i < dst_ranges.size(); ++i) {
            if (std::get<0>(dst_ranges[i]) == std::get<0>(dst_ranges[i - 1]) &&
                std::get<1>(dst_ranges[i]) < std::get<2>(dst_ranges[i - 1])) {
                if (err) *err = "overlapping destination tensor spans";
                return false;
            }
        }
    }
    return true;
}

}  // namespace

bool TensorFileReader::read_window(uint64_t aligned_lo, uint64_t aligned_hi, uint64_t raw_end,
                                   bool auto_direct, uint8_t * slab, bool allow_direct_buf,
                                   int & out_errno) const {
    const size_t read_len = (size_t) (aligned_hi - aligned_lo);
    const size_t need_end = (size_t) (raw_end - aligned_lo);
    const bool has_direct = allow_direct_buf && direct_.is_open();

    // Strict O_DIRECT (Mode::Direct): skip cachestat so direct-read tests
    // always bypass the page cache.
    if (mode_ == Mode::Direct && has_direct) {
        const int64_t got = direct_.read_upto(aligned_lo, slab, read_len);
        if (got >= 0 && (size_t) got >= need_end) {
            direct_bytes_.fetch_add(need_end, std::memory_order_relaxed);
            return true;
        }
        cache_touched_.fetch_add(1, std::memory_order_relaxed);
        if (buffered_.read_at(aligned_lo, slab, need_end)) {
            buffered_bytes_.fetch_add(need_end, std::memory_order_relaxed);
            return true;
        }
        out_errno = errno;
        return false;
    }

    // Per-destination O_DIRECT (host/managed, integrated GPU, or discrete GPU
    // under host RAM pressure): query cachestat(2) (zero readahead) and serve
    // buffered only when >=90% resident; otherwise stream straight via O_DIRECT.
    if (auto_direct && mode_ == Mode::Auto && has_direct) {
        const int64_t cbytes = buffered_.cached_bytes_in_range(aligned_lo, need_end);
        if (cbytes >= 0) {
            cachestat_seen_.store(true, std::memory_order_relaxed);
            if ((size_t) cbytes >= need_end - need_end / 10) {
                cache_touched_.fetch_add(1, std::memory_order_relaxed);
                if (buffered_.read_at(aligned_lo, slab, need_end)) {
                    cached_bytes_.fetch_add((uint64_t) cbytes, std::memory_order_relaxed);
                    buffered_bytes_.fetch_add(need_end, std::memory_order_relaxed);
                    return true;
                }
                out_errno = errno;
                return false;
            }
        }
        const int64_t got = direct_.read_upto(aligned_lo, slab, read_len);
        if (got >= 0 && (size_t) got >= need_end) {
            direct_bytes_.fetch_add(need_end, std::memory_order_relaxed);
            return true;
        }
        cache_touched_.fetch_add(1, std::memory_order_relaxed);
        if (buffered_.read_at(aligned_lo, slab, need_end)) {
            buffered_bytes_.fetch_add(need_end, std::memory_order_relaxed);
            return true;
        }
        out_errno = errno;
        return false;
    }

    // Buffered coalesced pread (discrete GPU fitting in host RAM, Mode::Buffered,
    // or filesystem without O_DIRECT). Skip per-batch cachestat(2) syscalls in
    // Mode::Auto (auto_direct == false) to avoid ~450-900 extra syscalls per
    // load, while preserving cachestat(2) telemetry in Mode::Buffered.
    if (mode_ == Mode::Buffered) {
        const int64_t cbytes = buffered_.cached_bytes_in_range(aligned_lo, need_end);
        if (cbytes >= 0) {
            cachestat_seen_.store(true, std::memory_order_relaxed);
            cached_bytes_.fetch_add((uint64_t) cbytes, std::memory_order_relaxed);
        }
    }
    cache_touched_.fetch_add(1, std::memory_order_relaxed);
    if (buffered_.read_at(aligned_lo, slab, need_end)) {
        buffered_bytes_.fetch_add(need_end, std::memory_order_relaxed);
        return true;
    }
    out_errno = errno;
    return false;
}

bool TensorFileReader::discrete_gpu_auto_direct(uint64_t discrete_bytes,
                                                bool have_avail,
                                                uint64_t avail_bytes) {
    if (!have_avail) return false;
    constexpr uint64_t kMinHeadroomBytes = (uint64_t) 16 << 30;
    return discrete_bytes > avail_bytes / 2 ||
           avail_bytes <= kMinHeadroomBytes ||
           discrete_bytes > avail_bytes - kMinHeadroomBytes;
}

bool TensorFileReader::load_sources(const std::vector<const TensorFileReader *> & sources,
                                    const std::vector<ShardedTensorSpan> & spans,
                                    std::string * err) {
    if (!validate_destination_spans(spans, err)) return false;
    for (const ShardedTensorSpan & s : spans) {
        if (s.size == 0 || (!s.tensor && !s.host_dst)) continue;
        if (s.source_index >= sources.size() || !sources[s.source_index] ||
            !sources[s.source_index]->buffered_.is_open()) {
            if (err) *err = "weight file is not open";
            return false;
        }
        const uint64_t fsize = sources[s.source_index]->buffered_.size();
        if (s.file_offset > fsize || s.size > fsize - s.file_offset) {
            if (err) {
                *err = std::string("weight span out of range for tensor ") +
                       (s.tensor ? ggml_get_name(s.tensor) : "host_dst");
            }
            return false;
        }
    }

    // Partition spans by target memory kind. Both discrete GPUs and integrated
    // non-managed GPUs stream through PinnedUploadPipeline (one DeviceRing per
    // device); host/managed buffers and raw host_dst copy directly across workers.
    PinnedUploadPipeline & pipe = PinnedUploadPipeline::instance();
    struct GpuGroup {
        bool                                   integrated = false;
        std::vector<const ShardedTensorSpan *> spans;
    };
    std::map<int, bool> pipe_ok;
    auto device_pipe_ok = [&](int dev) {
        auto it = pipe_ok.find(dev);
        if (it != pipe_ok.end()) return it->second;
        std::string init_err;
        const bool ok = pipe.available(dev, &init_err);
        if (!ok && !init_err.empty()) {
            std::fprintf(stderr, "[loader] pinned upload ring unavailable for device %d (%s); using fallback\n",
                         dev, init_err.c_str());
        }
        pipe_ok.emplace(dev, ok);
        return ok;
    };

    std::map<int, GpuGroup> gpu_groups;
    std::vector<const ShardedTensorSpan *> host_spans;
    std::vector<const ShardedTensorSpan *> fallback_spans;
    for (const ShardedTensorSpan & s : spans) {
        if (s.size == 0 || (!s.tensor && !s.host_dst)) continue;
        if (!s.tensor) {
            host_spans.push_back(&s);
            continue;
        }
        const UploadTargetInfo info = inspect_upload_target(s.tensor);
        if (info.kind == UploadTargetKind::DeviceGpu && device_pipe_ok(info.device)) {
            GpuGroup & g = gpu_groups[info.device];
            g.integrated = info.integrated;
            g.spans.push_back(&s);
        } else if (info.kind == UploadTargetKind::HostDirect) {
            host_spans.push_back(&s);
        } else {
            fallback_spans.push_back(&s);
        }
    }

    const size_t max_payload = pipe.slab_payload_bytes();
    const size_t max_window  = pipe.slab_capacity_bytes();

    std::atomic<bool> failed{false};
    std::mutex error_mu;
    std::string first_error;
    auto record_error = [&](std::string msg) {
        std::lock_guard<std::mutex> lk(error_mu);
        if (!failed.exchange(true)) first_error = std::move(msg);
    };

    struct DestGroup {
        bool                                 is_gpu      = false;
        bool                                 integrated  = false;
        int                                  device      = -1;
        bool                                 auto_direct = true;
        std::shared_ptr<PinnedUploadSession> session;
        std::vector<ReadBatch>               batches;
    };
    std::vector<DestGroup> groups;
    groups.reserve(gpu_groups.size() + (host_spans.empty() ? 0 : 1));
    for (auto & entry : gpu_groups) {
        const int dev = entry.first;
        GpuGroup & group = entry.second;
        std::vector<ReadBatch> b = plan_read_batches(group.spans, max_payload, max_window);
        if (b.empty()) continue;
        std::string sess_err;
        auto sess = pipe.create_session(dev, &sess_err);
        if (!sess) {
            record_error(sess_err.empty() ? "failed to create GPU upload session" : sess_err);
            if (err) *err = first_error;
            return false;
        }
        DestGroup dg;
        dg.is_gpu = true;
        dg.integrated = group.integrated;
        dg.device = dev;
        dg.auto_direct = true;
        dg.session = std::move(sess);
        dg.batches = std::move(b);
        groups.push_back(std::move(dg));
    }
    if (!host_spans.empty()) {
        std::vector<ReadBatch> b = plan_read_batches(host_spans, max_payload, max_window);
        if (!b.empty()) {
            DestGroup dg;
            dg.is_gpu = false;
            dg.auto_direct = true;
            dg.batches = std::move(b);
            groups.push_back(std::move(dg));
        }
    }

    // Per-destination O_DIRECT policy in Auto mode:
    // - HostDirect and integrated GPUs: auto_direct = true (avoid page-cache churn).
    // - Discrete GPUs: buffered while unique planned read windows fit within
    //   half of available host RAM and >= 16 GiB MemAvailable headroom
    //   (cgroup-bounded via query_host_available_bytes()); otherwise auto_direct = true.
    //   (MemFree is intentionally excluded because clean page-cache pages from
    //   warm swap peers are reclaimable without forcing O_DIRECT.)
    std::vector<const std::vector<ReadBatch> *> discrete_batch_lists;
    for (const DestGroup & dg : groups) {
        if (dg.is_gpu && !dg.integrated) discrete_batch_lists.push_back(&dg.batches);
    }
    if (!discrete_batch_lists.empty()) {
        uint64_t avail = 0;
        const bool have_avail = query_host_available_bytes(avail);
        const uint64_t discrete_bytes = unique_batch_window_bytes(discrete_batch_lists);
        const bool discrete_direct = discrete_gpu_auto_direct(discrete_bytes, have_avail, avail);
        for (DestGroup & dg : groups) {
            if (dg.is_gpu && !dg.integrated) dg.auto_direct = discrete_direct;
        }
    }

    // Dynamic proportional work-stealing across destination groups: workers pick
    // the lowest-progress group whose ring has a free slab right now, avoiding
    // cross-device head-of-line blocking when one GPU's ring backpressures.
    size_t total_batches = 0;
    for (const DestGroup & dg : groups) total_batches += dg.batches.size();
    if (total_batches > 0) {
        std::vector<std::atomic<size_t>> cursors(groups.size());
        for (auto & c : cursors) c.store(0, std::memory_order_relaxed);
        const int n_workers = std::max(1, std::min<int>(kDefaultReaders, (int) total_batches));

        bool synced_all = false;
        struct GroupSyncGuard {
            PinnedUploadPipeline & pipe;
            std::vector<DestGroup> & groups;
            bool & done;
            ~GroupSyncGuard() {
                if (done) return;
                for (const DestGroup & dg : groups) {
                    if (dg.is_gpu && dg.session) (void) pipe.synchronize(dg.device, dg.session);
                }
            }
        } sync_guard{pipe, groups, synced_all};

        pipe.run_workers(n_workers, [&](int) {
            AlignedScratch scratch;
            std::vector<std::pair<double, size_t>> order;
            order.reserve(groups.size());
            while (!failed.load(std::memory_order_relaxed)) {
                order.clear();
                for (size_t g = 0; g < groups.size(); ++g) {
                    const size_t cur = cursors[g].load(std::memory_order_relaxed);
                    if (cur < groups[g].batches.size()) {
                        order.emplace_back(((double) cur + 0.5) / (double) groups[g].batches.size(), g);
                    }
                }
                if (order.empty()) break;
                if (order.size() > 1) std::sort(order.begin(), order.end());

                size_t chosen_g = groups.size();
                size_t bi = 0;
                PinnedUploadPipeline::Slab slab;

                if (order.size() > 1) {
                    for (const auto & item : order) {
                        const size_t g = item.second;
                        if (!groups[g].is_gpu) {
                            const size_t idx = cursors[g].fetch_add(1, std::memory_order_relaxed);
                            if (idx < groups[g].batches.size()) {
                                chosen_g = g;
                                bi = idx;
                                break;
                            }
                            continue;
                        }
                        bool busy = false;
                        std::string acq_err;
                        PinnedUploadPipeline::Slab cand = pipe.try_acquire_slab(groups[g].device, busy, &acq_err);
                        if (cand.index >= 0) {
                            const size_t idx = cursors[g].fetch_add(1, std::memory_order_relaxed);
                            if (idx < groups[g].batches.size()) {
                                chosen_g = g;
                                bi = idx;
                                slab = cand;
                                break;
                            }
                            pipe.release_slab(cand);
                        } else if (!busy) {
                            record_error(acq_err.empty() ? "failed to acquire pinned upload slab" : acq_err);
                            return;
                        }
                    }
                }

                if (chosen_g == groups.size()) {
                    const size_t g = order[0].second;
                    if (groups[g].is_gpu) {
                        std::string acq_err;
                        slab = pipe.acquire_slab(groups[g].device, &acq_err);
                        if (slab.index < 0) {
                            record_error(acq_err.empty() ? "failed to acquire pinned upload slab" : acq_err);
                            return;
                        }
                        bi = cursors[g].fetch_add(1, std::memory_order_relaxed);
                        if (bi >= groups[g].batches.size()) {
                            pipe.release_slab(slab);
                            continue;
                        }
                        chosen_g = g;
                    } else {
                        bi = cursors[g].fetch_add(1, std::memory_order_relaxed);
                        if (bi >= groups[g].batches.size()) continue;
                        chosen_g = g;
                    }
                }

                DestGroup & dg = groups[chosen_g];
                ReadBatch & b = dg.batches[bi];
                int read_errno = 0;
                if (dg.is_gpu) {
                    struct SlabGuard {
                        PinnedUploadPipeline & p;
                        PinnedUploadPipeline::Slab & s;
                        ~SlabGuard() { if (s.index >= 0) p.release_slab(s); }
                    } slab_guard{pipe, slab};
                    if (!sources[b.source_index]->read_window(b.aligned_lo, b.aligned_hi, b.raw_end,
                                                              dg.auto_direct, slab.ptr,
                                                              /*allow_direct_buf=*/true, read_errno)) {
                        record_error(std::string("failed to read weights of tensor ") +
                                     b.first_name + ": " + std::strerror(read_errno));
                        return;
                    }
                    std::string sub_err;
                    if (!pipe.submit(slab, dg.session, std::move(b.copies), &sub_err)) {
                        record_error(sub_err.empty() ? "GPU weight upload failed" : sub_err);
                        return;
                    }
                } else {
                    const size_t read_len = (size_t) (b.aligned_hi - b.aligned_lo);
                    uint8_t * buf = scratch.ensure(read_len);
                    if (!sources[b.source_index]->read_window(b.aligned_lo, b.aligned_hi, b.raw_end,
                                                              dg.auto_direct, buf,
                                                              scratch.direct_safe, read_errno)) {
                        record_error(std::string("failed to read weights of tensor ") +
                                     b.first_name + ": " + std::strerror(read_errno));
                        return;
                    }
                    for (const PinnedSlabCopy & c : b.copies) {
                        std::memcpy(c.dst, buf + c.slab_offset, c.size);
                    }
                }
            }
        });

        for (const DestGroup & dg : groups) {
            if (!dg.is_gpu) continue;
            std::string sync_err;
            if (!pipe.synchronize(dg.device, dg.session, &sync_err)) {
                record_error(sync_err.empty() ? "GPU weight synchronize failed" : sync_err);
            }
        }
        synced_all = true;
    }

    // Fallback spans: meta/split tensors (written whole serially) and devices
    // without a pinned ring (e.g. GGML_CUDA_NO_PINNED=1 or ring init failure).
    if (!failed.load() && !fallback_spans.empty()) {
        struct FallbackPiece {
            const ShardedTensorSpan * span;
            size_t                    at;
            size_t                    size;
        };
        std::vector<FallbackPiece> pieces, whole;
        for (const ShardedTensorSpan * s : fallback_spans) {
            if (whole_writes_only(s->tensor)) {
                whole.push_back({s, 0, s->size});
            } else {
                for (size_t at = 0; at < s->size; at += kFallbackPieceBytes) {
                    pieces.push_back({s, at, std::min(kFallbackPieceBytes, s->size - at)});
                }
            }
        }
        auto copy_piece = [&](const FallbackPiece & p, std::vector<uint8_t> & buf) -> bool {
            buf.resize(p.size);
            const TensorFileReader & src = *sources[p.span->source_index];
            src.cache_touched_.fetch_add(1, std::memory_order_relaxed);
            if (!src.buffered_.read_at(p.span->file_offset + p.at, buf.data(), p.size)) {
                record_error(std::string("failed to read weights of tensor ") +
                             ggml_get_name(p.span->tensor) + ": " + std::strerror(errno));
                return false;
            }
            src.buffered_bytes_.fetch_add(p.size, std::memory_order_relaxed);
            ggml_backend_tensor_set(p.span->tensor, buf.data(), p.span->tensor_offset + p.at, p.size);
            return true;
        };
        if (!pieces.empty()) {
            std::atomic<size_t> next{0};
            const int n_threads = std::min<int>(kFallbackWriters, (int) pieces.size());
            pipe.run_workers(n_threads, [&](int) {
                std::vector<uint8_t> buf;
                for (size_t i; !failed.load(std::memory_order_relaxed) &&
                               (i = next.fetch_add(1, std::memory_order_relaxed)) < pieces.size();) {
                    if (!copy_piece(pieces[i], buf)) return;
                }
            });
        }
        std::vector<uint8_t> whole_buf;
        for (const FallbackPiece & p : whole) {
            if (failed.load(std::memory_order_relaxed) || !copy_piece(p, whole_buf)) break;
        }
    }

    if (failed.load() && err) *err = first_error;
    return !failed.load();
}

bool TensorFileReader::open(const std::string & path, std::string * err, Mode mode) {
    buffered_.close();
    direct_.close();
    mode_ = mode;
    cache_touched_.store(0, std::memory_order_relaxed);
    cached_bytes_.store(0, std::memory_order_relaxed);
    direct_bytes_.store(0, std::memory_order_relaxed);
    buffered_bytes_.store(0, std::memory_order_relaxed);
    cachestat_seen_.store(false, std::memory_order_relaxed);

    // Existing kill switch: loaders then fall back to copying out of their mapping.
    if (const char * off = std::getenv("LUCE_NO_PREAD"); off && *off && std::strcmp(off, "0") != 0) {
        if (err) *err = "threaded weight reads disabled (LUCE_NO_PREAD)";
        return false;
    }
    if (!buffered_.open(path, /*direct=*/false, err)) return false;

    if (mode != Mode::Buffered) {
        std::string direct_err;
        if (!direct_.open(path, /*direct=*/true, &direct_err)) {
            if (mode == Mode::Direct) {
                buffered_.close();
                if (err) *err = "direct reads unavailable: " + direct_err;
                return false;
            }
        } else if (direct_.identity() != buffered_.identity()) {
            // File was replaced on disk between the buffered and direct opens;
            // never mix descriptors from two generations.
            direct_.close();
            if (mode == Mode::Direct) {
                buffered_.close();
                if (err) *err = "weight file changed on disk while opening direct descriptor: " + path;
                return false;
            }
        }
    }
    return true;
}

bool TensorFileReader::load(const std::vector<TensorFileSpan> & spans, std::string * err) const {
    if (!buffered_.is_open()) {
        if (err) *err = "weight file is not open";
        return false;
    }
    std::vector<ShardedTensorSpan> sharded;
    sharded.reserve(spans.size());
    for (const TensorFileSpan & s : spans) {
        sharded.push_back(ShardedTensorSpan{0, s.tensor, s.tensor_offset, s.file_offset, s.size, s.host_dst});
    }
    return load_sources({this}, sharded, err);
}

bool load_sharded_tensor_spans(const std::vector<TensorFileSource> & sources,
                               const std::vector<ShardedTensorSpan> & spans,
                               std::string * err) {
    if (!validate_destination_spans(spans, err)) return false;

    std::vector<bool> source_used(sources.size(), false);
    uint64_t total_wanted = 0;
    for (const ShardedTensorSpan & s : spans) {
        if (s.size == 0 || (!s.tensor && !s.host_dst)) continue;
        if (s.source_index >= sources.size()) {
            if (err) *err = "weight span source index out of range";
            return false;
        }
        const TensorFileSource & src = sources[s.source_index];
        if (src.mapping && (s.file_offset > src.mapping_size || s.size > src.mapping_size - s.file_offset)) {
            if (err) {
                *err = std::string("weight span out of range for tensor ") +
                       (s.tensor ? ggml_get_name(s.tensor) : "host_dst");
            }
            return false;
        }
        source_used[s.source_index] = true;
        total_wanted += s.size;
    }
    if (total_wanted == 0) return true;

    size_t used_shards = 0;
    bool all_have_mapping = true;
    for (size_t i = 0; i < sources.size(); ++i) {
        if (!source_used[i]) continue;
        ++used_shards;
        if (!sources[i].mapping) all_have_mapping = false;
    }

    const auto t0 = std::chrono::steady_clock::now();

    std::vector<std::unique_ptr<TensorFileReader>> readers(sources.size());
    std::vector<const TensorFileReader *> reader_ptrs(sources.size(), nullptr);
    std::string open_err;
    bool opened_all = true;
    bool identity_mismatch = false;
    for (size_t i = 0; i < sources.size(); ++i) {
        if (!source_used[i]) continue;
        readers[i] = std::make_unique<TensorFileReader>();
        if (!readers[i]->open(sources[i].path, &open_err)) {
            opened_all = false;
            break;
        }
        if (sources[i].expected_identity.valid && readers[i]->identity() != sources[i].expected_identity) {
            identity_mismatch = true;
            open_err = "weight file changed on disk during load: " + sources[i].path;
            opened_all = false;
            break;
        }
        reader_ptrs[i] = readers[i].get();
    }

    if (opened_all) {
        if (!TensorFileReader::load_sources(reader_ptrs, spans, err)) return false;
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        bool any_direct = false, any_buffered = false, any_cachestat = false;
        uint64_t total_cached = 0, total_window = 0;
        for (size_t i = 0; i < sources.size(); ++i) {
            if (!reader_ptrs[i]) continue;
            const TensorFileReader & r = *reader_ptrs[i];
            const uint64_t wb = r.window_bytes();
            if (r.used_direct()) any_direct = true;
            if (r.used_buffered()) any_buffered = true;
            if (r.cachestat_available()) any_cachestat = true;
            total_cached += std::min<uint64_t>(wb, r.cached_bytes());
            total_window += wb;
        }
        const char * mode_str = (any_direct && any_buffered) ? "direct+buffered"
                              : (any_direct ? "direct" : "buffered");
        char shard_buf[32] = "";
        if (used_shards > 1) std::snprintf(shard_buf, sizeof(shard_buf), " (%zu shards)", used_shards);
        if (any_cachestat && total_window > 0) {
            std::fprintf(stderr, "[load] %.2f GiB%s in %.2f s (%.2f GB/s) pipelined (%s), %.0f%% cached\n",
                         total_wanted / 1073741824.0, shard_buf, s, s > 0 ? total_wanted / s / 1e9 : 0.0,
                         mode_str, 100.0 * (double) total_cached / (double) total_window);
        } else {
            std::fprintf(stderr, "[load] %.2f GiB%s in %.2f s (%.2f GB/s) pipelined (%s)\n",
                         total_wanted / 1073741824.0, shard_buf, s, s > 0 ? total_wanted / s / 1e9 : 0.0,
                         mode_str);
        }
        return true;
    }

    if (identity_mismatch || !all_have_mapping) {
        if (err) *err = open_err.empty() ? "failed to open weight file and no mapping fallback provided" : open_err;
        return false;
    }

    // Fallback when threaded file I/O is disabled (LUCE_NO_PREAD=1): copy from mappings.
    std::vector<UploadPiece> pieces;
    std::vector<const ShardedTensorSpan *> whole;
    for (const ShardedTensorSpan & s : spans) {
        if (s.size == 0 || (!s.tensor && !s.host_dst)) continue;
        const uint8_t * src = static_cast<const uint8_t *>(sources[s.source_index].mapping) + s.file_offset;
        if (!s.tensor) {
            std::memcpy(s.host_dst, src, s.size);
            continue;
        }
        if (whole_writes_only(s.tensor)) {
            whole.push_back(&s);
            continue;
        }
        for (size_t at = 0; at < s.size; at += kFallbackPieceBytes) {
            pieces.push_back(UploadPiece{s.tensor, src + at, s.tensor_offset + at,
                                         std::min(s.size - at, kFallbackPieceBytes)});
        }
    }
    bool upload_ok = true;
    upload_pieces(pieces, 0, &upload_ok);
    if (!upload_ok) {
        if (err) *err = "GPU weight upload failed";
        return false;
    }
    for (const ShardedTensorSpan * s : whole) {
        ggml_backend_tensor_set(s->tensor,
                                static_cast<const uint8_t *>(sources[s->source_index].mapping) + s->file_offset,
                                s->tensor_offset, s->size);
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[load] %.2f GiB in %.2f s (%.2f GB/s) from mapping\n",
                 total_wanted / 1073741824.0, s, s > 0 ? total_wanted / s / 1e9 : 0.0);
    return true;
}

bool load_tensor_spans(const std::string & path, const void * mapping, size_t mapping_size,
                       const std::vector<TensorFileSpan> & spans, std::string * err,
                       const FileIdentity * expected_identity) {
    TensorFileSource src;
    src.path = path;
    src.mapping = mapping;
    src.mapping_size = mapping_size;
    if (expected_identity) src.expected_identity = *expected_identity;
    std::vector<ShardedTensorSpan> sharded;
    sharded.reserve(spans.size());
    for (const TensorFileSpan & s : spans) {
        sharded.push_back(ShardedTensorSpan{0, s.tensor, s.tensor_offset, s.file_offset, s.size, s.host_dst});
    }
    return load_sharded_tensor_spans({src}, sharded, err);
}

}  // namespace luce::common
