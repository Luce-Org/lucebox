// Native GGUF loader for Qwen3.8-Flash-Next (`qwen4exp`).
//
// Ported structure from upstream llama.cpp `src/models/qwen4exp.cpp` and the
// strix-halo lazy PLE reader (`llama-lazy-reader.h`), but this is a hand-rolled
// Luzebox loader: no llama_model, no libllama. Standard split GGUFs (bartowski,
// unsloth, ISTA-DASLab, ...) spread the trunk across N shards named
// "...-00001-of-00003.gguf"; every shard is opened and each wanted tensor is
// resolved from whichever shard holds it. The per_layer_token_embd lookup table
// stays on disk behind a pread pool regardless of which shard owns it.

#include "qwen4exp_carve.h"
#include "qwen4exp_internal.h"
#include "qwen4exp_mtp.h"

#include "common/gguf_bounds.h"
#include "common/gguf_kv.h"
#include "common/gguf_mmap.h"
#include "common/parallel_upload.h"
#include "common/platform_io.h"
#include "common/tensor_file_reader.h"

#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace luce::common {
namespace {

constexpr const char * kArch = "qwen4exp";

// Read an int-valued array whose element type may be INT32 or UINT32.
std::vector<int32_t> get_i32_array(const gguf_context * g,
                                   const std::string & key) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY) return {};
    const gguf_type type = gguf_get_arr_type(g, id);
    const size_t n = gguf_get_arr_n(g, id);
    const void * raw = gguf_get_arr_data(g, id);
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        if (type == GGUF_TYPE_UINT32) {
            out[i] = static_cast<int32_t>(static_cast<const uint32_t *>(raw)[i]);
        } else if (type == GGUF_TYPE_INT32) {
            out[i] = static_cast<const int32_t *>(raw)[i];
        } else {
            return {};
        }
    }
    return out;
}

// PLE metadata uses uint64 arrays (offsets, vocab sizes, per-ngram multipliers).
std::vector<uint64_t> get_u64_array(const gguf_context * g,
                                    const std::string & key) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY) return {};
    const gguf_type type = gguf_get_arr_type(g, id);
    const size_t n = gguf_get_arr_n(g, id);
    if (type != GGUF_TYPE_UINT64 && type != GGUF_TYPE_UINT32 &&
        type != GGUF_TYPE_INT64) {
        return {};
    }
    const void * raw = gguf_get_arr_data(g, id);
    std::vector<uint64_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        if (type == GGUF_TYPE_UINT64) {
            out[i] = static_cast<const uint64_t *>(raw)[i];
        } else if (type == GGUF_TYPE_INT64) {
            out[i] = static_cast<uint64_t>(static_cast<const int64_t *>(raw)[i]);
        } else {
            out[i] = static_cast<const uint32_t *>(raw)[i];
        }
    }
    return out;
}

struct TensorAllocation {
    ggml_tensor * tensor = nullptr;
    size_t file_offset = 0;
    size_t file_size = 0;
    size_t buffer_offset = 0;
    size_t shard = 0;
    bool on_expert = false;   // routed expert stack placed on the expert backend
};

// One opened GGUF shard of a (possibly split) model.
struct ShardSource {
    std::string    path;
    gguf_context * gctx = nullptr;
    ggml_context * meta = nullptr;
};

// Discover every sibling shard of a standard split GGUF: a primary named
// "...-00001-of-00003.gguf" yields the full 3-shard list. Anything that is not
// split shard 1 (single-file models included) yields just the primary itself.
std::vector<std::string> discover_shard_paths(const std::string & primary) {
    const std::string ext = ".gguf";
    if (primary.size() <= ext.size() ||
        primary.compare(primary.size() - ext.size(), ext.size(), ext) != 0) {
        return {primary};
    }
    const std::string stem = primary.substr(0, primary.size() - ext.size());

    const size_t of = stem.rfind("-of-");
    if (of == std::string::npos) return {primary};

    const std::string total_str = stem.substr(of + 4);
    if (total_str.empty() || total_str.size() > 9) return {primary};
    for (const char c : total_str) {
        if (c < '0' || c > '9') return {primary};
    }

    size_t idx_start = of;
    while (idx_start > 0 && stem[idx_start - 1] >= '0' && stem[idx_start - 1] <= '9') {
        --idx_start;
    }
    const std::string idx_str = stem.substr(idx_start, of - idx_start);
    if (idx_str.empty() || idx_str.size() > 9) return {primary};

    const int index = std::atoi(idx_str.c_str());
    const int total = std::atoi(total_str.c_str());
    if (index != 1 || total < 1 || total > 99999) return {primary};

    std::vector<std::string> paths;
    paths.reserve(static_cast<size_t>(total));
    const std::string prefix = stem.substr(0, idx_start);
    for (int i = 1; i <= total; ++i) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%0*d", static_cast<int>(idx_str.size()), i);
        paths.push_back(prefix + buf + "-of-" + total_str + ext);
    }
    return paths;
}

constexpr const char * kPleTensor = "per_layer_token_embd.weight";

// Bytes of the per-layer token embedding table, which decode reads from the page cache (0: the model has none).
uint64_t ple_table_bytes(const std::vector<ShardSource> & shards) {
    for (const ShardSource & shard : shards) {
        const int64_t tid = gguf_find_tensor(shard.gctx, kPleTensor);
        if (tid >= 0) return gguf_get_tensor_size(shard.gctx, tid);
    }
    return 0;
}

// Split mode: the routed expert stacks' buffer on the expert device. An integrated device whose carve cannot hold
// them beside kQwen4ExpCarveReserve takes them in allocation order up to that reserve, and the rest go to a second
// buffer in locked host memory it reads from the same DRAM (qwen4exp_carve.h). Locking them needs
// LimitMEMLOCK=infinity (or root).
bool alloc_expert_buffers(Qwen4ExpWeights & out, const std::vector<Qwen4ExpExpertSpan> & spans, size_t expert_size,
                          uint64_t ple_bytes, std::string & error) {
    auto gib = [](uint64_t b) { return b / 1073741824.0; };
    const int gpu = ggml_backend_cuda_get_device_id(out.expert_backend);
    size_t device_free = 0, device_total = 0, uma_room = 0;
    ggml_backend_cuda_get_device_memory(gpu, &device_free, &device_total);
    const bool integrated = ggml_backend_cuda_get_uma_room(gpu, &uma_room);
    if (!integrated || expert_size + kQwen4ExpCarveReserve <= device_free) {
        out.expert_buf = ggml_backend_alloc_buffer(out.expert_backend, expert_size);
        if (!out.expert_buf) {
            error = "expert weight buffer allocation failed";
            return false;
        }
        ggml_backend_buffer_set_usage(out.expert_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        return true;
    }
    const uint64_t host_available = host_available_bytes();
    const Qwen4ExpCarvePlan plan = qwen4exp_plan_carve(spans, expert_size, device_free, host_available);
    char why[512];
    if (!plan.ok()) {
        std::snprintf(why, sizeof(why), "the %.2f GiB of routed experts do not fit expert device %d: %.2f GiB free in "
                      "its carve (keeping %.2f GiB), %.2f GiB of host memory available for the %.2f GiB past it "
                      "(keeping %.2f GiB)", gib(expert_size), gpu, gib(device_free), gib(kQwen4ExpCarveReserve),
                      gib(host_available), gib(plan.host_bytes), gib(kQwen4ExpHostKeep));
        error = why;
        return false;
    }
    out.expert_buf = ggml_backend_alloc_buffer(out.expert_backend, plan.cut);
    if (!out.expert_buf) {
        error = "expert weight buffer allocation failed (the carve's part)";
        return false;
    }
    ggml_backend_buffer_set_usage(out.expert_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    // Only the second buffer may go to host memory: the spill is on for its allocation alone.
    const size_t locked_before = ggml_backend_cuda_host_spill_bytes(gpu);
    const size_t lockable = ggml_backend_cuda_set_host_spill(gpu, kQwen4ExpCarveReserve, plan.host_bytes);
    if (lockable >= plan.host_bytes) out.expert_host_buf = ggml_backend_alloc_buffer(out.expert_backend, plan.host_bytes);
    ggml_backend_cuda_set_host_spill(gpu, 0, 0);
    if (!out.expert_host_buf) {
        ggml_backend_buffer_free(out.expert_buf);
        out.expert_buf = nullptr;
        if (lockable < plan.host_bytes) {
            std::snprintf(why, sizeof(why), "the routed experts past expert device %d's carve need %.2f GiB of locked "
                          "host memory, but only %.2f GiB can be locked (RLIMIT_MEMLOCK). Run as a service with "
                          "LimitMEMLOCK=infinity (or as root), or raise `ulimit -l`", gpu, gib(plan.host_bytes),
                          gib(lockable));
        } else {
            std::snprintf(why, sizeof(why), "locking %.2f GiB of host memory for the routed experts past expert "
                          "device %d's carve failed", gib(plan.host_bytes), gpu);
        }
        error = why;
        return false;
    }
    ggml_backend_buffer_set_usage(out.expert_host_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::fprintf(stderr, "[qwen4exp] device %d: experts past the carve (keeping %.2f GiB free) go to locked host "
                 "memory: %.2f GiB in the carve, %.2f GiB locked (%.2f GiB available, %.2f GiB left)\n", gpu,
                 gib(kQwen4ExpCarveReserve), gib(plan.cut), gib(ggml_backend_cuda_host_spill_bytes(gpu) - locked_before),
                 gib(host_available), gib(host_available - plan.host_bytes));
    if (host_available - plan.host_bytes < kQwen4ExpHostKeep + ple_bytes) {
        std::fprintf(stderr, "[qwen4exp] the %.2f GiB per-layer embedding table no longer fits the page cache beside "
                     "them: decode reads part of it from the drive\n", gib(ple_bytes));
    }
    return true;
}

}  // namespace

// ─── Qwen4ExpPleReader ──────────────────────────────────────────────────

#if defined(_WIN32)
#include <io.h>
#include <fcntl.h>
#endif

Qwen4ExpPleReader::~Qwen4ExpPleReader() { close(); }

void Qwen4ExpPleReader::close() {
#if !defined(_WIN32)
    if (mapped_ && mapped_size_ > 0) {
        ::munmap(mapped_, mapped_size_);
    }
    mapped_ = nullptr;
    mapped_size_ = 0;
#endif
    if (fd_ >= 0) {
#if defined(_WIN32)
        _close(fd_);
#else
        ::close(fd_);
#endif
    }
    fd_ = -1;
    to_float_ = nullptr;
}

bool Qwen4ExpPleReader::open_at(const std::string & path, size_t file_offset, int64_t head_dim,
                                int64_t n_rows, ggml_type type, size_t file_size,
                                int n_threads, std::string & out_error) {
    close();
    if (head_dim <= 0 || n_rows <= 0) {
        out_error = "qwen4exp: invalid shard-2 PLE tensor shape";
        return false;
    }
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    if (!traits || !traits->to_float) {
        out_error = std::string("qwen4exp: no F32 dequantizer for shard-2 type ") +
                    ggml_type_name(type);
        return false;
    }
    const size_t row_size = ggml_row_size(type, head_dim);
    const size_t expected = static_cast<size_t>(n_rows) * row_size;
    if (expected != file_size) {
        char message[256];
        std::snprintf(message, sizeof(message),
            "qwen4exp: shard-2 row math mismatch: %lld rows * %zu B = %zu, tensor says %zu",
            static_cast<long long>(n_rows), row_size, expected, file_size);
        out_error = message;
        return false;
    }

    type_      = type;
    base_      = file_offset;
    head_dim_  = head_dim;
    n_rows_    = n_rows;
    to_float_  = traits->to_float;
    row_size_  = row_size;
    n_threads_ = std::max(1, n_threads);

#if defined(_WIN32)
    fd_ = _open(path.c_str(), _O_RDONLY | _O_BINARY);
    if (fd_ < 0) {
        out_error = "qwen4exp: open shard 2 failed on Windows";
        to_float_ = nullptr;
        return false;
    }
    // _lseeki64 + _read cannot be interleaved across threads on one descriptor.
    n_threads_ = 1;
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        out_error = "qwen4exp: open shard 2 failed: " + std::string(std::strerror(errno));
        to_float_ = nullptr;
        return false;
    }
    const char * mmap_env = std::getenv("LUCE_Q4_PLE_MMAP");
    const bool use_mmap = (mmap_env == nullptr || std::atoi(mmap_env) != 0);
    if (use_mmap) {
        struct stat st{};
        if (::fstat(fd_, &st) == 0 && st.st_size > 0 && static_cast<size_t>(st.st_size) >= base_ + expected) {
            void * p = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd_, 0);
            if (p != MAP_FAILED) {
                mapped_ = p;
                mapped_size_ = static_cast<size_t>(st.st_size);
                const char * pref_env = std::getenv("LUCE_Q4_PLE_PREFAULT");
                const bool prefault = (pref_env != nullptr && std::atoi(pref_env) != 0);
                const long page_size_l = ::sysconf(_SC_PAGESIZE);
                const size_t page_size = page_size_l > 0 ? static_cast<size_t>(page_size_l) : 4096u;
                const size_t aligned_off = base_ & ~(page_size - 1);
                const size_t aligned_len = std::min(mapped_size_ - aligned_off, expected + (base_ - aligned_off));
                const int madv_rc = ::madvise(static_cast<uint8_t *>(mapped_) + aligned_off, aligned_len,
                                              prefault ? MADV_WILLNEED : MADV_RANDOM);
                if (madv_rc != 0) {
                    std::fprintf(stderr, "[qwen4exp] PLE madvise(%s) failed: %s\n",
                                 prefault ? "MADV_WILLNEED" : "MADV_RANDOM", std::strerror(errno));
                }
                std::fprintf(stderr, "[qwen4exp] PLE engram table mapped (%.2f GiB, zero-syscall%s)\n",
                             expected / 1073741824.0, (prefault && madv_rc == 0) ? ", MADV_WILLNEED" : "");
            }
        }
    }
#endif
    return true;
}

bool Qwen4ExpPleReader::open(const std::string & path, const char * tensor_name,
                             int n_threads, std::string & out_error) {
    ggml_context * meta_ctx = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = &meta_ctx;
    gguf_context * gctx = gguf_init_from_file(path.c_str(), params);
    if (!gctx) {
        out_error = "qwen4exp: shard 2 gguf_init_from_file failed: " + path;
        return false;
    }
    const int64_t tid = gguf_find_tensor(gctx, tensor_name);
    if (tid < 0) {
        out_error = std::string("qwen4exp: shard 2 missing tensor ") + tensor_name;
        gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }
    const ggml_type type = gguf_get_tensor_type(gctx, tid);
    const size_t data_offset = gguf_get_data_offset(gctx);
    const size_t file_offset = data_offset + gguf_get_tensor_offset(gctx, tid);
    const ggml_tensor * t = ggml_get_tensor(meta_ctx, tensor_name);
    if (!t) {
        out_error = "qwen4exp: shard 2 tensor descriptor missing";
        gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }
    const int64_t head_dim = t->ne[0];
    const int64_t n_rows   = t->ne[1];
    const size_t file_size = gguf_get_tensor_size(gctx, tid);
    gguf_free(gctx);
    if (meta_ctx) ggml_free(meta_ctx);

    return open_at(path, file_offset, head_dim, n_rows, type, file_size, n_threads, out_error);
}

bool Qwen4ExpPleReader::gather(const int32_t * rows, int64_t n, float * dst) const {
    if (fd_ < 0 || to_float_ == nullptr || n <= 0) return false;

#if !defined(_WIN32)
    if (mapped_ != nullptr) {
        const uint8_t * base_ptr = static_cast<const uint8_t *>(mapped_) + base_;
        for (int64_t i = 0; i < n; ++i) {
            if (rows[i] < 0 || static_cast<int64_t>(rows[i]) >= n_rows_) return false;
        }
        if (n_threads_ == 1 || n <= 256) {
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t * src = base_ptr + static_cast<size_t>(rows[i]) * row_size_;
                to_float_(src, dst + static_cast<size_t>(i) * static_cast<size_t>(head_dim_), head_dim_);
            }
            return true;
        }
        const int nw = std::min<int>(n_threads_, static_cast<int>((n + 63) / 64));
        auto map_worker = [&](int w) {
            const int64_t begin = n * w / nw;
            const int64_t end   = n * (w + 1) / nw;
            for (int64_t i = begin; i < end; ++i) {
                const uint8_t * src = base_ptr + static_cast<size_t>(rows[i]) * row_size_;
                to_float_(src, dst + static_cast<size_t>(i) * static_cast<size_t>(head_dim_), head_dim_);
            }
        };
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nw - 1));
        for (int w = 1; w < nw; ++w) pool.emplace_back(map_worker, w);
        map_worker(0);
        for (auto & th : pool) th.join();
        return true;
    }
#endif

    std::vector<std::pair<int32_t, int32_t>> pairs;
    pairs.reserve(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        if (rows[i] < 0 || static_cast<int64_t>(rows[i]) >= n_rows_) return false;
        pairs.emplace_back(rows[i], static_cast<int32_t>(i));
    }
    std::sort(pairs.begin(), pairs.end());  // equal/adjacent rows -> sequential file order

    std::vector<uint8_t> scratch(static_cast<size_t>(n) * static_cast<size_t>(row_size_));
    std::vector<std::exception_ptr> errs(static_cast<size_t>(n_threads_));

    auto worker = [&](int w, int n_workers) {
        try {
            const int64_t begin = static_cast<int64_t>(n) * w / n_workers;
            const int64_t end   = static_cast<int64_t>(n) * (w + 1) / n_workers;
            uint8_t * buf = scratch.data() + static_cast<size_t>(begin) *
                            static_cast<size_t>(row_size_);
            for (int64_t k = begin; k < end; ++k, buf += row_size_) {
                const int64_t at = static_cast<int64_t>(base_) +
                                   static_cast<int64_t>(pairs[static_cast<size_t>(k)].first) *
                                   static_cast<int64_t>(row_size_);
                size_t got = 0;
                while (got < row_size_) {
#if defined(_WIN32)
                    // One shared descriptor: keep the seek+read pair atomic so a
                    // concurrent gather() caller cannot move the offset under us.
                    int r = 0;
                    {
                        std::lock_guard<std::mutex> guard(io_mutex_);
                        if (_lseeki64(fd_, at + static_cast<int64_t>(got), SEEK_SET) < 0) {
                            throw std::runtime_error("qwen4exp: shard-2 seek failed");
                        }
                        r = _read(fd_, buf + got,
                                  static_cast<unsigned>(row_size_ - got));
                    }
#else
                    const ssize_t r = ::pread(fd_, buf + got, row_size_ - got,
                                              static_cast<off_t>(at) + static_cast<off_t>(got));
#endif
                    if (r <= 0) throw std::runtime_error("qwen4exp: shard-2 read failed");
                    got += static_cast<size_t>(r);
                }
                to_float_(reinterpret_cast<const void *>(buf),
                          dst + static_cast<size_t>(pairs[static_cast<size_t>(k)].second) *
                                static_cast<size_t>(head_dim_),
                          head_dim_);
            }
        } catch (...) {
            errs[static_cast<size_t>(w)] = std::current_exception();
        }
    };

    // A decode or verify step gathers one row per PLE head per token: up to 128 rows at Flash-Next's verify widths.
    // Where the OS takes a read-ahead hint, hinting every row and then reading serially beat 31 spawned
    // readers there (64 rows: 0.56 vs 0.87 ms with every row missing the page cache, 0.15 vs 0.89 ms with every row
    // cached; 128 rows: 0.81 vs 1.0 ms). Prompt chunks keep the readers.
#if defined(POSIX_FADV_WILLNEED)
    constexpr int64_t kSerialRows = 128;
#else
    constexpr int64_t kSerialRows = 63;
#endif
    if (n_threads_ == 1 || n <= kSerialRows) {
#if defined(POSIX_FADV_WILLNEED)
        // A row the page cache misses costs one SSD read. Hinting every row first starts those reads together, so
        // the serial reads below wait about one read instead of one per row (16 rows: 0.5 vs 2.2 to 3.3 ms); a
        // cached row only pays the hint's system call.
        for (const auto & p : pairs) {
            const int64_t at = static_cast<int64_t>(base_) +
                               static_cast<int64_t>(p.first) * static_cast<int64_t>(row_size_);
            (void) posix_fadvise(fd_, static_cast<off_t>(at), static_cast<off_t>(row_size_), POSIX_FADV_WILLNEED);
        }
#endif
        // A serial fallback must cover every row. Dividing the range by the
        // configured pool size here used to process only the first 1/N chunk
        // when a T=1 decode gathered fewer rows than the pool had workers.
        worker(0, 1);
        if (errs[0]) return false;
        return true;
    }

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int w = 1; w < n_threads_; ++w) pool.emplace_back(worker, w, n_threads_);
    worker(0, n_threads_);
    for (auto & th : pool) th.join();

    for (const std::exception_ptr & e : errs) {
        if (e) return false;
    }
    return true;
}

// ─── Loader ─────────────────────────────────────────────────────────────

std::string pick_qwen4exp_mtp_sidecar(std::vector<std::string> names) {
    std::sort(names.begin(), names.end());
    for (const std::string & name : names) {
        if (name.size() > 9 && name.compare(0, 4, "mtp-") == 0 && name.compare(name.size() - 5, 5, ".gguf") == 0) {
            return name;
        }
    }
    return {};
}

std::string find_qwen4exp_mtp_sidecar(const std::string & model_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir = fs::absolute(model_path, ec).parent_path().parent_path() / "MTP";
    std::vector<std::string> names;
    for (const fs::directory_entry & entry : fs::directory_iterator(dir, ec)) {
        if (entry.is_regular_file(ec)) names.push_back(entry.path().filename().string());
    }
    const std::string name = pick_qwen4exp_mtp_sidecar(std::move(names));
    return name.empty() ? std::string() : (dir / name).string();
}

ggml_context * Qwen4ExpDerived::open(size_t n_tensors) {
    const ggml_init_params ip = { n_tensors * ggml_tensor_overhead(), nullptr, true };
    blocks_.push_back({ ggml_init(ip), nullptr });
    return blocks_.back().first;
}

bool Qwen4ExpDerived::commit(ggml_backend_t backend) {
    auto & [ctx, buf] = blocks_.back();
    buf = ctx ? ggml_backend_alloc_ctx_tensors(ctx, backend) : nullptr;
    if (!buf) {
        if (ctx) ggml_free(ctx);
        blocks_.pop_back();
        return false;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return true;
}

void Qwen4ExpDerived::free() {
    for (auto & [ctx, buf] : blocks_) {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
    blocks_.clear();
}

size_t Qwen4ExpDerived::total_bytes() const {
    size_t total = 0;
    for (const auto & [ctx, buf] : blocks_) {
        (void) ctx;
        if (buf) total += ggml_backend_buffer_get_size(buf);
    }
    return total;
}

void free_qwen4exp_derived(Qwen4ExpWeights & w, bool keep_experts) {
    auto clear_layer = [](Qwen4ExpLayer & L) {
        L.ssm_gate_ba = L.ssm_alpha_beta = nullptr;
        if (L.hc_attn_down_inject) L.hc_attn_down = L.hc_attn_inject = nullptr;
        if (L.hc_ffn_down_inject)  L.hc_ffn_down  = L.hc_ffn_inject  = nullptr;
        if (L.attn_qkv_gate)       L.attn_qkv     = L.attn_gate      = nullptr;
        if (L.ssm_beta_alpha)      L.ssm_beta     = L.ssm_alpha      = nullptr;
    };
    for (Qwen4ExpLayer & L : w.layers) clear_layer(L);
    clear_layer(w.mtp);
    w.qsa_ones = nullptr;
    w.ahead_router.clear();
    w.ahead_ids.clear();
    w.split_hot_lut = nullptr;
    w.derived.free();
    if (!keep_experts) {
        w.static_ahead_router.clear();
        w.static_ahead_ids.clear();
        w.static_ahead_derived.free();
        w.output_tail = nullptr;
        w.expert_derived.free();
    }
}

// Zero-copy 2D sub-tensor aliases over merged weights (`hc_*_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`)
// emitted by newer llama.cpp converters (e.g. Qwen4-35B-A3B). Each split alias points directly into the merged
// tensor's allocated buffer at its row offset, so existing graph paths and RDNA4 fusions run with zero extra VRAM.
static bool build_qwen4exp_split_aliases(Qwen4ExpWeights & w, std::string & error) {
    const int64_t hc_dim = (int64_t) w.n_embd * w.n_hc;
    const int64_t conv_channels = 2 * (int64_t) w.ssm_n_group * w.ssm_d_state + w.ssm_d_inner;
    size_t count = 0;
    auto count_layer = [&](const Qwen4ExpLayer & L) {
        if (L.hc_attn_down_inject) count += 2;
        if (L.hc_ffn_down_inject)  count += 2;
        if (L.attn_qkv_gate)       count += 2;
        if (L.ssm_beta_alpha)      count += 2;
    };
    for (const Qwen4ExpLayer & L : w.layers) count_layer(L);
    if (w.mtp_eh_proj) count_layer(w.mtp);
    if (count == 0) return true;

    ggml_context * ctx = w.derived.open(count);
    if (!ctx) {
        error = "failed to allocate split-alias metadata context";
        return false;
    }
    auto split_rows = [&](ggml_tensor * merged, int64_t expected_in, int64_t n_a, int64_t n_b,
                          const char * name_a, const char * name_b,
                          ggml_tensor *& out_a, ggml_tensor *& out_b) -> bool {
        if (!merged) return true;
        if (merged->ne[0] != expected_in || merged->ne[1] != n_a + n_b ||
            merged->ne[2] != 1 || merged->ne[3] != 1 || !merged->buffer || !merged->data) {
            error = std::string("unexpected shape for merged tensor ") + merged->name;
            return false;
        }
        ggml_tensor * a = ggml_new_tensor_2d(ctx, merged->type, merged->ne[0], n_a);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, merged->type, merged->ne[0], n_b);
        if (!a || !b) {
            error = "failed to create split-alias tensor descriptors";
            return false;
        }
        ggml_format_name(a, "%s.%s", merged->name, name_a);
        ggml_format_name(b, "%s.%s", merged->name, name_b);
        char * base = static_cast<char *>(merged->data);
        if (ggml_backend_tensor_alloc(merged->buffer, a, base) != GGML_STATUS_SUCCESS ||
            ggml_backend_tensor_alloc(merged->buffer, b, base + (size_t) n_a * merged->nb[1]) != GGML_STATUS_SUCCESS) {
            error = std::string("failed to alias merged tensor ") + merged->name;
            return false;
        }
        out_a = a;
        out_b = b;
        return true;
    };
    auto apply_layer = [&](Qwen4ExpLayer & L) -> bool {
        return split_rows(L.hc_attn_down_inject, hc_dim, w.hc_lowrank, w.n_hc, "down", "inject",
                          L.hc_attn_down, L.hc_attn_inject) &&
               split_rows(L.hc_ffn_down_inject, hc_dim, w.hc_lowrank, w.n_hc, "down", "inject",
                          L.hc_ffn_down, L.hc_ffn_inject) &&
               split_rows(L.attn_qkv_gate, w.n_embd, conv_channels, w.ssm_d_inner, "qkv", "gate",
                          L.attn_qkv, L.attn_gate) &&
               split_rows(L.ssm_beta_alpha, w.n_embd, w.linear_value_heads, w.linear_value_heads, "beta", "alpha",
                          L.ssm_beta, L.ssm_alpha);
    };
    for (Qwen4ExpLayer & L : w.layers) {
        if (!apply_layer(L)) return false;
    }
    if (w.mtp_eh_proj && !apply_layer(w.mtp)) return false;
    return true;
}


// One [n_embd, 2*H_v] view over ssm_alpha and ssm_beta per linear layer, when the weight buffer holds them back to back
// (GGUF table order, alpha first): decode and verify steps project both with one matmul. Each MMVF row has its own
// block and a block size set by the column count, so every row is the sum its own product forms. Views only, no
// memory; a layer whose projections are apart keeps the two matmuls.
static void build_qwen4exp_alpha_beta(Qwen4ExpWeights & w) {
#if defined(GGML_USE_HIP)
    std::vector<Qwen4ExpLayer *> linear;
    for (Qwen4ExpLayer & L : w.layers) {
        const ggml_tensor * a = L.ssm_alpha, * b = L.ssm_beta;
        if (L.is_full_attention || !a || !b || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(a, b) || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || a->ne[2] != 1 ||
            a->ne[3] != 1 || !a->buffer || a->buffer != b->buffer || a->view_src || b->view_src ||
            (const char *) b->data != (const char *) a->data + ggml_nbytes(a)) continue;
        linear.push_back(&L);
    }
    if (linear.empty()) return;
    ggml_context * ctx = w.derived.open(linear.size());
    if (!ctx) return;
    for (Qwen4ExpLayer * L : linear) {
        ggml_tensor * ab = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L->ssm_alpha->ne[0], 2 * L->ssm_alpha->ne[1]);
        ggml_format_name(ab, "%s|beta", L->ssm_alpha->name);
        if (ggml_backend_tensor_alloc(L->ssm_alpha->buffer, ab, L->ssm_alpha->data) == GGML_STATUS_SUCCESS) {
            L->ssm_alpha_beta = ab;
        }
    }
#else
    // HIP only: CUDA routes the two 48-row products and the stacked 96-row one to different kernels at 4+ columns.
    (void) w;
#endif
}

bool qwen4exp_validate_ple_table(int64_t table_head_dim,
                                 int64_t table_n_rows,
                                 int expected_head_dim,
                                 const std::vector<int64_t> & offsets,
                                 const std::vector<int64_t> & vocab_sizes,
                                 std::string & out_error) {
    if (expected_head_dim <= 0 || table_head_dim != expected_head_dim) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "PLE table row width mismatch: table has %lld floats per row, trunk expects %d",
                      static_cast<long long>(table_head_dim), expected_head_dim);
        out_error = buf;
        return false;
    }
    if (table_n_rows <= 0 || table_n_rows > INT32_MAX) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "PLE table row count out of range: %lld", static_cast<long long>(table_n_rows));
        out_error = buf;
        return false;
    }
    if (offsets.size() != vocab_sizes.size()) {
        out_error = "PLE head offsets/vocab sizes length mismatch";
        return false;
    }
    const uint64_t n_rows_u = static_cast<uint64_t>(table_n_rows);
    for (size_t h = 0; h < offsets.size(); ++h) {
        if (offsets[h] < 0 || vocab_sizes[h] <= 0) {
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "PLE head %zu has invalid range: offset=%lld vocab_size=%lld",
                          h, static_cast<long long>(offsets[h]), static_cast<long long>(vocab_sizes[h]));
            out_error = buf;
            return false;
        }
        const uint64_t off_u = static_cast<uint64_t>(offsets[h]);
        const uint64_t voc_u = static_cast<uint64_t>(vocab_sizes[h]);
        if (off_u > n_rows_u || voc_u > n_rows_u - off_u) {
            char buf[224];
            std::snprintf(buf, sizeof(buf),
                          "PLE table too small for head %zu: needs rows [%llu, %llu), table has %lld rows",
                          h, static_cast<unsigned long long>(off_u),
                          static_cast<unsigned long long>(off_u + voc_u),
                          static_cast<long long>(table_n_rows));
            out_error = buf;
            return false;
        }
    }
    return true;
}


static bool build_qwen4exp_mtp_subset(Qwen4ExpWeights & out, ggml_backend_t backend, int mtp_vocab,
                                      const std::vector<int32_t> & vocab_ids,
                                      const uint8_t * output_bytes, size_t output_span_size,
                                      const std::vector<float> * precomputed_embeddings,
                                      std::string & err_out) {
    if (!output_bytes || !out.output || out.output->ne[0] != out.n_embd || out.output->ne[1] < out.n_vocab) {
        err_out = "MTP subset output source missing or mismatched";
        return false;
    }
    const size_t rb = ggml_row_size(out.output->type, out.n_embd);
    for (int32_t id : vocab_ids) {
        if (id < 0 || id >= out.output->ne[1] || (size_t) (id + 1) * rb > output_span_size) {
            err_out = "MTP subset token id out of output.weight range";
            return false;
        }
    }
    out.mtp_vocab_ids = vocab_ids;
    const int64_t nv = (int64_t) out.mtp_vocab_ids.size();
    ggml_init_params vp{ggml_tensor_overhead() * 2 + 1024, nullptr, true};
    out.mtp_vocab_ctx = ggml_init(vp);
    if (!out.mtp_vocab_ctx) {
        err_out = "MTP subset metadata allocation failed";
        return false;
    }
    out.mtp_output = ggml_new_tensor_2d(out.mtp_vocab_ctx, out.output->type, out.n_embd, nv);
    // F32 preserves CpuEmbedder's results for all input quant types; CUDA
    // GET_ROWS does not support every K/IQ quantization of token_embd.
    out.mtp_embd = ggml_new_tensor_2d(out.mtp_vocab_ctx, GGML_TYPE_F32, out.n_embd, nv);
    out.mtp_vocab_buf = ggml_backend_alloc_ctx_tensors(out.mtp_vocab_ctx, backend);
    if (!out.mtp_vocab_buf) {
        err_out = "MTP subset buffer allocation failed";
        return false;
    }
    ggml_backend_buffer_set_usage(out.mtp_vocab_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // Gathered on several threads into host arrays, then uploaded via upload_pieces().
    std::vector<uint8_t> rows((size_t) nv * rb);
    std::vector<float> local_embeddings;
    if (!precomputed_embeddings) {
        local_embeddings.resize((size_t) nv * (size_t) out.n_embd);
    }
    const float * embed_ptr = precomputed_embeddings ? precomputed_embeddings->data() : local_embeddings.data();
    std::atomic<int64_t> next_batch{0};
    std::atomic<bool> embed_failed{false};
    const int n = std::clamp((int) std::thread::hardware_concurrency(), 1, 16);
    PinnedUploadPipeline::instance().run_workers(n, [&](int) {
        for (int64_t begin; (begin = next_batch.fetch_add(256)) < nv;) {
            const int count = (int) std::min<int64_t>(256, nv - begin);
            for (int i = 0; i < count; ++i) {
                std::memcpy(rows.data() + (size_t) (begin + i) * rb,
                            output_bytes + (size_t) out.mtp_vocab_ids[begin + i] * rb, rb);
            }
            if (!precomputed_embeddings &&
                !out.embedder.embed(out.mtp_vocab_ids.data() + begin, count,
                                    local_embeddings.data() + (size_t) begin * (size_t) out.n_embd)) {
                embed_failed.store(true, std::memory_order_relaxed);
            }
        }
    });
    if (embed_failed.load()) {
        err_out = "MTP subset embedding gather failed";
        return false;
    }
    std::vector<UploadPiece> mtp_pieces;
    append_upload_pieces(mtp_pieces, out.mtp_output, rows.data(), rows.size());
    append_upload_pieces(mtp_pieces, out.mtp_embd,
                         reinterpret_cast<const uint8_t *>(embed_ptr),
                         (size_t) nv * (size_t) out.n_embd * sizeof(float));
    bool mtp_upload_ok = true;
    upload_pieces(mtp_pieces, 0, &mtp_upload_ok);
    if (!mtp_upload_ok) {
        err_out = "MTP subset weight upload failed";
        return false;
    }
    std::fprintf(stderr, "[qwen4exp-mtp] subset budget=%d rows=%lld head_bytes=%zu embedding_bytes=%zu\n",
                 mtp_vocab, (long long) nv, ggml_nbytes(out.mtp_output), ggml_nbytes(out.mtp_embd));
    return true;
}

static bool build_qwen4exp_target_derived(
        Qwen4ExpWeights & out, ggml_backend_t backend,
        const std::unordered_map<const ggml_tensor *, std::pair<const uint8_t *, size_t>> & mapped_src,
        std::string & error) {
    if (!build_qwen4exp_split_aliases(out, error)) return false;

    std::vector<UploadPiece> pieces;
    std::vector<float> host_ba;
    std::vector<Qwen4ExpLayer *> gate_linear;
    for (Qwen4ExpLayer & L : out.layers) {
        if (L.is_full_attention || !L.ssm_dt_bias || !L.ssm_a) continue;
        const int64_t H = ggml_nelements(L.ssm_dt_bias);
        if (L.ssm_dt_bias->type != GGML_TYPE_F32 || L.ssm_a->type != GGML_TYPE_F32 ||
            ggml_nelements(L.ssm_a) != H ||
            !ggml_is_contiguous(L.ssm_dt_bias) || !ggml_is_contiguous(L.ssm_a)) {
            gate_linear.clear();
            break;
        }
        gate_linear.push_back(&L);
    }
    if (!gate_linear.empty()) {
        ggml_context * ctx = out.derived.open(gate_linear.size());
        size_t total_floats = 0;
        for (Qwen4ExpLayer * L : gate_linear) {
            L->ssm_gate_ba = ctx ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * ggml_nelements(L->ssm_dt_bias)) : nullptr;
            if (L->ssm_gate_ba) total_floats += 2 * (size_t) ggml_nelements(L->ssm_dt_bias);
        }
        if (!out.derived.commit(backend)) {
            for (Qwen4ExpLayer * L : gate_linear) L->ssm_gate_ba = nullptr;
            gate_linear.clear();
        } else {
            host_ba.resize(total_floats);
            pieces.reserve(gate_linear.size() + 2);
            size_t pos = 0;
            auto read_f32 = [&](ggml_tensor * t, float * dst, size_t count) {
                const size_t bytes = count * sizeof(float);
                auto it = mapped_src.find(t);
                if (it != mapped_src.end() && it->second.first != nullptr && it->second.second >= bytes) {
                    std::memcpy(dst, it->second.first, bytes);
                } else {
                    ggml_backend_tensor_get(t, dst, 0, bytes);
                }
            };
            for (Qwen4ExpLayer * L : gate_linear) {
                const size_t H = (size_t) ggml_nelements(L->ssm_dt_bias);
                read_f32(L->ssm_dt_bias, host_ba.data() + pos, H);
                read_f32(L->ssm_a, host_ba.data() + pos + H, H);
                pieces.push_back(UploadPiece{
                    L->ssm_gate_ba,
                    reinterpret_cast<const uint8_t *>(host_ba.data() + pos),
                    0,
                    2 * H * sizeof(float),
                });
                pos += 2 * H;
            }
        }
    }

    build_qwen4exp_alpha_beta(out);

    std::vector<float> qsa_ones_host;
    if (out.indexer_n_head > 0) {
        ggml_context * ctx = out.derived.open(1);
        out.qsa_ones = ctx ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, out.indexer_n_head, 128) : nullptr;
        if (!out.derived.commit(backend)) {
            out.qsa_ones = nullptr;
        } else {
            qsa_ones_host.assign((size_t) ggml_nelements(out.qsa_ones), 1.0f);
            pieces.push_back(UploadPiece{
                out.qsa_ones,
                reinterpret_cast<const uint8_t *>(qsa_ones_host.data()),
                0,
                ggml_nbytes(out.qsa_ones),
            });
        }
    }

    std::vector<int32_t> split_lut_host;
    if (out.replica_split) {
        const int split_exp = std::clamp((out.n_expert * out.replica_split_pct + 50) / 100, 1, out.n_expert - 1);
        ggml_context * lctx = out.derived.open(1);
        out.split_hot_lut = lctx ? ggml_new_tensor_1d(lctx, GGML_TYPE_I32, out.n_expert) : nullptr;
        if (!out.split_hot_lut || !out.derived.commit(backend)) {
            error = "failed to allocate replica split_hot_lut";
            return false;
        }
        split_lut_host.assign((size_t) out.n_expert, -1);
        for (int e = 0; e < split_exp; ++e) split_lut_host[(size_t) e] = e;
        pieces.push_back(UploadPiece{
            out.split_hot_lut,
            reinterpret_cast<const uint8_t *>(split_lut_host.data()),
            0,
            split_lut_host.size() * sizeof(int32_t),
        });
    }

    if (!pieces.empty()) {
        bool ok = true;
        upload_pieces(pieces, 0, &ok);
        if (!ok) {
            for (Qwen4ExpLayer * L : gate_linear) L->ssm_gate_ba = nullptr;
            out.qsa_ones = nullptr;
            if (out.replica_split) {
                out.split_hot_lut = nullptr;
                error = "failed to upload replica split_hot_lut";
                return false;
            }
        }
    }
    return true;
}

bool load_qwen4exp_gguf(const std::string & path, ggml_backend_t backend,
                        Qwen4ExpWeights & out, const std::string & mtp_override, int mtp_vocab,
                        const std::string & ple_override, int concurrency_hint, int ctx_hint,
                        ggml_type kv_type, Qwen4ExpExpertLayout expert_layout) {
    const auto t_load_begin = std::chrono::steady_clock::now();
    out.gfx1151 = ggml_backend_cuda_qwen4exp_supported(backend);
    out.qsa = ggml_backend_cuda_qsa_supported(backend);
    if (out.expert_backend) {
        out.expert_gfx1151 = ggml_backend_cuda_qwen4exp_supported(out.expert_backend);
    }
    // The profile also covers the expert device, so a gfx1151 that holds the experts allocates them in device memory
    // rather than the managed memory ggml gives a large allocation on an integrated GPU. Only the GPU reads those
    // pages, so the kernel sees them as idle and swaps them out; the GPU then faults them back in mid-prompt
    // (R9700 + Strix Halo: a 32K prompt took up to 58 s instead of 17 s, swapping 0.5 GB/s each way).
    const Qwen4ExpCudaScope profile(out.graph_fusions());

    // Resolve the shard list (and optional MTP sidecar) upfront so fast
    // reinstate validates both the resolved shard list and every shard's file
    // identity before reusing retained expert stacks or metadata.
    const std::string mtp_path = mtp_override == "0" ? std::string() :
        mtp_override.empty() ? find_qwen4exp_mtp_sidecar(path) : mtp_override;
    std::vector<std::string> raw_shards = discover_shard_paths(path);
    std::vector<std::string> shard_paths;
    shard_paths.reserve(raw_shards.size() + 1);
    for (size_t si = 0; si < raw_shards.size(); ++si) {
        // When --ple supplies a standalone engram table, a split GGUF's table-only shard may be omitted on disk.
        if (!ple_override.empty() && si > 0) {
            std::error_code ec;
            if (!std::filesystem::exists(raw_shards[si], ec)) {
                std::fprintf(stderr, "[qwen4exp] skipping absent shard %s (--ple supplied)\n", raw_shards[si].c_str());
                continue;
            }
        }
        shard_paths.push_back(std::move(raw_shards[si]));
    }
    if (!mtp_path.empty()) {
        std::fprintf(stderr, "[qwen4exp] MTP sidecar: %s\n", mtp_path.c_str());
        shard_paths.push_back(mtp_path);
    }

    const int target_dev_id = ggml_backend_cuda_get_device_id(backend);
    const bool layout_matches =
        expert_layout == Qwen4ExpExpertLayout::Auto ||
        (expert_layout == Qwen4ExpExpertLayout::ReplicaSplit && out.replica_split) ||
        (expert_layout == Qwen4ExpExpertLayout::ExpertOffload && !out.replica_split);

    // Fast reinstate path: target-only release (`keep_experts=true`) kept the
    // expert stacks, ggml tensor descriptors, PLE reader, CPU token_embd copy,
    // and target span layout. Skip re-parsing all 5 GGUF shards and 248k-token
    // BPE tables when every shard's file identity matches (via ReadOnlyFile
    // without mmap unless LUCE_NO_PREAD=1), read output.weight MTP rows and
    // ssm_dt_bias/ssm_a via ReadOnlyFile::read_at() concurrently with MTP CPU
    // embedding dequantization while load_sharded_tensor_spans() streams the
    // trunk over PCIe, then consolidate MTP + derived uploads into one pass.
    if (out.kept_expert_buf != nullptr && out.kept_target_plan.valid &&
        layout_matches &&
        out.ctx != nullptr && !out.embedder.tok_embd_owned.empty() &&
        out.kept_target_plan.model_path == path &&
        out.kept_target_plan.mtp_override == mtp_override &&
        out.kept_target_plan.ple_override == ple_override &&
        out.kept_target_plan.mtp_vocab == mtp_vocab &&
        out.kept_target_plan.target_device == target_dev_id &&
        out.kept_target_plan.shard_paths == shard_paths &&
        out.kept_target_plan.shard_identities.size() == shard_paths.size()) {
        const Qwen4ExpKeptTargetPlan & plan = out.kept_target_plan;
        auto fail_fast = [&](const std::string & message) {
            set_last_error("qwen4exp: " + message);
            free_qwen4exp_weights(out, /*keep_experts=*/false);
            return false;
        };

        const char * no_pread_env = std::getenv("LUCE_NO_PREAD");
        const bool use_mmap_fallback = (no_pread_env && *no_pread_env && std::strcmp(no_pread_env, "0") != 0);

        std::vector<ReadOnlyFile> files;
        std::vector<GgufMmap> mmaps;
        std::vector<uint64_t> shard_sizes(plan.shard_paths.size(), 0);
        bool identities_match = true;
        if (use_mmap_fallback) {
            mmaps.resize(plan.shard_paths.size());
            for (size_t s = 0; s < plan.shard_paths.size(); ++s) {
                std::string mmap_error;
                if (!mmaps[s].open(plan.shard_paths[s], mmap_error)) return fail_fast(mmap_error);
                if (mmaps[s].identity() != plan.shard_identities[s]) {
                    identities_match = false;
                    break;
                }
                shard_sizes[s] = mmaps[s].size();
            }
        } else {
            files.resize(plan.shard_paths.size());
            for (size_t s = 0; s < plan.shard_paths.size(); ++s) {
                std::string open_err;
                if (!files[s].open(plan.shard_paths[s], /*direct=*/false, &open_err)) {
                    return fail_fast(open_err);
                }
                if (files[s].identity() != plan.shard_identities[s]) {
                    identities_match = false;
                    break;
                }
                shard_sizes[s] = files[s].size();
            }
        }

        if (identities_match) {
            out.expert_buf = out.kept_expert_buf;
            out.expert_host_buf = out.kept_expert_host_buf;
            out.kept_expert_buf = nullptr;
            out.kept_expert_host_buf = nullptr;

            // Fast reinstate skips GGUF re-parsing, so on Linux ROCm/HIP it can
            // reach hipMalloc microseconds after an outgoing swap peer called
            // hipFree while AMDGPU KFD is still draining its async BO unmap
            // queue (~4-15 ms). Trim and try allocating immediately; only wait
            // briefly on Linux HIP when reclaim can plausibly satisfy the shortfall.
            {
                if (target_dev_id >= 0) {
                    ggml_backend_cuda_trim_pool(backend);
                }
                out.buf = ggml_backend_alloc_buffer(backend, plan.allocation_size);
#if defined(__linux__) && defined(GGML_USE_HIP)
                if (!out.buf && target_dev_id >= 0) {
                    size_t dev_free = 0, dev_total = 0;
                    ggml_backend_cuda_get_device_memory(target_dev_id, &dev_free, &dev_total);
                    if (dev_total >= plan.allocation_size) {
                        for (int attempt = 0; attempt < 100 && !out.buf; ++attempt) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            ggml_backend_cuda_trim_pool(backend);
                            out.buf = ggml_backend_alloc_buffer(backend, plan.allocation_size);
                        }
                    }
                }
#endif
                if (!out.buf) return fail_fast("weight buffer allocation failed");
            }
            ggml_backend_buffer_set_usage(out.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            char * base = static_cast<char *>(ggml_backend_buffer_get_base(out.buf));
            for (const Qwen4ExpKeptSpan & sp : plan.target_spans) {
                if (ggml_backend_tensor_alloc(out.buf, sp.tensor, base + sp.buffer_offset) != GGML_STATUS_SUCCESS) {
                    return fail_fast("weight tensor allocation failed");
                }
            }

            const auto t_upload_begin = std::chrono::steady_clock::now();
            std::vector<TensorFileSource> sources(plan.shard_paths.size());
            for (size_t s = 0; s < plan.shard_paths.size(); ++s) {
                sources[s].path = plan.shard_paths[s];
                sources[s].mapping = use_mmap_fallback ? mmaps[s].data() : nullptr;
                sources[s].mapping_size = use_mmap_fallback ? mmaps[s].size() : 0;
                sources[s].expected_identity = plan.shard_identities[s];
            }
            std::vector<ShardedTensorSpan> spans;
            spans.reserve(plan.target_spans.size());
            uint64_t total_bytes = 0;
            for (const Qwen4ExpKeptSpan & sp : plan.target_spans) {
                if (sp.shard >= shard_sizes.size() ||
                    sp.file_offset + sp.file_size < sp.file_offset ||
                    sp.file_offset + sp.file_size > shard_sizes[sp.shard]) {
                    return fail_fast("truncated tensor data for " + std::string(sp.tensor->name));
                }
                spans.push_back(ShardedTensorSpan{sp.shard, sp.tensor, 0, sp.file_offset, sp.file_size});
                total_bytes += sp.file_size;
            }

            // Validate MTP output.weight bounds and gate_ba source bounds up front.
            const bool have_mtp = out.mtp_eh_proj != nullptr && !plan.mtp_vocab_ids.empty();
            const int64_t nv = have_mtp ? (int64_t) plan.mtp_vocab_ids.size() : 0;
            const size_t rb = (have_mtp && out.output) ? ggml_row_size(out.output->type, out.n_embd) : 0;
            if (have_mtp) {
                if (!out.output || out.output->ne[0] != out.n_embd || out.output->ne[1] < out.n_vocab ||
                    plan.output_shard >= shard_sizes.size() ||
                    plan.output_file_offset + plan.output_file_size < plan.output_file_offset ||
                    plan.output_file_offset + plan.output_file_size > shard_sizes[plan.output_shard]) {
                    return fail_fast("MTP subset output source invalid");
                }
                for (int32_t id : plan.mtp_vocab_ids) {
                    if (id < 0 || id >= out.output->ne[1] ||
                        (size_t) (id + 1) * rb > plan.output_file_size) {
                        return fail_fast("MTP subset token id out of output.weight range");
                    }
                }
            }

            bool gate_ba_valid = !plan.gate_ba_sources.empty();
            size_t total_ba_floats = 0;
            for (const Qwen4ExpKeptGateBaSource & src : plan.gate_ba_sources) {
                if (src.layer_index >= out.layers.size()) { gate_ba_valid = false; break; }
                const Qwen4ExpLayer & L = out.layers[src.layer_index];
                if (L.is_full_attention || !L.ssm_dt_bias || !L.ssm_a) { gate_ba_valid = false; break; }
                const int64_t H = ggml_nelements(L.ssm_dt_bias);
                const size_t need_bytes = (size_t) H * sizeof(float);
                if (L.ssm_dt_bias->type != GGML_TYPE_F32 || L.ssm_a->type != GGML_TYPE_F32 ||
                    ggml_nelements(L.ssm_a) != H ||
                    !ggml_is_contiguous(L.ssm_dt_bias) || !ggml_is_contiguous(L.ssm_a) ||
                    src.dt_shard >= shard_sizes.size() || src.a_shard >= shard_sizes.size() ||
                    src.dt_size != need_bytes || src.a_size != need_bytes ||
                    src.dt_offset + src.dt_size < src.dt_offset ||
                    src.dt_offset + src.dt_size > shard_sizes[src.dt_shard] ||
                    src.a_offset + src.a_size < src.a_offset ||
                    src.a_offset + src.a_size > shard_sizes[src.a_shard]) {
                    gate_ba_valid = false;
                    break;
                }
                total_ba_floats += 2 * (size_t) H;
            }

            // Concurrently with trunk PCIe upload:
            // 1) read ssm_dt_bias + ssm_a into host_ba via ReadOnlyFile::read_at()
            // 2) read output.weight MTP rows into mtp_output_rows via coalesced ReadOnlyFile::read_at()
            // 3) dequantize mtp_embeddings on worker threads
            std::vector<uint8_t> mtp_output_rows;
            std::vector<float> mtp_embeddings;
            std::vector<float> host_ba;
            std::atomic<bool> prep_failed{false};
            std::string prep_err;
            std::mutex prep_err_mu;
            auto record_prep_error = [&](const std::string & msg) {
                std::lock_guard<std::mutex> lk(prep_err_mu);
                if (prep_err.empty()) prep_err = msg;
                prep_failed.store(true, std::memory_order_relaxed);
            };
            std::thread prep_thread;
            struct ThreadJoinGuard {
                std::thread & th;
                ~ThreadJoinGuard() { if (th.joinable()) th.join(); }
            } prep_guard{prep_thread};

            if (have_mtp) out.embedder.tok_embd_bytes = out.embedder.tok_embd_owned.data();
            if (have_mtp || gate_ba_valid) {
                try {
                    prep_thread = std::thread([&]() {
                        try {
                            if (gate_ba_valid) {
                                host_ba.resize(total_ba_floats);
                                size_t pos = 0;
                                for (const Qwen4ExpKeptGateBaSource & src : plan.gate_ba_sources) {
                                    const size_t H = src.dt_size / sizeof(float);
                                    if (use_mmap_fallback) {
                                        std::memcpy(host_ba.data() + pos,
                                                    static_cast<const uint8_t *>(mmaps[src.dt_shard].data()) + src.dt_offset,
                                                    src.dt_size);
                                        std::memcpy(host_ba.data() + pos + H,
                                                    static_cast<const uint8_t *>(mmaps[src.a_shard].data()) + src.a_offset,
                                                    src.a_size);
                                    } else {
                                        if (!files[src.dt_shard].read_at(src.dt_offset, host_ba.data() + pos, src.dt_size) ||
                                            !files[src.a_shard].read_at(src.a_offset, host_ba.data() + pos + H, src.a_size)) {
                                            record_prep_error("failed to read ssm_dt_bias/ssm_a: " +
                                                              std::string(std::strerror(errno)));
                                            return;
                                        }
                                    }
                                    pos += 2 * H;
                                }
                            }
                            if (have_mtp) {
                                mtp_output_rows.resize((size_t) nv * rb);
                                mtp_embeddings.resize((size_t) nv * (size_t) out.n_embd);

                                std::thread io_thread([&]() {
                                    try {
                                        if (use_mmap_fallback) {
                                            const uint8_t * src_base =
                                                static_cast<const uint8_t *>(mmaps[plan.output_shard].data()) +
                                                plan.output_file_offset;
                                            for (int64_t i = 0; i < nv; ++i) {
                                                std::memcpy(mtp_output_rows.data() + (size_t) i * rb,
                                                            src_base + (size_t) plan.mtp_vocab_ids[(size_t) i] * rb,
                                                            rb);
                                            }
                                        } else {
                                            constexpr size_t kMaxRunBytes = 4u << 20;
                                            const size_t max_run_rows = std::max<size_t>(1, kMaxRunBytes / std::max<size_t>(1, rb));
                                            int64_t i = 0;
                                            while (i < nv) {
                                                const int64_t start_i = i;
                                                const int32_t start_id = plan.mtp_vocab_ids[(size_t) i];
                                                ++i;
                                                while (i < nv &&
                                                       (size_t) (i - start_i) < max_run_rows &&
                                                       plan.mtp_vocab_ids[(size_t) i] == plan.mtp_vocab_ids[(size_t) i - 1] + 1) {
                                                    ++i;
                                                }
                                                const size_t run_rows = (size_t) (i - start_i);
                                                const uint64_t off = plan.output_file_offset + (uint64_t) start_id * rb;
                                                if (!files[plan.output_shard].read_at(
                                                        off, mtp_output_rows.data() + (size_t) start_i * rb,
                                                        run_rows * rb)) {
                                                    record_prep_error("failed to read output.weight MTP rows: " +
                                                                      std::string(std::strerror(errno)));
                                                    return;
                                                }
                                            }
                                        }
                                    } catch (...) {
                                        record_prep_error("MTP output row read failed");
                                    }
                                });
                                struct IoGuard {
                                    std::thread & t;
                                    ~IoGuard() { if (t.joinable()) t.join(); }
                                } io_guard{io_thread};

                                std::atomic<int64_t> next_batch{0};
                                const int n = std::clamp((int) std::thread::hardware_concurrency() / 2, 1, 8);
                                PinnedUploadPipeline::instance().run_workers(n, [&](int) {
                                    for (int64_t begin; (begin = next_batch.fetch_add(256)) < nv;) {
                                        const int count = (int) std::min<int64_t>(256, nv - begin);
                                        if (!out.embedder.embed(plan.mtp_vocab_ids.data() + begin, count,
                                                                mtp_embeddings.data() + (size_t) begin * (size_t) out.n_embd)) {
                                            record_prep_error("MTP subset embedding gather failed");
                                        }
                                    }
                                });
                            }
                        } catch (...) {
                            record_prep_error("MTP/derived prep failed");
                        }
                    });
                } catch (...) {
                    return fail_fast("failed to launch MTP/derived prep worker");
                }
            }

            std::string load_err;
            const bool load_ok = load_sharded_tensor_spans(sources, spans, &load_err);
            if (prep_thread.joinable()) prep_thread.join();
            if (!load_ok) return fail_fast(load_err.empty() ? "weight upload failed" : load_err);
            if (prep_failed.load()) return fail_fast(prep_err.empty() ? "MTP/derived prep failed" : prep_err);

            const auto t_upload_end = std::chrono::steady_clock::now();
            {
                const double s = std::chrono::duration<double>(t_upload_end - t_upload_begin).count();
                std::fprintf(stderr, "[qwen4exp] uploaded %.2f GiB in %.2f s (%.2f GB/s); the expert stacks stayed on the expert device\n",
                             total_bytes / 1073741824.0, s, s > 0 ? total_bytes / s / 1e9 : 0.0);
            }

            out.embedder.tok_embd_bytes = out.embedder.tok_embd_owned.data();

            // Allocate MTP vocab buffer + derived buffers and upload everything in one consolidated pass.
            std::vector<UploadPiece> consolidated_pieces;
            if (have_mtp) {
                out.mtp_vocab_ids = plan.mtp_vocab_ids;
                ggml_init_params vp{ggml_tensor_overhead() * 2 + 1024, nullptr, true};
                out.mtp_vocab_ctx = ggml_init(vp);
                if (!out.mtp_vocab_ctx) return fail_fast("MTP subset metadata allocation failed");
                out.mtp_output = ggml_new_tensor_2d(out.mtp_vocab_ctx, out.output->type, out.n_embd, nv);
                out.mtp_embd   = ggml_new_tensor_2d(out.mtp_vocab_ctx, GGML_TYPE_F32, out.n_embd, nv);
                out.mtp_vocab_buf = ggml_backend_alloc_ctx_tensors(out.mtp_vocab_ctx, backend);
                if (!out.mtp_vocab_buf) return fail_fast("MTP subset buffer allocation failed");
                ggml_backend_buffer_set_usage(out.mtp_vocab_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                append_upload_pieces(consolidated_pieces, out.mtp_output, mtp_output_rows.data(), (size_t) nv * rb);
                append_upload_pieces(consolidated_pieces, out.mtp_embd,
                                     reinterpret_cast<const uint8_t *>(mtp_embeddings.data()),
                                     (size_t) nv * (size_t) out.n_embd * sizeof(float));
            }

            std::vector<Qwen4ExpLayer *> gate_layers;
            if (gate_ba_valid && !host_ba.empty()) {
                ggml_context * ctx = out.derived.open(plan.gate_ba_sources.size());
                for (const Qwen4ExpKeptGateBaSource & src : plan.gate_ba_sources) {
                    Qwen4ExpLayer & L = out.layers[src.layer_index];
                    L.ssm_gate_ba = ctx ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * ggml_nelements(L.ssm_dt_bias)) : nullptr;
                    gate_layers.push_back(&L);
                }
                if (!out.derived.commit(backend)) {
                    for (Qwen4ExpLayer * L : gate_layers) L->ssm_gate_ba = nullptr;
                    gate_layers.clear();
                } else {
                    size_t pos = 0;
                    for (Qwen4ExpLayer * L : gate_layers) {
                        const size_t H = (size_t) ggml_nelements(L->ssm_dt_bias);
                        consolidated_pieces.push_back(UploadPiece{
                            L->ssm_gate_ba,
                            reinterpret_cast<const uint8_t *>(host_ba.data() + pos),
                            0,
                            2 * H * sizeof(float),
                        });
                        pos += 2 * H;
                    }
                }
            }

            std::vector<float> qsa_ones_host;
            if (out.indexer_n_head > 0) {
                ggml_context * ctx = out.derived.open(1);
                out.qsa_ones = ctx ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, out.indexer_n_head, 128) : nullptr;
                if (!out.derived.commit(backend)) {
                    out.qsa_ones = nullptr;
                } else {
                    qsa_ones_host.assign((size_t) ggml_nelements(out.qsa_ones), 1.0f);
                    consolidated_pieces.push_back(UploadPiece{
                        out.qsa_ones,
                        reinterpret_cast<const uint8_t *>(qsa_ones_host.data()),
                        0,
                        ggml_nbytes(out.qsa_ones),
                    });
                }
            }

            std::vector<int32_t> split_lut_host;
            if (out.replica_split) {
                const int split_exp = std::clamp((out.n_expert * out.replica_split_pct + 50) / 100, 1, out.n_expert - 1);
                ggml_context * lctx = out.derived.open(1);
                out.split_hot_lut = lctx ? ggml_new_tensor_1d(lctx, GGML_TYPE_I32, out.n_expert) : nullptr;
                if (!out.split_hot_lut || !out.derived.commit(backend)) {
                    return fail_fast("failed to allocate replica split_hot_lut");
                }
                split_lut_host.assign((size_t) out.n_expert, -1);
                for (int e = 0; e < split_exp; ++e) split_lut_host[(size_t) e] = e;
                consolidated_pieces.push_back(UploadPiece{
                    out.split_hot_lut,
                    reinterpret_cast<const uint8_t *>(split_lut_host.data()),
                    0,
                    split_lut_host.size() * sizeof(int32_t),
                });
            }

            if (!consolidated_pieces.empty()) {
                bool upload_ok = true;
                upload_pieces(consolidated_pieces, 0, &upload_ok);
                if (!upload_ok) {
                    if (have_mtp) return fail_fast("MTP subset weight upload failed");
                    if (out.replica_split) return fail_fast("failed to upload replica split_hot_lut");
                    for (Qwen4ExpLayer * L : gate_layers) L->ssm_gate_ba = nullptr;
                    out.qsa_ones = nullptr;
                }
            }
            if (have_mtp) {
                std::fprintf(stderr, "[qwen4exp-mtp] subset budget=%d rows=%lld head_bytes=%zu embedding_bytes=%zu\n",
                             mtp_vocab, (long long) nv, ggml_nbytes(out.mtp_output), ggml_nbytes(out.mtp_embd));
            }
            const auto t_mtp_end = std::chrono::steady_clock::now();

            {
                std::string alias_err;
                if (!build_qwen4exp_split_aliases(out, alias_err)) return fail_fast(alias_err);
            }
            build_qwen4exp_alpha_beta(out);
            if (!out.ple_reader.available() && plan.has_ple) {
                std::string reader_error;
                const bool ple_ok = plan.ple_file_size > 0
                    ? out.ple_reader.open_at(plan.ple_path, plan.ple_file_offset,
                                             plan.ple_head_dim, plan.ple_n_rows, plan.ple_type,
                                             plan.ple_file_size, 32, reader_error)
                    : out.ple_reader.open(plan.ple_path, kPleTensor, 32, reader_error);
                if (!ple_ok) {
                    return fail_fast(reader_error);
                }
            }

            const auto t_end = std::chrono::steady_clock::now();
            auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
            std::fprintf(stderr, "[qwen4exp] load stages: metadata %.2f, upload %.2f, embeddings+mtp %.2f, "
                         "derived+ple %.2f s\n", secs(t_load_begin, t_upload_begin), secs(t_upload_begin, t_upload_end),
                         secs(t_upload_end, t_mtp_end), secs(t_mtp_end, t_end));
            return true;
        }
        std::fprintf(stderr, "[qwen4exp] shard file identity changed on disk; falling back to full cold reload\n");
    }

    // If retained target-only state could not take the fast path, tear down
    // retained contexts/MTP pointers; also verify shard file identities before
    // allowing a cold reload to reuse kept_expert_buf (e.g. remote_layers_ > 0).
    if (out.kept_target_plan.valid || out.ctx != nullptr) {
        free_qwen4exp_weights(out, /*keep_experts=*/false);
    } else if (out.kept_expert_buf != nullptr) {
        bool experts_valid = out.kept_target_plan.shard_paths == shard_paths &&
                             out.kept_target_plan.shard_identities.size() == shard_paths.size();
        for (size_t s = 0; experts_valid && s < shard_paths.size(); ++s) {
            FileIdentity cur_id;
            if (!query_file_identity(shard_paths[s], cur_id) ||
                cur_id != out.kept_target_plan.shard_identities[s]) {
                experts_valid = false;
            }
        }
        if (!experts_valid) {
            free_qwen4exp_weights(out, /*keep_experts=*/false);
        }
    }

    // Parse all shard GGUF headers in parallel with bounded concurrency
    // (saves ~1.5 s on 5-shard cold starts).
    std::vector<ShardSource> shards(shard_paths.size());
    {
        bool shards_committed = false;
        struct ShardsGuard {
            std::vector<ShardSource> & list;
            bool & committed;
            ~ShardsGuard() {
                if (committed) return;
                for (ShardSource & opened : list) {
                    if (opened.gctx) gguf_free(opened.gctx);
                    if (opened.meta) ggml_free(opened.meta);
                }
            }
        } shards_guard{shards, shards_committed};

        std::atomic<size_t> next_shard{0};
        const int n_open = std::min<int>((int) shard_paths.size(), 8);
        PinnedUploadPipeline::instance().run_workers(n_open, [&](int) {
            for (size_t s; (s = next_shard.fetch_add(1, std::memory_order_relaxed)) < shard_paths.size();) {
                shards[s].path = shard_paths[s];
                gguf_init_params params{};
                params.no_alloc = true;
                params.ctx = &shards[s].meta;
                shards[s].gctx = gguf_init_from_file(shard_paths[s].c_str(), params);
            }
        });

        for (size_t s = 0; s < shards.size(); ++s) {
            if (!shards[s].gctx) {
                set_last_error("qwen4exp: gguf_init_from_file failed: " + shards[s].path);
                return false;
            }
        }
        shards_committed = true;
    }
    gguf_context * gctx = shards.front().gctx;
    ggml_context * meta_ctx = shards.front().meta;

    auto fail = [&](const std::string & message) {
        set_last_error("qwen4exp: " + message);
        const bool metas_owned_by_out = (out.ctx != nullptr);
        free_qwen4exp_weights(out, /*keep_experts=*/false);
        for (ShardSource & shard : shards) {
            if (shard.gctx) gguf_free(shard.gctx);
            if (!metas_owned_by_out && shard.meta) ggml_free(shard.meta);
            shard.gctx = nullptr;
            shard.meta = nullptr;
        }
        return false;
    };

    const int64_t arch_id = gguf_find_key(gctx, "general.architecture");
    const char * arch = arch_id >= 0 ? gguf_get_val_str(gctx, arch_id) : nullptr;
    if (!arch || std::strcmp(arch, kArch) != 0) {
        return fail(std::string("unexpected architecture '") + (arch ? arch : "") + "'");
    }

    const std::string P = std::string(kArch) + ".";
    const uint32_t n_layer_all = get_u32_or(gctx, P + "block_count", 0);
    const uint32_t n_nextn     = get_u32_or(gctx, P + "nextn_predict_layers", 0);
    if (n_nextn > 1 || n_nextn >= n_layer_all) {
        return fail("invalid nextn_predict_layers=" + std::to_string(n_nextn) +
                    " for block_count=" + std::to_string(n_layer_all));
    }
    const uint32_t n_layer  = n_layer_all - n_nextn;
    const uint32_t n_embd   = get_u32_or(gctx, P + "embedding_length", 0);
    const uint32_t n_head   = get_u32_or(gctx, P + "attention.head_count", 0);
    const uint32_t n_head_kv = get_u32_or(gctx, P + "attention.head_count_kv", 0);
    const uint32_t head_k   = get_u32_or(gctx, P + "attention.key_length", 0);
    const uint32_t head_v   = get_u32_or(gctx, P + "attention.value_length", 0);
    const uint32_t fai      = get_u32_or(gctx, P + "full_attention_interval", 0);
    const uint32_t n_ff_exp = get_u32_or(gctx, P + "expert_feed_forward_length", 0);
    const uint32_t n_ff_sh  = get_u32_or(gctx, P + "expert_shared_feed_forward_length", 0);
    const uint32_t n_expert = get_u32_or(gctx, P + "expert_count", 0);
    const uint32_t n_used   = get_u32_or(gctx, P + "expert_used_count", 0);
    const uint32_t n_hc     = get_u32_or(gctx, P + "hyper_connection.count", 0);
    const uint32_t hc_lr    = get_u32_or(gctx, P + "hyper_connection.low_rank", 0);
    const uint32_t ssm_conv = get_u32_or(gctx, P + "ssm.conv_kernel", 0);
    const uint32_t ssm_inner = get_u32_or(gctx, P + "ssm.inner_size", 0);
    const uint32_t ssm_state = get_u32_or(gctx, P + "ssm.state_size", 0);
    const uint32_t ssm_dt   = get_u32_or(gctx, P + "ssm.time_step_rank", 0);
    const uint32_t ssm_grp  = get_u32_or(gctx, P + "ssm.group_count", 0);
    const uint32_t idx_head = get_u32_or(gctx, P + "attention.indexer.head_count", 0);
    const uint32_t idx_dim  = get_u32_or(gctx, P + "attention.indexer.key_length", 0);
    const uint32_t idx_topk = get_u32_or(gctx, P + "attention.indexer.top_k", 0);
    const uint32_t ple_hdim = get_u32_or(gctx, P + "embedding_length_per_layer_input", 0);
    const uint32_t ple_ng   = get_u32_or(gctx, P + "ple.ngram_size", 0);
    const uint32_t ple_hpn  = get_u32_or(gctx, P + "ple.heads_per_ngram", 0);
    const uint32_t ple_conv = get_u32_or(gctx, P + "ple.conv_kernel", 0);

    if (n_layer == 0 || n_embd == 0 || n_head == 0 || n_head_kv == 0 ||
        head_k != 256 || head_v != 256 || fai == 0 || n_ff_exp == 0 ||
        n_expert == 0 || n_used == 0 || n_used > n_expert || n_hc <= 1 ||
        hc_lr == 0 || ssm_conv < 2 || ssm_inner == 0 || ssm_state == 0 ||
        ssm_inner % ssm_state != 0 ||
        ssm_dt == 0 || ssm_grp == 0 || idx_head == 0 || idx_dim == 0 ||
        idx_topk == 0 || ple_hdim == 0 || ple_ng < 2 || ple_hpn == 0 ||
        ple_conv < 2 || n_layer % fai != 0) {
        char message[512];
        std::snprintf(message, sizeof(message),
            "invalid hparams: layers=%u embd=%u heads=%u/%u head=%ux%u fai=%u "
            "ff{exp=%u sh=%u} experts=%u/%u hc=%u/%u ssm{%u,%u,%u,%u,%u} "
            "indexer{%u,%u,%u} ple{%u,ng=%u,hpn=%u,conv=%u}",
            n_layer, n_embd, n_head, n_head_kv, head_k, head_v, fai,
            n_ff_exp, n_ff_sh, n_expert, n_used, n_hc, hc_lr,
            ssm_conv, ssm_inner, ssm_state, ssm_dt, ssm_grp,
            idx_head, idx_dim, idx_topk, ple_hdim, ple_ng, ple_hpn, ple_conv);
        return fail(message);
    }

    out.n_layer = static_cast<int>(n_layer);
    out.n_embd = static_cast<int>(n_embd);
    out.n_head = static_cast<int>(n_head);
    out.n_head_kv = static_cast<int>(n_head_kv);
    out.n_embd_head_k = static_cast<int>(head_k);
    out.n_embd_head_v = static_cast<int>(head_v);
    out.full_attention_interval = static_cast<int>(fai);
    out.n_ff_exp = static_cast<int>(n_ff_exp);
    out.n_expert = static_cast<int>(n_expert);
    out.n_expert_used = static_cast<int>(n_used);
    out.n_hc = static_cast<int>(n_hc);
    out.hc_lowrank = static_cast<int>(hc_lr);
    out.ssm_d_conv = static_cast<int>(ssm_conv);
    out.ssm_d_inner = static_cast<int>(ssm_inner);
    out.ssm_d_state = static_cast<int>(ssm_state);
    out.ssm_n_group = static_cast<int>(ssm_grp);
    out.linear_value_heads = static_cast<int>(ssm_inner / ssm_state);
    out.indexer_n_head = static_cast<int>(idx_head);
    out.indexer_head_size = static_cast<int>(idx_dim);
    out.indexer_top_k = static_cast<int>(idx_topk);
    out.ple_ngram_size = static_cast<int>(ple_ng);
    out.ple_heads_per_ngram = static_cast<int>(ple_hpn);
    out.ple_conv_kernel = static_cast<int>(ple_conv);
    out.ple_head_dim = static_cast<int>(ple_hdim);
    out.ple_n_heads = static_cast<int>((ple_ng - 1) * ple_hpn);
    out.rope_dimension_count = static_cast<int>(get_u32_or(gctx, P + "rope.dimension_count", 64));
    out.rope_theta = get_f32_or(gctx, P + "rope.freq_base", 1e7f);
    out.rms_eps = get_f32_or(gctx, P + "attention.layer_norm_rms_epsilon", 1e-6f);

    const std::vector<int32_t> sections = get_i32_array(gctx, P + "rope.dimension_sections");
    if (sections.size() >= 4) {
        out.rope_sections[0] = sections[0];
        out.rope_sections[1] = sections[1];
        out.rope_sections[2] = sections[2];
        out.rope_sections[3] = sections[3];
    }
    out.compress_ratios = get_i32_array(gctx, P + "attention.compress_ratios");
    if (out.compress_ratios.size() < n_layer) {
        return fail("missing or short attention.compress_ratios");
    }
    // Selected attention runs the exact integer cell-id kernel, which covers
    // blocks of 4 tokens (every published Qwen3.8-Flash-Next GGUF).
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (out.compress_ratios[il] > 1 && out.compress_ratios[il] != 4) {
            return fail("layer " + std::to_string(il) + ": attention block ratio " +
                        std::to_string(out.compress_ratios[il]) + " is not supported (only 4)");
        }
    }
    out.ple_layer_ids = get_i32_array(gctx, P + "ple.layers");
    {
        const std::vector<uint64_t> offs = get_u64_array(gctx, P + "ple.head_offsets");
        const std::vector<uint64_t> vsz  = get_u64_array(gctx, P + "ple.head_vocab_sizes");
        out.ple_head_offsets.assign(offs.begin(), offs.end());
        out.ple_head_vocab_sizes.assign(vsz.begin(), vsz.end());
    }
    out.ple_layer_multipliers = get_u64_array(gctx, P + "ple.layer_multipliers");
    out.ple_eos_token_id = static_cast<int32_t>(get_u32_or(gctx, P + "ple.eos_token_id", 0xFFFFFFFFu));
    out.ple_image_token_id = static_cast<int32_t>(get_u32_or(gctx, P + "ple.image_token_id", 0xFFFFFFFFu));
    if (out.ple_head_offsets.size() != static_cast<size_t>(out.ple_n_heads) ||
        out.ple_head_vocab_sizes.size() != static_cast<size_t>(out.ple_n_heads)) {
        return fail("ple head offset/vocab arrays do not match (ngram_size-1)*heads_per_ngram");
    }

    const uint32_t missing_token = 0xFFFFFFFFu;
    const uint32_t eos = get_u32_or(gctx, "tokenizer.ggml.eos_token_id", missing_token);
    const uint32_t eot = get_u32_or(gctx, "tokenizer.ggml.eot_token_id", missing_token);
    out.eos_id = eos == missing_token ? -1 : static_cast<int32_t>(eos);
    out.eos_chat_id = eot == missing_token ? -1 : static_cast<int32_t>(eot);

    out.layers.assign(n_layer, Qwen4ExpLayer{});

    // Resolve a tensor by name across every shard's descriptor context.
    auto tensor = [&](const char * name) {
        for (const ShardSource & shard : shards) {
            ggml_tensor * value = ggml_get_tensor(shard.meta, name);
            if (value) return value;
        }
        return static_cast<ggml_tensor *>(nullptr);
    };
    auto layer_tensor = [&](uint32_t il, const char * suffix) {
        char name[160];
        std::snprintf(name, sizeof(name), "blk.%u.%s", il, suffix);
        return tensor(name);
    };
    auto is_ple_layer = [&](uint32_t il) {
        return std::find(out.ple_layer_ids.begin(), out.ple_layer_ids.end(),
                         static_cast<int32_t>(il)) != out.ple_layer_ids.end();
    };

    out.tok_embd = tensor("token_embd.weight");
    out.output   = tensor("output.weight");
    out.output_hc_norm = tensor("output_hc_norm.weight");
    out.output_hc_down = tensor("output_hc_down.weight");
    out.output_hc_up   = tensor("output_hc_up.weight");
    if (!out.tok_embd || !out.output) {
        return fail("missing token_embd/output tensor");
    }
    if (!out.output_hc_norm || !out.output_hc_down || !out.output_hc_up) {
        return fail("missing output_hc_norm/down/up tensor");
    }
    out.n_vocab = static_cast<int>(out.tok_embd->ne[1]);

    const ShardSource * mtp_shard =
        (!mtp_path.empty() && !shards.empty() && shards.back().path == mtp_path) ? &shards.back() : nullptr;
    auto mtp_tensor = [&](const char * name) -> ggml_tensor * {
        if (mtp_shard) {
            if (ggml_tensor * value = ggml_get_tensor(mtp_shard->meta, name)) return value;
        }
        return tensor(name);
    };
    auto mtp_layer_tensor = [&](uint32_t il, const char * suffix) -> ggml_tensor * {
        char name[160];
        std::snprintf(name, sizeof(name), "blk.%u.%s", il, suffix);
        return mtp_tensor(name);
    };
    const bool has_embedded_mtp = (n_nextn == 1) && (layer_tensor(n_layer, "nextn.eh_proj.weight") != nullptr);
    const bool load_mtp = (mtp_override != "0") && (!mtp_path.empty() || has_embedded_mtp);
    if (load_mtp && mtp_path.empty()) {
        std::fprintf(stderr, "[qwen4exp] MTP: embedded blk.%u\n", n_layer);
    }

    for (uint32_t il = 0; il < n_layer + (load_mtp ? 1u : 0u); ++il) {
        const bool is_mtp = il == n_layer;   // MTP layer (sidecar or embedded): full attention, no PLE
        Qwen4ExpLayer & layer = is_mtp ? out.mtp : out.layers[il];
        layer.is_full_attention = is_mtp || out.compress_ratios[il] > 0;
        layer.is_ple = !is_mtp && is_ple_layer(il);
        auto get_lt = [&](const char * suffix) -> ggml_tensor * {
            return is_mtp ? mtp_layer_tensor(il, suffix) : layer_tensor(il, suffix);
        };

        layer.hc_attn_norm = get_lt("hc_attn_norm.weight");
        layer.hc_attn_up = get_lt("hc_attn_up.weight");
        layer.hc_attn_down_inject = get_lt("hc_attn_down_inject.weight");
        if (!layer.hc_attn_down_inject) {
            layer.hc_attn_down = get_lt("hc_attn_down.weight");
            layer.hc_attn_inject = get_lt("hc_attn_inject.weight");
        }
        layer.hc_ffn_norm = get_lt("hc_ffn_norm.weight");
        layer.hc_ffn_up = get_lt("hc_ffn_up.weight");
        layer.hc_ffn_down_inject = get_lt("hc_ffn_down_inject.weight");
        if (!layer.hc_ffn_down_inject) {
            layer.hc_ffn_down = get_lt("hc_ffn_down.weight");
            layer.hc_ffn_inject = get_lt("hc_ffn_inject.weight");
        }
        const bool hc_attn_ok = layer.hc_attn_down_inject || (layer.hc_attn_down && layer.hc_attn_inject);
        const bool hc_ffn_ok  = layer.hc_ffn_down_inject  || (layer.hc_ffn_down  && layer.hc_ffn_inject);
        if (!layer.hc_attn_norm || !layer.hc_attn_up || !hc_attn_ok ||
            !layer.hc_ffn_norm  || !layer.hc_ffn_up  || !hc_ffn_ok) {
            return fail("layer " + std::to_string(il) + " missing HC tensor");
        }

        if (layer.is_full_attention) {
            layer.wq = get_lt("attn_q.weight");
            layer.wk = get_lt("attn_k.weight");
            layer.wv = get_lt("attn_v.weight");
            layer.wo = get_lt("attn_output.weight");
            layer.q_norm = get_lt("attn_q_norm.weight");
            layer.k_norm = get_lt("attn_k_norm.weight");
            layer.indexer_q_proj = get_lt("indexer.q_proj.weight");
            layer.indexer_k_proj = get_lt("indexer.k_proj.weight");
            layer.indexer_q_norm = get_lt("indexer.q_norm.weight");
            layer.indexer_k_norm = get_lt("indexer.k_norm.weight");
            if (!layer.wq || !layer.wk || !layer.wv || !layer.wo ||
                !layer.q_norm || !layer.k_norm || !layer.indexer_q_proj ||
                !layer.indexer_k_proj || !layer.indexer_q_norm ||
                !layer.indexer_k_norm) {
                return fail("layer " + std::to_string(il) + " missing full-attention/indexer tensor");
            }
        } else {
            layer.attn_qkv_gate = get_lt("attn_qkv_gate.weight");
            if (!layer.attn_qkv_gate) {
                layer.attn_qkv = get_lt("attn_qkv.weight");
                layer.attn_gate = get_lt("attn_gate.weight");
            }
            layer.ssm_conv1d = get_lt("ssm_conv1d.weight");
            layer.ssm_beta_alpha = get_lt("ssm_beta_alpha.weight");
            if (!layer.ssm_beta_alpha) {
                layer.ssm_alpha = get_lt("ssm_alpha.weight");
                layer.ssm_beta = get_lt("ssm_beta.weight");
            }
            layer.ssm_a = get_lt("ssm_a");
            layer.ssm_dt_bias = get_lt("ssm_dt.bias");
            layer.ssm_norm = get_lt("ssm_norm.weight");
            layer.ssm_out = get_lt("ssm_out.weight");
            const bool qkv_ok = layer.attn_qkv_gate || (layer.attn_qkv && layer.attn_gate);
            const bool ab_ok  = layer.ssm_beta_alpha || (layer.ssm_alpha && layer.ssm_beta);
            if (!qkv_ok || !layer.ssm_conv1d || !ab_ok || !layer.ssm_a ||
                !layer.ssm_dt_bias || !layer.ssm_norm || !layer.ssm_out) {
                return fail("layer " + std::to_string(il) + " missing linear-attention tensor");
            }
        }

        if (layer.is_ple) {
            layer.ple_conv1d = get_lt("ple_conv1d.weight");
            layer.ple_key = get_lt("ple_key.weight");
            layer.ple_value = get_lt("ple_value.weight");
            layer.ple_norm_conv = get_lt("ple_norm_conv.weight");
            layer.ple_norm_key = get_lt("ple_norm_key.weight");
            layer.ple_norm_query = get_lt("ple_norm_query.weight");
            if (!layer.ple_conv1d || !layer.ple_key || !layer.ple_value ||
                !layer.ple_norm_conv || !layer.ple_norm_key ||
                !layer.ple_norm_query) {
                return fail("layer " + std::to_string(il) + " missing PLE tensor");
            }
        }

        layer.ffn_gate_inp = get_lt("ffn_gate_inp.weight");
        layer.ffn_gate_exps = get_lt("ffn_gate_exps.weight");
        layer.ffn_up_exps = get_lt("ffn_up_exps.weight");
        layer.ffn_down_exps = get_lt("ffn_down_exps.weight");
        layer.ffn_gate_inp_shexp = get_lt("ffn_gate_inp_shexp.weight");
        layer.ffn_gate_shexp = get_lt("ffn_gate_shexp.weight");
        layer.ffn_up_shexp = get_lt("ffn_up_shexp.weight");
        layer.ffn_down_shexp = get_lt("ffn_down_shexp.weight");
        if (!layer.ffn_gate_inp || !layer.ffn_gate_exps || !layer.ffn_up_exps ||
            !layer.ffn_down_exps || !layer.ffn_gate_inp_shexp ||
            !layer.ffn_gate_shexp || !layer.ffn_up_shexp || !layer.ffn_down_shexp) {
            return fail("layer " + std::to_string(il) + " missing MoE tensor");
        }
    }

    if (load_mtp) {
        out.mtp_enorm     = mtp_layer_tensor(n_layer, "nextn.enorm.weight");
        out.mtp_hnorm     = mtp_layer_tensor(n_layer, "nextn.hnorm.weight");
        out.mtp_eh_proj   = mtp_layer_tensor(n_layer, "nextn.eh_proj.weight");
        // Some converters emit the MTP HC head as the sidecar's own top-level
        // output_hc_* tensors instead of blk.<n>.nextn.hc_head_*. Prefer the
        // scoped name, then look strictly inside the sidecar shard - never the
        // trunk, whose own output head carries identical names.
        auto mtp_head = [&](const char * scoped, const char * flat) -> ggml_tensor * {
            if (ggml_tensor * value = mtp_layer_tensor(n_layer, scoped)) return value;
            if (!mtp_shard) return nullptr;
            return ggml_get_tensor(mtp_shard->meta, flat);
        };
        out.mtp_head_norm = mtp_head("nextn.hc_head_norm.weight", "output_hc_norm.weight");
        out.mtp_head_down = mtp_head("nextn.hc_head_down.weight", "output_hc_down.weight");
        out.mtp_head_up   = mtp_head("nextn.hc_head_up.weight", "output_hc_up.weight");
        const Qwen4ExpLayer * full = nullptr;
        for (const Qwen4ExpLayer & layer : out.layers) if (layer.is_full_attention) { full = &layer; break; }
        const std::string mtp_label = mtp_path.empty() ? "embedded blk." + std::to_string(n_layer) : mtp_path;
        if (!out.mtp_enorm || !out.mtp_hnorm || !out.mtp_eh_proj || !out.mtp_head_norm ||
            !out.mtp_head_down || !out.mtp_head_up || !full ||
            !ggml_are_same_shape(out.mtp.wq, full->wq) || !ggml_are_same_shape(out.mtp.ffn_gate_exps, full->ffn_gate_exps)) {
            return fail("MTP " + mtp_label + " does not match this trunk");
        }
        // Every shape the MTP forward graph (qwen4exp_graph.cpp: mtp_forward_batch) feeds into a
        // matmul/reshape with no further checking, validated once here instead of failing deep in the
        // graph (or worse, silently producing garbage).
        if (!qwen4exp_mtp_shapes_valid({
                    out.mtp_eh_proj->ne[0], out.mtp_eh_proj->ne[1],
                    out.mtp_enorm->ne[0], out.mtp_hnorm->ne[0], out.mtp_head_norm->ne[0],
                    out.mtp_head_down->ne[0], out.mtp_head_down->ne[1],
                    out.mtp_head_up->ne[0], out.mtp_head_up->ne[1]},
                (int64_t) n_embd, (int64_t) n_hc, (int64_t) hc_lr)) {
            return fail("MTP " + mtp_label + " has mismatched projection/head tensor shapes");
        }
    }

    // Allocate exactly the referenced tensors (the shard-2 PLE table is never uploaded).
    std::unordered_set<ggml_tensor *> wanted;
    auto add = [&](ggml_tensor * value) { if (value) wanted.insert(value); };
    add(out.output);
    add(out.output_hc_norm);
    add(out.output_hc_down);
    add(out.output_hc_up);
    for (ggml_tensor * t : {out.mtp_enorm, out.mtp_hnorm, out.mtp_eh_proj, out.mtp_head_norm, out.mtp_head_down, out.mtp_head_up}) add(t);
    for (uint32_t il = 0; il < n_layer + (load_mtp ? 1u : 0u); ++il) {
        Qwen4ExpLayer & layer = il == n_layer ? out.mtp : out.layers[il];
        add(layer.hc_attn_norm); add(layer.hc_attn_down); add(layer.hc_attn_up);
        add(layer.hc_attn_inject); add(layer.hc_attn_down_inject);
        add(layer.hc_ffn_norm); add(layer.hc_ffn_down);
        add(layer.hc_ffn_up); add(layer.hc_ffn_inject); add(layer.hc_ffn_down_inject);
        add(layer.attn_qkv); add(layer.attn_gate); add(layer.attn_qkv_gate);
        add(layer.ssm_conv1d); add(layer.ssm_alpha); add(layer.ssm_beta); add(layer.ssm_beta_alpha);
        add(layer.ssm_a); add(layer.ssm_dt_bias); add(layer.ssm_norm); add(layer.ssm_out);
        add(layer.wq); add(layer.wk); add(layer.wv); add(layer.wo);
        add(layer.q_norm); add(layer.k_norm);
        add(layer.indexer_q_proj); add(layer.indexer_k_proj);
        add(layer.indexer_q_norm); add(layer.indexer_k_norm);
        add(layer.ple_conv1d); add(layer.ple_key); add(layer.ple_value);
        add(layer.ple_norm_conv); add(layer.ple_norm_key); add(layer.ple_norm_query);
        add(layer.ffn_gate_inp);
        add(layer.ffn_gate_exps); add(layer.ffn_up_exps); add(layer.ffn_down_exps);
        add(layer.ffn_gate_inp_shexp); add(layer.ffn_gate_shexp);
        add(layer.ffn_up_shexp); add(layer.ffn_down_shexp);
    }

    ggml_backend_buffer_type_t buffer_type =
        ggml_backend_get_default_buffer_type(backend);
    ggml_backend_buffer_type_t expert_type = out.expert_backend
        ? ggml_backend_get_default_buffer_type(out.expert_backend) : buffer_type;

    out.replica_split = false;
    out.replica_split_pct = 68;
    std::unordered_set<ggml_tensor *> expert_stacks;
    if (out.expert_backend) {
        auto enable_replica_split = [&]() -> bool {
            out.replica_split = true;
            if (const char * sp = std::getenv("LUCE_Q4_SPLIT_PCT")) {
                out.replica_split_pct = std::clamp(std::atoi(sp), 1, 99);
            }
            ggml_init_params rparams{};
            rparams.mem_size = ggml_tensor_overhead() * (size_t) out.n_layer * 3 + 4096;
            rparams.no_alloc = true;
            out.replica_ctx = ggml_init(rparams);
            if (!out.replica_ctx) return fail("failed to create expert replica context");
            for (Qwen4ExpLayer & layer : out.layers) {
                layer.ffn_gate_exps_replica = ggml_dup_tensor(out.replica_ctx, layer.ffn_gate_exps);
                layer.ffn_up_exps_replica   = ggml_dup_tensor(out.replica_ctx, layer.ffn_up_exps);
                layer.ffn_down_exps_replica = ggml_dup_tensor(out.replica_ctx, layer.ffn_down_exps);
                if (!layer.ffn_gate_exps_replica || !layer.ffn_up_exps_replica || !layer.ffn_down_exps_replica) {
                    return fail("failed to duplicate routed expert descriptors for replica split");
                }
                ggml_format_name(layer.ffn_gate_exps_replica, "%s.replica", layer.ffn_gate_exps->name);
                ggml_format_name(layer.ffn_up_exps_replica,   "%s.replica", layer.ffn_up_exps->name);
                ggml_format_name(layer.ffn_down_exps_replica, "%s.replica", layer.ffn_down_exps->name);
            }
            return true;
        };
        auto mark_expert_offload = [&]() {
            for (Qwen4ExpLayer & layer : out.layers) {
                expert_stacks.insert({layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps});
            }
        };

        if (expert_layout == Qwen4ExpExpertLayout::LocalOnly) {
            // Preserve KV-only overflow layout: keep all weights on GPU 0.
        } else if (expert_layout == Qwen4ExpExpertLayout::ReplicaSplit) {
            if (!enable_replica_split()) return false;
        } else if (expert_layout == Qwen4ExpExpertLayout::ExpertOffload) {
            mark_expert_offload();
        } else {
            // When the entire model fits on GPU 0 with headroom for KV cache + graphs, enable
            // LuceLoop-style parallel dual-GPU split: GPU 0 holds 100% of weights (zero-hop T=1 decode)
            // and GPU 1 holds a full replica of routed experts so T>=2 (verify & prefill) runs concurrently
            // on both GPUs. Set LUCE_Q4_REPLICA_SPLIT=0 to force classic expert-offload split.
            const char * rep_env = std::getenv("LUCE_Q4_REPLICA_SPLIT");
            const bool allow_replica = (rep_env == nullptr || std::atoi(rep_env) != 0);
            const bool force_replica = (rep_env != nullptr && std::atoi(rep_env) > 0);
            size_t total_gpu0_bytes = 0;
            for (ggml_tensor * t : wanted) {
                total_gpu0_bytes = align_up(total_gpu0_bytes, ggml_backend_buft_get_alignment(buffer_type));
                total_gpu0_bytes += ggml_backend_buft_get_alloc_size(buffer_type, t);
            }
            size_t gpu0_free = 0, gpu0_total = 0, gpu0_dev_free = 0;
            ggml_backend_cuda_get_device_memory(ggml_backend_cuda_get_device_id(backend), &gpu0_free, &gpu0_total);
            ggml_backend_dev_memory(ggml_backend_get_device(backend), &gpu0_dev_free, &gpu0_total);
            gpu0_free = std::min(gpu0_free, gpu0_dev_free);
            constexpr size_t kReplicaHeadroom = 4ull << 30;
            if (allow_replica && total_gpu0_bytes + kReplicaHeadroom <= gpu0_free) {
                // Check whether GPU 1 also has enough free memory for BOTH the expert replica AND
                // any remote full-attention KV caches needed for multi-user / 256K serving.
                size_t replica_bytes = 0;
                for (const Qwen4ExpLayer & layer : out.layers) {
                    replica_bytes = align_up(replica_bytes, ggml_backend_buft_get_alignment(expert_type));
                    replica_bytes += ggml_backend_buft_get_alloc_size(expert_type, layer.ffn_gate_exps);
                    replica_bytes = align_up(replica_bytes, ggml_backend_buft_get_alignment(expert_type));
                    replica_bytes += ggml_backend_buft_get_alloc_size(expert_type, layer.ffn_up_exps);
                    replica_bytes = align_up(replica_bytes, ggml_backend_buft_get_alignment(expert_type));
                    replica_bytes += ggml_backend_buft_get_alloc_size(expert_type, layer.ffn_down_exps);
                }
                size_t kv_need = 0;
                if (concurrency_hint > 1 && ctx_hint > 0 && out.full_attention_interval > 0) {
                    const size_t n_full = (size_t) (out.n_layer / out.full_attention_interval);
                    const size_t kv_per_tok = n_full * (
                        (size_t) out.n_head_kv *
                            (ggml_row_size(kv_type, out.n_embd_head_k) + ggml_row_size(kv_type, out.n_embd_head_v)) +
                        (size_t) out.indexer_head_size * sizeof(float) * 5 / 4);
                    kv_need = (size_t) concurrency_hint * (size_t) std::min<int>(ctx_hint, 262144) * kv_per_tok;
                }
                size_t exp_free_dev = 0, exp_free_host = 0, exp_total = 0;
                ggml_backend_cuda_get_device_memory(ggml_backend_cuda_get_device_id(out.expert_backend), &exp_free_dev, &exp_total);
                ggml_backend_dev_memory(ggml_backend_get_device(out.expert_backend), &exp_free_host, &exp_total);
                // Credit already-retained expert buffer on GPU 1 so it is not double-counted against free VRAM.
                const size_t kept_bytes = out.kept_expert_buf ? ggml_backend_buffer_get_size(out.kept_expert_buf) : 0;
                const size_t exp_free = std::min(exp_free_dev, exp_free_host) + kept_bytes;
                if (force_replica || replica_bytes + kv_need + kReplicaHeadroom <= exp_free) {
                    if (!enable_replica_split()) return false;
                } else {
                    std::fprintf(stderr,
                        "[qwen4exp] keeping all %.2f GiB weights on GPU 0 (reserving GPU 1 for %.2f GiB remote KV cache; "
                        "replica needs %.2f GiB, GPU 1 free %.2f GiB)\n",
                        total_gpu0_bytes / 1073741824.0, kv_need / 1073741824.0,
                        replica_bytes / 1073741824.0, exp_free / 1073741824.0);
                }
            } else {
                mark_expert_offload();
            }
        }
    }
    std::unordered_map<ggml_tensor *, ggml_tensor *> replica_of;
    if (out.replica_split) {
        replica_of.reserve((size_t) out.n_layer * 3);
        for (const Qwen4ExpLayer & layer : out.layers) {
            replica_of[layer.ffn_gate_exps] = layer.ffn_gate_exps_replica;
            replica_of[layer.ffn_up_exps]   = layer.ffn_up_exps_replica;
            replica_of[layer.ffn_down_exps] = layer.ffn_down_exps_replica;
        }
    }
    std::vector<TensorAllocation> allocations;
    allocations.reserve(wanted.size() + replica_of.size());
    size_t allocation_size = 0, expert_size = 0, resolved_wanted = 0;
    for (size_t s = 0; s < shards.size(); ++s) {
        const int64_t n_tensors = gguf_get_n_tensors(shards[s].gctx);
        for (int64_t tid = 0; tid < n_tensors; ++tid) {
            const char * name = gguf_get_tensor_name(shards[s].gctx, tid);
            ggml_tensor * value = ggml_get_tensor(shards[s].meta, name);
            if (!value || wanted.find(value) == wanted.end()) continue;
            ++resolved_wanted;
            const bool on_expert = expert_stacks.count(value) > 0;
            ggml_backend_buffer_type_t buft = on_expert ? expert_type : buffer_type;
            size_t & size = on_expert ? expert_size : allocation_size;
            size = align_up(size, ggml_backend_buft_get_alignment(buft));
            TensorAllocation allocation;
            allocation.tensor = value;
            allocation.file_offset = gguf_get_data_offset(shards[s].gctx) +
                                     gguf_get_tensor_offset(shards[s].gctx, tid);
            allocation.file_size = gguf_get_tensor_size(shards[s].gctx, tid);
            allocation.buffer_offset = size;
            allocation.shard = s;
            allocation.on_expert = on_expert;
            size += ggml_backend_buft_get_alloc_size(buft, value);
            allocations.push_back(allocation);

            auto rit = replica_of.find(value);
            if (rit != replica_of.end()) {
                expert_size = align_up(expert_size, ggml_backend_buft_get_alignment(expert_type));
                TensorAllocation rep = allocation;
                rep.tensor = rit->second;
                rep.buffer_offset = expert_size;
                rep.on_expert = true;
                expert_size += ggml_backend_buft_get_alloc_size(expert_type, rep.tensor);
                allocations.push_back(rep);
            }
        }
    }
    if (resolved_wanted != wanted.size()) {
        return fail("failed to resolve every trunk tensor in the GGUF table");
    }

    out.ctx = meta_ctx;
    for (size_t s = 1; s < shards.size(); ++s) {
        out.extra_meta_ctxs.push_back(shards[s].meta);
    }
    out.buf = ggml_backend_alloc_buffer(backend, allocation_size);
    if (!out.buf) return fail("weight buffer allocation failed");
    ggml_backend_buffer_set_usage(out.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<Qwen4ExpExpertSpan> expert_spans;   // in increasing offset order
    for (const TensorAllocation & allocation : allocations) {
        if (allocation.on_expert) {
            expert_spans.push_back({allocation.buffer_offset,
                                    ggml_backend_buft_get_alloc_size(expert_type, allocation.tensor)});
        }
    }
    // A reinstate keeps the expert stacks where they are: the same tensors get the same offsets in the same buffers.
    const bool experts_kept = out.kept_expert_buf != nullptr;
    if (experts_kept) {
        const size_t carve = ggml_backend_buffer_get_size(out.kept_expert_buf);
        const size_t host = out.kept_expert_host_buf ? ggml_backend_buffer_get_size(out.kept_expert_host_buf) : 0;
        if (expert_size == 0 || carve + host != expert_size ||
            !qwen4exp_carve_cut_valid(expert_spans, expert_size, carve)) {
            return fail("the kept expert buffers do not match the expert stacks");
        }
        out.expert_buf = out.kept_expert_buf;
        out.expert_host_buf = out.kept_expert_host_buf;
        out.kept_expert_buf = nullptr;
        out.kept_expert_host_buf = nullptr;
    } else if (expert_size > 0) {
        std::string error;
        if (!alloc_expert_buffers(out, expert_spans, expert_size, ple_table_bytes(shards), error)) return fail(error);
    }
    // The stacks from the carve buffer's end on live in the host buffer, at their offsets less the carve's size.
    const size_t expert_cut = out.expert_host_buf ? ggml_backend_buffer_get_size(out.expert_buf) : expert_size;
    for (const TensorAllocation & allocation : allocations) {
        ggml_backend_buffer_t buffer = allocation.on_expert ? out.expert_buf : out.buf;
        size_t offset = allocation.buffer_offset;
        if (allocation.on_expert && offset >= expert_cut) {
            buffer = out.expert_host_buf;
            offset -= expert_cut;
        }
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(buffer));
        if (ggml_backend_tensor_alloc(buffer, allocation.tensor, base + offset) != GGML_STATUS_SUCCESS) {
            return fail("weight tensor allocation failed");
        }
    }

    // Every shard is mapped; each tensor reads its bytes from the shard that
    // owns it, at that shard's data offset.
    std::vector<GgufMmap> mmaps(shards.size());
    for (size_t s = 0; s < shards.size(); ++s) {
        std::string mmap_error;
        if (!mmaps[s].open(shards[s].path, mmap_error)) return fail(mmap_error);
    }

    size_t token_shard = 0;
    int64_t token_tid = -1;
    for (size_t s = 0; s < shards.size(); ++s) {
        token_tid = gguf_find_tensor(shards[s].gctx, "token_embd.weight");
        if (token_tid >= 0) {
            token_shard = s;
            break;
        }
    }
    if (token_tid < 0) return fail("token_embd.weight missing from tensor table");
    const size_t token_relative_offset = gguf_get_tensor_offset(shards[token_shard].gctx, token_tid);
    const size_t token_size = gguf_get_tensor_size(shards[token_shard].gctx, token_tid);
    const size_t token_data_offset = gguf_get_data_offset(shards[token_shard].gctx);
    if (!gguf_tensor_in_file(token_data_offset, token_relative_offset, token_size, mmaps[token_shard].size())) {
        return fail("truncated token_embd.weight");
    }

    const auto t_upload_begin = std::chrono::steady_clock::now();
    std::vector<TensorFileSource> sources(shards.size());
    for (size_t s = 0; s < shards.size(); ++s) {
        sources[s].path = shards[s].path;
        sources[s].mapping = mmaps[s].data();
        sources[s].mapping_size = mmaps[s].size();
        sources[s].expected_identity = mmaps[s].identity();
    }
    std::vector<ShardedTensorSpan> spans;
    spans.reserve(allocations.size() + 1);
    uint64_t total_bytes = 0;
    for (const TensorAllocation & allocation : allocations) {
        const GgufMmap & mmap = mmaps[allocation.shard];
        if (allocation.file_offset + allocation.file_size < allocation.file_offset ||
            allocation.file_offset + allocation.file_size > mmap.size()) {
            return fail("truncated tensor data for " + std::string(allocation.tensor->name));
        }
        if (experts_kept && allocation.on_expert) continue;
        spans.push_back(ShardedTensorSpan{
            allocation.shard,
            allocation.tensor,
            0,
            allocation.file_offset,
            allocation.file_size,
        });
        total_bytes += allocation.file_size;
    }
    // Load CPU token_embd.weight in the same shared sharded reader pass (reused
    // on target-only reinstates when already populated).
    if (out.embedder.tok_embd_owned.size() != token_size) {
        out.embedder.tok_embd_owned.resize(token_size);
        spans.push_back(ShardedTensorSpan{
            token_shard, nullptr, 0,
            token_data_offset + token_relative_offset, token_size,
            out.embedder.tok_embd_owned.data(),
        });
        total_bytes += token_size;
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        std::string load_err;
        if (!load_sharded_tensor_spans(sources, spans, &load_err)) {
            return fail(load_err.empty() ? "weight upload failed" : load_err);
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[qwen4exp] uploaded %.2f GiB in %.2f s (%.2f GB/s)%s\n",
                     total_bytes / 1073741824.0, s, s > 0 ? total_bytes / s / 1e9 : 0.0,
                     experts_kept ? "; the expert stacks stayed on the expert device" : "");
    }
    const auto t_upload_end = std::chrono::steady_clock::now();

    out.embedder.tok_embd_bytes = out.embedder.tok_embd_owned.data();
    out.embedder.tok_embd_type = gguf_get_tensor_type(shards[token_shard].gctx, token_tid);
    out.embedder.n_embd = out.n_embd;
    out.embedder.n_vocab = out.n_vocab;
    out.embedder.row_bytes = token_size / static_cast<size_t>(out.n_vocab);

    if (out.mtp_eh_proj) {
        const auto types = get_i32_array(gctx, "tokenizer.ggml.token_type");
        const int64_t names = gguf_find_key(gctx, "tokenizer.ggml.tokens");
        const int64_t merges = gguf_find_key(gctx, "tokenizer.ggml.merges");
        if (mtp_vocab <= 0 || types.size() != (size_t) out.n_vocab || names < 0 || merges < 0 ||
            gguf_get_kv_type(gctx, names) != GGUF_TYPE_ARRAY || gguf_get_arr_type(gctx, names) != GGUF_TYPE_STRING ||
            gguf_get_arr_n(gctx, names) != (size_t) out.n_vocab ||
            gguf_get_kv_type(gctx, merges) != GGUF_TYPE_ARRAY || gguf_get_arr_type(gctx, merges) != GGUF_TYPE_STRING ||
            gguf_get_arr_n(gctx, merges) == 0) {
            return fail("MTP subset requires BPE tokens, merges and token types");
        }
        std::vector<int32_t> required{out.eos_id, out.eos_chat_id, out.ple_eos_token_id, out.ple_image_token_id};
        for (int id = 0; id < out.n_vocab; ++id) {
            const std::string name = gguf_get_arr_str(gctx, names, id);
            // Normal=1; retain every other type plus explicitly delimited
            // control spellings even if a converter marked them as normal.
            if (types[id] != 1 || (name.size() >= 2 && name.front() == '<' && name.back() == '>')) required.push_back(id);
        }
        for (int64_t key = 0; key < gguf_get_n_kv(gctx); ++key) {
            const std::string name = gguf_get_key(gctx, key);
            if (name.compare(0, 15, "tokenizer.ggml.") == 0 && name.size() >= 9 &&
                name.compare(name.size() - 9, 9, "_token_id") == 0) {
                const auto type = gguf_get_kv_type(gctx, key);
                if (type == GGUF_TYPE_UINT32) required.push_back((int32_t) gguf_get_val_u32(gctx, key));
                if (type == GGUF_TYPE_INT32) required.push_back(gguf_get_val_i32(gctx, key));
            }
        }
        const std::vector<int32_t> vocab_ids = qwen4exp_mtp_vocab_ids(out.n_vocab, mtp_vocab, required);
        const uint8_t * output_bytes = nullptr;
        size_t output_span_size = 0;
        for (const auto & a : allocations) if (a.tensor == out.output) {
            output_bytes = static_cast<const uint8_t *>(mmaps[a.shard].data()) + a.file_offset;
            output_span_size = a.file_size;
        }
        std::string mtp_err;
        if (!build_qwen4exp_mtp_subset(out, backend, mtp_vocab, vocab_ids,
                                       output_bytes, output_span_size, nullptr, mtp_err)) {
            return fail(mtp_err);
        }
    }

    const auto t_mtp_end = std::chrono::steady_clock::now();
    {
        std::unordered_map<const ggml_tensor *, std::pair<const uint8_t *, size_t>> mapped_src;
        mapped_src.reserve(allocations.size());
        for (const TensorAllocation & a : allocations) {
            mapped_src[a.tensor] = {
                static_cast<const uint8_t *>(mmaps[a.shard].data()) + a.file_offset,
                a.file_size,
            };
        }
        std::string derived_err;
        if (!build_qwen4exp_target_derived(out, backend, mapped_src, derived_err)) {
            return fail(derived_err);
        }
    }

    // The PLE lookup table is served lazily from --ple when supplied, else from
    // whichever shard holds it (ISTA-DASLab and Unsloth isolate it in shard 2;
    // bartowski-style splits keep it in shard 1; single-file models in `path`).
    bool has_ple = false;
    std::string ple_path;
    size_t ple_shard = 0;
    uint64_t ple_file_offset = 0;
    int64_t ple_head_dim = 0;
    int64_t ple_n_rows = 0;
    ggml_type ple_type = GGML_TYPE_COUNT;
    size_t ple_file_size = 0;
    if (!out.ple_layer_ids.empty()) {
        std::string reader_error;
        if (!ple_override.empty()) {
            ple_path = ple_override;
            // A 2,048-token prefill gathers ~49k random rows of the n-gram table from disk; with 4 readers the cold
            // preads alone took ~0.8 s of TTFT. 32 keep the NVMe queue full (gather() reads a decode step serially).
            if (!out.ple_reader.open(ple_path, kPleTensor, 32, reader_error)) {
                return fail(reader_error);
            }
            has_ple = true;
        } else {
            int64_t ple_tid = -1;
            for (size_t s = 0; s < shards.size(); ++s) {
                const int64_t tid = gguf_find_tensor(shards[s].gctx, kPleTensor);
                if (tid >= 0) {
                    ple_shard = s;
                    ple_tid = tid;
                    break;
                }
            }
            if (ple_tid < 0) {
                return fail(std::string("missing tensor ") + kPleTensor);
            }
            const ggml_tensor * ple_t = ggml_get_tensor(shards[ple_shard].meta, kPleTensor);
            if (!ple_t) {
                return fail("shard PLE tensor descriptor missing");
            }
            ple_path        = shards[ple_shard].path;
            ple_type        = gguf_get_tensor_type(shards[ple_shard].gctx, ple_tid);
            ple_file_offset = gguf_get_data_offset(shards[ple_shard].gctx) +
                              gguf_get_tensor_offset(shards[ple_shard].gctx, ple_tid);
            ple_head_dim    = ple_t->ne[0];
            ple_n_rows      = ple_t->ne[1];
            ple_file_size   = gguf_get_tensor_size(shards[ple_shard].gctx, ple_tid);
            has_ple         = true;
            // A 2,048-token prefill gathers ~49k random rows of the n-gram table from disk; with 4 readers the cold
            // preads alone took ~0.8 s of TTFT. 32 keep the NVMe queue full (gather() reads a decode step serially).
            if (!out.ple_reader.open_at(ple_path, ple_file_offset, ple_head_dim, ple_n_rows,
                                        ple_type, ple_file_size, 32, reader_error)) {
                return fail(reader_error);
            }
        }
        if (!qwen4exp_validate_ple_table(out.ple_reader.head_dim(), out.ple_reader.n_rows(),
                                         out.ple_head_dim, out.ple_head_offsets,
                                         out.ple_head_vocab_sizes, reader_error)) {
            out.ple_reader.close();
            return fail(reader_error);
        }
        out.ple_source_path = ple_path;
    }

    for (ShardSource & shard : shards) {
        gguf_free(shard.gctx);
        shard.gctx = nullptr;
    }
    gctx = nullptr;
    meta_ctx = nullptr;  // owned by out.ctx / out.extra_meta_ctxs from here on
    {
        const auto t_end = std::chrono::steady_clock::now();
        auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        std::fprintf(stderr, "[qwen4exp] load stages: metadata %.2f, upload %.2f, embeddings+mtp %.2f, "
                     "derived+ple %.2f s\n", secs(t_load_begin, t_upload_begin), secs(t_upload_begin, t_upload_end),
                     secs(t_upload_end, t_mtp_end), secs(t_mtp_end, t_end));
    }

    char summary[512];
    std::snprintf(summary, sizeof(summary),
        "qwen4exp trunk loaded: %d layers (%d linear + %d full), %zu tensors %.2f GiB "
        "from %zu shard(s), experts=%d/%d hc=%d/%d ple_layers=%zu ngram=%d "
        "heads_per_ngram=%d table_rows=%lld eos=%d",
        out.n_layer,
        out.n_layer - out.n_layer / out.full_attention_interval,
        out.n_layer / out.full_attention_interval,
        allocations.size(), (allocation_size + expert_size) / (1024.0 * 1024.0 * 1024.0),
        shards.size(),
        out.n_expert_used, out.n_expert, out.n_hc, out.hc_lowrank,
        out.ple_layer_ids.size(), out.ple_ngram_size, out.ple_heads_per_ngram,
        static_cast<long long>(out.ple_reader.n_rows()), out.eos_id);
    set_last_error(summary);
    std::fprintf(stderr, "[qwen4exp] %s\n", summary);
    if (out.expert_buf) {
        out.kept_target_plan = {};
        out.kept_target_plan.valid = true;
        out.kept_target_plan.model_path = path;
        out.kept_target_plan.mtp_override = mtp_override;
        out.kept_target_plan.ple_override = ple_override;
        out.kept_target_plan.mtp_vocab = mtp_vocab;
        out.kept_target_plan.target_device = target_dev_id;
        out.kept_target_plan.shard_paths = shard_paths;
        out.kept_target_plan.shard_identities.reserve(mmaps.size());
        for (const GgufMmap & mm : mmaps) {
            out.kept_target_plan.shard_identities.push_back(mm.identity());
        }
        out.kept_target_plan.allocation_size = allocation_size;
        out.kept_target_plan.mtp_vocab_ids = out.mtp_vocab_ids;
        out.kept_target_plan.has_ple = has_ple;
        out.kept_target_plan.ple_path = ple_path;
        out.kept_target_plan.ple_shard = ple_shard;
        out.kept_target_plan.ple_file_offset = ple_file_offset;
        out.kept_target_plan.ple_head_dim = ple_head_dim;
        out.kept_target_plan.ple_n_rows = ple_n_rows;
        out.kept_target_plan.ple_type = ple_type;
        out.kept_target_plan.ple_file_size = ple_file_size;
        out.kept_target_plan.target_spans.reserve(allocations.size());
        std::unordered_map<const ggml_tensor *, const TensorAllocation *> alloc_by_tensor;
        alloc_by_tensor.reserve(allocations.size());
        for (const TensorAllocation & a : allocations) {
            alloc_by_tensor[a.tensor] = &a;
            if (a.on_expert) continue;
            out.kept_target_plan.target_spans.push_back(Qwen4ExpKeptSpan{
                a.shard, a.tensor, a.file_offset, a.file_size, a.buffer_offset,
            });
            if (a.tensor == out.output) {
                out.kept_target_plan.output_shard = a.shard;
                out.kept_target_plan.output_file_offset = a.file_offset;
                out.kept_target_plan.output_file_size = a.file_size;
            }
        }
        for (size_t il = 0; il < out.layers.size(); ++il) {
            const Qwen4ExpLayer & L = out.layers[il];
            if (L.is_full_attention || !L.ssm_dt_bias || !L.ssm_a) continue;
            auto it_dt = alloc_by_tensor.find(L.ssm_dt_bias);
            auto it_a  = alloc_by_tensor.find(L.ssm_a);
            if (it_dt != alloc_by_tensor.end() && it_a != alloc_by_tensor.end()) {
                out.kept_target_plan.gate_ba_sources.push_back(Qwen4ExpKeptGateBaSource{
                    il,
                    it_dt->second->shard, it_dt->second->file_offset, it_dt->second->file_size,
                    it_a->second->shard,  it_a->second->file_offset,  it_a->second->file_size,
                });
            }
        }
        if (out.replica_split) {
            std::fprintf(stderr, "[qwen4exp] parallel dual-GPU split (%d/%d%%): %.2f GiB on GPU 0 (all weights), %.2f GiB expert replica on GPU 1\n",
                         out.replica_split_pct, 100 - out.replica_split_pct,
                         allocation_size / 1073741824.0, expert_size / 1073741824.0);
        } else {
            std::fprintf(stderr, "[qwen4exp] split: %.2f GiB on the target device, %.2f GiB of routed experts on the expert device\n",
                         allocation_size / 1073741824.0, expert_size / 1073741824.0);
        }
    }
    return true;
}

void free_qwen4exp_weights(Qwen4ExpWeights & w, bool keep_experts) {
    w.hot.reset();   // first: its copier reads the expert stacks
    if (keep_experts && w.expert_buf && !w.kept_expert_buf && w.kept_target_plan.valid) {
        // Target-only release fast path: free every target GPU allocation while
        // keeping the expert stacks, expert-device derived tensors, lightweight
        // CPU tensor descriptors, PLE reader, and target span layout for fast reinstate.
        if (w.buf) {
            ggml_backend_buffer_free(w.buf);
            w.buf = nullptr;
        }
        if (w.mtp_vocab_buf) ggml_backend_buffer_free(w.mtp_vocab_buf);
        if (w.mtp_vocab_ctx) ggml_free(w.mtp_vocab_ctx);
        w.mtp_vocab_buf = nullptr;
        w.mtp_vocab_ctx = nullptr;
        w.mtp_output = nullptr;
        w.mtp_embd = nullptr;
        w.kept_expert_buf = w.expert_buf;
        w.kept_expert_host_buf = w.expert_host_buf;
        w.expert_buf = nullptr;
        w.expert_host_buf = nullptr;
        free_qwen4exp_derived(w, /*keep_experts=*/true);
        for (const Qwen4ExpKeptSpan & sp : w.kept_target_plan.target_spans) {
            if (sp.tensor) {
                sp.tensor->buffer = nullptr;
                sp.tensor->data = nullptr;
            }
        }
        w.embedder.tok_embd_bytes = w.embedder.tok_embd_owned.empty() ? nullptr : w.embedder.tok_embd_owned.data();
        return;
    }

    w.ple_reader.close();
    if (keep_experts) {
        w.kept_target_plan.valid = false;
        w.kept_target_plan.target_spans.clear();
        w.kept_target_plan.mtp_vocab_ids.clear();
    } else {
        w.kept_target_plan = {};
    }
    if (w.buf) {
        ggml_backend_buffer_free(w.buf);
        w.buf = nullptr;
    }
    if (keep_experts && w.expert_buf && !w.kept_expert_buf) {
        w.kept_expert_buf = w.expert_buf;
        w.kept_expert_host_buf = w.expert_host_buf;
        w.expert_buf = nullptr;
        w.expert_host_buf = nullptr;
    }
    for (ggml_backend_buffer_t * b : {&w.expert_buf, &w.expert_host_buf}) {
        if (*b) ggml_backend_buffer_free(*b);
        *b = nullptr;
    }
    if (!keep_experts) {
        for (ggml_backend_buffer_t * b : {&w.kept_expert_buf, &w.kept_expert_host_buf}) {
            if (*b) ggml_backend_buffer_free(*b);
            *b = nullptr;
        }
    }
    free_qwen4exp_derived(w, keep_experts);
    if (w.replica_ctx) {
        ggml_free(w.replica_ctx);
        w.replica_ctx = nullptr;
    }
    w.replica_split = false;
    for (ggml_context * extra : w.extra_meta_ctxs) {
        if (extra) ggml_free(extra);
    }
    w.extra_meta_ctxs.clear();
    if (w.ctx) {
        ggml_free(w.ctx);
        w.ctx = nullptr;
    }
    if (!keep_experts) w.embedder.tok_embd_owned.clear();   // a release of the target keeps the host copy
    w.embedder.tok_embd_bytes = nullptr;
    w.layers.clear();
    w.tok_embd = nullptr;
    w.output = nullptr;
    w.output_hc_norm = nullptr;
    w.output_hc_down = nullptr;
    w.output_hc_up = nullptr;
    if (w.mtp_vocab_buf) ggml_backend_buffer_free(w.mtp_vocab_buf);
    if (w.mtp_vocab_ctx) ggml_free(w.mtp_vocab_ctx);
    w.mtp_vocab_buf = nullptr;
    w.mtp_vocab_ctx = nullptr;
    reset_qwen4exp_mtp_fields(w);
}

}  // namespace luce::common
