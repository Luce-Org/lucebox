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
#include <stdexcept>
#include <string>
#include <thread>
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
    type_ = gguf_get_tensor_type(gctx, tid);
    const size_t data_offset = gguf_get_data_offset(gctx);
    base_ = data_offset + gguf_get_tensor_offset(gctx, tid);

    const ggml_tensor * t = ggml_get_tensor(meta_ctx, tensor_name);
    if (!t) {
        out_error = "qwen4exp: shard 2 tensor descriptor missing";
        gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }
    head_dim_ = t->ne[0];
    n_rows_   = t->ne[1];

    const ggml_type_traits * traits = ggml_get_type_traits(type_);
    if (!traits || !traits->to_float) {
        out_error = std::string("qwen4exp: no F32 dequantizer for shard-2 type ") +
                    ggml_type_name(type_);
        gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }
    to_float_ = traits->to_float;
    row_size_ = ggml_row_size(type_, head_dim_);

    const size_t expected = static_cast<size_t>(n_rows_) * row_size_;
    const size_t file_size = gguf_get_tensor_size(gctx, tid);
    if (expected != file_size) {
        char message[256];
        std::snprintf(message, sizeof(message),
            "qwen4exp: shard-2 row math mismatch: %lld rows * %zu B = %zu, tensor says %zu",
            static_cast<long long>(n_rows_), row_size_, expected, file_size);
        out_error = message;
        gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }

    n_threads_ = std::max(1, n_threads);

#if defined(_WIN32)
    fd_ = _open(path.c_str(), _O_RDONLY | _O_BINARY);
    if (fd_ < 0) {
        out_error = "qwen4exp: open shard 2 failed on Windows";
        to_float_ = nullptr;
        gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }
    // _lseeki64 + _read cannot be interleaved across threads on one descriptor.
    n_threads_ = 1;
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        out_error = "qwen4exp: open shard 2 failed: " + std::string(std::strerror(errno));
        to_float_ = nullptr;
        gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }
#endif

    gguf_free(gctx);
    if (meta_ctx) ggml_free(meta_ctx);
    return true;
}

bool Qwen4ExpPleReader::gather(const int32_t * rows, int64_t n, float * dst) const {
    if (fd_ < 0 || to_float_ == nullptr || n <= 0) return false;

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
    for (Qwen4ExpLayer & L : w.layers) L.ssm_gate_ba = L.ssm_alpha_beta = nullptr;
    w.qsa_ones = nullptr;
    w.ahead_router.clear();
    w.ahead_ids.clear();
    w.derived.free();
    if (!keep_experts) {
        w.static_ahead_router.clear();
        w.static_ahead_ids.clear();
        w.static_ahead_derived.free();
        w.output_tail = nullptr;
        w.expert_derived.free();
    }
}

// [dt_bias | A] per linear layer, so decode and verify steps hand the raw alpha/beta projections to the recurrence
// (ggml_gated_delta_net_set_raw_gates) instead of running the add, softplus, mul and sigmoid kernels. Without it the
// graph keeps those ops.
static void build_qwen4exp_gate_ba(
        Qwen4ExpWeights & w,
        ggml_backend_t backend,
        const std::unordered_map<const ggml_tensor *, std::pair<const uint8_t *, size_t>> & mapped_src) {
    std::vector<Qwen4ExpLayer *> linear;
    for (Qwen4ExpLayer & L : w.layers) {
        if (L.is_full_attention || !L.ssm_dt_bias || !L.ssm_a) continue;
        const int64_t H = ggml_nelements(L.ssm_dt_bias);
        if (L.ssm_dt_bias->type != GGML_TYPE_F32 || L.ssm_a->type != GGML_TYPE_F32 || ggml_nelements(L.ssm_a) != H ||
            !ggml_is_contiguous(L.ssm_dt_bias) || !ggml_is_contiguous(L.ssm_a)) return;
        linear.push_back(&L);
    }
    if (linear.empty()) return;
    ggml_context * ctx = w.derived.open(linear.size());
    size_t total_floats = 0;
    for (Qwen4ExpLayer * L : linear) {
        L->ssm_gate_ba = ctx ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * ggml_nelements(L->ssm_dt_bias)) : nullptr;
        if (L->ssm_gate_ba) total_floats += 2 * (size_t) ggml_nelements(L->ssm_dt_bias);
    }
    if (!w.derived.commit(backend)) {
        for (Qwen4ExpLayer * L : linear) L->ssm_gate_ba = nullptr;
        return;
    }
    std::vector<float> host_ba(total_floats);
    std::vector<UploadPiece> gate_pieces;
    gate_pieces.reserve(linear.size());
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
    for (Qwen4ExpLayer * L : linear) {
        const size_t H = (size_t) ggml_nelements(L->ssm_dt_bias);
        read_f32(L->ssm_dt_bias, host_ba.data() + pos, H);
        read_f32(L->ssm_a, host_ba.data() + pos + H, H);
        gate_pieces.push_back(UploadPiece{
            L->ssm_gate_ba,
            reinterpret_cast<const uint8_t *>(host_ba.data() + pos),
            0,
            2 * H * sizeof(float),
        });
        pos += 2 * H;
    }
    bool gate_ok = true;
    upload_pieces(gate_pieces, 0, &gate_ok);
    if (!gate_ok) {
        for (Qwen4ExpLayer * L : linear) L->ssm_gate_ba = nullptr;
    }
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

// QSA scores weigh every indexer head by 1.0: one ones tensor serves every layer and row count up to 128, instead of
// building the constant in each graph.
static void build_qwen4exp_qsa_ones(Qwen4ExpWeights & w, ggml_backend_t backend) {
    if (w.indexer_n_head <= 0) return;
    ggml_context * ctx = w.derived.open(1);
    w.qsa_ones = ctx ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.indexer_n_head, 128) : nullptr;
    if (!w.derived.commit(backend)) {
        w.qsa_ones = nullptr;
        return;
    }
    const std::vector<float> ones((size_t) ggml_nelements(w.qsa_ones), 1.0f);
    ggml_backend_tensor_set(w.qsa_ones, ones.data(), 0, ggml_nbytes(w.qsa_ones));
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

static void build_qwen4exp_target_derived(
        Qwen4ExpWeights & out, ggml_backend_t backend,
        const std::unordered_map<const ggml_tensor *, std::pair<const uint8_t *, size_t>> & mapped_src) {
    build_qwen4exp_gate_ba(out, backend, mapped_src);
    build_qwen4exp_alpha_beta(out);
    build_qwen4exp_qsa_ones(out, backend);
}

bool load_qwen4exp_gguf(const std::string & path, ggml_backend_t backend,
                        Qwen4ExpWeights & out, const std::string & mtp_override, int mtp_vocab) {
    const auto t_load_begin = std::chrono::steady_clock::now();
    out.gfx1151 = ggml_backend_cuda_qwen4exp_supported(backend);
    out.qsa = ggml_backend_cuda_qsa_supported(backend);
    // The profile also covers the expert device, so a gfx1151 that holds the experts allocates them in device memory
    // rather than the managed memory ggml gives a large allocation on an integrated GPU. Only the GPU reads those
    // pages, so the kernel sees them as idle and swaps them out; the GPU then faults them back in mid-prompt
    // (R9700 + Strix Halo: a 32K prompt took up to 58 s instead of 17 s, swapping 0.5 GB/s each way).
    const Qwen4ExpCudaScope profile(out.gfx1151 || out.expert_gfx1151);

    // Resolve the shard list (and optional MTP sidecar) upfront so fast
    // reinstate validates both the resolved shard list and every shard's file
    // identity before reusing retained expert stacks or metadata.
    const std::string mtp_path = mtp_override == "0" ? std::string() :
        mtp_override.empty() ? find_qwen4exp_mtp_sidecar(path) : mtp_override;
    std::vector<std::string> shard_paths = discover_shard_paths(path);
    if (!mtp_path.empty()) {
        std::fprintf(stderr, "[qwen4exp] MTP sidecar: %s\n", mtp_path.c_str());
        shard_paths.push_back(mtp_path);
    }

    const int target_dev_id = ggml_backend_cuda_get_device_id(backend);

    // Fast reinstate path: target-only release (`keep_experts=true`) kept the
    // expert stacks, ggml tensor descriptors, PLE reader, CPU token_embd copy,
    // and target span layout. Skip re-parsing all 5 GGUF shards and 248k-token
    // BPE tables when every shard's file identity matches, overlap MTP CPU
    // embedding dequantization with weight upload, and stream MTP tables
    // through PinnedUploadPipeline.
    if (out.kept_expert_buf != nullptr && out.kept_target_plan.valid &&
        out.ctx != nullptr && !out.embedder.tok_embd_owned.empty() &&
        out.kept_target_plan.model_path == path &&
        out.kept_target_plan.mtp_override == mtp_override &&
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

        std::vector<GgufMmap> mmaps(plan.shard_paths.size());
        bool identities_match = true;
        for (size_t s = 0; s < plan.shard_paths.size(); ++s) {
            std::string mmap_error;
            if (!mmaps[s].open(plan.shard_paths[s], mmap_error)) return fail_fast(mmap_error);
            if (mmaps[s].identity() != plan.shard_identities[s]) {
                identities_match = false;
                break;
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
                        for (int attempt = 0; attempt < 20 && !out.buf; ++attempt) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(5));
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
                sources[s].mapping = mmaps[s].data();
                sources[s].mapping_size = mmaps[s].size();
                sources[s].expected_identity = mmaps[s].identity();
            }
            std::vector<ShardedTensorSpan> spans;
            spans.reserve(plan.target_spans.size());
            uint64_t total_bytes = 0;
            for (const Qwen4ExpKeptSpan & sp : plan.target_spans) {
                if (sp.shard >= mmaps.size() ||
                    sp.file_offset + sp.file_size < sp.file_offset ||
                    sp.file_offset + sp.file_size > mmaps[sp.shard].size()) {
                    return fail_fast("truncated tensor data for " + std::string(sp.tensor->name));
                }
                spans.push_back(ShardedTensorSpan{sp.shard, sp.tensor, 0, sp.file_offset, sp.file_size});
                total_bytes += sp.file_size;
            }

            // Overlap pure-RAM MTP F32 embedding dequantization with GPU weight upload.
            std::vector<float> mtp_embeddings;
            std::atomic<bool> mtp_embed_failed{false};
            std::thread mtp_embed_thread;
            struct ThreadJoinGuard {
                std::thread & th;
                ~ThreadJoinGuard() { if (th.joinable()) th.join(); }
            } mtp_guard{mtp_embed_thread};

            const bool have_mtp = out.mtp_eh_proj != nullptr && !plan.mtp_vocab_ids.empty();
            if (have_mtp) {
                const int64_t nv = (int64_t) plan.mtp_vocab_ids.size();
                const size_t rb = out.output ? ggml_row_size(out.output->type, out.n_embd) : 0;
                if (!out.output || out.output->ne[0] != out.n_embd || out.output->ne[1] < out.n_vocab ||
                    plan.output_shard >= mmaps.size() ||
                    plan.output_file_offset + plan.output_file_size < plan.output_file_offset ||
                    plan.output_file_offset + plan.output_file_size > mmaps[plan.output_shard].size()) {
                    return fail_fast("MTP subset output source invalid");
                }
                for (int32_t id : plan.mtp_vocab_ids) {
                    if (id < 0 || id >= out.output->ne[1] ||
                        (size_t) (id + 1) * rb > plan.output_file_size) {
                        return fail_fast("MTP subset token id out of output.weight range");
                    }
                }
                try {
                    mtp_embeddings.resize((size_t) nv * (size_t) out.n_embd);
                } catch (...) {
                    return fail_fast("MTP subset embedding buffer allocation failed");
                }
                out.embedder.tok_embd_bytes = out.embedder.tok_embd_owned.data();
                try {
                    mtp_embed_thread = std::thread([&, nv]() {
                        try {
                            std::atomic<int64_t> next_batch{0};
                            const int n = std::clamp((int) std::thread::hardware_concurrency() / 2, 1, 16);
                            PinnedUploadPipeline::instance().run_workers(n, [&](int) {
                                for (int64_t begin; (begin = next_batch.fetch_add(256)) < nv;) {
                                    const int count = (int) std::min<int64_t>(256, nv - begin);
                                    if (!out.embedder.embed(plan.mtp_vocab_ids.data() + begin, count,
                                                            mtp_embeddings.data() + (size_t) begin * (size_t) out.n_embd)) {
                                        mtp_embed_failed.store(true, std::memory_order_relaxed);
                                    }
                                }
                            });
                        } catch (...) {
                            mtp_embed_failed.store(true, std::memory_order_relaxed);
                        }
                    });
                } catch (...) {
                    return fail_fast("failed to launch MTP embedding worker");
                }
            }

            std::string load_err;
            const bool load_ok = load_sharded_tensor_spans(sources, spans, &load_err);
            if (mtp_embed_thread.joinable()) mtp_embed_thread.join();
            if (!load_ok) return fail_fast(load_err.empty() ? "weight upload failed" : load_err);

            const auto t_upload_end = std::chrono::steady_clock::now();
            {
                const double s = std::chrono::duration<double>(t_upload_end - t_upload_begin).count();
                std::fprintf(stderr, "[qwen4exp] uploaded %.2f GiB in %.2f s (%.2f GB/s); the expert stacks stayed on the expert device\n",
                             total_bytes / 1073741824.0, s, s > 0 ? total_bytes / s / 1e9 : 0.0);
            }

            out.embedder.tok_embd_bytes = out.embedder.tok_embd_owned.data();
            if (have_mtp) {
                if (mtp_embed_failed.load()) return fail_fast("MTP subset embedding gather failed");
                const uint8_t * output_bytes =
                    static_cast<const uint8_t *>(mmaps[plan.output_shard].data()) + plan.output_file_offset;
                std::string mtp_err;
                if (!build_qwen4exp_mtp_subset(out, backend, mtp_vocab, plan.mtp_vocab_ids,
                                               output_bytes, plan.output_file_size, &mtp_embeddings, mtp_err)) {
                    return fail_fast(mtp_err);
                }
            }

            const auto t_mtp_end = std::chrono::steady_clock::now();
            {
                std::unordered_map<const ggml_tensor *, std::pair<const uint8_t *, size_t>> mapped_src;
                mapped_src.reserve(plan.target_spans.size());
                for (const Qwen4ExpKeptSpan & sp : plan.target_spans) {
                    mapped_src[sp.tensor] = {
                        static_cast<const uint8_t *>(mmaps[sp.shard].data()) + sp.file_offset,
                        sp.file_size,
                    };
                }
                build_qwen4exp_target_derived(out, backend, mapped_src);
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
    const uint32_t n_layer  = get_u32_or(gctx, P + "block_count", 0);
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

    for (uint32_t il = 0; il < n_layer + (mtp_path.empty() ? 0u : 1u); ++il) {
        const bool is_mtp = il == n_layer;   // the sidecar's layer: full attention, no PLE
        Qwen4ExpLayer & layer = is_mtp ? out.mtp : out.layers[il];
        layer.is_full_attention = is_mtp || out.compress_ratios[il] > 0;
        layer.is_ple = !is_mtp && is_ple_layer(il);

        layer.hc_attn_norm = layer_tensor(il, "hc_attn_norm.weight");
        layer.hc_attn_down = layer_tensor(il, "hc_attn_down.weight");
        layer.hc_attn_up = layer_tensor(il, "hc_attn_up.weight");
        layer.hc_attn_inject = layer_tensor(il, "hc_attn_inject.weight");
        layer.hc_ffn_norm = layer_tensor(il, "hc_ffn_norm.weight");
        layer.hc_ffn_down = layer_tensor(il, "hc_ffn_down.weight");
        layer.hc_ffn_up = layer_tensor(il, "hc_ffn_up.weight");
        layer.hc_ffn_inject = layer_tensor(il, "hc_ffn_inject.weight");
        if (!layer.hc_attn_norm || !layer.hc_attn_down ||
            !layer.hc_attn_up || !layer.hc_attn_inject || !layer.hc_ffn_norm ||
            !layer.hc_ffn_down || !layer.hc_ffn_up || !layer.hc_ffn_inject) {
            return fail("layer " + std::to_string(il) + " missing HC tensor");
        }

        if (layer.is_full_attention) {
            layer.wq = layer_tensor(il, "attn_q.weight");
            layer.wk = layer_tensor(il, "attn_k.weight");
            layer.wv = layer_tensor(il, "attn_v.weight");
            layer.wo = layer_tensor(il, "attn_output.weight");
            layer.q_norm = layer_tensor(il, "attn_q_norm.weight");
            layer.k_norm = layer_tensor(il, "attn_k_norm.weight");
            layer.indexer_q_proj = layer_tensor(il, "indexer.q_proj.weight");
            layer.indexer_k_proj = layer_tensor(il, "indexer.k_proj.weight");
            layer.indexer_q_norm = layer_tensor(il, "indexer.q_norm.weight");
            layer.indexer_k_norm = layer_tensor(il, "indexer.k_norm.weight");
            if (!layer.wq || !layer.wk || !layer.wv || !layer.wo ||
                !layer.q_norm || !layer.k_norm || !layer.indexer_q_proj ||
                !layer.indexer_k_proj || !layer.indexer_q_norm ||
                !layer.indexer_k_norm) {
                return fail("layer " + std::to_string(il) + " missing full-attention/indexer tensor");
            }
        } else {
            layer.attn_qkv = layer_tensor(il, "attn_qkv.weight");
            layer.attn_gate = layer_tensor(il, "attn_gate.weight");
            layer.ssm_conv1d = layer_tensor(il, "ssm_conv1d.weight");
            layer.ssm_alpha = layer_tensor(il, "ssm_alpha.weight");
            layer.ssm_beta = layer_tensor(il, "ssm_beta.weight");
            layer.ssm_a = layer_tensor(il, "ssm_a");
            layer.ssm_dt_bias = layer_tensor(il, "ssm_dt.bias");
            layer.ssm_norm = layer_tensor(il, "ssm_norm.weight");
            layer.ssm_out = layer_tensor(il, "ssm_out.weight");
            if (!layer.attn_qkv || !layer.attn_gate || !layer.ssm_conv1d ||
                !layer.ssm_alpha || !layer.ssm_beta || !layer.ssm_a ||
                !layer.ssm_dt_bias || !layer.ssm_norm || !layer.ssm_out) {
                return fail("layer " + std::to_string(il) + " missing linear-attention tensor");
            }
        }

        if (layer.is_ple) {
            layer.ple_conv1d = layer_tensor(il, "ple_conv1d.weight");
            layer.ple_key = layer_tensor(il, "ple_key.weight");
            layer.ple_value = layer_tensor(il, "ple_value.weight");
            layer.ple_norm_conv = layer_tensor(il, "ple_norm_conv.weight");
            layer.ple_norm_key = layer_tensor(il, "ple_norm_key.weight");
            layer.ple_norm_query = layer_tensor(il, "ple_norm_query.weight");
            if (!layer.ple_conv1d || !layer.ple_key || !layer.ple_value ||
                !layer.ple_norm_conv || !layer.ple_norm_key ||
                !layer.ple_norm_query) {
                return fail("layer " + std::to_string(il) + " missing PLE tensor");
            }
        }

        layer.ffn_gate_inp = layer_tensor(il, "ffn_gate_inp.weight");
        layer.ffn_gate_exps = layer_tensor(il, "ffn_gate_exps.weight");
        layer.ffn_up_exps = layer_tensor(il, "ffn_up_exps.weight");
        layer.ffn_down_exps = layer_tensor(il, "ffn_down_exps.weight");
        layer.ffn_gate_inp_shexp = layer_tensor(il, "ffn_gate_inp_shexp.weight");
        layer.ffn_gate_shexp = layer_tensor(il, "ffn_gate_shexp.weight");
        layer.ffn_up_shexp = layer_tensor(il, "ffn_up_shexp.weight");
        layer.ffn_down_shexp = layer_tensor(il, "ffn_down_shexp.weight");
        if (!layer.ffn_gate_inp || !layer.ffn_gate_exps || !layer.ffn_up_exps ||
            !layer.ffn_down_exps || !layer.ffn_gate_inp_shexp ||
            !layer.ffn_gate_shexp || !layer.ffn_up_shexp || !layer.ffn_down_shexp) {
            return fail("layer " + std::to_string(il) + " missing MoE tensor");
        }
    }

    if (!mtp_path.empty()) {
        out.mtp_enorm     = layer_tensor(n_layer, "nextn.enorm.weight");
        out.mtp_hnorm     = layer_tensor(n_layer, "nextn.hnorm.weight");
        out.mtp_eh_proj   = layer_tensor(n_layer, "nextn.eh_proj.weight");
        // Some converters emit the MTP HC head as the sidecar's own top-level
        // output_hc_* tensors instead of blk.<n>.nextn.hc_head_*. Prefer the
        // scoped name, then look strictly inside the sidecar shard - never the
        // trunk, whose own output head carries identical names.
        const ShardSource * mtp_shard =
            (!shards.empty() && shards.back().path == mtp_path) ? &shards.back() : nullptr;
        auto mtp_head = [&](const char * scoped, const char * flat) -> ggml_tensor * {
            if (ggml_tensor * value = layer_tensor(n_layer, scoped)) return value;
            if (!mtp_shard) return nullptr;
            return ggml_get_tensor(mtp_shard->meta, flat);
        };
        out.mtp_head_norm = mtp_head("nextn.hc_head_norm.weight", "output_hc_norm.weight");
        out.mtp_head_down = mtp_head("nextn.hc_head_down.weight", "output_hc_down.weight");
        out.mtp_head_up   = mtp_head("nextn.hc_head_up.weight", "output_hc_up.weight");
        const Qwen4ExpLayer * full = nullptr;
        for (const Qwen4ExpLayer & layer : out.layers) if (layer.is_full_attention) { full = &layer; break; }
        if (!out.mtp_enorm || !out.mtp_hnorm || !out.mtp_eh_proj || !out.mtp_head_norm ||
            !out.mtp_head_down || !out.mtp_head_up || !full ||
            !ggml_are_same_shape(out.mtp.wq, full->wq) || !ggml_are_same_shape(out.mtp.ffn_gate_exps, full->ffn_gate_exps)) {
            return fail("MTP sidecar " + mtp_path + " does not match this trunk");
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
            return fail("MTP sidecar " + mtp_path + " has mismatched projection/head tensor shapes");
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
    for (uint32_t il = 0; il < n_layer + (mtp_path.empty() ? 0u : 1u); ++il) {
        Qwen4ExpLayer & layer = il == n_layer ? out.mtp : out.layers[il];
        add(layer.hc_attn_norm); add(layer.hc_attn_down); add(layer.hc_attn_up);
        add(layer.hc_attn_inject); add(layer.hc_ffn_norm); add(layer.hc_ffn_down);
        add(layer.hc_ffn_up); add(layer.hc_ffn_inject);
        add(layer.attn_qkv); add(layer.attn_gate);
        add(layer.ssm_conv1d); add(layer.ssm_alpha); add(layer.ssm_beta);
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

    std::unordered_set<ggml_tensor *> expert_stacks;
    if (out.expert_backend) {
        for (Qwen4ExpLayer & layer : out.layers) {
            expert_stacks.insert({layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps});
        }
    }
    ggml_backend_buffer_type_t buffer_type =
        ggml_backend_get_default_buffer_type(backend);
    ggml_backend_buffer_type_t expert_type = out.expert_backend
        ? ggml_backend_get_default_buffer_type(out.expert_backend) : buffer_type;
    std::vector<TensorAllocation> allocations;
    allocations.reserve(wanted.size());
    size_t allocation_size = 0, expert_size = 0;
    for (size_t s = 0; s < shards.size(); ++s) {
        const int64_t n_tensors = gguf_get_n_tensors(shards[s].gctx);
        for (int64_t tid = 0; tid < n_tensors; ++tid) {
            const char * name = gguf_get_tensor_name(shards[s].gctx, tid);
            ggml_tensor * value = ggml_get_tensor(shards[s].meta, name);
            if (!value || wanted.find(value) == wanted.end()) continue;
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
        }
    }
    if (allocations.size() != wanted.size()) {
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
        build_qwen4exp_target_derived(out, backend, mapped_src);
    }

    // The PLE lookup table is served lazily from whichever shard holds it
    // (ISTA-DASLab isolates it in a separate shard; bartowski-style splits keep
    // it in shard 1; single-file models trivially have it in `path`).
    if (!out.ple_layer_ids.empty()) {
        std::string ple_path;
        for (const ShardSource & shard : shards) {
            if (gguf_find_tensor(shard.gctx, kPleTensor) >= 0) {
                ple_path = shard.path;
                break;
            }
        }
        if (ple_path.empty()) {
            ple_path = shards.front().path;
        }
        std::string reader_error;
        // A 2,048-token prefill gathers ~49k random rows of the n-gram table from disk; with 4 readers the cold
        // preads alone took ~0.8 s of TTFT. 32 keep the NVMe queue full (gather() reads a decode step serially).
        if (!out.ple_reader.open(ple_path, kPleTensor, 32, reader_error)) {
            return fail(reader_error);
        }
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
        out.kept_target_plan.mtp_vocab = mtp_vocab;
        out.kept_target_plan.target_device = target_dev_id;
        out.kept_target_plan.shard_paths = shard_paths;
        out.kept_target_plan.shard_identities.reserve(mmaps.size());
        for (const GgufMmap & mm : mmaps) {
            out.kept_target_plan.shard_identities.push_back(mm.identity());
        }
        out.kept_target_plan.allocation_size = allocation_size;
        out.kept_target_plan.mtp_vocab_ids = out.mtp_vocab_ids;
        out.kept_target_plan.target_spans.reserve(allocations.size());
        for (const TensorAllocation & a : allocations) {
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
        std::fprintf(stderr, "[qwen4exp] split: %.2f GiB on the target device, %.2f GiB of routed experts on the expert device\n",
                     allocation_size / 1073741824.0, expert_size / 1073741824.0);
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
