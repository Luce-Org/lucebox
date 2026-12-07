// TensorFileReader: spans larger than one read, unaligned file offsets and
// writes at an offset inside a tensor land byte for byte, through the page
// cache and with direct reads, and whole into a tensor-parallel (meta)
// buffer; a span outside the file or its tensor is refused.

#include "CppUnitTestFramework.hpp"
#include "../../src/common/gguf_mmap.h"
#include "../../src/common/parallel_upload.h"
#include "../../src/common/tensor_file_reader.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace luce::common;

namespace {
struct TensorFileReaderFixture {};

// Offset-sensitive non-repeating byte pattern so a misplaced 4 KiB page or
// 16 MiB slab within a file cannot evade verification.
uint8_t pattern(size_t i) {
    return (uint8_t) (((i * 131u) ^ ((i >> 8) * 17u) ^ ((i >> 16) * 29u) ^ ((i >> 24) * 53u)) + 7u);
}

std::string unique_temp_tag() {
    static std::atomic<uint64_t> serial{0};
    const auto ticks = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
    return std::to_string(ticks) + "_" + std::to_string(serial.fetch_add(1, std::memory_order_relaxed));
}

// A temporary file of `size` pattern bytes, removed with the object.
struct PatternFile {
    std::string path;
    bool ok = false;
    explicit PatternFile(size_t size) {
        path = (std::filesystem::temp_directory_path() /
                ("tensor_file_reader_" + unique_temp_tag())).string();
        std::vector<uint8_t> bytes(size);
        for (size_t i = 0; i < size; ++i) bytes[i] = pattern(i);
        FILE * f = std::fopen(path.c_str(), "wb");
        if (f) {
            ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
            ok = std::fclose(f) == 0 && ok;
        }
    }
    ~PatternFile() { std::remove(path.c_str()); }
};

using BackendPtr = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using ContextPtr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using BufferPtr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

// Loads a multi-piece span from an unaligned offset and a span at a tensor
// offset with `mode`; empty when every byte landed, else what went wrong.
std::string spans_land(TensorFileReader::Mode mode) {
    const size_t big = ((size_t) 40 << 20) + 123;  // more than one 32 MiB read
    PatternFile file(big + 8192);
    if (!file.ok) return "could not write the temporary file";
    BackendPtr backend(ggml_backend_cpu_init(), ggml_backend_free);
    ContextPtr ctx(ggml_init({1u << 16, nullptr, true}), ggml_free);
    if (!backend || !ctx) return "no CPU backend";
    ggml_tensor * a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, (int64_t) big);
    ggml_tensor * b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 4096);
    BufferPtr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
    if (!buf) return "no tensor buffer";
    ggml_backend_buffer_clear(buf.get(), 0);

    TensorFileReader reader;
    std::string err;
    if (!reader.open(file.path, &err, mode)) {
        // A file system without direct reads (tmpfs): nothing to exercise.
        if (mode == TensorFileReader::Mode::Direct) return "skip: " + err;
        return "open: " + err;
    }
    if (mode == TensorFileReader::Mode::Direct && !reader.direct()) return "direct mode opened buffered";
    // `a` from file offset 5 (unaligned); 1000 bytes of `b` at tensor offset
    // 100 from file offset 4097.
    if (!reader.load({{a, 0, 5, big}, {b, 100, 4097, 1000}}, &err)) return "load: " + err;

    std::vector<uint8_t> got(big);
    ggml_backend_tensor_get(a, got.data(), 0, big);
    for (size_t i = 0; i < big; ++i) {
        if (got[i] != pattern(5 + i)) return "tensor a differs at byte " + std::to_string(i);
    }
    std::vector<uint8_t> got_b(4096);
    ggml_backend_tensor_get(b, got_b.data(), 0, got_b.size());
    for (size_t i = 0; i < got_b.size(); ++i) {
        const uint8_t want = i >= 100 && i < 1100 ? pattern(4097 + i - 100) : 0;
        if (got_b[i] != want) return "tensor b differs at byte " + std::to_string(i);
    }
    return "";
}
}  // namespace

TEST_CASE(TensorFileReaderFixture, spans_land_byte_for_byte_buffered) {
    const std::string err = spans_land(TensorFileReader::Mode::Buffered);
    CHECK(err.empty());
    if (!err.empty()) std::fprintf(stderr, "%s\n", err.c_str());
}

// Direct reads where the file system has them (a forced direct open fails
// elsewhere): whole aligned blocks around unaligned spans.
TEST_CASE(TensorFileReaderFixture, spans_land_byte_for_byte_direct) {
    const std::string err = spans_land(TensorFileReader::Mode::Direct);
    if (err.rfind("skip: ", 0) == 0) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return;
    }
    CHECK(err.empty());
    if (!err.empty()) std::fprintf(stderr, "%s\n", err.c_str());
}

static ggml_backend_meta_split_state mirrored_split_state(const ggml_tensor *, void *) {
    return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, 1, {1}};
}

// A meta (tensor-parallel) buffer takes a tensor only whole: a span larger
// than one read still lands in one write, byte for byte.
TEST_CASE(TensorFileReaderFixture, meta_buffer_spans_land_whole) {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    REQUIRE(cpu != nullptr);
    ggml_backend_dev_t meta = ggml_backend_meta_device(&cpu, 1, mirrored_split_state, nullptr);
    if (!meta) {
        std::fprintf(stderr, "skip: no meta device over the CPU\n");
        return;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(meta);
    REQUIRE(buft != nullptr && ggml_backend_buft_is_meta(buft));

    const size_t big = ((size_t) 40 << 20) + 64;  // more than one 32 MiB read
    PatternFile file(big + 4096);
    REQUIRE(file.ok);
    ContextPtr ctx(ggml_init({1u << 16, nullptr, true}), ggml_free);
    REQUIRE(ctx != nullptr);
    ggml_tensor * t  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, (int64_t) big);
    ggml_tensor * t2 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 4096);
    BufferPtr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft), ggml_backend_buffer_free);
    REQUIRE(buf != nullptr);

    TensorFileReader reader;
    std::string err;
    REQUIRE(reader.open(file.path, &err, TensorFileReader::Mode::Buffered));
    // Multiple distinct meta tensors share one placeholder data pointer and must both load cleanly.
    CHECK(reader.load({{t, 0, 7, big}, {t2, 0, 123, 4096}}, &err));
    // Duplicate whole-write spans on the same backing meta tensor must be rejected.
    CHECK(!reader.load({{t2, 0, 0, 4096}, {t2, 0, 64, 4096}}, &err));
    std::vector<uint8_t> got(big);
    ggml_backend_tensor_get(t, got.data(), 0, big);
    size_t bad = big;
    for (size_t i = 0; i < big && bad == big; ++i) {
        if (got[i] != pattern(7 + i)) bad = i;
    }
    CHECK(bad == big);
    if (bad != big) std::fprintf(stderr, "meta tensor differs at byte %zu\n", bad);
    std::vector<uint8_t> got2(4096);
    ggml_backend_tensor_get(t2, got2.data(), 0, 4096);
    for (size_t i = 0; i < 4096; ++i) {
        REQUIRE(got2[i] == pattern(123 + i));
    }
}

TEST_CASE(TensorFileReaderFixture, refuses_spans_out_of_range) {
    PatternFile file(4096);
    REQUIRE(file.ok);
    BackendPtr backend(ggml_backend_cpu_init(), ggml_backend_free);
    ContextPtr ctx(ggml_init({1u << 16, nullptr, true}), ggml_free);
    REQUIRE(backend && ctx);
    ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 256);
    BufferPtr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
    REQUIRE(buf != nullptr);

    TensorFileReader reader;
    REQUIRE(reader.open(file.path));
    std::string err;
    CHECK(!reader.load({{t, 0, 4000, 200}}, &err));  // past the end of the file
    CHECK(!reader.load({{t, 100, 0, 200}}, &err));   // past the end of the tensor
    CHECK(reader.load({{t, 56, 0, 200}}, &err));
}

// Coalesced adjacent spans, small gaps (<= 256 KiB), large gaps (> 256 KiB),
// unsorted offsets, overlapping source bytes, and many tiny (< 1 MiB) spans
// all land byte-for-byte without clobbering neighboring tensor bytes.
TEST_CASE(TensorFileReaderFixture, coalesced_and_scattered_spans_land_exact) {
    const size_t file_size = (size_t) 24 << 20;
    PatternFile file(file_size);
    REQUIRE(file.ok);

    BackendPtr backend(ggml_backend_cpu_init(), ggml_backend_free);
    ContextPtr ctx(ggml_init({1u << 20, nullptr, true}), ggml_free);
    REQUIRE(backend && ctx);

    struct Spec {
        ggml_tensor * t;
        size_t tensor_off;
        uint64_t file_off;
        size_t size;
        size_t total;
    };
    std::vector<Spec> specs;
    auto add = [&](size_t total, size_t toff, uint64_t foff, size_t sz) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, (int64_t) total);
        specs.push_back({t, toff, foff, sz, total});
    };

    // Oversized (> 16 MiB) unaligned span.
    add(((size_t) 18 << 20) + 77, 0, 13, ((size_t) 18 << 20) + 77);
    // Adjacent + small-gap spans (coalesced into one read batch).
    uint64_t off = (size_t) 19 << 20;
    for (int i = 0; i < 64; ++i) {
        const size_t sz = (size_t) (4096 + (i % 7) * 513);
        add(sz + 64, 32, off, sz);
        off += sz + ((i % 4 == 0) ? 0u : (i % 4 == 1) ? 32u : 16384u);
    }
    // Disjoint span past a > 512 KiB gap.
    off += 1024 * 1024;
    add(65536, 0, off, 65536);
    // Overlapping source range copied into a second tensor (tied-weight / ssm_gate_ba pattern).
    add(65536, 0, off, 65536);

    BufferPtr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
    REQUIRE(buf != nullptr);
    ggml_backend_buffer_clear(buf.get(), 0x5A);

    // Feed spans in reverse order to exercise sorting + coalescing.
    std::vector<TensorFileSpan> spans;
    spans.reserve(specs.size());
    for (auto it = specs.rbegin(); it != specs.rend(); ++it) {
        spans.push_back({it->t, it->tensor_off, it->file_off, it->size});
    }

    TensorFileReader reader;
    std::string err;
    REQUIRE(reader.open(file.path, &err, TensorFileReader::Mode::Buffered));
    REQUIRE(reader.load(spans, &err));

    std::vector<uint8_t> got;
    for (const Spec & s : specs) {
        got.resize(s.total);
        ggml_backend_tensor_get(s.t, got.data(), 0, s.total);
        for (size_t i = 0; i < s.total; ++i) {
            const uint8_t want = (i >= s.tensor_off && i < s.tensor_off + s.size)
                ? pattern((size_t) (s.file_off + (i - s.tensor_off)))
                : (uint8_t) 0x5A;
            if (got[i] != want) {
                std::fprintf(stderr, "mismatch at byte %zu (file_off=%llu)\n",
                             i, (unsigned long long) s.file_off);
                REQUIRE(got[i] == want);
            }
        }
    }
}

// Exercises PinnedUploadPipeline on a real CUDA/HIP discrete GPU:
// 1. O_DIRECT straight into mmap + MADV_DONTFORK + cudaHostRegister pinned slabs
//    (verifying reads_bypassed_cache() == true, i.e., no VM_PFNMAP -EFAULT),
// 2. load_tensor_spans() per-destination cachestat / buffered / O_DIRECT path,
// 3. upload_pieces() pipelined H2D path with mixed oversized + <1 MiB spans.
TEST_CASE(TensorFileReaderFixture, discrete_gpu_direct_and_warm_pipelined) {
    if (ggml_backend_cuda_get_device_count() <= 0) {
        std::fprintf(stderr, "skip: no CUDA/HIP device\n");
        return;
    }
    BackendPtr backend(ggml_backend_cuda_init(0), ggml_backend_free);
    if (!backend) {
        std::fprintf(stderr, "skip: ggml_backend_cuda_init(0) failed\n");
        return;
    }

    const size_t file_size = (size_t) 36 << 20;
    PatternFile file(file_size);
    REQUIRE(file.ok);

    ContextPtr ctx(ggml_init({1u << 20, nullptr, true}), ggml_free);
    REQUIRE(ctx != nullptr);

    struct Spec {
        ggml_tensor * t;
        uint64_t file_off;
        size_t size;
    };
    std::vector<Spec> specs;
    auto add = [&](uint64_t foff, size_t sz) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, (int64_t) sz);
        specs.push_back({t, foff, sz});
    };

    // Oversized (> 16 MiB) unaligned tensor.
    add(37, ((size_t) 20 << 20) + 19);
    // 48 small/medium scattered tensors (< 1 MiB norms + hot-expert-sized slices).
    uint64_t off = (size_t) 21 << 20;
    for (int i = 0; i < 48; ++i) {
        const size_t sz = (i % 5 == 0) ? 4096u : (i % 5 == 1) ? 32768u : 196608u;
        add(off, sz);
        off += sz + ((i % 3 == 0) ? 32u : (i % 3 == 1) ? 65536u : 524288u);
        if (off + 262144u >= file_size) break;
    }

    BufferPtr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
    REQUIRE(buf != nullptr);

    int dev = -1;
    bool is_managed = true;
    CHECK(ggml_backend_cuda_buffer_inspect(buf.get(), &dev, &is_managed));
    CHECK(dev == 0);
    std::string pipe_err;
    if (is_managed || !PinnedUploadPipeline::instance().available(dev, &pipe_err)) {
        std::fprintf(stderr, "skip: pinned GPU pipeline inactive (is_managed=%d, err=%s)\n",
                     (int) is_managed, pipe_err.c_str());
        return;
    }

    std::vector<TensorFileSpan> spans;
    spans.reserve(specs.size());
    for (auto it = specs.rbegin(); it != specs.rend(); ++it) {
        spans.push_back({it->t, 0, it->file_off, it->size});
    }

    auto verify_all = [&](const char * label) {
        std::vector<uint8_t> got;
        for (const Spec & s : specs) {
            got.resize(s.size);
            ggml_backend_tensor_get(s.t, got.data(), 0, s.size);
            for (size_t i = 0; i < s.size; ++i) {
                if (got[i] != pattern((size_t) (s.file_off + i))) {
                    std::fprintf(stderr, "%s: mismatch at byte %zu (file_off=%llu)\n",
                                 label, i, (unsigned long long) s.file_off);
                    REQUIRE(got[i] == pattern((size_t) (s.file_off + i)));
                }
            }
        }
    };

    // 1. Strict O_DIRECT into registered pinned slabs (when FS supports O_DIRECT).
    {
        ggml_backend_buffer_clear(buf.get(), 0);
        TensorFileReader reader;
        std::string err;
        if (reader.open(file.path, &err, TensorFileReader::Mode::Direct)) {
            REQUIRE(reader.direct());
            REQUIRE(reader.load(spans, &err));
            CHECK(reader.reads_bypassed_cache());
            verify_all("gpu-direct");
        } else {
            std::fprintf(stderr, "skip O_DIRECT check on tmpfs: %s\n", err.c_str());
        }
    }

    // 2. load_tensor_spans() hybrid path.
    {
        ggml_backend_buffer_clear(buf.get(), 0);
        GgufMmap mm;
        std::string err;
        REQUIRE(mm.open(file.path, err));
        REQUIRE(load_tensor_spans(file.path, mm.data(), mm.size(), spans, &err));
        verify_all("gpu-load_tensor_spans");
    }

    // 3. upload_pieces() pipelined warm path.
    {
        ggml_backend_buffer_clear(buf.get(), 0);
        GgufMmap mm;
        std::string err;
        REQUIRE(mm.open(file.path, err));
        std::vector<UploadPiece> pieces;
        for (const Spec & s : specs) {
            append_upload_pieces(pieces, s.t, static_cast<const uint8_t *>(mm.data()) + s.file_off, s.size);
        }
        const size_t uploaded = upload_pieces(pieces);
        CHECK(uploaded > 0);
        verify_all("gpu-upload_pieces");
    }
}

// Exercises load_sharded_tensor_spans() across 3 shards (distinct patterns,
// unsorted interleaved spans sharing identical file offsets across shards,
// optional nullptr mappings, SourceLoadStats, and concurrent CPU + GPU
// destinations when GPUs are present).
TEST_CASE(TensorFileReaderFixture, sharded_multi_destination_load_exact) {
    auto shard_pat = [](size_t shard, size_t off) -> uint8_t {
        return (uint8_t) (((off * 131u) ^ ((off >> 8) * 19u) ^ ((off >> 16) * 37u) ^ (shard * 73u)) + 19u);
    };
    struct ShardFile {
        std::string path;
        bool ok = false;
        ShardFile(size_t shard_idx, size_t size, decltype(shard_pat) & fn) {
            path = (std::filesystem::temp_directory_path() /
                    ("tensor_file_shard_" + std::to_string(shard_idx) + "_" +
                     unique_temp_tag())).string();
            std::vector<uint8_t> bytes(size);
            for (size_t i = 0; i < size; ++i) bytes[i] = fn(shard_idx, i);
            FILE * f = std::fopen(path.c_str(), "wb");
            if (f) {
                ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
                ok = std::fclose(f) == 0 && ok;
            }
        }
        ~ShardFile() { std::remove(path.c_str()); }
    };

    const size_t shard_sz = (size_t) 20 << 20;
    ShardFile s0(0, shard_sz, shard_pat);
    ShardFile s1(1, shard_sz, shard_pat);
    ShardFile s2(2, 4096, shard_pat);  // unreferenced shard
    REQUIRE(s0.ok && s1.ok && s2.ok);

    BackendPtr cpu(ggml_backend_cpu_init(), ggml_backend_free);
    REQUIRE(cpu != nullptr);
    ContextPtr cpu_ctx(ggml_init({1u << 18, nullptr, true}), ggml_free);
    REQUIRE(cpu_ctx != nullptr);

    struct CheckSpec {
        size_t shard;
        ggml_tensor * t;
        uint64_t foff;
        size_t size;
    };
    std::vector<CheckSpec> checks;
    auto add_to = [&](ggml_context * c, size_t shard, uint64_t foff, size_t sz) {
        ggml_tensor * t = ggml_new_tensor_1d(c, GGML_TYPE_I8, (int64_t) sz);
        checks.push_back({shard, t, foff, sz});
    };

    // Identical file offsets in shard 0 and shard 1 to verify shards never coalesce across files.
    add_to(cpu_ctx.get(), 0, 17, ((size_t) 17 << 20) + 11);
    add_to(cpu_ctx.get(), 1, 17, 65536);
    add_to(cpu_ctx.get(), 0, 65536 + 1024, 32768);
    add_to(cpu_ctx.get(), 1, 65536 + 1024, 32768);

    BufferPtr cpu_buf(ggml_backend_alloc_ctx_tensors(cpu_ctx.get(), cpu.get()), ggml_backend_buffer_free);
    REQUIRE(cpu_buf != nullptr);
    ggml_backend_buffer_clear(cpu_buf.get(), 0);

    // Also populate GPU device(s) concurrently in the same load_sharded_tensor_spans() call.
    std::vector<BackendPtr> gpus;
    std::vector<ContextPtr> gpu_ctxs;
    std::vector<BufferPtr>  gpu_bufs;
    const int n_gpu = std::min(2, ggml_backend_cuda_get_device_count());
    for (int d = 0; d < n_gpu; ++d) {
        BackendPtr b(ggml_backend_cuda_init(d), ggml_backend_free);
        if (!b) continue;
        ContextPtr c(ggml_init({1u << 18, nullptr, true}), ggml_free);
        REQUIRE(c != nullptr);
        add_to(c.get(), (size_t) (d % 2), 123, 131072);
        add_to(c.get(), (size_t) ((d + 1) % 2), (size_t) 1 << 20, ((size_t) 17 << 20) + 5);
        add_to(c.get(), (size_t) (d % 2), (size_t) 1 << 20, 4096);
        BufferPtr buf(ggml_backend_alloc_ctx_tensors(c.get(), b.get()), ggml_backend_buffer_free);
        REQUIRE(buf != nullptr);
        ggml_backend_buffer_clear(buf.get(), 0);
        gpus.push_back(std::move(b));
        gpu_ctxs.push_back(std::move(c));
        gpu_bufs.push_back(std::move(buf));
    }

    // Interleave in reverse order; mapping is intentionally nullptr.
    // Also exercise raw host_dst spans alongside backend tensors.
    std::vector<TensorFileSource> sources = {
        TensorFileSource{s0.path, nullptr, 0},
        TensorFileSource{s1.path, nullptr, 0},
        TensorFileSource{s2.path, nullptr, 0},
    };
    std::vector<ShardedTensorSpan> spans;
    spans.reserve(checks.size() + 1);
    for (auto it = checks.rbegin(); it != checks.rend(); ++it) {
        spans.push_back(ShardedTensorSpan{it->shard, it->t, 0, it->foff, it->size});
    }
    std::vector<uint8_t> host_raw(8192, 0);
    spans.push_back(ShardedTensorSpan{1, nullptr, 0, 513, host_raw.size(), host_raw.data()});

    std::string err;
    REQUIRE(load_sharded_tensor_spans(sources, spans, &err));

    std::vector<uint8_t> got;
    for (const CheckSpec & ck : checks) {
        got.resize(ck.size);
        ggml_backend_tensor_get(ck.t, got.data(), 0, ck.size);
        for (size_t i = 0; i < ck.size; ++i) {
            const uint8_t want = shard_pat(ck.shard, (size_t) (ck.foff + i));
            if (got[i] != want) {
                std::fprintf(stderr, "sharded mismatch shard=%zu foff=%llu byte=%zu\n",
                             ck.shard, (unsigned long long) ck.foff, i);
                REQUIRE(got[i] == want);
            }
        }
    }
    for (size_t i = 0; i < host_raw.size(); ++i) {
        REQUIRE(host_raw[i] == shard_pat(1, 513 + i));
    }

    // Reject out-of-range source_index and overlapping host_dst spans.
    ShardedTensorSpan bad = spans.front();
    bad.source_index = 99;
    CHECK(!load_sharded_tensor_spans(sources, {bad}, &err));
    CHECK(!load_sharded_tensor_spans(sources, {
        ShardedTensorSpan{1, nullptr, 0, 0, 128, host_raw.data()},
        ShardedTensorSpan{1, nullptr, 0, 0, 128, host_raw.data() + 64},
    }, &err));
}

// Non-4 KiB-aligned EOF span loads cleanly in buffered and direct modes, and
// reads_bypassed_cache() stays false until an O_DIRECT read actually executes.
TEST_CASE(TensorFileReaderFixture, unaligned_eof_and_zero_bypass_telemetry) {
    const size_t file_size = ((size_t) 16 << 20) + 731;
    PatternFile file(file_size);
    REQUIRE(file.ok);

    BackendPtr backend(ggml_backend_cpu_init(), ggml_backend_free);
    ContextPtr ctx(ggml_init({1u << 16, nullptr, true}), ggml_free);
    REQUIRE(backend && ctx);
    const size_t span_off = file_size - 9123;
    const size_t span_sz  = 9123;
    ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, (int64_t) span_sz);
    BufferPtr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
    REQUIRE(buf != nullptr);

    TensorFileReader reader;
    std::string err;
    if (reader.open(file.path, &err, TensorFileReader::Mode::Direct)) {
        CHECK(!reader.reads_bypassed_cache());  // no reads executed yet
        ggml_backend_buffer_clear(buf.get(), 0);
        REQUIRE(reader.load({{t, 0, span_off, span_sz}}, &err));
        CHECK(reader.reads_bypassed_cache());
        std::vector<uint8_t> got(span_sz);
        ggml_backend_tensor_get(t, got.data(), 0, span_sz);
        for (size_t i = 0; i < span_sz; ++i) {
            REQUIRE(got[i] == pattern(span_off + i));
        }
    } else {
        REQUIRE(reader.open(file.path, &err, TensorFileReader::Mode::Buffered));
        CHECK(!reader.reads_bypassed_cache());
        ggml_backend_buffer_clear(buf.get(), 0);
        REQUIRE(reader.load({{t, 0, span_off, span_sz}}, &err));
        CHECK(!reader.reads_bypassed_cache());
        std::vector<uint8_t> got(span_sz);
        ggml_backend_tensor_get(t, got.data(), 0, span_sz);
        for (size_t i = 0; i < span_sz; ++i) {
            REQUIRE(got[i] == pattern(span_off + i));
        }
    }
}

// Rejects a raw span crossing a non-contiguous view stride gap and rejects
// overlapping destination spans in the same load().
TEST_CASE(TensorFileReaderFixture, rejects_strided_view_and_overlapping_destinations) {
    PatternFile file(8192);
    REQUIRE(file.ok);

    BackendPtr backend(ggml_backend_cpu_init(), ggml_backend_free);
    ContextPtr ctx(ggml_init({1u << 16, nullptr, true}), ggml_free);
    REQUIRE(backend && ctx);
    ggml_tensor * base = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I8, 64, 16);
    BufferPtr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
    REQUIRE(buf != nullptr);

    // Non-contiguous strided view: 16 bytes wide with row stride 64 across 4 rows.
    ggml_tensor * view = ggml_view_2d(ctx.get(), base, 16, 4, base->nb[1], 0);
    REQUIRE(!ggml_is_contiguous(view));

    TensorFileReader reader;
    std::string err;
    REQUIRE(reader.open(file.path, &err, TensorFileReader::Mode::Buffered));
    // Crosses stride gap (size 32 > contiguous row run 16): must be rejected.
    CHECK(!reader.load({{view, 0, 0, 32}}, &err));
    // Stays within one contiguous row run (size 16 <= 16): accepted.
    CHECK(reader.load({{view, 0, 0, 16}}, &err));

    // Overlapping destination spans on `base`: must be rejected.
    CHECK(!reader.load({{base, 0, 0, 128}, {base, 64, 128, 128}}, &err));
    // Adjacent non-overlapping spans on `base`: accepted.
    CHECK(reader.load({{base, 0, 0, 128}, {base, 128, 128, 128}}, &err));
}

// Rejects loading from a replaced file on disk when expected_identity does not
// match (even if the replacement has identical size), and never mixes bytes
// from the new inode with an already-opened mapping of the old inode.
TEST_CASE(TensorFileReaderFixture, rejects_replaced_file_identity_mismatch) {
    auto write_fill = [](const std::string & p, uint8_t fill) -> bool {
        std::vector<uint8_t> bytes(8192, fill);
        FILE * f = std::fopen(p.c_str(), "wb");
        if (!f) return false;
        const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
        return std::fclose(f) == 0 && ok;
    };
    const std::string path_a = (std::filesystem::temp_directory_path() /
                                ("tensor_file_id_a_" + unique_temp_tag())).string();
    const std::string path_b = (std::filesystem::temp_directory_path() /
                                ("tensor_file_id_b_" + unique_temp_tag())).string();
    struct RemoveGuard {
        std::string a, b;
        ~RemoveGuard() { std::remove(a.c_str()); std::remove(b.c_str()); }
    } guard{path_a, path_b};
    REQUIRE(write_fill(path_a, 0xAA));
    REQUIRE(write_fill(path_b, 0xBB));

    GgufMmap mm_a;
    std::string err;
    REQUIRE(mm_a.open(path_a, err));
    const FileIdentity id_a = mm_a.identity();
    REQUIRE(id_a.valid);

#if defined(_WIN32)
    // Windows refuses renaming over a file with an open mapping; release the
    // mapping before replacement and exercise the unmapped identity check.
    mm_a = GgufMmap{};
#endif

    // Atomically replace path_a with path_b (different inode, identical size, distinct bytes).
    std::error_code ec;
    std::filesystem::rename(path_b, path_a, ec);
    REQUIRE(!ec);

    BackendPtr backend(ggml_backend_cpu_init(), ggml_backend_free);
    ContextPtr ctx(ggml_init({1u << 16, nullptr, true}), ggml_free);
    REQUIRE(backend && ctx);
    ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 4096);
    BufferPtr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
    REQUIRE(buf != nullptr);

    // Without a mapping fallback, both pipelined and legacy paths must reject
    // opening the replaced file on disk.
    TensorFileSource unmapped_src;
    unmapped_src.path = path_a;
    unmapped_src.expected_identity = id_a;
    CHECK(!load_sharded_tensor_spans({unmapped_src}, {ShardedTensorSpan{0, t, 0, 0, 4096}}, &err));

#if !defined(_WIN32)
    // With mapping = mm_a: normal disk open must reject the replaced file;
    // under LUCE_NO_PREAD=1 it reads solely from mm_a and never returns 0xBB.
    TensorFileSource mapped_src;
    mapped_src.path = path_a;
    mapped_src.mapping = mm_a.data();
    mapped_src.mapping_size = mm_a.size();
    mapped_src.expected_identity = id_a;
    ggml_backend_buffer_clear(buf.get(), 0);
    const char * no_pread = std::getenv("LUCE_NO_PREAD");
    const bool pread_disabled = (no_pread && *no_pread && std::strcmp(no_pread, "0") != 0);
    const bool mapped_ok = load_sharded_tensor_spans({mapped_src}, {ShardedTensorSpan{0, t, 0, 0, 4096}}, &err);
    if (!pread_disabled) {
        CHECK(!mapped_ok);
    } else if (mapped_ok) {
        std::vector<uint8_t> got(4096);
        ggml_backend_tensor_get(t, got.data(), 0, got.size());
        for (uint8_t b : got) REQUIRE(b == 0xAA);
    }
#endif
}

// WorkerPool propagates exceptions thrown from worker threads without
// terminating or wedging the pool for subsequent calls.
TEST_CASE(TensorFileReaderFixture, worker_pool_propagates_exceptions_cleanly) {
    PinnedUploadPipeline & pipe = PinnedUploadPipeline::instance();
    bool caught = false;
    try {
        pipe.run_workers(4, [](int tid) {
            if (tid == 2) throw std::runtime_error("worker test boom");
        });
    } catch (const std::runtime_error & e) {
        caught = std::string(e.what()) == "worker test boom";
    }
    CHECK(caught);

    // Pool must remain usable and un-wedged after a worker exception.
    std::atomic<int> sum{0};
    pipe.run_workers(4, [&](int tid) { sum.fetch_add(tid + 1, std::memory_order_relaxed); });
    CHECK(sum.load() == 10);
}

// (a) Discrete-GPU Mode::Auto O_DIRECT policy uses MemAvailable (cgroup-bounded)
// rather than MemFree, so warm clean page-cache pages from swap peers do not
// falsely force O_DIRECT, while Mode::Buffered preserves cachestat telemetry.
TEST_CASE(TensorFileReaderFixture, discrete_gpu_auto_direct_uses_mem_available_and_buffered_cachestat) {
    constexpr uint64_t GiB = (uint64_t) 1 << 30;

    // Unknown host availability -> stay buffered.
    CHECK(!TensorFileReader::discrete_gpu_auto_direct(15 * GiB, /*have_avail=*/false, 0));

    // Warm swap peer scenario (e.g. Flash-Next holding 72 GiB on iGPU, MemAvailable = 48 GiB,
    // MemFree may be low, loading 14.33 GiB discrete target): ample MemAvailable headroom
    // (> 2x and > 16 GiB reserve) -> stays buffered (false).
    CHECK(!TensorFileReader::discrete_gpu_auto_direct(15 * GiB, /*have_avail=*/true, 48 * GiB));

    // Exceeds half of MemAvailable -> O_DIRECT.
    CHECK(TensorFileReader::discrete_gpu_auto_direct(25 * GiB, /*have_avail=*/true, 48 * GiB));

    // Leaves less than 16 GiB MemAvailable headroom -> O_DIRECT.
    CHECK(TensorFileReader::discrete_gpu_auto_direct(15 * GiB, /*have_avail=*/true, 30 * GiB));

    // Tight cgroup/MemAvailable <= 16 GiB -> O_DIRECT even for small payloads.
    CHECK(TensorFileReader::discrete_gpu_auto_direct(1 * GiB, /*have_avail=*/true, 16 * GiB));
    CHECK(TensorFileReader::discrete_gpu_auto_direct(1 * GiB, /*have_avail=*/true, 0));

    // Mode::Buffered preserves cachestat(2) telemetry when supported by the kernel.
    const size_t sz = (size_t) 1 << 20;
    PatternFile file(sz);
    REQUIRE(file.ok);
    BackendPtr backend(ggml_backend_cpu_init(), ggml_backend_free);
    ContextPtr ctx(ggml_init({1u << 16, nullptr, true}), ggml_free);
    REQUIRE(backend && ctx);
    ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, (int64_t) sz);
    BufferPtr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
    REQUIRE(buf != nullptr);

    TensorFileReader reader;
    std::string err;
    REQUIRE(reader.open(file.path, &err, TensorFileReader::Mode::Buffered));
    REQUIRE(reader.load({{t, 0, 0, sz}}, &err));
    CHECK(reader.used_buffered());
    CHECK(!reader.used_direct());
    if (reader.cachestat_available()) {
        CHECK(reader.cached_bytes() <= reader.window_bytes());
    }
}
