// The files of a KV cache directory: index, budget, TTL, writer thread
// and the .dkv format (disk_store.h).

#include "common/kv/disk_store.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <map>
#include <set>
#include <system_error>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace luce::common {

namespace fs = std::filesystem;

// ─── Utility ────────────────────────────────────────────────────────────

static bool mkdir_p(const std::string & path) {
    std::error_code ec;
    if (fs::is_directory(path, ec)) return true;
    fs::create_directories(path, ec);
    return fs::is_directory(path, ec);
}

static uint64_t now_unix() {
    return (uint64_t)std::time(nullptr);
}

// Little-endian I/O helpers.
static void write_u64(FILE * f, uint64_t v) { std::fwrite(&v, 8, 1, f); }
static bool read_u32(FILE * f, uint32_t & out) { return std::fread(&out, 4, 1, f) == 1; }
static bool read_u64(FILE * f, uint64_t & out) { return std::fread(&out, 8, 1, f) == 1; }
static bool read_i64(FILE * f, int64_t & out)  { return std::fread(&out, 8, 1, f) == 1; }
static bool read_u16(FILE * f, uint16_t & out) { return std::fread(&out, 2, 1, f) == 1; }

// 64-bit safe absolute seek.
static bool seek_to(FILE * f, uint64_t offset) {
#if defined(_WIN32)
    return _fseeki64(f, (__int64)offset, SEEK_SET) == 0;
#else
    return fseeko(f, (off_t)offset, SEEK_SET) == 0;
#endif
}

// ─── Checksum ───────────────────────────────────────────────────────────
// Streaming XXH64 (seed 0): fast enough for multi-GB payloads, unlike SHA-1,
// and detects bit flips and torn writes in any part of the file.
namespace {
class Checksum64 {
public:
    Checksum64() {
        v_[0] = P1 + P2;
        v_[1] = P2;
        v_[2] = 0;
        v_[3] = 0 - P1;
    }
    void update(const void * data, size_t n) {
        const uint8_t * p = (const uint8_t *)data;
        total_ += n;
        if (buf_len_ > 0) {
            const size_t take = std::min(n, sizeof(buf_) - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            n -= take;
            if (buf_len_ < sizeof(buf_)) return;
            stripe(buf_);
            buf_len_ = 0;
        }
        while (n >= 32) {
            stripe(p);
            p += 32;
            n -= 32;
        }
        if (n > 0) {
            std::memcpy(buf_, p, n);
            buf_len_ = n;
        }
    }
    uint64_t digest() const {
        uint64_t h;
        if (total_ >= 32) {
            h = rotl(v_[0], 1) + rotl(v_[1], 7) + rotl(v_[2], 12) + rotl(v_[3], 18);
            for (int i = 0; i < 4; ++i) h = merge(h, v_[i]);
        } else {
            h = P5;
        }
        h += total_;
        const uint8_t * p = buf_;
        size_t n = buf_len_;
        while (n >= 8) {
            h ^= round(0, read64(p));
            h = rotl(h, 27) * P1 + P4;
            p += 8;
            n -= 8;
        }
        if (n >= 4) {
            uint32_t w;
            std::memcpy(&w, p, 4);
            h ^= (uint64_t)w * P1;
            h = rotl(h, 23) * P2 + P3;
            p += 4;
            n -= 4;
        }
        while (n > 0) {
            h ^= (*p) * P5;
            h = rotl(h, 11) * P1;
            ++p;
            --n;
        }
        h ^= h >> 33;
        h *= P2;
        h ^= h >> 29;
        h *= P3;
        h ^= h >> 32;
        return h;
    }

private:
    static constexpr uint64_t P1 = 11400714785074694791ULL;
    static constexpr uint64_t P2 = 14029467366897019727ULL;
    static constexpr uint64_t P3 = 1609587929392839161ULL;
    static constexpr uint64_t P4 = 9650029242287828579ULL;
    static constexpr uint64_t P5 = 2870177450012600261ULL;
    static uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
    static uint64_t read64(const uint8_t * p) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        return v;
    }
    static uint64_t round(uint64_t acc, uint64_t input) {
        acc += input * P2;
        acc = rotl(acc, 31);
        return acc * P1;
    }
    static uint64_t merge(uint64_t acc, uint64_t v) {
        acc ^= round(0, v);
        return acc * P1 + P4;
    }
    void stripe(const uint8_t * p) {
        v_[0] = round(v_[0], read64(p));
        v_[1] = round(v_[1], read64(p + 8));
        v_[2] = round(v_[2], read64(p + 16));
        v_[3] = round(v_[3], read64(p + 24));
    }
    uint64_t v_[4];
    uint8_t buf_[32];
    size_t buf_len_ = 0;
    uint64_t total_ = 0;
};

// Sequential file I/O that feeds every byte through the checksum.
struct HashedWriter {
    FILE * f;
    Checksum64 sum;
    bool ok = true;
    void write(const void * p, size_t n) {
        if (!ok || n == 0) return;
        ok = std::fwrite(p, 1, n, f) == n;
        sum.update(p, n);
    }
};

struct HashedReader {
    FILE * f;
    Checksum64 sum;
    bool read(void * p, size_t n) {
        if (n == 0) return true;
        if (std::fread(p, 1, n, f) != n) return false;
        sum.update(p, n);
        return true;
    }
};
}  // namespace

bool disk_cache_digest_enabled() {
    static const bool on = [] {
        const char * v = std::getenv("LUCE_DISK_CACHE_DIGEST");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

uint64_t snapshot_state_digest(const ModelBackend::SnapshotRef & ref,
                               int * n_tensors, uint64_t * n_bytes) {
    Checksum64 sum;
    int tensors = 0;
    uint64_t bytes = 0;
    const int64_t pos = ref.cur_pos;
    const int64_t tok = ref.last_tok;
    sum.update(&pos, sizeof(pos));
    sum.update(&tok, sizeof(tok));
    std::vector<uint8_t> tmp;
    if (ref.ctx) {
        for (ggml_tensor * t = ggml_get_first_tensor(ref.ctx); t;
             t = ggml_get_next_tensor(ref.ctx, t)) {
            const size_t nb = ggml_nbytes(t);
            const int32_t type = (int32_t)t->type;
            sum.update(t->name, std::strlen(t->name));
            sum.update(&type, sizeof(type));
            sum.update(t->ne, sizeof(t->ne));
            if (t->buffer && nb > 0) {
                if (ggml_backend_buffer_is_host(t->buffer)) {
                    sum.update(t->data, nb);
                } else {
                    const size_t chunk = 64u << 20;
                    tmp.resize(std::min(nb, chunk));
                    for (size_t off = 0; off < nb; off += chunk) {
                        const size_t n = std::min(chunk, nb - off);
                        ggml_backend_tensor_get(t, tmp.data(), off, n);
                        sum.update(tmp.data(), n);
                    }
                }
            }
            ++tensors;
            bytes += nb;
        }
    }
    if (n_tensors) *n_tensors = tensors;
    if (n_bytes) *n_bytes = bytes;
    return sum.digest();
}

// ─── Header (de)serialization ───────────────────────────────────────────

static void serialize_header(const DiskCacheHeader & hdr,
                             uint8_t raw[DISK_CACHE_HEADER_SIZE]) {
    std::memset(raw, 0, DISK_CACHE_HEADER_SIZE);
    std::memcpy(raw + 0,  hdr.magic, 4);
    std::memcpy(raw + 4,  &hdr.version, 4);
    std::memcpy(raw + 8,  hdr.layout_id, 16);
    std::memcpy(raw + 24, &hdr.cur_pos, 4);
    std::memcpy(raw + 28, &hdr.n_tensors, 4);
    std::memcpy(raw + 32, &hdr.token_count, 4);
    std::memcpy(raw + 36, hdr.token_hash, 16);
    std::memcpy(raw + 52, &hdr.payload_bytes, 8);
    std::memcpy(raw + 60, &hdr.created_at, 8);
    std::memcpy(raw + DISK_CACHE_LAST_USED_OFFSET, &hdr.last_used, 8);
    const uint32_t last_tok = (uint32_t)hdr.last_tok;
    std::memcpy(raw + 76, &last_tok, 4);
    std::memcpy(raw + 80, hdr.identity_salt, 16);
}

static void parse_header(const uint8_t raw[DISK_CACHE_HEADER_SIZE],
                         DiskCacheHeader & hdr) {
    std::memcpy(hdr.magic,          raw + 0, 4);
    std::memcpy(&hdr.version,       raw + 4, 4);
    std::memcpy(hdr.layout_id,      raw + 8, 16);
    std::memcpy(&hdr.cur_pos,       raw + 24, 4);
    std::memcpy(&hdr.n_tensors,     raw + 28, 4);
    std::memcpy(&hdr.token_count,   raw + 32, 4);
    std::memcpy(hdr.token_hash,     raw + 36, 16);
    std::memcpy(&hdr.payload_bytes, raw + 52, 8);
    std::memcpy(&hdr.created_at,    raw + 60, 8);
    std::memcpy(&hdr.last_used,     raw + DISK_CACHE_LAST_USED_OFFSET, 8);
    uint32_t last_tok = 0;
    std::memcpy(&last_tok,          raw + 76, 4);
    hdr.last_tok = (int32_t)last_tok;
    std::memcpy(hdr.identity_salt,  raw + 80, 16);
}

// The checksum covers the header with last_used zeroed: a hit rewrites
// that field in place.
static void hash_header(Checksum64 & sum, const uint8_t raw[DISK_CACHE_HEADER_SIZE]) {
    uint8_t copy[DISK_CACHE_HEADER_SIZE];
    std::memcpy(copy, raw, DISK_CACHE_HEADER_SIZE);
    std::memset(copy + DISK_CACHE_LAST_USED_OFFSET, 0, 8);
    sum.update(copy, DISK_CACHE_HEADER_SIZE);
}

// Skip the tensor table and key tokens of a file positioned after its
// header, then read the auxiliary blob.
static bool read_aux_section(FILE * f, uint32_t n_tensors, uint32_t token_count,
                             std::string & aux) {
    for (uint32_t i = 0; i < n_tensors; ++i) {
        uint16_t name_len = 0;
        if (!read_u16(f, name_len) ||
            std::fseek(f, (long)name_len + 4 + 32 + 8, SEEK_CUR) != 0) {
            return false;
        }
    }
    // Key tokens: up to 4 * 2^32 bytes, so step in bounded seeks.
    uint64_t skip = 4ull * token_count;
    while (skip > 0) {
        const long step = (long)std::min<uint64_t>(skip, 1u << 30);
        if (std::fseek(f, step, SEEK_CUR) != 0) return false;
        skip -= (uint64_t)step;
    }
    uint32_t len = 0;
    if (!read_u32(f, len) || len > (64u << 20)) return false;
    aux.resize(len);
    return len == 0 || std::fread(aux.data(), 1, len, f) == len;
}

// Flush a written file to stable storage.
static bool sync_file(FILE * f) {
#if defined(_WIN32)
    return _commit(_fileno(f)) == 0;
#else
    return ::fdatasync(fileno(f)) == 0;
#endif
}

// Make a rename inside `dir` durable (POSIX; a no-op elsewhere).
static void sync_directory(const std::string & dir) {
#if !defined(_WIN32)
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd >= 0) {
        (void)::fsync(fd);
        ::close(fd);
    }
#else
    (void)dir;
#endif
}

static double mib(uint64_t bytes) { return (double)bytes / (1024.0 * 1024.0); }

// Check file metadata without constructing a GGML tensor: removed types have
// zero block sizes, and ggml_new_tensor/ggml_row_size assume valid dimensions.
static bool valid_tensor_metadata(uint32_t type, const int64_t ne[4], uint64_t nbytes) {
    if (type >= GGML_TYPE_COUNT) return false;
    const auto tensor_type = (ggml_type)type;
    const int64_t block = ggml_blck_size(tensor_type);
    const size_t width = ggml_type_size(tensor_type);
    if (block <= 0 || width == 0 || ne[0] < 0 || ne[0] % block != 0) return false;
    // ggml_row_size multiplies by width before dividing by the block size.
    if ((uint64_t)ne[0] > SIZE_MAX / width) return false;
    uint64_t bytes = width * (uint64_t)ne[0] / (uint64_t)block;
    uint64_t elements = (uint64_t)ne[0];
    for (int d = 1; d < 4; ++d) {
        if (ne[d] < 0) return false;
        const uint64_t dim = (uint64_t)ne[d];
        if (dim && (bytes > SIZE_MAX / dim || elements > INT64_MAX / dim)) return false;
        bytes *= dim;
        elements *= dim;
    }
    return bytes == nbytes && bytes <= SIZE_MAX - GGML_MEM_ALIGN;
}

// ─── Construction ───────────────────────────────────────────────────────

DiskStore::DiskStore(const DiskCacheConfig & config) : config_(config) {}

DiskStore::~DiskStore() {
    if (writer_.joinable()) {
        drain();
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_writer_ = true;
        }
        writer_cv_.notify_all();
        writer_.join();
    }
#if defined(_WIN32)
    if (lock_handle_) CloseHandle(lock_handle_);
#else
    for (auto & held : identities_) {
        if (held.second.fd >= 0) ::close(held.second.fd);
    }
    if (index_fd_ >= 0) ::close(index_fd_);
    if (lock_fd_ >= 0) ::close(lock_fd_);
#endif
}

uint64_t DiskStore::now() const {
    return clock_ ? clock_() : now_unix();
}

static bool has_suffix(const std::string & s, const char * suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

static bool is_hex32(const std::string & s) {
    if (s.size() != 32) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

// The size of an open file.
static bool open_file_size(FILE * f, uint64_t & size) {
#if defined(_WIN32)
    const __int64 n = _filelengthi64(_fileno(f));
    if (n < 0) return false;
    size = (uint64_t)n;
    return true;
#else
    struct stat st{};
    if (::fstat(fileno(f), &st) != 0) return false;
    size = (uint64_t)st.st_size;
    return true;
#endif
}

// Open a temporary file for writing, locked for as long as it stays open
// (POSIX): another server's start-up leaves it alone.
static FILE * open_locked_temp(const std::string & path) {
#if defined(_WIN32)
    return std::fopen(path.c_str(), "wb");
#else
    int fd = -1;
    // Another server's start-up may remove the file between the open and the
    // lock: then lock the one created after it.
    for (int attempt = 0; attempt < 3 && fd < 0; ++attempt) {
        fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) return nullptr;
        struct stat opened{}, named{};
        if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
            ::close(fd);
            return nullptr;
        }
        if (::fstat(fd, &opened) != 0 || ::stat(path.c_str(), &named) != 0 ||
            opened.st_ino != named.st_ino || opened.st_dev != named.st_dev) {
            ::close(fd);
            fd = -1;
        }
    }
    if (fd < 0) return nullptr;
    FILE * f = ::fdopen(fd, "wb");
    if (!f) ::close(fd);
    return f;
#endif
}

// Remove a leftover temporary file unless a writer holds it.
static bool remove_stale_temp(const std::string & path) {
#if defined(_WIN32)
    std::error_code ec;
    return fs::remove(path, ec);
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    bool removed = false;
    if (::flock(fd, LOCK_EX | LOCK_NB) == 0) removed = ::unlink(path.c_str()) == 0;
    ::close(fd);
    return removed;
#endif
}

// Validate a snapshot file without reading tensor data: header, version,
// tensor table, payload sum and exact file size. A file cut short by a crash
// or a full disk, or written by an older format, fails here. Bit corruption
// inside the file is caught by the checksum when it is read (read_file).
static bool validate_snapshot_file(const std::string & path,
                                   DiskCacheHeader & hdr,
                                   uint64_t & file_size,
                                   const char *& why) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) { why = "unreadable"; return false; }
    // The size of the file opened, which another server may unlink or
    // replace meanwhile; the open file stays readable.
    if (!open_file_size(f, file_size)) {
        std::fclose(f);
        why = "unreadable size";
        return false;
    }
    bool ok = false;
    do {
        uint8_t raw[DISK_CACHE_HEADER_SIZE];
        if (std::fread(raw, 1, sizeof(raw), f) != sizeof(raw)) {
            why = "short header"; break;
        }
        DiskCacheHeader h{};
        parse_header(raw, h);
        if (std::memcmp(h.magic, "DKVC", 4) != 0) { why = "bad magic"; break; }
        if (h.version != DISK_CACHE_VERSION) { why = "old or unknown version"; break; }
        if (h.cur_pos == 0 || h.cur_pos > h.token_count) {
            why = "snapshot past key"; break;
        }
        if (h.n_tensors == 0 || h.n_tensors > 4096) { why = "tensor count"; break; }
        uint64_t table_bytes = 0;
        uint64_t payload = 0;
        bool table_ok = true;
        for (uint32_t i = 0; i < h.n_tensors && table_ok; ++i) {
            uint16_t name_len = 0;
            uint32_t type = 0;
            int64_t ne[4] = {};
            uint64_t nbytes = 0;
            table_ok = read_u16(f, name_len) && name_len < GGML_MAX_NAME &&
                std::fseek(f, name_len, SEEK_CUR) == 0 && read_u32(f, type) &&
                type < GGML_TYPE_COUNT;
            for (int d = 0; d < 4 && table_ok; ++d) table_ok = read_i64(f, ne[d]);
            table_ok = table_ok && read_u64(f, nbytes) &&
                valid_tensor_metadata(type, ne, nbytes) &&
                payload <= file_size && nbytes <= file_size - payload;
            payload += nbytes;
            table_bytes += 2 + name_len + 4 + 32 + 8;
        }
        if (!table_ok) { why = "bad tensor table"; break; }
        if (payload != h.payload_bytes) { why = "payload mismatch"; break; }
        uint32_t aux_len = 0;
        const uint64_t aux_at = DISK_CACHE_HEADER_SIZE + table_bytes +
            4ull * h.token_count;
        if (aux_at + 4 > file_size ||
            !seek_to(f, aux_at) || !read_u32(f, aux_len)) {
            why = "truncated metadata"; break;
        }
        const uint64_t expected =
            aux_at + 4 + aux_len + payload + DISK_CACHE_CHECKSUM_SIZE;
        if (file_size != expected) { why = "truncated or oversized"; break; }
        hdr = h;
        ok = true;
    } while (false);
    std::fclose(f);
    return ok;
}

// ─── Initialization ─────────────────────────────────────────────────────

std::shared_ptr<DiskStore> DiskStore::open(const DiskCacheConfig & config,
                                           std::function<uint64_t()> clock,
                                           std::function<uint64_t()> free_space,
                                           bool & failed) {
    failed = false;
    if (!mkdir_p(config.cache_dir)) {
        std::fprintf(stderr, "[disk-cache] disabled: failed to create dir: %s\n",
                     config.cache_dir.c_str());
        failed = true;
        return {};
    }
    // One store per directory per process: every model of the process that
    // uses the directory shares its lock, index, writer and budget.
    static std::mutex registry_mu;
    static std::map<std::string, std::weak_ptr<DiskStore>> registry;
    std::error_code ec;
    std::string key = fs::weakly_canonical(fs::absolute(config.cache_dir, ec), ec).string();
    if (key.empty()) key = config.cache_dir;
    std::lock_guard<std::mutex> registry_lock(registry_mu);
    if (auto open = registry[key].lock()) {
        std::fprintf(stderr,
                     "[disk-cache] %s is already open in this process: sharing it "
                     "(one budget and one writer for every model)\n",
                     config.cache_dir.c_str());
        return open;
    }
    std::shared_ptr<DiskStore> store(new DiskStore(config));
    store->clock_ = std::move(clock);
    store->free_space_ = std::move(free_space);
    if (!store->lock_dir()) {
        std::fprintf(stderr,
                     "[disk-cache] disabled: cannot lock %s (held by an older server, "
                     "or not writable) (pass --kv-cache-dir <other dir> to give this one "
                     "its own)\n",
                     config.cache_dir.c_str());
        return {};
    }
    {
        IndexLock index_lock(*store);
        std::lock_guard<std::mutex> lock(store->mu_);
        store->scan_all();
        if (index_lock.locked()) {
            // Budget and TTL hold from the first moment, before any request.
            store->expire_locked();
            (void)store->make_room_locked(0);  // over it with pins alone: they stay
        } else {
            std::fprintf(stderr, "[disk-cache] %s/.index.lock is held by another server: "
                         "the TTL and the budget apply at this server's first write\n",
                         config.cache_dir.c_str());
        }
    }
    store->writer_ = std::thread([raw = store.get()] { raw->writer_loop(); });
    registry[key] = store;
    return store;
}

bool DiskStore::lock_dir() {
    const std::string lock_path = config_.cache_dir + "/.lock";
#if defined(_WIN32)
    // A share-mode-zero handle excludes every other server before scanning
    // temporaries or enforcing the budget, just like flock on POSIX.
    lock_handle_ = CreateFileW(fs::path(lock_path).c_str(), GENERIC_READ | GENERIC_WRITE,
                              0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    const bool locked = lock_handle_ != INVALID_HANDLE_VALUE;
    if (!locked) lock_handle_ = nullptr;
#else
    // Shared: every server of this format uses the directory together. An
    // older server takes it exclusively, which keeps both sides apart.
    lock_fd_ = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    bool locked = lock_fd_ >= 0 && ::flock(lock_fd_, LOCK_SH | LOCK_NB) == 0;
    if (locked) {
        const std::string index_path = config_.cache_dir + "/.index.lock";
        index_fd_ = ::open(index_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        locked = index_fd_ >= 0;
    }
    if (!locked && lock_fd_ >= 0) {
        ::close(lock_fd_);
        lock_fd_ = -1;
    }
#endif
    return locked;
}

bool DiskStore::lock_index(bool respect_abort) {
#if !defined(_WIN32)
    if (index_fd_ < 0) return true;
    // A peer holds it for a scan and a rename; a stopped or stuck peer would
    // hold it for good, so give up after a while, or when drain() aborts.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kIndexLockSeconds);
    while (::flock(index_fd_, LOCK_EX | LOCK_NB) != 0) {
        if ((errno != EWOULDBLOCK && errno != EINTR) ||
            (respect_abort && abort_write_.load()) ||
            std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
#else
    (void)respect_abort;
#endif
    return true;
}

void DiskStore::unlock_index() {
#if !defined(_WIN32)
    if (index_fd_ >= 0) (void)::flock(index_fd_, LOCK_UN);
#endif
}

DiskStore::IndexLock::IndexLock(DiskStore & store, bool acquire)
    : store_(store), mu_lock_(store.index_mu_, std::defer_lock) {
    if (acquire) (void)try_lock();
}

DiskStore::IndexLock::~IndexLock() {
    unlock();
}

bool DiskStore::IndexLock::try_lock(bool respect_abort) {
    if (locked_) return true;
    mu_lock_.lock();
    if (store_.lock_index(respect_abort)) {
        locked_ = true;
        return true;
    }
    mu_lock_.unlock();
    return false;
}

void DiskStore::IndexLock::unlock() {
    if (!locked_) return;
    store_.unlock_index();
    locked_ = false;
    mu_lock_.unlock();
}

bool DiskStore::hold_identity(const std::array<uint8_t, 16> & salt) {
    std::lock_guard<std::mutex> lock(mu_);
    HeldIdentity & held = identities_[salt];
    if (held.models > 0) {
        ++held.models;
        return true;
    }
#if !defined(_WIN32)
    const std::string path = config_.cache_dir + "/.identity-" + hex_string(salt.data(), 16) + ".lock";
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0 || ::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        if (fd >= 0) ::close(fd);
        identities_.erase(salt);
        return false;
    }
    held.fd = fd;
#endif
    held.models = 1;
    return true;
}

void DiskStore::release_identity(const std::array<uint8_t, 16> & salt) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = identities_.find(salt);
    if (it == identities_.end() || --it->second.models > 0) return;
#if !defined(_WIN32)
    if (it->second.fd >= 0) ::close(it->second.fd);
#endif
    identities_.erase(it);
}

bool DiskStore::local_locked(const DiskEntry & e) const {
    return identities_.count(e.salt) != 0;
}

// ─── Directory scanning ─────────────────────────────────────────────────

// Remove a layout directory when only its metadata files remain.
static void cleanup_empty_layout_dir(const std::string & layout_dir) {
    if (layout_dir.empty()) return;
    const fs::path p(layout_dir);
    if (!is_hex32(p.filename().string())) return;
    std::error_code ec;
    if (fs::is_symlink(p, ec) || ec || !fs::is_directory(p, ec) || ec) return;
    bool has_content = false;
    std::vector<std::string> meta_files;
    for (const auto & se : fs::directory_iterator(p, ec)) {
        if (ec) return;
        const std::string name = se.path().filename().string();
        if (name == "meta.json" ||
            name == "meta.json.tmp" ||
            name.rfind("meta.json.tmp.", 0) == 0) {
            meta_files.push_back(se.path().string());
        } else {
            has_content = true;
            break;
        }
    }
    if (ec || has_content) return;
    for (const auto & mf : meta_files) {
        std::error_code rec;
        fs::remove(mf, rec);
    }
    std::error_code rec;
    fs::remove(p, rec);  // only removes if empty
}

void DiskStore::scan_all() {
    entries_.clear();
    total_bytes_ = 0;
    size_t removed = 0;
    std::error_code ec;
    for (const auto & de : fs::directory_iterator(config_.cache_dir, ec)) {
        const std::string base = de.path().filename().string();
        if (!is_hex32(base)) continue;
        std::error_code dec;
        if (de.is_symlink(dec) || dec || !de.is_directory(dec) || dec) continue;
        bool kept_any = false;
        std::error_code sec;
        for (const auto & se : fs::directory_iterator(de.path(), sec)) {
            const std::string name = se.path().filename().string();
            const std::string path = se.path().string();
            std::error_code rec;
            if (has_suffix(name, ".dkv.tmp")) {
                // A write a server never renamed into place (one still being
                // written holds its lock).
                if (remove_stale_temp(path)) ++removed;
                else kept_any = true;
                continue;
            }
            if (!has_suffix(name, ".dkv")) continue;
            DiskCacheHeader hdr{};
            uint64_t size = 0;
            const char * why = "";
            bool ok = validate_snapshot_file(path, hdr, size, why);
            if (ok && (hex_string(hdr.layout_id, 16) != base ||
                       hex_string(hdr.token_hash, 16) + ".dkv" != name)) {
                ok = false;
                why = "name does not match header";
            }
            if (!ok) {
                std::fprintf(stderr, "[disk-cache] removing %s: %s\n",
                             path.c_str(), why);
                fs::remove(path, rec);
                ++removed;
                continue;
            }
            DiskEntry entry;
            entry.id          = next_entry_id_++;
            entry.path        = path;
            std::memcpy(entry.token_hash.data(), hdr.token_hash, 16);
            std::memcpy(entry.layout_id.data(), hdr.layout_id, 16);
            entry.token_count = hdr.token_count;
            entry.cur_pos     = hdr.cur_pos;
            entry.last_used   = hdr.last_used & ~DISK_CACHE_PINNED_BIT;
            entry.pinned      = (hdr.last_used & DISK_CACHE_PINNED_BIT) != 0;
            entry.payload_bytes = hdr.payload_bytes;
            entry.file_size   = size;
            entry.created_at  = hdr.created_at;
            std::memcpy(entry.salt.data(), hdr.identity_salt, 16);
            total_bytes_ += entry.file_size;
            entries_.push_back(std::move(entry));
            kept_any = true;
        }
        if (!sec && !kept_any) cleanup_empty_layout_dir(de.path().string());
    }
    std::fprintf(stderr, "[disk-cache] scanned %zu files, %.1f MB (%zu removed)\n",
                 entries_.size(), mib(total_bytes_), removed);
}

// ─── Other servers' files ───────────────────────────────────────────────

std::vector<DiskStore::ScannedFile> DiskStore::scan_files(bool * scan_ok) const {
    if (scan_ok) *scan_ok = true;
    std::vector<ScannedFile> out;
    std::error_code ec;
    fs::directory_iterator it(config_.cache_dir, ec);
    if (ec) {
        if (scan_ok) *scan_ok = false;
        std::fprintf(stderr, "[disk-cache] scan_files failed on %s: %s\n",
                     config_.cache_dir.c_str(), ec.message().c_str());
        return out;
    }
    const fs::directory_iterator end;
    for (; it != end; it.increment(ec)) {
        if (ec) break;
        const auto & de = *it;
        const std::string base = de.path().filename().string();
        if (!is_hex32(base)) continue;
        std::error_code dec;
        if (de.is_symlink(dec)) continue;
        if (dec) {
            if (scan_ok) *scan_ok = false;
            continue;
        }
        if (!de.is_directory(dec)) continue;
        if (dec) {
            if (scan_ok) *scan_ok = false;
            continue;
        }
        std::error_code sec;
        fs::directory_iterator sit(de.path(), sec);
        if (sec) {
            if (scan_ok) *scan_ok = false;
            std::fprintf(stderr, "[disk-cache] scan_files failed on %s: %s\n",
                         de.path().string().c_str(), sec.message().c_str());
            continue;
        }
        for (; sit != end; sit.increment(sec)) {
            if (sec) break;
            const auto & se = *sit;
            const std::string name = se.path().filename().string();
            if (!has_suffix(name, ".dkv")) continue;
            ScannedFile file;
            file.path = se.path().string();
            FILE * f = std::fopen(file.path.c_str(), "rb");
            if (!f) continue;  // deleted meanwhile
            const bool ok = open_file_size(f, file.size) && read_header(f, file.hdr) &&
                std::memcmp(file.hdr.magic, "DKVC", 4) == 0 &&
                file.hdr.version == DISK_CACHE_VERSION;
            std::fclose(f);
            if (ok) out.push_back(std::move(file));
        }
        if (sec) {
            if (scan_ok) *scan_ok = false;
            std::fprintf(stderr, "[disk-cache] scan_files error iterating %s: %s\n",
                         de.path().string().c_str(), sec.message().c_str());
        }
    }
    if (ec) {
        if (scan_ok) *scan_ok = false;
        std::fprintf(stderr, "[disk-cache] scan_files error iterating %s: %s\n",
                     config_.cache_dir.c_str(), ec.message().c_str());
    }
    return out;
}

void DiskStore::merge_locked(const std::vector<ScannedFile> & files) {
    std::map<std::string, size_t> by_path;
    for (size_t i = 0; i < entries_.size(); ++i) by_path.emplace(entries_[i].path, i);
    std::vector<bool> seen(entries_.size(), false);
    size_t added = 0, gone = 0;
    for (const ScannedFile & file : files) {
        const auto it = by_path.find(file.path);
        if (it != by_path.end()) {
            seen[it->second] = true;
            DiskEntry & e = entries_[it->second];
            // This process's own files keep its in-memory times (it touches
            // them); another server's file reads as it stored them.
            if (e.pending || local_locked(e)) continue;
            e.last_used = file.hdr.last_used & ~DISK_CACHE_PINNED_BIT;
            e.pinned = (file.hdr.last_used & DISK_CACHE_PINNED_BIT) != 0;
            e.created_at = file.hdr.created_at;
            e.payload_bytes = file.hdr.payload_bytes;
            if (e.file_size != file.size) {
                total_bytes_ = total_bytes_ - std::min<size_t>(total_bytes_, e.file_size) + file.size;
                e.file_size = file.size;
            }
            continue;
        }
        DiskEntry entry;
        std::memcpy(entry.salt.data(), file.hdr.identity_salt, 16);
        // Only another server's files are new to the index: one of this
        // process's that it lacks was deleted after the scan.
        if (local_locked(entry)) continue;
        entry.id          = next_entry_id_++;
        entry.path        = file.path;
        std::memcpy(entry.token_hash.data(), file.hdr.token_hash, 16);
        std::memcpy(entry.layout_id.data(), file.hdr.layout_id, 16);
        entry.token_count = file.hdr.token_count;
        entry.cur_pos     = file.hdr.cur_pos;
        entry.last_used   = file.hdr.last_used & ~DISK_CACHE_PINNED_BIT;
        entry.pinned      = (file.hdr.last_used & DISK_CACHE_PINNED_BIT) != 0;
        entry.payload_bytes = file.hdr.payload_bytes;
        entry.file_size   = file.size;
        entry.created_at  = file.hdr.created_at;
        total_bytes_ += entry.file_size;
        entries_.push_back(std::move(entry));
        ++added;
    }
    // Files another server deleted (queued writes are not on disk yet).
    for (size_t i = seen.size(); i-- > 0;) {
        if (seen[i] || entries_[i].pending) continue;
        forget_entry_locked(i);
        ++gone;
    }
    if (added || gone) {
        std::fprintf(stderr, "[disk-cache] directory merged: %zu files of other servers added, "
                     "%zu gone, %zu files %.1f MB in all\n",
                     added, gone, entries_.size(), mib(total_bytes_));
    }
}

// ─── Index maintenance ──────────────────────────────────────────────────

bool DiskStore::expired(const DiskEntry & e, uint64_t t) const {
    return config_.ttl_seconds > 0 && t > e.last_used &&
           t - e.last_used > config_.ttl_seconds;
}

void DiskStore::release_pending_locked(DiskEntry & e) {
    if (!e.pending) return;
    pending_bytes_ -= std::min<uint64_t>(pending_bytes_, e.file_size);
    e.pending.reset();
}

// The stored last_used of `e`: the time, with the pinned bit.
static uint64_t stored_last_used(const DiskStore::DiskEntry & e) {
    return e.last_used | (e.pinned ? DISK_CACHE_PINNED_BIT : 0);
}

// False when the file is gone (another server evicted it).
static bool rewrite_last_used(const DiskStore::DiskEntry & e) {
    // Not fsynced: a crash may age an entry, but clean restarts retain uses.
    FILE * f = std::fopen(e.path.c_str(), "r+b");
    if (!f) return errno != ENOENT;
    if (std::fseek(f, DISK_CACHE_LAST_USED_OFFSET, SEEK_SET) == 0) write_u64(f, stored_last_used(e));
    std::fclose(f);
    return true;
}

bool DiskStore::touch_locked(DiskEntry & e) {
    e.last_used = now();
    return e.pending || rewrite_last_used(e);  // a queued write publishes the latest timestamp
}

void DiskStore::set_pinned_locked(DiskEntry & e, bool on) {
    if (e.pinned == on) return;
    e.pinned = on;
    if (!e.pending) (void)rewrite_last_used(e);
}

bool DiskStore::set_pinned(const std::array<uint8_t, 16> & layout_id,
                           const PrefixHash & hash, bool on) {
    IndexLock index_lock(*this);
    if (!index_lock.locked()) {
        std::fprintf(stderr, "[disk-cache] set_pinned aborted: cannot acquire .index.lock\n");
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    for (auto & e : entries_) {
        if (e.token_hash == hash && e.layout_id == layout_id) {
            set_pinned_locked(e, on);
            return true;
        }
    }
    return false;
}

bool DiskStore::unpin_file(const std::string & rel_path) {
    if (rel_path.empty()) return true;
    const fs::path rel(rel_path);
    const std::string layout = rel.parent_path().filename().string();
    const std::string name = rel.filename().string();
    IndexLock index_lock(*this);
    if (!index_lock.locked()) {
        std::fprintf(stderr, "[disk-cache] unpin_file aborted: cannot acquire .index.lock\n");
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    for (auto & e : entries_) {
        const fs::path p(e.path);
        if (p.filename() == name && p.parent_path().filename() == layout) {
            set_pinned_locked(e, false);
        }
    }
    return true;
}

bool DiskStore::remove_entry(size_t idx, const char * why) {
    DiskEntry & e = entries_[idx];
    const bool queued = e.pending != nullptr;
    const std::array<uint8_t, 16> layout_id = e.layout_id;
    const std::string layout_dir = fs::path(e.path).parent_path().string();
    std::fprintf(stderr, "[disk-cache] %s: removing %s%s (%u tokens, %.1f MB)\n",
                 why, e.path.c_str(), queued ? " (not yet written)" : "",
                 e.token_count, mib(e.file_size));
    if (queued) {
        // Not on disk yet: drop it from the queue; a write in progress
        // finds its entry gone and deletes its temporary file.
        queue_.erase(std::remove(queue_.begin(), queue_.end(), e.id), queue_.end());
        release_pending_locked(e);
        ++stats_.write_cancelled;
    } else {
        std::error_code ec;
        fs::remove(e.path, ec);
        if (ec) {
            std::fprintf(stderr, "[disk-cache] %s: failed to remove %s: %s\n",
                         why, e.path.c_str(), ec.message().c_str());
            return false;
        }
    }
    total_bytes_ -= std::min<size_t>(total_bytes_, e.file_size);
    entries_.erase(entries_.begin() + (long)idx);
    if (!queued) {
        bool layout_in_use = false;
        for (const auto & other : entries_) {
            if (other.layout_id == layout_id) {
                layout_in_use = true;
                break;
            }
        }
        if (!layout_in_use) cleanup_empty_layout_dir(layout_dir);
    }
    done_cv_.notify_all();
    return true;
}

void DiskStore::forget_entry_locked(size_t idx) {
    total_bytes_ -= std::min<size_t>(total_bytes_, entries_[idx].file_size);
    entries_.erase(entries_.begin() + (long)idx);
}

void DiskStore::expire_locked(bool local_only) {
    const uint64_t t = now();
    for (size_t i = entries_.size(); i-- > 0;) {
        if (local_only && !local_locked(entries_[i])) continue;
        if (!pinned_locked(entries_[i]) && expired(entries_[i], t)) {
            remove_entry(i, "ttl expired");
        }
    }
}



uint64_t DiskStore::budget_locked() {
    uint64_t budget = config_.budget_bytes;
    // Never plan past the filesystem: the cache's bytes already on disk
    // plus the free space, minus a reserve for everything else.
    uint64_t available = 0;
    uint64_t reserve = config_.free_space_reserve_bytes;
    bool known = false;
    if (free_space_) {
        available = free_space_();
        known = true;
    } else {
        std::error_code ec;
        const auto space = fs::space(config_.cache_dir, ec);
        if (!ec) {
            available = (uint64_t)space.available;
            reserve = std::max<uint64_t>(
                reserve, std::min<uint64_t>((uint64_t)space.capacity / 20, 16ull << 30));
            known = true;
        }
    }
    if (known) {
        const uint64_t on_disk = total_bytes_ - std::min<uint64_t>(total_bytes_, pending_bytes_);
        const uint64_t room = available > reserve ? available - reserve : 0;
        const uint64_t limit = on_disk + room;
        if (limit < budget) budget = limit;
    }
    const bool clamped = budget < config_.budget_bytes;
    const bool was_clamped = effective_budget_ < config_.budget_bytes;
    const uint64_t moved = budget > effective_budget_
        ? budget - effective_budget_ : effective_budget_ - budget;
    if (effective_budget_ == 0 || clamped != was_clamped ||
        (clamped && moved >= (1ull << 30))) {
        std::fprintf(stderr,
                     "[disk-cache] budget %.1f GB (configured %.1f GB, free space "
                     "%.1f GB)\n",
                     (double)budget / 1073741824.0,
                     (double)config_.budget_bytes / 1073741824.0,
                     (double)available / 1073741824.0);
    }
    effective_budget_ = budget;
    return budget;
}

uint64_t DiskStore::budget_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return effective_budget_;
}

size_t DiskStore::total_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return total_bytes_;
}

size_t DiskStore::entry_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return entries_.size();
}

DiskCacheStats DiskStore::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    DiskCacheStats out = stats_;
    out.pending_bytes = pending_bytes_;
    out.pending_files = 0;
    for (const auto & e : entries_) out.pending_files += e.pending ? 1 : 0;
    return out;
}

static std::string entry_rel_path(const DiskStore::DiskEntry & e) {
    return hex_string(e.layout_id.data(), 16) + "/" +
           hex_string(e.token_hash.data(), 16) + ".dkv";
}

std::vector<DiskEntryInfo> DiskStore::list_entries(
        const std::array<uint8_t, 16> * active_layout) {
    std::vector<DiskEntryInfo> out;
    {
        // Preserve open()/writer_loop() lock ordering: IndexLock (index_mu_ + flock) before mu_.
        IndexLock index_lock(*this);
        bool scan_ok = false;
        std::vector<ScannedFile> files;
        if (index_lock.locked()) {
            files = scan_files(&scan_ok);
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (scan_ok) merge_locked(files);
        out.reserve(entries_.size());
        for (const auto & e : entries_) {
            DiskEntryInfo info;
            info.layout_id = hex_string(e.layout_id.data(), 16);
            info.rel_path = info.layout_id + "/" + hex_string(e.token_hash.data(), 16) + ".dkv";
            info.token_count = e.token_count;
            info.cur_pos = e.cur_pos;
            info.bytes = e.file_size > 0 ? e.file_size : e.payload_bytes;
            info.created_at = e.created_at > 0 ? e.created_at : e.last_used;
            info.last_used = e.last_used;
            info.pinned = e.pinned;
            info.active_layout = active_layout && e.layout_id == *active_layout;
            out.push_back(std::move(info));
        }
    }
    std::stable_sort(out.begin(), out.end(),
        [](const DiskEntryInfo & a, const DiskEntryInfo & b) {
            if (a.last_used != b.last_used) return a.last_used > b.last_used;
            return a.rel_path < b.rel_path;
        });
    return out;
}

DiskDeleteResult DiskStore::delete_matching(
        const std::function<bool(const DiskEntry &)> & match,
        bool include_pinned) {
    DiskDeleteResult res;
    // Preserve open()/writer_loop() lock ordering: IndexLock (index_mu_ + flock) before mu_.
    IndexLock index_lock(*this);
    if (!index_lock.locked()) {
        std::fprintf(stderr, "[disk-cache] delete aborted: cannot acquire .index.lock\n");
        res.ok = false;
        return res;
    }
    // Refresh peer files and on-disk pin headers under .index.lock so we never
    // delete a file another server just pinned or published.
    bool scan_ok = true;
    const std::vector<ScannedFile> files = scan_files(&scan_ok);
    if (!scan_ok) {
        std::fprintf(stderr, "[disk-cache] delete aborted: incomplete directory scan\n");
        res.ok = false;
        return res;
    }
    std::lock_guard<std::mutex> lock(mu_);
    merge_locked(files);
    for (size_t i = entries_.size(); i-- > 0;) {
        DiskEntry & e = entries_[i];
        if (!match(e)) continue;
        if (e.pinned && !include_pinned) {
            ++res.skipped;
            continue;
        }
        if (e.id == writing_id_) {
            ++res.skipped;
            continue;
        }
        const bool was_pending = e.pending != nullptr;
        const uint64_t bytes = e.file_size > 0 ? e.file_size : e.payload_bytes;
        const std::string rel = entry_rel_path(e);
        if (!remove_entry(i, "user-clear")) {
            ++res.skipped;
            continue;
        }
        ++res.deleted;
        if (!was_pending) res.freed_bytes += bytes;
        res.deleted_paths.push_back(rel);
    }
    return res;
}

DiskDeleteResult DiskStore::delete_paths(const std::vector<std::string> & rel_paths,
                                         bool include_pinned) {
    if (rel_paths.empty()) return {};
    const std::set<std::string> wanted(rel_paths.begin(), rel_paths.end());
    return delete_matching(
        [&wanted](const DiskEntry & e) { return wanted.count(entry_rel_path(e)) != 0; },
        include_pinned);
}

DiskDeleteResult DiskStore::clear_all(const std::string & only_layout_hex,
                                      bool include_pinned) {
    return delete_matching(
        [&only_layout_hex](const DiskEntry & e) {
            return only_layout_hex.empty() ||
                   hex_string(e.layout_id.data(), 16) == only_layout_hex;
        },
        include_pinned);
}

bool DiskStore::make_room_locked(uint64_t incoming, bool local_only, uint64_t keep) {
    const uint64_t budget = budget_locked();
    std::set<uint64_t> failed_ids;
    while ((uint64_t)total_bytes_ + incoming > budget) {
        size_t lru = entries_.size();
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (pinned_locked(entries_[i]) || (keep && entries_[i].id == keep)) continue;
            if (local_only && !local_locked(entries_[i])) continue;
            if (!failed_ids.empty() && failed_ids.count(entries_[i].id) != 0) continue;
            if (lru == entries_.size() || entries_[i].last_used < entries_[lru].last_used) {
                lru = i;
            }
        }
        if (lru == entries_.size()) return false;  // the pinned/unremovable files fill it
        const uint64_t id = entries_[lru].id;
        if (!remove_entry(lru, "budget (lru)")) failed_ids.insert(id);
    }
    return true;
}

// ─── Writer ─────────────────────────────────────────────────────────────

void DiskStore::writer_loop() {
    std::unique_lock<std::mutex> lock(mu_);
    while (true) {
        writer_cv_.wait(lock, [&] { return stop_writer_ || !queue_.empty(); });
        if (queue_.empty()) break;  // stopping
        const uint64_t id = queue_.front();
        queue_.pop_front();
        const int idx = find_entry_id(id);
        if (idx < 0 || !entries_[(size_t)idx].pending) continue;
        std::shared_ptr<PendingWrite> job = entries_[(size_t)idx].pending;
        job->last_used = entries_[(size_t)idx].last_used;
        job->pinned = entries_[(size_t)idx].pinned;
        writing_id_ = id;
        abort_write_.store(false);
        lock.unlock();

        const std::string tmp_path = job->path + ".tmp";
        const std::string dir = fs::path(job->path).parent_path().string();
        const auto t0 = std::chrono::steady_clock::now();
        // Held (and locked) until the rename: another server's start-up
        // removes only temporaries nobody writes. A directory another
        // server's start-up removed as empty is made again.
        mkdir_p(dir);
        FILE * f = open_locked_temp(tmp_path);
        if (!f && errno == ENOENT && mkdir_p(dir)) f = open_locked_temp(tmp_path);
        bool ok = f && write_file(f, *job);
        int err = ok ? 0 : errno;

        // Publish under the directory's index lock: the files of the other
        // servers merged in, then the TTL and the budget over the whole
        // directory (never this file), then the rename.
        bool publish = ok && !abort_write_.load();
        bool scan_ok = true;
        std::vector<ScannedFile> files;
        IndexLock index_lock(*this, /*acquire=*/false);
        if (publish && !index_lock.try_lock(/*respect_abort=*/true)) {
            publish = ok = false;
            err = EWOULDBLOCK;   // another server holds the directory
        }
        if (publish) files = scan_files(&scan_ok);
        if (publish && !scan_ok) {
            publish = ok = false;
            err = EIO;
        }
        lock.lock();
        bool fits = true;
        if (publish) {
            merge_locked(files);
            expire_locked();
            if (find_entry_id(id) >= 0) fits = make_room_locked(0, false, id);
        }
        const int at = find_entry_id(id);
        if (ok && !fits) {
            ok = false;
            err = ENOSPC;
        }
#if defined(_WIN32)
        // Windows renames and removes only closed files.
        if (f) std::fclose(f);
        f = nullptr;
#endif
        if (ok && at >= 0 && !abort_write_.load()) {
            ok = std::rename(tmp_path.c_str(), job->path.c_str()) == 0;
            if (!ok) err = errno;
        }
        if (!ok || at < 0 || abort_write_.load()) std::remove(tmp_path.c_str());
        if (f) std::fclose(f);
        if (ok && at >= 0 && !abort_write_.load()) sync_directory(dir);
        if (at >= 0) {
            DiskEntry & e = entries_[(size_t)at];
            if (ok && !abort_write_.load()) {
                // A hit or a pin while the file was being written: record it too.
                if (e.last_used != job->last_used || e.pinned != job->pinned) {
                    rewrite_last_used(e);
                }
                release_pending_locked(e);
                ++stats_.writes;
                stats_.write_bytes += e.file_size;
                std::fprintf(stderr,
                             "[disk-cache] wrote %s (%u tokens, %u pos, %.1f MB, %.2fs)\n",
                             fs::path(e.path).filename().string().c_str(),
                             e.token_count, e.cur_pos, mib(e.file_size),
                             std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t0).count());
            } else {
                ++stats_.write_failures;
                std::fprintf(stderr, "[disk-cache] write failed (%s): %s\n",
                             abort_write_.load() ? "time limit"
                             : !fits ? "no room beside the pinned files"
                             : err == EWOULDBLOCK ? "another server holds .index.lock"
                             : std::strerror(err),
                             e.path.c_str());
                remove_entry((size_t)at, "write failed");
            }
        }
        // After the header holds a pin set while writing: another server
        // evicts only what it sees unpinned.
        index_lock.unlock();
        job.reset();  // frees the payload unless a lookup still copies it
        writing_id_ = 0;
        done_cv_.notify_all();
    }
}

DiskDrainResult DiskStore::drain(double max_seconds,
                                 const Owner * only) {
    DiskDrainResult out;
    if (!writer_.joinable()) return out;
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(mu_);
    const uint64_t files0 = stats_.writes;
    const uint64_t bytes0 = stats_.write_bytes;
    const auto mine = [&](uint64_t id) {
        if (!only) return true;
        const int idx = find_entry_id(id);
        return idx >= 0 && entries_[(size_t)idx].layout_id == only->layout &&
            entries_[(size_t)idx].salt == only->salt;
    };
    const auto idle = [&] {
        for (const uint64_t id : queue_) {
            if (mine(id)) return false;
        }
        return writing_id_ == 0 || !mine(writing_id_);
    };
    if (max_seconds < 0) {
        done_cv_.wait(lock, idle);
    } else if (!done_cv_.wait_until(
                   lock, t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                       std::chrono::duration<double>(max_seconds)),
                   idle)) {
        const std::deque<uint64_t> queued = queue_;
        for (const uint64_t id : queued) {
            if (!mine(id)) continue;
            ++out.cancelled;
            const int idx = find_entry_id(id);
            if (idx >= 0) remove_entry((size_t)idx, "flush time limit");
            queue_.erase(std::remove(queue_.begin(), queue_.end(), id), queue_.end());
        }
        if (writing_id_ != 0 && mine(writing_id_)) {
            ++out.cancelled;
            abort_write_.store(true);
        }
        done_cv_.wait(lock, idle);
    }
    out.files = stats_.writes - files0;
    out.bytes = stats_.write_bytes - bytes0;
    out.seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    return out;
}

int DiskStore::find_entry_id(uint64_t id) const {
    for (int i = 0; i < (int)entries_.size(); ++i) {
        if (entries_[(size_t)i].id == id) return i;
    }
    return -1;
}

// ─── File I/O: Write ────────────────────────────────────────────────────

bool DiskStore::write_file(FILE * f, const PendingWrite & job) {
    ggml_context * ctx = job.snap.ctx();

    uint32_t n_tensors = 0;
    uint64_t payload_bytes = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        n_tensors++;
        payload_bytes += ggml_nbytes(t);
    }

    DiskCacheHeader hdr{};
    std::memcpy(hdr.magic, "DKVC", 4);
    hdr.version = DISK_CACHE_VERSION;
    std::memcpy(hdr.layout_id, job.layout_id.data(), 16);
    hdr.cur_pos       = (uint32_t)job.snap.cur_pos();
    hdr.n_tensors     = n_tensors;
    hdr.token_count   = (uint32_t)job.key.size();
    const PrefixHash ph = hash_prefix(job.key.data(), (int)job.key.size());
    std::memcpy(hdr.token_hash, ph.data(), 16);
    hdr.payload_bytes = payload_bytes;
    hdr.created_at    = job.created_at;
    hdr.last_used     = job.last_used | (job.pinned ? DISK_CACHE_PINNED_BIT : 0);
    hdr.last_tok      = job.snap.last_tok();
    std::memcpy(hdr.identity_salt, job.salt.data(), 16);

    uint8_t raw[DISK_CACHE_HEADER_SIZE];
    serialize_header(hdr, raw);
    HashedWriter w{f, {}};
    w.ok = std::fwrite(raw, 1, sizeof(raw), f) == sizeof(raw);
    hash_header(w.sum, raw);

    for (ggml_tensor * t = ggml_get_first_tensor(ctx); w.ok && t; t = ggml_get_next_tensor(ctx, t)) {
        const uint16_t name_len = (uint16_t)std::strlen(t->name);
        const uint32_t type = (uint32_t)t->type;
        const uint64_t nbytes = ggml_nbytes(t);
        w.write(&name_len, 2);
        w.write(t->name, name_len);
        w.write(&type, 4);
        for (int d = 0; d < 4; ++d) w.write(&t->ne[d], 8);
        w.write(&nbytes, 8);
    }
    // The exact key: a hit compares it with the prompt before restoring.
    w.write(job.key.data(), job.key.size() * sizeof(int32_t));
    const uint32_t aux_len = (uint32_t)job.aux.size();
    w.write(&aux_len, 4);
    w.write(job.aux.data(), job.aux.size());
    // Tensor data: the snapshot's bytes as stored, no conversion. The payload
    // is host memory (OwnedSnapshot), written in bounded chunks so a drain
    // time limit can stop it.
    constexpr size_t kChunk = 8u << 20;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); w.ok && t; t = ggml_get_next_tensor(ctx, t)) {
        const size_t nbytes = ggml_nbytes(t);
        for (size_t offset = 0; w.ok && offset < nbytes; offset += kChunk) {
            if (abort_write_.load(std::memory_order_relaxed)) w.ok = false;
            w.write((const char *)t->data + offset, std::min(kChunk, nbytes - offset));
        }
    }
    const uint64_t digest = w.sum.digest();
    bool ok = w.ok && std::fwrite(&digest, 1, 8, f) == 8;
    // Durable before the rename publishes it.
    ok = ok && std::fflush(f) == 0 && sync_file(f);
    return ok;
}

// ─── File I/O: Read ─────────────────────────────────────────────────────

OwnedSnapshot DiskStore::read_file(const std::string & path,
                                   const std::vector<int32_t> & prompt_ids,
                                   const std::array<uint8_t, 16> & layout_id,
                                   const std::array<uint8_t, 16> & salt) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (errno == ENOENT) {
            std::fprintf(stderr, "[disk-cache] %s is gone (another server evicted it)\n",
                         path.c_str());
        }
        return {};
    }
    const auto fail = [&](const char * why) {
        if (why) std::fprintf(stderr, "[disk-cache] rejecting %s: %s\n", path.c_str(), why);
        std::fclose(f);
        return OwnedSnapshot{};
    };
    HashedReader r{f, {}};
    // The file opened: another server may unlink it meanwhile, and it stays
    // readable to the end.
    uint64_t file_size = 0;
    if (!open_file_size(f, file_size)) return fail("unreadable size");
    uint8_t raw[DISK_CACHE_HEADER_SIZE];
    if (std::fread(raw, 1, sizeof(raw), f) != sizeof(raw)) return fail("short header");
    hash_header(r.sum, raw);
    DiskCacheHeader hdr{};
    parse_header(raw, hdr);
    if (std::memcmp(hdr.magic, "DKVC", 4) != 0 || hdr.version != DISK_CACHE_VERSION) {
        return fail("bad magic or version");
    }
    if (std::memcmp(hdr.layout_id, layout_id.data(), 16) != 0) return fail("layout");
    if (std::memcmp(hdr.identity_salt, salt.data(), 16) != 0) {
        return fail("written by another model/KV type/config");
    }
    // Never restore a snapshot that extends past the tokens its key covers
    // (see save_async()).
    if (hdr.cur_pos == 0 || hdr.cur_pos > hdr.token_count || hdr.cur_pos > INT_MAX) {
        return fail("snapshot past its key");
    }
    if (hdr.token_count != prompt_ids.size()) return fail("key length");
    if (hdr.n_tensors == 0 || hdr.n_tensors > 4096) return fail("tensor count");
    if (hdr.payload_bytes > file_size) return fail("payload size");

    std::vector<DiskTensorEntry> table;
    table.reserve(hdr.n_tensors);
    uint64_t payload = 0;
    for (uint32_t i = 0; i < hdr.n_tensors; ++i) {
        DiskTensorEntry ent;
        uint16_t name_len = 0;
        char name_buf[GGML_MAX_NAME] = {};
        uint64_t nbytes = 0;
        if (!r.read(&name_len, 2) || name_len >= GGML_MAX_NAME ||
            !r.read(name_buf, name_len) || !r.read(&ent.type, 4) ||
            ent.type >= GGML_TYPE_COUNT) {
            return fail("bad tensor table");
        }
        for (int d = 0; d < 4; ++d) {
            if (!r.read(&ent.ne[d], 8) || ent.ne[d] < 0) return fail("bad tensor table");
        }
        if (!r.read(&nbytes, 8) || !valid_tensor_metadata(ent.type, ent.ne, nbytes) ||
            payload > hdr.payload_bytes || nbytes > hdr.payload_bytes - payload) {
            return fail("bad tensor metadata");
        }
        ent.name = name_buf;
        ent.nbytes = (size_t)nbytes;
        payload += nbytes;
        table.push_back(std::move(ent));
    }
    if (payload != hdr.payload_bytes) return fail("payload size");
    // The stored key must be exactly this prompt (not just its hash): a
    // state keyed on another token stream, e.g. a compressed view, can
    // never be restored for it.
    std::vector<int32_t> stored(prompt_ids.size());
    if (!r.read(stored.data(), stored.size() * sizeof(int32_t)) || stored != prompt_ids) {
        return fail("stored tokens differ from the prompt");
    }
    uint32_t aux_len = 0;
    if (!r.read(&aux_len, 4) || aux_len > (64u << 20)) return fail("aux");
    std::string aux(aux_len, '\0');
    if (!r.read(aux.data(), aux_len)) return fail("aux");

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (size_t)(hdr.n_tensors + 4) + 4096;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return fail("ggml_init");
    for (const auto & ent : table) {
        ggml_tensor * t = ggml_new_tensor(ctx, (ggml_type)ent.type, 4, ent.ne);
        if (!t || ggml_nbytes(t) != ent.nbytes) {
            ggml_free(ctx);
            return fail("tensor size");
        }
        ggml_set_name(t, ent.name.c_str());
    }
    // Host buffer from the CPU buffer type: no backend object to keep alive;
    // the adopting backend frees the buffer in snapshot_free().
    ggml_backend_buffer_t buf =
        ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    if (!buf) {
        ggml_free(ctx);
        return fail("buffer allocation");
    }
    OwnedSnapshot out(ctx, buf, (int)hdr.cur_pos, hdr.last_tok);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (!r.read(t->data, ggml_nbytes(t))) return fail("truncated payload");
    }
    uint64_t stored_sum = 0;
    if (std::fread(&stored_sum, 1, 8, f) != 8) return fail("missing checksum");
    if (std::fgetc(f) != EOF) return fail("trailing bytes");
    if (stored_sum != r.sum.digest()) return fail("checksum mismatch (corrupt file)");
    std::fclose(f);
    return out;
}

// ─── Header I/O ─────────────────────────────────────────────────────────

bool DiskStore::write_header(FILE * f, const DiskCacheHeader & hdr) {
    uint8_t raw[DISK_CACHE_HEADER_SIZE];
    serialize_header(hdr, raw);
    return std::fwrite(raw, 1, sizeof(raw), f) == sizeof(raw);
}

bool DiskStore::read_aux(const std::string & path, std::string & aux) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    DiskCacheHeader hdr{};
    const bool ok = read_header(f, hdr) &&
        read_aux_section(f, hdr.n_tensors, hdr.token_count, aux);
    std::fclose(f);
    return ok;
}

bool DiskStore::read_header(FILE * f, DiskCacheHeader & hdr) {
    uint8_t raw[DISK_CACHE_HEADER_SIZE];
    if (std::fread(raw, 1, sizeof(raw), f) != sizeof(raw)) return false;
    parse_header(raw, hdr);
    return true;
}

}  // namespace luce::common
