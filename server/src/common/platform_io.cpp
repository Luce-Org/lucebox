#include "platform_io.h"

// Shared with the RAM check for managed allocations in ggml-cuda.
#include "../../deps/llama.cpp/ggml/src/ggml-cuda/uma-budget.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <algorithm>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <intrin.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  if defined(__linux__)
#    include <sys/syscall.h>
#  endif
#  include <unistd.h>
#endif

namespace luce::common {

ReadOnlyFile & ReadOnlyFile::operator=(ReadOnlyFile && o) noexcept {
    if (this != &o) {
        close();
        handle_ = o.handle_;
        size_ = o.size_;
        direct_ = o.direct_;
        identity_ = o.identity_;
        o.handle_ = -1;
        o.size_ = 0;
        o.direct_ = false;
        o.identity_ = {};
    }
    return *this;
}

bool ReadOnlyFile::read_at(uint64_t offset, void * buf, size_t size) const {
    const int64_t n = read_upto(offset, buf, size);
    if (n < 0) return false;
    if ((size_t) n < size) { errno = EIO; return false; }
    return true;
}

#if defined(_WIN32)

size_t ReadOnlyFile::direct_align() { return 4096; }

bool query_file_identity_handle(intptr_t handle, FileIdentity & out) {
    out = {};
    HANDLE h = (HANDLE) handle;
    LARGE_INTEGER sz{};
    BY_HANDLE_FILE_INFORMATION fi{};
    if (h == INVALID_HANDLE_VALUE || !GetFileSizeEx(h, &sz) || !GetFileInformationByHandle(h, &fi)) {
        return false;
    }
    out.dev = (uint64_t) fi.dwVolumeSerialNumber;
    out.ino = ((uint64_t) fi.nFileIndexHigh << 32) | (uint64_t) fi.nFileIndexLow;
    out.size = (uint64_t) sz.QuadPart;
    out.mtime_ns = (int64_t) ((((uint64_t) fi.ftLastWriteTime.dwHighDateTime << 32) |
                               (uint64_t) fi.ftLastWriteTime.dwLowDateTime) * 100ull);
    out.valid = true;
    return true;
}

bool ReadOnlyFile::open(const std::string & path, bool direct, std::string * err) {
    close();
    if (direct) {
        if (err) *err = "direct reads are not supported on this platform";
        return false;
    }
    // Paths are UTF-8, as the model loader takes them.
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring wpath(wlen > 0 ? (size_t) wlen : 0, L'\0');
    if (wlen <= 0 || MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen) != wlen) {
        if (err) *err = "cannot open " + path;
        return false;
    }
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    FileIdentity id{};
    if (h == INVALID_HANDLE_VALUE || !query_file_identity_handle((intptr_t) h, id)) {
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        if (err) *err = "cannot open " + path;
        return false;
    }
    handle_ = (intptr_t) h;
    size_ = id.size;
    identity_ = id;
    return true;
}

void ReadOnlyFile::close() {
    if (handle_ >= 0) CloseHandle((HANDLE) handle_);
    handle_ = -1;
    size_ = 0;
    direct_ = false;
    identity_ = {};
}

int64_t ReadOnlyFile::read_upto(uint64_t offset, void * buf, size_t size) const {
    uint8_t * out = static_cast<uint8_t *>(buf);
    size_t done = 0;
    while (done < size) {
        OVERLAPPED ov{};
        ov.Offset = (DWORD) ((offset + done) & 0xffffffffu);
        ov.OffsetHigh = (DWORD) ((offset + done) >> 32);
        const size_t want = size - done;
        DWORD got = 0;
        if (!ReadFile((HANDLE) handle_, out + done, (DWORD) (want > 0x40000000u ? 0x40000000u : want),
                      &got, &ov)) {
            if (GetLastError() == ERROR_HANDLE_EOF) break;
            errno = EIO;
            return -1;
        }
        if (got == 0) break;
        done += got;
    }
    return (int64_t) done;
}

int64_t ReadOnlyFile::cached_bytes_in_range(uint64_t, size_t) const {
    return -1;
}

void ReadOnlyFile::advise_willneed(uint64_t, size_t) const {}

void advise_mapped_willneed(const void *, size_t, uint64_t, size_t) {}

bool query_file_identity(const std::string & path, FileIdentity & out) {
    out = {};
    ReadOnlyFile f;
    if (!f.open(path, /*direct=*/false)) return false;
    out = f.identity();
    return out.valid;
}

bool query_host_available_bytes(uint64_t & out) {
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (!GlobalMemoryStatusEx(&st)) {
        out = 0;
        return false;
    }
    out = (uint64_t) st.ullAvailPhys;
    return true;
}

uint64_t host_available_bytes() {
    uint64_t out = 0;
    return query_host_available_bytes(out) ? out : 0;
}

bool query_host_available_bytes_with_gpu_pool(uint64_t & out) {
    return query_host_available_bytes(out);
}

uint64_t host_available_bytes_with_gpu_pool() {
    uint64_t out = 0;
    return query_host_available_bytes_with_gpu_pool(out) ? out : 0;
}

void * alloc_direct_anon_pages(size_t, size_t * out_mapped_size, bool, std::string * err) {
    if (out_mapped_size) *out_mapped_size = 0;
    if (err) *err = "anonymous direct pages are not supported on this platform";
    return nullptr;
}

void free_direct_anon_pages(void *, size_t) {}

uint32_t host_word_load_acquire(const uint32_t * p) {
    const uint32_t v = *(const volatile uint32_t *) p;
    _ReadWriteBarrier();
    return v;
}

void host_word_store_release(uint32_t * p, uint32_t v) {
    _ReadWriteBarrier();
    *(volatile uint32_t *) p = v;
}

void cpu_relax() {
#if defined(_M_X64) || defined(_M_IX86)
    _mm_pause();
#endif
}

#else  // POSIX

namespace {

FileIdentity file_identity_from_stat(const struct stat & st) {
    FileIdentity id{};
    id.dev = (uint64_t) st.st_dev;
    id.ino = (uint64_t) st.st_ino;
    id.size = (uint64_t) st.st_size;
#if defined(__APPLE__)
    id.mtime_ns = (int64_t) st.st_mtimespec.tv_sec * 1000000000LL + (int64_t) st.st_mtimespec.tv_nsec;
#else
    id.mtime_ns = (int64_t) st.st_mtim.tv_sec * 1000000000LL + (int64_t) st.st_mtim.tv_nsec;
#endif
    id.valid = true;
    return id;
}

}  // namespace

size_t ReadOnlyFile::direct_align() {
    static const size_t align = []() -> size_t {
        const long ps = sysconf(_SC_PAGESIZE);
        return ps > 4096 ? (size_t) ps : (size_t) 4096;
    }();
    return align;
}

bool query_file_identity_handle(intptr_t handle, FileIdentity & out) {
    out = {};
    struct stat st{};
    if (handle < 0 || ::fstat((int) handle, &st) != 0 || !S_ISREG(st.st_mode)) return false;
    out = file_identity_from_stat(st);
    return true;
}

bool ReadOnlyFile::open(const std::string & path, bool direct, std::string * err) {
    close();
    int flags = O_RDONLY | O_CLOEXEC;
#if defined(O_DIRECT)
    if (direct) flags |= O_DIRECT;
#else
    if (direct) {
        if (err) *err = "direct reads are not supported on this platform";
        return false;
    }
#endif
    const int fd = ::open(path.c_str(), flags);
    FileIdentity id{};
    if (fd < 0 || !query_file_identity_handle(fd, id)) {
        if (fd >= 0) ::close(fd);
        if (err) *err = "cannot open " + path;
        return false;
    }
    handle_ = fd;
    size_ = id.size;
    direct_ = direct;
    identity_ = id;
    return true;
}

void ReadOnlyFile::close() {
    if (handle_ >= 0) ::close((int) handle_);
    handle_ = -1;
    size_ = 0;
    direct_ = false;
    identity_ = {};
}

int64_t ReadOnlyFile::read_upto(uint64_t offset, void * buf, size_t size) const {
    uint8_t * out = static_cast<uint8_t *>(buf);
    size_t done = 0;
    while (done < size) {
        const ssize_t n = pread((int) handle_, out + done, size - done, (off_t) (offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) return -1;
        if (n == 0) break;
        done += (size_t) n;
        // A direct read comes back short only at the end of the file, and
        // a retry from there would not be block-aligned.
        if (direct_ && done < size) break;
    }
    return (int64_t) done;
}

int64_t ReadOnlyFile::cached_bytes_in_range(uint64_t offset, size_t size) const {
#if defined(__linux__) && defined(__NR_cachestat)
    if (handle_ < 0) return -1;
    if (size == 0) return 0;
    struct kernel_cachestat_range {
        uint64_t off;
        uint64_t len;
    };
    struct kernel_cachestat {
        uint64_t nr_cache;
        uint64_t nr_dirty;
        uint64_t nr_writeback;
        uint64_t nr_evicted;
        uint64_t nr_recently_evicted;
    };
    static const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    kernel_cachestat_range rng{offset, (uint64_t) size};
    kernel_cachestat cs{};
    if (::syscall(__NR_cachestat, (int) handle_, &rng, &cs, 0u) != 0) {
        return -1;
    }
    const uint64_t p_lo = offset / (uint64_t) page;
    const uint64_t p_hi = (offset + (uint64_t) size + (uint64_t) page - 1) / (uint64_t) page;
    const uint64_t total_pages = p_hi > p_lo ? (p_hi - p_lo) : 1;
    if (cs.nr_cache >= total_pages) return (int64_t) size;
    if ((offset % (uint64_t) page) == 0 && ((uint64_t) size % (uint64_t) page) == 0) {
        return (int64_t) std::min<uint64_t>((uint64_t) size, cs.nr_cache * (uint64_t) page);
    }
    const double frac = (double) cs.nr_cache / (double) total_pages;
    return (int64_t) std::min<uint64_t>((uint64_t) size, (uint64_t) (frac * (double) size));
#else
    (void) offset; (void) size;
    return -1;
#endif
}

void ReadOnlyFile::advise_willneed(uint64_t offset, size_t size) const {
#if defined(POSIX_FADV_WILLNEED)
    if (handle_ >= 0 && size > 0) {
        (void) posix_fadvise((int) handle_, (off_t) offset, (off_t) size, POSIX_FADV_WILLNEED);
    }
#else
    (void) offset; (void) size;
#endif
}

void advise_mapped_willneed(const void * map, size_t map_size, uint64_t offset, size_t size) {
    if (!map || size == 0 || offset + size > map_size) return;
    static const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const size_t start = (size_t) offset / page * page;
    (void) madvise(const_cast<uint8_t *>(static_cast<const uint8_t *>(map)) + start,
                   size + ((size_t) offset - start), MADV_WILLNEED);
}

bool query_file_identity(const std::string & path, FileIdentity & out) {
    out = {};
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    out = file_identity_from_stat(st);
    return true;
}

static bool query_host_available_bytes_impl(uint64_t & out, bool include_gpu_pool) {
    out = 0;
#if defined(__linux__)
    uint64_t room = 0;
    const bool limited = ggml_cuda_uma_cgroup_room_bytes(&room);
    std::string meminfo;
    if (ggml_cuda_uma_read_meminfo(&meminfo)) {
        std::string zoneinfo;
        (void) ggml_cuda_uma_read_zoneinfo(&zoneinfo);
        uint64_t live_gpu_host = 0;
        const bool live_known = include_gpu_pool && ggml_cuda_uma_live_gpu_host_bytes(&live_gpu_host);
        // Subtract pages trapped in MIGRATE_CMA (unusable by mlock/pinned host
        // tiers and GPU GTT allocations), matching lucebox-memory-guard.
        // Only credit the reclaimable amdgpu TTM page pool when explicitly
        // requested by callers that enforce an aggregate UMA budget.
        if (ggml_cuda_uma_available_bytes(
                meminfo.c_str(), live_known ? &live_gpu_host : nullptr,
                limited ? &room : nullptr, &out,
                zoneinfo.empty() ? nullptr : zoneinfo.c_str())) {
            return true;
        }
    }
    if (limited) {
        out = room;
        return true;
    }
    return false;
#else
    (void) include_gpu_pool;
    return false;
#endif
}

bool query_host_available_bytes(uint64_t & out) {
    return query_host_available_bytes_impl(out, /*include_gpu_pool=*/false);
}

uint64_t host_available_bytes() {
    uint64_t out = 0;
    return query_host_available_bytes(out) ? out : 0;
}

bool query_host_available_bytes_with_gpu_pool(uint64_t & out) {
    return query_host_available_bytes_impl(out, /*include_gpu_pool=*/true);
}

uint64_t host_available_bytes_with_gpu_pool() {
    uint64_t out = 0;
    return query_host_available_bytes_with_gpu_pool(out) ? out : 0;
}

void * alloc_direct_anon_pages(size_t size, size_t * out_mapped_size, bool hugepage, std::string * err) {
    if (out_mapped_size) *out_mapped_size = 0;
#if defined(__linux__)
    if (size == 0) return nullptr;
    const size_t align = ReadOnlyFile::direct_align();
    const size_t rounded = (size + align - 1) & ~(align - 1);
    void * mem = ::mmap(nullptr, rounded, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        if (err) *err = "mmap failed for direct anonymous pages";
        return nullptr;
    }
#if defined(MADV_HUGEPAGE)
    if (hugepage) (void) ::madvise(mem, rounded, MADV_HUGEPAGE);
#else
    (void) hugepage;
#endif
#if defined(MADV_DONTFORK)
    if (::madvise(mem, rounded, MADV_DONTFORK) != 0) {
        if (err) *err = "madvise(MADV_DONTFORK) failed for direct anonymous pages";
        ::munmap(mem, rounded);
        return nullptr;
    }
#endif
    if (out_mapped_size) *out_mapped_size = rounded;
    return mem;
#else
    (void) size; (void) hugepage;
    if (err) *err = "anonymous direct pages are not supported on this platform";
    return nullptr;
#endif
}

void free_direct_anon_pages(void * ptr, size_t mapped_size) {
#if defined(__linux__)
    if (ptr && mapped_size > 0) ::munmap(ptr, mapped_size);
#else
    (void) ptr; (void) mapped_size;
#endif
}

uint32_t host_word_load_acquire(const uint32_t * p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
void host_word_store_release(uint32_t * p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}

#endif

}  // namespace luce::common
