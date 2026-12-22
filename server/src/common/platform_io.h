// Portable host I/O and host-shared words: the POSIX / Windows differences
// live in platform_io.cpp only.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace luce::common {

struct FileIdentity {
    uint64_t dev      = 0;
    uint64_t ino      = 0;
    uint64_t size     = 0;
    int64_t  mtime_ns = 0;
    bool     valid    = false;

    bool operator==(const FileIdentity & o) const {
        return valid && o.valid && dev == o.dev && ino == o.ino && size == o.size && mtime_ns == o.mtime_ns;
    }
    bool operator!=(const FileIdentity & o) const { return !(*this == o); }
};

// A read-only file with positional reads that several threads may issue at
// once. With `direct` the page cache is bypassed (O_DIRECT); reads must then
// cover whole kDirectAlign blocks into kDirectAlign-aligned memory, and open
// fails where direct reads are unsupported (Windows) so the caller can fall
// back to another path.
class ReadOnlyFile {
public:
    static constexpr size_t kDirectAlign = 4096;
    // Runtime O_DIRECT alignment: max(kDirectAlign, OS page size) so 16K/64K
    // ARM64 kernels keep slabs page-disjoint and O_DIRECT-aligned.
    static size_t direct_align();

    ReadOnlyFile() = default;
    ReadOnlyFile(ReadOnlyFile && o) noexcept { *this = static_cast<ReadOnlyFile &&>(o); }
    ReadOnlyFile & operator=(ReadOnlyFile && o) noexcept;
    ReadOnlyFile(const ReadOnlyFile &) = delete;
    ReadOnlyFile & operator=(const ReadOnlyFile &) = delete;
    ~ReadOnlyFile() { close(); }

    bool open(const std::string & path, bool direct = false, std::string * err = nullptr);
    void close();
    bool is_open() const { return handle_ >= 0; }
    bool direct() const { return direct_; }
    uint64_t size() const { return size_; }
    const FileIdentity & identity() const { return identity_; }

    // Reads exactly `size` bytes at `offset`; false on an error or end of
    // file (errno set).
    bool read_at(uint64_t offset, void * buf, size_t size) const;
    // Reads up to `size` bytes at `offset`, stopping early only at the end
    // of the file; the byte count, or -1 on an error (errno set).
    int64_t read_upto(uint64_t offset, void * buf, size_t size) const;
    // Queries how many bytes of [offset, offset + size) are currently resident
    // in the OS page cache without triggering disk I/O or readahead (Linux
    // cachestat(2)). Returns [0, size], or -1 when unsupported or disallowed
    // (e.g. non-owned read-only files returning EPERM, older kernels, Windows).
    int64_t cached_bytes_in_range(uint64_t offset, size_t size) const;
    // Hint that [offset, offset + size) will be read soon; no-op where the
    // platform has no such hint.
    void advise_willneed(uint64_t offset, size_t size) const;

private:
    intptr_t     handle_   = -1;   // POSIX descriptor or Windows HANDLE
    uint64_t     size_     = 0;
    bool         direct_   = false;
    FileIdentity identity_{};
};

// Queries the file identity (device/volume, inode/file-index, size, mtime) of `path`
// or an open POSIX fd / Windows HANDLE.
bool query_file_identity(const std::string & path, FileIdentity & out);
bool query_file_identity_handle(intptr_t handle, FileIdentity & out);

// Memory the host can still hand out without swapping (Linux MemAvailable / cgroup,
// Windows available physical memory); 0 when unknown.
uint64_t host_available_bytes();
// Same as host_available_bytes(), distinguishing a real 0 (cgroup full) from unknown.
bool query_host_available_bytes(uint64_t & out);
// Same as host_available_bytes(), also crediting reclaimable amdgpu TTM page-pool
// pages on Linux (still excluding MIGRATE_CMA and bounded by cgroups). Use ONLY
// when the caller enforces an aggregate UMA budget so shared RAM is never double-counted.
uint64_t host_available_bytes_with_gpu_pool();
bool query_host_available_bytes_with_gpu_pool(uint64_t & out);

// Allocates `size` bytes (rounded up to direct_align()) of anonymous pages
// marked MADV_DONTFORK (and optionally MADV_HUGEPAGE) on Linux so O_DIRECT
// and GPU host-registration cannot suffer fork() CoW faults. Returns nullptr
// where unsupported or on failure. Release with free_direct_anon_pages().
void * alloc_direct_anon_pages(size_t size, size_t * out_mapped_size = nullptr,
                               bool hugepage = false, std::string * err = nullptr);
void free_direct_anon_pages(void * ptr, size_t mapped_size);

// Hint that [offset, offset + size) of a read-only mapping of `map_size`
// bytes at `map` will be read soon; no-op where unsupported.
void advise_mapped_willneed(const void * map, size_t map_size, uint64_t offset, size_t size);

// Acquire / release on a 32-bit word shared with a device or another thread
// through host-mapped memory, and the spin-wait pause.
uint32_t host_word_load_acquire(const uint32_t * p);
void host_word_store_release(uint32_t * p, uint32_t v);
void cpu_relax();

}  // namespace luce::common
