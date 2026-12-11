// The key of a cached prefix: a truncated SHA-1 of its token ids. The RAM
// index and the disk files use the same key.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>

namespace luce::common {

// SHA-1 hash of a prefix (truncated to 16 bytes).
using PrefixHash = std::array<uint8_t, 16>;
PrefixHash hash_prefix(const int32_t * ids, int count);

// Lower-case hex of `len` bytes: the names of what a hash keys (disk files
// and their layout directories).
std::string hex_string(const uint8_t * data, int len);

// Fast O(1) sampled 64-bit structural fingerprint of ids[0..len) for cheap
// mismatch rejection before exact std::equal().
inline uint64_t prefix_fp64(const int32_t * ids, int len) {
    if (len <= 0) return 0;
    auto mix_u64 = [](uint64_t x) -> uint64_t {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    const int probes[8] = {
        0,
        std::min(len - 1, 1),
        len / 4,
        len / 2,
        static_cast<int>((static_cast<int64_t>(len) * 3) / 4),
        std::max(0, len - 17),
        std::max(0, len - 2),
        len - 1,
    };
    uint64_t h = mix_u64(static_cast<uint64_t>(len));
    for (int p : probes) {
        h = mix_u64(h ^ static_cast<uint32_t>(ids[p]));
    }
    return h;
}

}  // namespace luce::common
