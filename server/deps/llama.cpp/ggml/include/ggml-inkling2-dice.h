#pragma once

#include <cmath>
#include <cstdint>

// One random field shared by host verification and device drafting. Pack
// absolute position and global token ID injectively, independent of the
// branch, slot, graph bucket, and number of proposals. SplitMix64 finalizer.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline double ggml_inkling2_gumbel(uint64_t nonce, uint32_t pos, uint32_t token) {
    uint64_t x = nonce + ((uint64_t(pos) << 32) | token) * 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    // Midpoints of 2^52 bins are strictly inside (0,1), even at the ends.
    const double u = (double(x >> 12) + 0.5) * 0x1p-52;
    return -log(-log(u));
}
