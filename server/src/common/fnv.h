// FNV-1a 64: one step per word (kvflash ledger and question-id hashes).
#pragma once

#include <cstdint>

namespace luce::common {

constexpr uint64_t kFnvBasis = 1469598103934665603ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

inline uint64_t fnv1a_mix(uint64_t h, uint64_t word) { return (h ^ word) * kFnvPrime; }

}  // namespace luce::common
