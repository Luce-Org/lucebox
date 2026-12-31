#pragma once

#include "batch_slot_manager.h"
#include "common/pinned_transfer.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <optional>
#include <limits>
#include <vector>

namespace luce::common {

// Reserved configuration value; resolved before model workers start.
inline constexpr size_t kAutoKvOffloadBytes = (std::numeric_limits<size_t>::max)();

// Available physical RAM, bounded by Linux cgroup v2 limits when present.
// Unknown on unsupported platforms/controllers: automatic sizing disables.
// Root arguments also allow tests to exercise captured proc/cgroup trees.
std::optional<size_t> available_kv_offload_memory(
    const char * proc_root = "/proc", const char * cgroup_root = "/sys/fs/cgroup");

// At most a quarter of remaining host headroom across all models, including
// explicit caps. The model supplies the maximum useful checkpoint payload.
size_t auto_kv_offload_budget(size_t pool_bytes, size_t available_bytes,
                              size_t explicit_bytes, size_t auto_models);

// Resolve LUCE_KVFLASH_MAX_HOST_MB against available RAM, warning on malformed
// values with `tag` so every backend shares one host-cap policy.
size_t kvflash_resolve_host_cap_bytes(const char * tag = "[kvflash]");

// One physical-page plane, e.g. one Qwen KV head or one DS4 compressed
// tensor. The engine defines the layout; no model-specific state moves here.
struct PagedKvTensor {
    ggml_tensor * tensor = nullptr;
    size_t offset = 0;
    size_t block_bytes = 0;
};

// Same-slot suspension: only paged KV leaves the device. Recurrent/raw-ring/
// compressor/draft state stays in its reserved slot, and the slot manager
// retains positions, history and RNG. Copies complete before blocks change
// ownership. All calls run on the engine's sole worker thread.
class PagedKvOffload {
public:
    PagedKvOffload(BatchSlotManager & slots, PagedKvPool & pool,
                   ggml_backend_t backend, std::vector<PagedKvTensor> tensors);
    size_t capacity() const;
    uint64_t pinned_transfer_bytes() const { return transfer_.allocated_bytes(); }
    BatchEngine::KvOffloadState state(int slot) const;
    bool suspend(int slot, size_t available_bytes, std::string & error);
    bool restore(int slot, std::vector<int32_t> & blocks, std::string & error);
    void discard(int slot);
    void detach_tensors();
    void rebind_tensors(ggml_backend_t backend, std::vector<PagedKvTensor> tensors);

private:
    struct SavedSlot {
        std::unique_ptr<uint8_t[]> data;
        size_t size = 0;
    };
    bool payload_size(size_t blocks, size_t & bytes, std::string & error) const;
    BatchSlotManager & slots_;
    PagedKvPool & pool_;
    ggml_backend_t backend_;
    std::vector<PagedKvTensor> tensors_;
    std::vector<SavedSlot> saved_;
    PinnedTransfer transfer_;
};

} // namespace luce::common
