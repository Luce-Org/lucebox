#include "common/batching/kv_slot_residency.h"

#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>
#include <unordered_map>

namespace luce::common {

namespace {
struct QuarantinedArchive {
    void * k2_dev = nullptr;
    uint8_t * dcbox_host = nullptr;
    size_t dcbox_bytes = 0;
    bool dcbox_is_halo = false;
    void * k2_ws = nullptr;
    std::shared_ptr<KvSlotResidency::HaloSlabPool> halo_slab_pool;
    std::vector<std::shared_ptr<KvSlotResidency::HostChunkBuf>> dma_bufs;
    std::vector<std::vector<uint32_t>> pool_pins;
};
std::mutex g_quarantine_mu;
std::vector<QuarantinedArchive> g_quarantined_archives;
}  // namespace

KvSlotResidency::KvSlotResidency(
        PagedKvPool & pool, ggml_backend_t backend,
        std::vector<PagedKvTensor> tensors, Config cfg)
    : pool_(pool), backend_(backend), tensors_(std::move(tensors)), cfg_(cfg) {
    const int bs = std::max(1, (int)pool_.block_size());
    cfg_.chunk_tokens = std::max(bs, (cfg_.chunk_tokens / bs) * bs);
    blocks_per_chunk_ = cfg_.chunk_tokens / bs;
    budget_chunks_ = std::max(1, cfg_.per_slot_tokens / cfg_.chunk_tokens);
    const int pin_res_tok = kvflash_preamble_reserve_in_pool(
        budget_chunks_ * cfg_.chunk_tokens, cfg_.preamble_reserve_tokens,
        cfg_.chunk_tokens);
    pin_reserve_chunks_ = pin_res_tok / cfg_.chunk_tokens;
    size_t per_block = 0;
    for (const auto & t : tensors_) per_block += t.block_bytes;
    chunk_bytes_ = per_block * (size_t)blocks_per_chunk_;
    slots_.resize(pool_.max_sequences());
    rebuild_plane_cache();
    if (halo_slab_pool_) halo_slab_pool_->reset(chunk_bytes_);
}

KvSlotResidency::~KvSlotResidency() {
    free_k2_device();
    bool poisoned = k2_ws_poisoned_;
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
    poisoned = poisoned || (k2_ws_ && kvflash_fused_ws_drain_failed(k2_ws_));
#endif
    if (poisoned) {
        std::lock_guard<std::mutex> lock(g_quarantine_mu);
        g_quarantined_archives.push_back({
            k2_dev_, dcbox_host_, dcbox_alloc_bytes_.load(std::memory_order_relaxed),
            dcbox_is_halo_, k2_ws_, std::move(halo_slab_pool_),
            std::move(quarantined_dma_bufs_), std::move(quarantined_pool_pins_)});
        k2_dev_ = k2_ws_ = nullptr; dcbox_host_ = nullptr; dcbox_halo_dev_ = nullptr;
        dcbox_alloc_bytes_.store(0, std::memory_order_relaxed); dcbox_is_halo_ = false;
    }
}

void KvSlotResidency::configure_k2(int n_layers, int n_kv_heads, int head_dim) {
    k2_cfg_layers_ = n_layers;
    k2_cfg_kv_heads_ = n_kv_heads;
    k2_cfg_head_dim_ = head_dim;
}

size_t KvSlotResidency::k2_device_bytes_allocated() const {
    size_t total = k2_alloc_bytes_;
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
    total += kvflash_fused_ws_bytes(k2_ws_);
#endif
    return total;
}

int32_t KvSlotResidency::alloc_k2_slot(int owner_slot) {
    if (!k2_free_slots_.empty()) {
        const int32_t dst = k2_free_slots_.back();
        k2_free_slots_.pop_back();
        return dst;
    }
    if (is_dcbox()) return -1;
    // Reclaim a K2 slot from another slot (exact Q8_0 remains in ch.host),
    // preferring inactive slots first, then globally oldest last_use.
    int best_s = -1, best_c = -1;
    bool best_active = true;
    uint64_t best_use = std::numeric_limits<uint64_t>::max();
    for (int s = 0; s < (int)slots_.size(); ++s) {
        if (s == owner_slot) continue;
        const SlotState & other = slots_[(size_t)s];
        for (int c = 0; c < (int)other.chunks.size(); ++c) {
            const Chunk & ch = other.chunks[(size_t)c];
            if (ch.k2_slot < 0) continue;
            if (!other.active) {
                best_s = s; best_c = c; best_active = false;
                break;
            }
            if (best_active && (best_s < 0 || ch.last_use < best_use)) {
                best_s = s; best_c = c; best_use = ch.last_use;
            }
        }
        if (!best_active) break;
    }
    if (best_s >= 0 && best_c >= 0) {
        Chunk & victim = slots_[(size_t)best_s].chunks[(size_t)best_c];
        const int32_t dst = victim.k2_slot;
        victim.k2_slot = -1;
        return dst;
    }
    return -1;
}

bool KvSlotResidency::release_chunk_k2(Chunk & ch) {
    if (k2_ws_poisoned_) {
        ch.k2_slot = -1;
        return false;
    }
    if (ch.k2_slot >= 0) {
        k2_free_slots_.push_back(ch.k2_slot);
        ch.k2_slot = -1;
        return true;
    }
    return false;
}

bool KvSlotResidency::release_slot_k2(SlotState & st) {
    bool any = false;
    for (Chunk & ch : st.chunks) any |= release_chunk_k2(ch);
    return any;
}

void KvSlotResidency::free_k2_device() {
    bool drained = !k2_ws_poisoned_;
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
    if (drained && backend_ && (k2_dev_ || dcbox_host_)) {
        ggml_backend_synchronize(backend_);
    }
    if (drained) drained = !k2_ws_ || kvflash_fused_ws_try_drain(k2_ws_);
#endif
    for (SlotState & st : slots_) {
        for (Chunk & ch : st.chunks) ch.k2_slot = -1;
    }
    k2_free_slots_.clear();
    if (drained) {
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
        if (k2_dev_) { kvflash_k2_device_free(k2_dev_); k2_dev_ = nullptr; }
        if (dcbox_host_) {
            if (dcbox_is_halo_) kvflash_halo_host_free(dcbox_host_, dcbox_alloc_bytes_.load(std::memory_order_relaxed));
            else delete[] dcbox_host_;
        }
        if (k2_ws_) { kvflash_fused_ws_free(k2_ws_); k2_ws_ = nullptr; }
#else
        delete[] dcbox_host_;
#endif
        dcbox_host_ = nullptr; dcbox_halo_dev_ = nullptr;
        dcbox_alloc_bytes_.store(0, std::memory_order_relaxed); dcbox_is_halo_ = false;
    }
    // If !drained, retain k2_ws_ + device/dcbox/dma pointers so teardown can
    // retry drain or quarantine them for process lifetime rather than UAF.
    k2_pool_ptrs_.clear();
    dcbox_pool_v_ptrs_.clear();
    k2_chunk_bytes_ = 0;
    k2_cap_slots_ = 0;
    k2_overflow_count_ = 0;
    k2_layers_ = 0;
    k2_kv_heads_ = 0;
    k2_head_dim_ = 0;
    k2_pool_nb2_ = 0;
    if (drained) {
        k2_alloc_bytes_ = 0;
        k2_init_failed_ = false;
        k2_ws_poisoned_ = false;
        for (const auto & pin : quarantined_pool_pins_) {
            if (!pin.empty()) pool_.unpin_prefix_blocks(pin);
        }
        quarantined_pool_pins_.clear();
        quarantined_dma_bufs_.clear();
    } else {
        k2_init_failed_ = true;
        k2_ws_poisoned_ = true;
    }
}

bool KvSlotResidency::ensure_k2_ready(
        int n_layers, int n_kv_heads, int head_dim, std::string * error) {
    auto fail = [&](const char * msg, bool permanent) {
        if (permanent) k2_init_failed_ = true;
        if (error) *error = msg;
        return false;
    };
    const bool dcbox = is_dcbox();
    if ((dcbox ? (dcbox_host_ != nullptr) : (k2_dev_ != nullptr)) &&
        (!dcbox || !backend_ || k2_ws_ != nullptr) &&
        (dcbox || k2_ws_ != nullptr) &&
        k2_layers_ == n_layers && k2_kv_heads_ == n_kv_heads && k2_head_dim_ == head_dim) {
        return true;
    }
    if (k2_init_failed_) return fail("archive permanently unavailable for KV layout", false);
    if (cfg_.max_k2_device_bytes == 0 || n_layers <= 0 || n_layers > kFusedMaxLayers ||
        n_kv_heads <= 0 || head_dim <= 0 || head_dim % 32 != 0 || head_dim > 256 ||
        cfg_.chunk_tokens % (int)pool_.block_size() != 0) {
        return fail("archive geometry or budget unsupported", false);
    }
    if (dcbox && ((head_dim != 128 && head_dim != 256) || cfg_.chunk_tokens != 64 || (int)pool_.block_size() != 16)) {
        return fail("DCBOX requires D in {128, 256}, chunk_tokens=64, block_size=16", true);
    }
    const size_t expected_rb = (size_t)(head_dim / 32) * 34u;
    if (!dcbox && !backend_) return fail("K2 requires GPU backend", false);

    std::vector<const uint8_t *> k_ptrs, v_ptrs;
    size_t pool_nb2 = 0;
    if (backend_) {
        const size_t need_tensors = (size_t)(dcbox ? 2 : 1) * (size_t)n_layers * (size_t)n_kv_heads;
        if (tensors_.size() < need_tensors) {
            return fail("archive tensor count smaller than attention planes", false);
        }
        ggml_tensor * t0 = tensors_[0].tensor;
        if (!t0 || t0->type != GGML_TYPE_Q8_0 || !t0->data) {
            return fail("archive requires Q8_0 paged KV tensors", true);
        }
        pool_nb2 = t0->nb[2];
        k_ptrs.resize((size_t)n_layers);
        if (dcbox) v_ptrs.resize((size_t)n_layers);
        for (int l = 0; l < n_layers; ++l) {
            ggml_tensor * kl = tensors_[(size_t)l * (size_t)n_kv_heads].tensor;
            if (!kl || !kl->data || kl->type != GGML_TYPE_Q8_0 ||
                (dcbox && (kl->ne[0] != head_dim || kl->ne[2] != n_kv_heads ||
                           kl->nb[1] != expected_rb || kl->nb[2] != pool_nb2))) {
                return fail("archive K tensor invalid or non-Q8_0", true);
            }
            k_ptrs[(size_t)l] = static_cast<const uint8_t *>(kl->data);
            if (dcbox) {
                ggml_tensor * vl = tensors_[(size_t)(n_layers + l) * (size_t)n_kv_heads].tensor;
                if (!vl || !vl->data || vl->type != GGML_TYPE_Q8_0 ||
                    vl->ne[0] != head_dim || vl->ne[2] != n_kv_heads ||
                    vl->nb[1] != expected_rb || vl->nb[2] != pool_nb2) {
                    return fail("DCBOX V tensor invalid or non-Q8_0", true);
                }
                v_ptrs[(size_t)l] = static_cast<const uint8_t *>(vl->data);
            }
        }
    }

    const size_t cbytes = dcbox
        ? kvflash_dcbox256_chunk_bytes(n_layers, n_kv_heads, head_dim)
        : kvflash_k2_chunk_bytes(n_layers, n_kv_heads, cfg_.chunk_tokens, head_dim);
    if (cbytes == 0) return fail("archive zero chunk size", true);

    size_t budget = cfg_.max_k2_device_bytes;
    int cap_slots = 0, ov_slots = 0;
    if (dcbox) {
        if (cfg_.max_host_bytes > 0) {
            const size_t used = host_bytes_used();
            const size_t avail = cfg_.max_host_bytes > used ? (cfg_.max_host_bytes - used) : 0;
            budget = std::min(budget, avail);
        }
        if (budget < cbytes) return fail("DCBOX256 budget < 1 chunk", false);
        cap_slots = (int)(budget / cbytes);
    } else {
        if (ggml_backend_dev_t dev = ggml_backend_get_device(backend_)) {
            size_t fr = 0, tot = 0;
            ggml_backend_dev_memory(dev, &fr, &tot);
            if (tot > 0) {
                constexpr size_t kReserve = 512ULL << 20;
                const size_t safe = fr > kReserve ? (fr - kReserve) / 2 : 0;
                budget = std::min(budget, safe);
            }
        }
        const int total_slots = budget > cbytes ? (int)(budget / cbytes) : 0;
        if (total_slots < 2) return fail("transient VRAM pressure: <2 K2 slots available", false);
        ov_slots = std::min(32, std::max(1, total_slots / 16));
        cap_slots = total_slots - ov_slots;
    }

    if (k2_dev_ || dcbox_host_) free_k2_device();
    const size_t total_bytes = (size_t)(cap_slots + ov_slots) * cbytes;
    if (dcbox) {
        const bool require_halo_map =
            (backend_ != nullptr && cfg_.force_halo_mapped && ggml_backend_cuda_halo_device() >= 0);
        const uint8_t * hdev = nullptr; uint8_t * host_buf = nullptr; bool is_halo = false;
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
        if (backend_) { host_buf = kvflash_halo_host_alloc(total_bytes, &hdev); is_halo = (host_buf != nullptr); }
        if (require_halo_map && (!host_buf || !hdev)) {
            if (host_buf) kvflash_halo_host_free(host_buf, total_bytes);
            return fail("DCBOX256 HIP mapped host alloc failed", false);
        }
        KvFlashFusedWs * ws = (backend_ && !k2_ws_) ? kvflash_fused_ws_new() : k2_ws_;
        if (backend_ && !ws) {
            if (host_buf) kvflash_halo_host_free(host_buf, total_bytes);
            return fail("transient DCBOX256 workspace alloc failed", false);
        }
        k2_ws_ = ws;
#else
        if (require_halo_map) return fail("DCBOX256 HIP mapped host alloc unavailable", false);
#endif
        if (!host_buf) {
            host_buf = new (std::nothrow) uint8_t[total_bytes];
            if (!host_buf) return fail("DCBOX256 host alloc failed", false);
            hdev = nullptr; is_halo = false;
        }
        dcbox_host_ = host_buf; dcbox_halo_dev_ = hdev;
        dcbox_alloc_bytes_.store(total_bytes, std::memory_order_relaxed);
        dcbox_is_halo_ = is_halo; k2_alloc_bytes_ = 0;
    } else {
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
        std::string err;
        void * dev_buf = kvflash_k2_device_alloc(total_bytes, &err);
        if (!dev_buf) { if (error) *error = "transient K2 device alloc failed: " + err; return false; }
        KvFlashFusedWs * ws = k2_ws_ ? k2_ws_ : kvflash_fused_ws_new();
        if (!ws) { kvflash_k2_device_free(dev_buf); return fail("transient K2 workspace alloc failed", false); }
        k2_dev_ = dev_buf; k2_ws_ = ws; k2_alloc_bytes_ = total_bytes;
#else
        return fail("K2 unavailable in CPU-only build", false);
#endif
    }

    k2_pool_ptrs_ = std::move(k_ptrs);
    dcbox_pool_v_ptrs_ = std::move(v_ptrs);
    k2_pool_nb2_ = pool_nb2;
    k2_chunk_bytes_ = cbytes;
    k2_cap_slots_ = cap_slots;
    k2_overflow_count_ = ov_slots;
    k2_layers_ = n_layers;
    k2_kv_heads_ = n_kv_heads;
    k2_head_dim_ = head_dim;
    k2_free_slots_.resize((size_t)cap_slots);
    for (int i = 0; i < cap_slots; ++i) k2_free_slots_[(size_t)i] = cap_slots - 1 - i;
    return true;
}

KvSlotResidency::HaloSlabPool::Slab::~Slab() {
    if (host_base) {
        if (pool_allocated_bytes) {
            pool_allocated_bytes->fetch_sub(bytes, std::memory_order_relaxed);
        }
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
        kvflash_halo_host_free(host_base, bytes);
#endif
        host_base = nullptr;
        dev_base = nullptr;
    }
}

void KvSlotResidency::HaloSlabPool::reset(size_t new_chunk_bytes) {
    std::lock_guard<std::mutex> lock(mu);
    ++generation;
    chunk_bytes = new_chunk_bytes;
    free_chunks.clear();
}

bool KvSlotResidency::HaloSlabPool::alloc(
        size_t req_chunk_bytes, size_t mapped_cap,
        std::shared_ptr<Slab> & out_slab, size_t & out_offset,
        uint64_t & out_gen) {
    out_slab.reset();
    out_offset = 0;
    out_gen = 0;
    if (req_chunk_bytes == 0) return false;
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
    std::lock_guard<std::mutex> lock(mu);
    if (chunk_bytes != req_chunk_bytes) {
        ++generation;
        chunk_bytes = req_chunk_bytes;
        free_chunks.clear();
    }
    if (!free_chunks.empty()) {
        FreeEntry entry = std::move(free_chunks.back());
        free_chunks.pop_back();
        out_slab = std::move(entry.slab);
        out_offset = entry.offset;
        out_gen = generation;
        return true;
    }
    const size_t cur_alloc = allocated_bytes->load(std::memory_order_relaxed);
    const size_t avail_chunks =
        (mapped_cap > cur_alloc) ? ((mapped_cap - cur_alloc) / req_chunk_bytes) : 0;
    if (avail_chunks == 0) return false;
    const size_t chunks_per_slab = std::max<size_t>(1, kTargetSlabBytes / req_chunk_bytes);
    size_t slab_chunks = std::min(chunks_per_slab, avail_chunks);
    while (slab_chunks >= 1) {
        const size_t slab_bytes = slab_chunks * req_chunk_bytes;
        // Allocate C++ owner and reserve freelist capacity BEFORE acquiring the
        // HIP mapping so a throwing allocation can never leak the mapped slab.
        auto slab = std::make_shared<Slab>();
        if (slab_chunks > 1) {
            free_chunks.reserve(free_chunks.size() + slab_chunks - 1);
        }
        const uint8_t * dev_base = nullptr;
        if (uint8_t * host_base = kvflash_halo_host_alloc(slab_bytes, &dev_base)) {
            slab->host_base = host_base;
            slab->dev_base = dev_base;
            slab->bytes = slab_bytes;
            slab->pool_allocated_bytes = allocated_bytes;
            allocated_bytes->fetch_add(slab_bytes, std::memory_order_relaxed);
            if (slab_chunks > 1) {
                for (size_t i = slab_chunks - 1; i >= 1; --i) {
                    free_chunks.push_back({slab, i * req_chunk_bytes});
                }
            }
            out_slab = std::move(slab);
            out_offset = 0;
            out_gen = generation;
            return true;
        }
        if (slab_chunks == 1) break;
        slab_chunks = std::max<size_t>(1, slab_chunks / 2);
    }
    return false;
#else
    (void)mapped_cap;
    return false;
#endif
}

std::shared_ptr<KvSlotResidency::HostChunkBuf> KvSlotResidency::alloc_host_chunk(
        size_t bytes, bool zero_init) {
    auto counter = live_host_bytes_;
    std::weak_ptr<HaloSlabPool> pool_weak = halo_slab_pool_;
    auto buf = std::make_unique<HostChunkBuf>();
    uint64_t slab_gen = 0;
    if (bytes > 0) {
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
        if (cfg_.force_halo_mapped) {
            // Cap KFD-pinned UMA archive bytes so Mix + high-C never exhausts pinned RAM;
            // excess archive chunks gracefully stay pageable for normal PCIe recall.
            constexpr size_t kMaxHaloMappedBytes = size_t(48) << 30;
            const size_t mapped_cap = cfg_.max_host_bytes > 0
                ? std::min((cfg_.max_host_bytes * 3) / 4, kMaxHaloMappedBytes)
                : kMaxHaloMappedBytes;
            std::shared_ptr<HaloSlabPool::Slab> slab;
            size_t slab_offset = 0;
            if (halo_slab_pool_ &&
                halo_slab_pool_->alloc(bytes, mapped_cap, slab, slab_offset, slab_gen)) {
                buf->halo_slab = std::move(slab);
                buf->halo_host_ptr = buf->halo_slab->host_base + slab_offset;
                buf->halo_dev_ptr  = buf->halo_slab->dev_base + slab_offset;
            }
        }
#endif
        if (!buf->halo_host_ptr) {
            buf->ptr.reset(new uint8_t[bytes]);
        }
        buf->nbytes = bytes;
        if (zero_init) {
            std::memset(buf->data(), 0, bytes);
        }
    }
    const bool is_mapped = (buf->halo_host_ptr != nullptr);
    if (!is_mapped && bytes > 0) {
        counter->fetch_add(bytes, std::memory_order_relaxed);
    }
    return std::shared_ptr<HostChunkBuf>(
        buf.release(),
        [pool_weak, slab_gen, counter, bytes, is_mapped](HostChunkBuf * p) noexcept {
            if (!is_mapped && bytes > 0) {
                counter->fetch_sub(bytes, std::memory_order_relaxed);
            }
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
            if (p->halo_host_ptr && p->halo_slab) {
                try {
                    if (auto pool = pool_weak.lock()) {
                        std::lock_guard<std::mutex> lock(pool->mu);
                        if (pool->chunk_bytes == bytes && pool->generation == slab_gen) {
                            const size_t offset =
                                static_cast<size_t>(p->halo_host_ptr - p->halo_slab->host_base);
                            pool->free_chunks.push_back({std::move(p->halo_slab), offset});
                        }
                    }
                } catch (...) {
                    // Best-effort recycling: dropping p->halo_slab frees the slab cleanly.
                }
            }
#else
            (void)pool_weak;
            (void)slab_gen;
#endif
            delete p;
        });
}

int KvSlotResidency::count_evicted_halo_chunks(int slot) const {
    if (slot < 0 || slot >= (int)slots_.size() || !slots_[slot].active) return 0;
    const SlotState & st = slots_[slot];
    if ((size_t)st.resident_chunks >= st.chunks.size()) return 0;
    int count = 0;
    for (const Chunk & ch : st.chunks) {
        if (!ch.resident && ch.host && ch.host->halo_dev_ptr && ch.host->size() == chunk_bytes_) {
            ++count;
        }
    }
    return count;
}

bool KvSlotResidency::collect_evicted_halo_chunks(
        int slot,
        std::vector<const uint8_t *> & out_raw_q8,
        std::vector<const void *> & out_dcbox,
        std::string & error) const {
    auto fail = [&](const char * msg) { out_raw_q8.clear(); out_dcbox.clear(); error = msg; return false; };
    out_raw_q8.clear(); out_dcbox.clear();
    if (!is_dcbox()) return fail("collect_evicted_halo_chunks: archive format is not DCBOX256");
    if (k2_ws_poisoned_) return fail("collect_evicted_halo_chunks: archive poisoned by prior drain failure");
    if (slot < 0 || slot >= (int)slots_.size() || !slots_[(size_t)slot].active) {
        return fail("collect_evicted_halo_chunks: invalid or inactive slot");
    }
    const SlotState & st = slots_[(size_t)slot];
    if ((size_t)st.resident_chunks >= st.chunks.size()) return true;
    if (cfg_.force_halo_mapped && backend_ && ggml_backend_cuda_halo_device() >= 0 && !dcbox_halo_dev_) {
        return fail("collect_evicted_halo_chunks: DCBOX256 missing HIP device mapping");
    }
    const uint8_t * dcbox_base = dcbox_halo_dev_ ? dcbox_halo_dev_ : dcbox_host_;
    for (const Chunk & ch : st.chunks) {
        if (ch.resident) continue;
        if (!ch.host || ch.host->empty() || (chunk_bytes_ > 0 && ch.host->size() != chunk_bytes_)) {
            return fail("collect_evicted_halo_chunks: evicted chunk missing host payload");
        }
        if (!dcbox_base || k2_chunk_bytes_ == 0 || ch.k2_slot < 0 || ch.k2_slot >= k2_cap_slots_) {
            return fail("collect_evicted_halo_chunks: evicted chunk missing DCBOX256 plane");
        }
        out_raw_q8.push_back(ch.host->halo_dev_ptr);
        out_dcbox.push_back(dcbox_base + (size_t)ch.k2_slot * k2_chunk_bytes_);
    }
    return true;
}

void KvSlotResidency::rebuild_plane_cache() {
    cached_planes_.clear();
    cached_target_dev_ = -1;
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
    if (!backend_ || tensors_.empty() || chunk_bytes_ == 0) return;
    cached_planes_.reserve(tensors_.size());
    size_t chunk_off = 0;
    if (!ggml_backend_is_cuda(backend_)) return;
    const int device = ggml_backend_cuda_get_device_id(backend_);
    if (device < 0) return;
    const auto target = ggml_backend_cuda_buffer_type(device);
    for (const PagedKvTensor & t : tensors_) {
        if (!t.tensor || t.block_bytes == 0) continue;
        const ggml_backend_buffer_t tb =
            t.tensor->view_src ? t.tensor->view_src->buffer : t.tensor->buffer;
        if (!t.tensor->data || !tb || ggml_backend_buffer_get_type(tb) != target) {
            cached_planes_.clear();
            return;
        }
        cached_planes_.push_back({
            static_cast<uint8_t *>(t.tensor->data) + t.offset,
            t.block_bytes,
            chunk_off,
        });
        chunk_off += (size_t)blocks_per_chunk_ * t.block_bytes;
    }
    if (chunk_off != chunk_bytes_) {
        cached_planes_.clear();
        return;
    }
    cached_target_dev_ = device;
#endif
}

bool KvSlotResidency::transfer_chunks(
        const std::vector<uint32_t> & phys_blocks,
        const std::vector<uint8_t *> & host_chunks,
        bool is_d2h, std::string & error,
        const uint8_t * host_is_pinned,
        bool * out_synced) {
    if (out_synced) *out_synced = true;
    if (host_chunks.empty() || chunk_bytes_ == 0 || !backend_) return true;
    bool fallback = true;
    if (try_gpu_paged_transfer(
            phys_blocks, host_chunks, is_d2h, fallback, error, host_is_pinned, out_synced)) {
        return true;
    }
    if (!fallback) return false;
    // PinnedTransfer d2h/h2d return void: ggml aborts on a failed copy, so there
    // is no per-chunk result to check and no silent-corruption path here.
    auto xfer = transfer_.scope(backend_);
    const size_t bpc = (size_t)blocks_per_chunk_;
    for (size_t c = 0; c < host_chunks.size(); ++c) {
        const uint32_t * cblks = phys_blocks.data() + c * bpc;
        size_t n_lb = 0;
        while (n_lb < bpc && cblks[n_lb] != 0xFFFFFFFFu) ++n_lb;
        if (is_d2h && n_lb < bpc) {
            std::memset(host_chunks[c], 0, chunk_bytes_);
        }
        size_t plane_off = 0;
        for (const PagedKvTensor & t : tensors_) {
            if (!t.tensor || t.block_bytes == 0) continue;
            for (size_t i = 0; i < n_lb;) {
                size_t run = 1;
                while (i + run < n_lb && cblks[i + run] == cblks[i] + run) ++run;
                const size_t nbytes = run * t.block_bytes;
                const size_t dev_off = t.offset + (size_t)cblks[i] * t.block_bytes;
                uint8_t * hptr = host_chunks[c] + plane_off + i * t.block_bytes;
                if (is_d2h) xfer.d2h(t.tensor, dev_off, hptr, nbytes);
                else        xfer.h2d(t.tensor, dev_off, hptr, nbytes);
                i += run;
            }
            plane_off += bpc * t.block_bytes;
        }
    }
    xfer.finish();
    return true;
}

bool KvSlotResidency::try_gpu_paged_transfer(
        const std::vector<uint32_t> & phys_blocks,
        const std::vector<uint8_t *> & host_chunks,
        bool is_d2h, bool & out_fallback, std::string & error,
        const uint8_t * host_is_pinned,
        bool * out_synced) {
    out_fallback = true;
    if (out_synced) *out_synced = true;
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
    if (host_chunks.empty() || chunk_bytes_ == 0 || !backend_ || !k2_ws_healthy() ||
        cached_planes_.empty()) {
        return false;
    }
    if (!k2_ws_) {
        k2_ws_ = kvflash_fused_ws_new();
        if (!k2_ws_) return false;
    }
    // Order transfer stream after prior target graph writes/reads on backend_
    // via GPU event fence (falling back to host sync if no CUDA/HIP stream).
    void * fence_stream =
        ggml_backend_is_cuda(backend_) ? ggml_backend_cuda_enter_stream(backend_) : nullptr;
    if (!fence_stream) {
        ggml_backend_synchronize(backend_);
    }
    bool unsupported = false;
    bool synced = true;
    std::string gpu_err;
    if (kvflash_paged_transfer_gpu(
            k2_ws_, cached_planes_, blocks_per_chunk_, chunk_bytes_,
            phys_blocks.data(), host_chunks.data(), (int)host_chunks.size(),
            is_d2h, &unsupported, &gpu_err, &synced,
            cached_target_dev_, fence_stream, host_is_pinned)) {
        out_fallback = false;
        return true;
    }
    if (unsupported) {
        out_fallback = true;
        return false;
    }
    out_fallback = false;
    if (out_synced) *out_synced = synced;
    if (!synced) {
        quarantine_blocks(phys_blocks);
    }
    error = gpu_err.empty() ? "kvflash_paged_transfer_gpu failed" : gpu_err;
    return false;
#else
    (void)phys_blocks; (void)host_chunks; (void)is_d2h; (void)error;
    (void)host_is_pinned;
    return false;
#endif
}

int KvSlotResidency::compute_pinned_chunks(int preamble_tokens) const {
    const int pin_rows = kvflash_preamble_pin_rows(
        preamble_tokens, pin_reserve_chunks_ * cfg_.chunk_tokens);
    const int max_pin = std::max(0, budget_chunks_ - cfg_.tail_window_chunks - 2);
    return std::min(max_pin, (pin_rows + cfg_.chunk_tokens - 1) / cfg_.chunk_tokens);
}

template <typename T>
void KvSlotResidency::quarantine_blocks(const std::vector<T> & blocks) {
    std::vector<uint32_t> pin_blks;
    pin_blks.reserve(blocks.size());
    for (T pb : blocks) {
        if constexpr (std::is_signed_v<T>) {
            if (pb >= 0) pin_blks.push_back(static_cast<uint32_t>(pb));
        } else {
            if (pb != 0xFFFFFFFFu) pin_blks.push_back(pb);
        }
    }
    if (!pin_blks.empty() &&
        pool_.pin_physical_blocks(pin_blks) == PagedKvStatus::Ok) {
        quarantined_pool_pins_.push_back(std::move(pin_blks));
    }
    k2_ws_poisoned_ = true;
}

void KvSlotResidency::quarantine_external_failure() {
    k2_ws_poisoned_ = true;
    for (SlotState & st : slots_) {
        for (Chunk & ch : st.chunks) {
            if (ch.host) quarantined_dma_bufs_.push_back(ch.host);
        }
    }
}

void KvSlotResidency::clear(int slot) {
    if (slot < 0 || slot >= (int)slots_.size()) return;
    if (k2_ws_poisoned_) {
        for (Chunk & ch : slots_[(size_t)slot].chunks) {
            if (ch.host) quarantined_dma_bufs_.push_back(std::move(ch.host));
            ch.k2_slot = -1;
        }
        slots_[(size_t)slot] = SlotState{};
        return;
    }
    if (slots_[(size_t)slot].active && halo_mapped_requested() && backend_) {
        ggml_backend_synchronize(backend_);
    }
    release_slot_k2(slots_[(size_t)slot]);
    slots_[(size_t)slot] = SlotState{};
}

bool KvSlotResidency::detach_tensors() {
    for (int s = 0; s < (int)slots_.size(); ++s) clear(s);
    free_k2_device();
    if (k2_ws_poisoned_) {
        return false;
    }
    tensors_.clear();
    backend_ = nullptr;
    chunk_bytes_ = 0;
    cached_planes_.clear();
    cached_target_dev_ = -1;
    if (halo_slab_pool_) halo_slab_pool_->reset(0);
    return true;
}

void KvSlotResidency::rebind_tensors(
        ggml_backend_t backend, std::vector<PagedKvTensor> tensors) {
    if (halo_mapped_requested() && backend_) {
        ggml_backend_synchronize(backend_);
    }
    free_k2_device();
    backend_ = backend;
    tensors_ = std::move(tensors);
    size_t per_block = 0;
    for (const auto & t : tensors_) per_block += t.block_bytes;
    chunk_bytes_ = per_block * (size_t)blocks_per_chunk_;
    rebuild_plane_cache();
    if (halo_slab_pool_) halo_slab_pool_->reset(chunk_bytes_);
}

void KvSlotResidency::init_slot(
        int slot, PagedKvSequenceHandle handle, int preamble_tokens,
        int shared_tokens) {
    if (slot < 0 || slot >= (int)slots_.size()) return;
    clear(slot);
    SlotState & st = slots_[(size_t)slot];
    st.active = true;
    st.handle = handle;
    st.epoch = 1;
    st.pinned_chunks = compute_pinned_chunks(preamble_tokens);
    if (shared_tokens > 0) {
        on_tokens_written(slot, 0, shared_tokens);
    }
}

void KvSlotResidency::on_tokens_written(int slot, int old_pos, int new_pos) {
    if (slot < 0 || slot >= (int)slots_.size() || new_pos <= old_pos) return;
    SlotState & st = slots_[(size_t)slot];
    if (!st.active) return;
    const int first_c = old_pos / cfg_.chunk_tokens;
    const int last_c  = (new_pos - 1) / cfg_.chunk_tokens;
    if (last_c + 1 > (int)st.chunks.size()) {
        st.chunks.resize((size_t)(last_c + 1));
    }
    bool changed = false;
    for (int c = first_c; c <= last_c; ++c) {
        Chunk & ch = st.chunks[(size_t)c];
        if (!ch.resident) {
            ch.resident = true;
            ++st.resident_chunks;
            changed = true;
        }
        ch.dirty = true;
        ch.pinned = (c == 0) || (c < st.pinned_chunks);
        ch.last_use = ++global_clock_;
        (void)release_chunk_k2(ch);
    }
    const int bs = (int)pool_.block_size();
    const int old_blocks = (old_pos + bs - 1) / bs;
    const int new_blocks = (new_pos + bs - 1) / bs;
    if (changed || new_blocks != old_blocks) {
        ++st.epoch;
    }
}

bool KvSlotResidency::evict_chunks(
        int slot, SlotState & st, const std::vector<int> & chunk_indices,
        const std::vector<uint32_t> & block_table, std::string & error) {
    if (chunk_indices.empty()) return true;
    struct D2hItem {
        int c;
        uint32_t first_lb;
    };
    std::vector<D2hItem> d2h_list;
    d2h_list.reserve(chunk_indices.size());

    // Pre-validate every victim and check total host-RAM budget before
    // allocating or mutating any chunk state.
    size_t pending_new_host_bytes = 0;
    for (int chunk_idx : chunk_indices) {
        if (chunk_idx < 0 || chunk_idx >= (int)st.chunks.size()) {
            error = "evict_chunks out of chunk range";
            return false;
        }
        const Chunk & ch = st.chunks[(size_t)chunk_idx];
        if (!ch.resident) continue;
        const uint32_t first_lb = (uint32_t)chunk_idx * (uint32_t)blocks_per_chunk_;
        if (first_lb + (uint32_t)blocks_per_chunk_ > block_table.size()) {
            error = "evict_chunks out of block_table range";
            return false;
        }
        for (uint32_t i = 0; i < (uint32_t)blocks_per_chunk_; ++i) {
            if (block_table[first_lb + i] == PagedKvPool::kEvictedBlock) {
                error = "evict_chunks encountered already-evicted block";
                return false;
            }
        }
        const bool has_host = (ch.host && ch.host->size() == chunk_bytes_);
        const bool skip_d2h_clean = (!ch.dirty && has_host);
        if (!skip_d2h_clean && chunk_bytes_ > 0 && backend_) {
            const bool need_alloc = !has_host || ch.host.use_count() > 1;
            if (need_alloc) pending_new_host_bytes += chunk_bytes_;
        }
    }
    if (is_dcbox() && !dcbox_host_ && k2_cfg_layers_ > 0 &&
        !ensure_k2_ready(k2_cfg_layers_, k2_cfg_kv_heads_, k2_cfg_head_dim_, &error)) {
        return false;
    }
    const size_t reusable_mapped = (cfg_.force_halo_mapped && halo_slab_pool_)
        ? halo_slab_pool_->free_bytes() : 0;
    const size_t net_new_host_bytes = pending_new_host_bytes > reusable_mapped
        ? (pending_new_host_bytes - reusable_mapped) : 0;
    if (cfg_.max_host_bytes > 0 &&
        net_new_host_bytes > 0 &&
        host_bytes_used() + net_new_host_bytes > cfg_.max_host_bytes) {
        error = "kvflash host RAM archive budget exhausted";
        return false;
    }

    for (int chunk_idx : chunk_indices) {
        Chunk & ch = st.chunks[(size_t)chunk_idx];
        if (!ch.resident) continue;
        const uint32_t first_lb = (uint32_t)chunk_idx * (uint32_t)blocks_per_chunk_;
        const bool has_host = (ch.host && ch.host->size() == chunk_bytes_);
        const bool skip_d2h_clean = (!ch.dirty && has_host);
        if (skip_d2h_clean) {
            ++st.stats.d2h_skipped;
        } else if (chunk_bytes_ > 0 && backend_) {
            const bool need_alloc = !has_host || ch.host.use_count() > 1;
            if (need_alloc) {
                ch.host = alloc_host_chunk(chunk_bytes_);
            }
            d2h_list.push_back({chunk_idx, first_lb});
        }
    }

    // Single batched DMA + single GPU sync for all victims!
    if (!d2h_list.empty()) {
        std::vector<uint32_t> gpu_blks;
        std::vector<uint8_t *> gpu_dsts;
        std::vector<uint8_t> host_pinned;
        gpu_blks.reserve(d2h_list.size() * (size_t)blocks_per_chunk_);
        gpu_dsts.reserve(d2h_list.size());
        host_pinned.reserve(d2h_list.size());
        for (const auto & item : d2h_list) {
            const auto & host = st.chunks[(size_t)item.c].host;
            gpu_dsts.push_back(host->data());
            host_pinned.push_back(host->halo_host_ptr != nullptr ? 1 : 0);
            gpu_blks.insert(gpu_blks.end(),
                            block_table.begin() + item.first_lb,
                            block_table.begin() + item.first_lb + blocks_per_chunk_);
        }
        bool synced = true;
        if (!transfer_chunks(gpu_blks, gpu_dsts, /*is_d2h=*/true, error,
                             host_pinned.data(), &synced)) {
            if (!synced) {
                for (const auto & item : d2h_list) {
                    quarantined_dma_bufs_.push_back(st.chunks[(size_t)item.c].host);
                }
            }
            return false;
        }
    }

    // Quantize newly evicted chunks directly on GPU into DCBOX256 (mandatory,
    // fail-closed) or K2 archive (optional) BEFORE freeing physical K/V blocks.
    const bool dcbox = is_dcbox();
    if (dcbox && backend_) {
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
        if (!ensure_k2_ready(k2_cfg_layers_, k2_cfg_kv_heads_, k2_cfg_head_dim_, &error)) {
            return false;
        }
#else
        error = "evict_chunks: DCBOX256 quantizer unavailable in CPU-only build";
        return false;
#endif
    }
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
    if (!dcbox && !k2_dev_ && k2_cfg_layers_ > 0 && k2_cfg_kv_heads_ > 0 && k2_cfg_head_dim_ > 0) {
        ensure_k2_ready(k2_cfg_layers_, k2_cfg_kv_heads_, k2_cfg_head_dim_);
    }
    if ((dcbox ? (dcbox_host_ && backend_) : (k2_dev_ != nullptr)) && k2_ws_) {
        std::vector<int32_t> k2_phys;
        std::vector<int32_t> k2_dst;
        std::vector<int> k2_chunks;
        k2_phys.reserve(chunk_indices.size() * (size_t)blocks_per_chunk_);
        k2_dst.reserve(chunk_indices.size());
        k2_chunks.reserve(chunk_indices.size());
        for (int chunk_idx : chunk_indices) {
            Chunk & ch = st.chunks[(size_t)chunk_idx];
            if (!ch.resident || ch.k2_slot >= 0) continue;
            const int32_t dst = alloc_k2_slot(slot);
            if (dst < 0) {
                if (dcbox) {
                    for (int32_t d : k2_dst) k2_free_slots_.push_back(d);
                    error = "evict_chunks: DCBOX256 archive slot exhaustion";
                    return false;
                }
                continue;
            }
            const uint32_t first_lb = (uint32_t)chunk_idx * (uint32_t)blocks_per_chunk_;
            for (int i = 0; i < blocks_per_chunk_; ++i) {
                k2_phys.push_back((int32_t)block_table[first_lb + (uint32_t)i]);
            }
            k2_dst.push_back(dst);
            k2_chunks.push_back(chunk_idx);
        }
        if (!k2_dst.empty()) {
            void * fence_stream = (backend_ && ggml_backend_is_cuda(backend_))
                ? ggml_backend_cuda_enter_stream(backend_) : nullptr;
            if (!fence_stream && backend_) ggml_backend_synchronize(backend_);
            std::string k2_err;
            bool quant_synced = false;
            const bool ok = dcbox
                ? kvflash_dcbox256_quantize_paged_q8(
                      k2_ws_, k2_pool_ptrs_, dcbox_pool_v_ptrs_, k2_pool_nb2_,
                      k2_layers_, k2_kv_heads_, cfg_.chunk_tokens, (int)pool_.block_size(),
                      k2_phys, k2_dst, dcbox_host_, &k2_err, &quant_synced, fence_stream, k2_head_dim_)
                : kvflash_k2_quantize_paged_q8(
                      k2_ws_, k2_pool_ptrs_, k2_pool_nb2_,
                      k2_layers_, k2_kv_heads_, k2_head_dim_,
                      cfg_.chunk_tokens, (int)pool_.block_size(),
                      k2_phys, k2_dst, k2_dev_, &k2_err, &quant_synced, fence_stream);
            if (ok) {
                for (size_t i = 0; i < k2_chunks.size(); ++i) {
                    st.chunks[(size_t)k2_chunks[i]].k2_slot = k2_dst[i];
                }
            } else if (!quant_synced) {
                quarantine_blocks(k2_phys);
                error = std::string("evict_chunks: ") + (dcbox ? "dcbox256" : "k2") +
                        " quantization stream sync failed: " + k2_err;
                return false;
            } else {
                for (int32_t dst : k2_dst) k2_free_slots_.push_back(dst);
                if (dcbox) {
                    error = "evict_chunks: dcbox256 quantization failed: " + k2_err;
                    return false;
                }
            }
        }
    }
#endif

    for (int chunk_idx : chunk_indices) {
        Chunk & ch = st.chunks[(size_t)chunk_idx];
        if (!ch.resident) continue;
        const uint32_t first_lb = (uint32_t)chunk_idx * (uint32_t)blocks_per_chunk_;
        const PagedKvStatus ps = pool_.evict_logical_blocks(
            st.handle, first_lb, (uint32_t)blocks_per_chunk_);
        if (ps != PagedKvStatus::Ok) {
            error = std::string("evict_logical_blocks failed: ") + paged_kv_status_string(ps);
            return false;
        }
        ch.resident = false;
        ch.dirty = false;
        ch.recalled = false;
        --st.resident_chunks;
        ++st.stats.evictions;
    }
    ++st.epoch;
    return true;
}

bool KvSlotResidency::restore_chunks(
        SlotState & st, const std::vector<int> & chunk_indices,
        std::string & error) {
    if (chunk_indices.empty()) return true;
    struct PendingRestore {
        int c = -1;
        uint32_t first_lb = 0;
        std::vector<uint32_t> phys_blocks;
    };
    std::vector<PendingRestore> pending;
    pending.reserve(chunk_indices.size());

    // Step 1: validate every target chunk and its archived host payload BEFORE
    // mutating PagedKvPool or residency flags. Evicted shared chunks are always
    // restored privately from their archived host bytes (prevents recycled-pin
    // ABA attachment to an unrelated prefix checkpoint).
    for (int chunk_idx : chunk_indices) {
        if (chunk_idx < 0 || chunk_idx >= (int)st.chunks.size()) {
            error = "restore_chunks out of chunk range";
            return false;
        }
        const Chunk & ch = st.chunks[(size_t)chunk_idx];
        if (ch.resident) continue;
        if (chunk_bytes_ > 0 && backend_ &&
            (!ch.host || ch.host->size() != chunk_bytes_)) {
            error = "restore_chunks missing host payload";
            return false;
        }
        pending.push_back({chunk_idx, (uint32_t)chunk_idx * (uint32_t)blocks_per_chunk_, {}});
    }
    if (pending.empty()) return true;

    // Step 2: allocate all physical blocks transactionally; roll back any
    // earlier allocations if a later chunk fails.
    for (size_t i = 0; i < pending.size(); ++i) {
        const PagedKvStatus ps = pool_.restore_logical_blocks(
            st.handle, pending[i].first_lb, (uint32_t)blocks_per_chunk_,
            pending[i].phys_blocks);
        if (ps != PagedKvStatus::Ok) {
            for (size_t j = 0; j < i; ++j) {
                (void)pool_.evict_logical_blocks(
                    st.handle, pending[j].first_lb, (uint32_t)blocks_per_chunk_);
            }
            error = std::string("restore_logical_blocks failed: ") + paged_kv_status_string(ps);
            return false;
        }
    }

    // Step 3: single batched H2D DMA + single GPU sync for all recalled chunks.
    if (chunk_bytes_ > 0 && backend_) {
        std::vector<uint32_t> gpu_blks;
        std::vector<uint8_t *> gpu_srcs;
        std::vector<uint8_t> host_pinned;
        gpu_blks.reserve(pending.size() * (size_t)blocks_per_chunk_);
        gpu_srcs.reserve(pending.size());
        host_pinned.reserve(pending.size());
        for (const auto & item : pending) {
            const auto & host = st.chunks[(size_t)item.c].host;
            gpu_srcs.push_back(host->data());
            host_pinned.push_back(host->halo_host_ptr != nullptr ? 1 : 0);
            gpu_blks.insert(gpu_blks.end(), item.phys_blocks.begin(), item.phys_blocks.end());
        }
        bool synced = true;
        if (!transfer_chunks(gpu_blks, gpu_srcs, /*is_d2h=*/false, error,
                             host_pinned.data(), &synced)) {
            if (!synced) {
                for (const auto & item : pending) {
                    quarantined_dma_bufs_.push_back(st.chunks[(size_t)item.c].host);
                }
            }
            for (const auto & item : pending) {
                (void)pool_.evict_logical_blocks(
                    st.handle, item.first_lb, (uint32_t)blocks_per_chunk_);
            }
            return false;
        }
    }

    // Step 4: publish resident bits and epoch only after every block + DMA succeeded.
    for (const auto & item : pending) {
        Chunk & ch = st.chunks[(size_t)item.c];
        ch.resident = true;
        ch.dirty = false;
        ch.last_use = ++global_clock_;
        (void)release_chunk_k2(ch);
        ++st.resident_chunks;
        ++st.stats.recalls;
    }
    ++st.epoch;
    return true;
}

bool KvSlotResidency::would_evict(
        int slot, int cur_pos, int add_tokens) const {
    if (slot < 0 || slot >= (int)slots_.size() || add_tokens <= 0) return false;
    const SlotState & st = slots_[(size_t)slot];
    if (!st.active) return false;
    const int end_pos = cur_pos + add_tokens;
    const int new_chunks_needed =
        (end_pos + cfg_.chunk_tokens - 1) / cfg_.chunk_tokens -
        (cur_pos + cfg_.chunk_tokens - 1) / cfg_.chunk_tokens;
    return new_chunks_needed > 0 &&
           st.resident_chunks + new_chunks_needed > budget_chunks_;
}

bool KvSlotResidency::ensure_capacity(
        int slot, int cur_pos, int add_tokens, std::string & error,
        int decode_start_pos, int protected_chunk) {
    if (slot < 0 || slot >= (int)slots_.size()) return false;
    SlotState & st = slots_[(size_t)slot];
    if (!st.active || add_tokens <= 0) return true;

    const int cur_chunk = cur_pos / cfg_.chunk_tokens;
    const int end_pos = cur_pos + add_tokens;
    const int new_chunks_needed =
        (end_pos + cfg_.chunk_tokens - 1) / cfg_.chunk_tokens -
        (cur_pos + cfg_.chunk_tokens - 1) / cfg_.chunk_tokens;
    if (new_chunks_needed <= 0) return true;

    const int sealed_chunks = cur_pos / cfg_.chunk_tokens;
    PagedKvSequenceSnapshot snap;
    if (pool_.sequence(st.handle, snap) != PagedKvStatus::Ok) {
        error = "ensure_capacity: stale sequence handle";
        return false;
    }

    const int need_evict = st.resident_chunks + new_chunks_needed - budget_chunks_;
    if (need_evict <= 0) return true;
    std::vector<uint8_t> picked_mask((size_t)std::max(0, sealed_chunks), 0);
    std::vector<int> victims;
    victims.reserve((size_t)need_evict);
    // Pick all victims upfront, then execute ONE batched D2H + GPU sync.
    // Three-tier victim preference:
    //   Tier 0 (decode scratchpad cap): when generating past half the pool
    //           (e.g. >8K tokens of <think>), evict the oldest sealed
    //           current-turn generated chunks (c >= decode_start_chunk) first
    //           so prompt/tool observations are not wiped by a verbose trace.
    //   Tier 1: ordinary (!recalled) chunks by oldest last_use so bounded
    //           Mode-5 / TF-Rewind recalled evidence survives long traces.
    //   Tier 2: recalled chunks by lowest score (tie-break last_use) only if
    //           no ordinary sealed chunk remains eligible.
    const int tail_floor = std::max(0, cur_chunk - cfg_.tail_window_chunks);
    const int lim = std::min(sealed_chunks, (int)st.chunks.size());
    const int decode_start_chunk =
        kvflash_decode_start_chunk(decode_start_pos, cfg_.chunk_tokens);
    const int gen_cap = kvflash_decode_scratchpad_cap(
        budget_chunks_, cfg_.tail_window_chunks, new_chunks_needed);
    int gen_resident = 0;
    if (decode_start_chunk >= 0) {
        for (int c = decode_start_chunk; c < lim; ++c) {
            const Chunk & ch = st.chunks[(size_t)c];
            if (ch.resident && !ch.pinned && c != 0 && c != protected_chunk &&
                c >= st.pinned_chunks && c < tail_floor) {
                ++gen_resident;
            }
        }
    }
    for (int k = 0; k < need_evict; ++k) {
        int best = -1;
        if (decode_start_chunk >= 0 && gen_resident > gen_cap) {
            uint64_t best_use = std::numeric_limits<uint64_t>::max();
            for (int c = decode_start_chunk; c < lim; ++c) {
                if (picked_mask[(size_t)c]) continue;
                const Chunk & ch = st.chunks[(size_t)c];
                if (!ch.resident || ch.pinned || c == 0 || c == protected_chunk ||
                    c < st.pinned_chunks || c >= tail_floor) continue;
                if (best < 0 || ch.last_use < best_use) {
                    best = c; best_use = ch.last_use;
                }
            }
            if (best >= 0) --gen_resident;
        }
        if (best < 0) {
            bool best_recalled = true;
            float best_score = std::numeric_limits<float>::infinity();
            uint64_t best_use = std::numeric_limits<uint64_t>::max();
            for (int c = 0; c < lim; ++c) {
                if (picked_mask[(size_t)c]) continue;
                const Chunk & ch = st.chunks[(size_t)c];
                if (!ch.resident || ch.pinned || c == 0 || c == protected_chunk ||
                    c < st.pinned_chunks || c >= tail_floor) continue;
                if (!ch.recalled) {
                    if (best < 0 || best_recalled || ch.last_use < best_use) {
                        best = c; best_recalled = false; best_use = ch.last_use;
                    }
                } else if (best_recalled) {
                    const float sc = ch.has_score ? ch.score : -std::numeric_limits<float>::infinity();
                    if (best < 0 || sc < best_score ||
                        (sc == best_score && ch.last_use < best_use)) {
                        best = c; best_recalled = true; best_score = sc; best_use = ch.last_use;
                    }
                }
            }
            if (best >= 0 && decode_start_chunk >= 0 && best >= decode_start_chunk) {
                --gen_resident;
            }
        }
        if (best < 0) {
            error = "kvflash per-slot budget exhausted (no evictable sealed chunk)";
            return false;
        }
        picked_mask[(size_t)best] = 1;
        victims.push_back(best);
    }
    return evict_chunks(slot, st, victims, snap.block_table, error);
}

bool KvSlotResidency::apply_recall(
        int slot, int r_pos, int prompt_end,
        const std::vector<float> & chunk_scores, int recall_unit,
        std::vector<int> * picked_out, std::string & error,
        const std::vector<int> * forced_units,
        size_t * restored_chunks_out) {
    if (picked_out) picked_out->clear();
    if (restored_chunks_out) *restored_chunks_out = 0;
    if (slot < 0 || slot >= (int)slots_.size()) return false;
    SlotState & st = slots_[(size_t)slot];
    if (!st.active) return false;

    const int sealed = r_pos / cfg_.chunk_tokens;
    const int eff_pin_res = std::min(pin_reserve_chunks_, st.pinned_chunks);
    const KvFlashRecallGate gate = kvflash_recall_gate(
        /*turn_found=*/r_pos > 0, r_pos, prompt_end, cfg_.chunk_tokens,
        budget_chunks_, eff_pin_res, cfg_.recall_chunks);
    if (gate.skip != KvFlashRecallSkip::None) return true;

    const int score_n = std::min(sealed, (int)std::min(chunk_scores.size(), st.chunks.size()));
    for (int c = 0; c < score_n; ++c) {
        st.chunks[(size_t)c].score = chunk_scores[(size_t)c];
        st.chunks[(size_t)c].has_score = true;
    }

    KvFlashRecallIn rin;
    rin.n_pool_blocks = budget_chunks_;
    rin.cur_chunk = sealed;
    rin.recall_chunks = cfg_.recall_chunks;
    rin.unit = recall_unit > 0 ? recall_unit : kKvFlashRecallUnit;
    rin.reserve = gate.reserve;
    rin.pin_reserve_chunks = eff_pin_res;
    rin.pinned_chunks = st.pinned_chunks;
    // Close the [64, 640) dead zone when pinned_chunks < kKvFlashRecallUnit and unit < 10:
    // chunks [max(1, pinned_chunks)..first_window) are evictable, so allow recall on them.
    const int first_chunk = std::max(1, st.pinned_chunks);
    const int first_window = kvflash_recall_first_window(rin);
    const int k_units = rin.unit > 0 ? rin.recall_chunks / rin.unit : 0;
    std::vector<int> picked;
    if (forced_units) {
        const int first_u = std::max(1, (first_chunk + rin.unit - 1) / rin.unit);
        const int max_u   = std::min(sealed, std::max(0, first_window)) / rin.unit;
        picked.reserve((size_t)k_units);
        for (int b : *forced_units) {
            if ((int)picked.size() >= k_units) break;
            if (b >= first_u && b < max_u &&
                std::find(picked.begin(), picked.end(), b) == picked.end()) {
                picked.push_back(b);
            }
        }
    } else {
        picked = kvflash_recall_pick(
            chunk_scores, first_window, k_units, rin.unit, first_chunk);
    }
    if (picked_out) *picked_out = picked;

    std::vector<uint8_t> keep((size_t)sealed, 0);
    for (int c = 0; c < std::min(sealed, std::max(1, st.pinned_chunks)); ++c) keep[(size_t)c] = 1;
    for (int c = std::max(0, first_window); c < sealed; ++c) keep[(size_t)c] = 1;
    for (int b : picked) {
        const int c0 = b * rin.unit;
        const int c1 = std::min(sealed, c0 + rin.unit);
        for (int c = std::max(0, c0); c < c1; ++c) keep[(size_t)c] = 1;
    }

    PagedKvSequenceSnapshot snap;
    if (pool_.sequence(st.handle, snap) != PagedKvStatus::Ok) {
        error = "apply_recall: stale sequence handle";
        return false;
    }

    std::vector<int> to_evict;
    to_evict.reserve((size_t)budget_chunks_);
    for (int c = 0; c < sealed && c < (int)st.chunks.size(); ++c) {
        if (st.chunks[(size_t)c].resident && !keep[(size_t)c]) {
            to_evict.push_back(c);
        }
    }
    if (!evict_chunks(slot, st, to_evict, snap.block_table, error)) return false;

    std::vector<int> to_restore;
    const int room = std::max(0, budget_chunks_ - gate.reserve - st.resident_chunks);
    to_restore.reserve((size_t)room);
    for (int c = 0; c < sealed && c < (int)st.chunks.size() && (int)to_restore.size() < room; ++c) {
        if (keep[(size_t)c] && !st.chunks[(size_t)c].resident) {
            to_restore.push_back(c);
        }
    }
    if (!restore_chunks(st, to_restore, error)) return false;
    if (restored_chunks_out) *restored_chunks_out = to_restore.size();

    // Mark ONLY the bounded units explicitly selected by this recall as
    // recalled (replacing any prior recall set) so decode evicts ordinary
    // stale/thinking chunks before sacrificing recalled evidence.
    for (Chunk & ch : st.chunks) ch.recalled = false;
    for (int b : picked) {
        const int c0 = b * rin.unit;
        const int c1 = std::min(sealed, c0 + rin.unit);
        for (int c = std::max(0, c0); c < c1 && c < (int)st.chunks.size(); ++c) {
            if (st.chunks[(size_t)c].resident) {
                st.chunks[(size_t)c].recalled = true;
            }
        }
    }
    return true;
}

bool KvSlotResidency::score_exact_mass_gpu(
        int slot, int sealed,
        int n_layers, int n_q_heads, int n_kv_heads, int head_dim,
        const std::vector<const float *> & qs,
        std::vector<float> & out_top_scores,
        KvFlashFusedTiming * tm,
        std::string * error) {
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
    out_top_scores.clear();
    if (is_dcbox()) {
        if (error) *error = "score_exact_mass_gpu: disabled under DCBOX256 archive format";
        return false;
    }
    if (!k2_ws_healthy()) {
        if (error) *error = "score_exact_mass_gpu: K2 workspace poisoned";
        return false;
    }
    if (slot < 0 || slot >= (int)slots_.size() || sealed <= 0 || qs.empty()) return false;
    SlotState & st = slots_[(size_t)slot];
    if (!st.active || sealed > (int)st.chunks.size()) return false;
    if (!ensure_k2_ready(n_layers, n_kv_heads, head_dim, error)) return false;

    PagedKvSequenceSnapshot snap;
    if (pool_.sequence(st.handle, snap) != PagedKvStatus::Ok) {
        if (error) *error = "score_exact_mass_gpu: stale sequence handle";
        return false;
    }

    // Ensure GPU target writes to resident K blocks are visible to k2_ws_->stream.
    if (backend_) ggml_backend_synchronize(backend_);

    const int bpc = blocks_per_chunk_;
    const int nblk = head_dim / 32;
    const size_t total_blks_per_chunk =
        (size_t)n_layers * (size_t)n_kv_heads * (size_t)cfg_.chunk_tokens * (size_t)nblk;
    const size_t q8_k_bytes_per_chunk = total_blks_per_chunk * 34;

    KvFlashFusedPagedK pk;
    pk.pool = k2_pool_ptrs_;
    pk.pool_nb2 = k2_pool_nb2_;
    pk.block_size = (int)pool_.block_size();
    pk.k2_dev = k2_dev_;
    pk.chunk_k2_slot.assign((size_t)sealed, -1);
    pk.chunk_blocks.assign((size_t)sealed * (size_t)bpc, -1);

    // Cold post-restore misses: fill only FREE persistent K2 slots via GPU batch
    // quantization (never evicting other active lanes' K2 slots); route any
    // remaining misses to the dedicated batched GPU overflow scratch path.
    {
        std::vector<int> batch_chunks;
        std::vector<const uint8_t *> batch_q8;
        std::vector<int32_t> batch_dst;
        batch_chunks.reserve(std::min<size_t>((size_t)sealed, k2_free_slots_.size()));
        batch_q8.reserve(batch_chunks.capacity());
        batch_dst.reserve(batch_chunks.capacity());
        for (int c = 0; c < sealed && !k2_free_slots_.empty(); ++c) {
            Chunk & ch = st.chunks[(size_t)c];
            if (ch.resident || ch.k2_slot >= 0 ||
                !ch.host || ch.host->size() < q8_k_bytes_per_chunk) {
                continue;
            }
            const int32_t dst = k2_free_slots_.back();
            k2_free_slots_.pop_back();
            batch_chunks.push_back(c);
            batch_q8.push_back(ch.host->data());
            batch_dst.push_back(dst);
        }
        if (!batch_dst.empty()) {
            bool batch_synced = false;
            std::string berr;
            if (kvflash_k2_quantize_flat_q8(
                    k2_ws_, n_layers, n_kv_heads, head_dim, cfg_.chunk_tokens,
                    batch_q8, batch_dst, k2_dev_, &berr, &batch_synced)) {
                for (size_t i = 0; i < batch_chunks.size(); ++i) {
                    st.chunks[(size_t)batch_chunks[i]].k2_slot = batch_dst[i];
                }
            } else if (!batch_synced) {
                // Quarantine reserved batch_dst slots and poison on undrained GPU error.
                k2_ws_poisoned_ = true;
                if (error) *error = "score_exact_mass_gpu: flat K2 GPU batch drain failed: " + berr;
                return false;
            } else {
                // Synced failure (e.g. staging OOM): recycle slots and stream via overflow.
                for (int32_t d : batch_dst) k2_free_slots_.push_back(d);
            }
        }
    }

    for (int c = 0; c < sealed; ++c) {
        Chunk & ch = st.chunks[(size_t)c];
        if (ch.resident) {
            const uint32_t lb0 = (uint32_t)c * (uint32_t)bpc;
            if (lb0 + (uint32_t)bpc <= snap.block_table.size()) {
                bool all_ok = true;
                for (int i = 0; i < bpc; ++i) {
                    const uint32_t pb = snap.block_table[lb0 + (uint32_t)i];
                    if (pb == PagedKvPool::kEvictedBlock) { all_ok = false; break; }
                    pk.chunk_blocks[(size_t)c * (size_t)bpc + (size_t)i] = (int32_t)pb;
                }
                if (!all_ok) {
                    for (int i = 0; i < bpc; ++i) pk.chunk_blocks[(size_t)c * (size_t)bpc + (size_t)i] = -1;
                }
            }
        } else {
            if (ch.k2_slot >= 0) {
                pk.chunk_k2_slot[(size_t)c] = ch.k2_slot;
            } else if (ch.host && ch.host->size() >= q8_k_bytes_per_chunk) {
                // Stream cold/overflow chunks via the dedicated batched GPU
                // overflow scratch slots without evicting other active lanes.
                pk.chunk_k2_slot[(size_t)c] = -2;
                pk.overflow_chunks.push_back(c);
                pk.overflow_host_q8.push_back(ch.host->data());
            } else {
                pk.chunk_k2_slot[(size_t)c] = -1;
            }
        }
    }

    if (!pk.overflow_chunks.empty()) {
        if (k2_overflow_count_ <= 0) {
            if (error) *error = "score_exact_mass_gpu: no dedicated K2 overflow scratch slots";
            return false;
        }
        pk.k2_dev_mut = k2_dev_;
        pk.overflow_scratch_slots.reserve((size_t)k2_overflow_count_);
        for (int i = 0; i < k2_overflow_count_; ++i) {
            pk.overflow_scratch_slots.push_back(k2_cap_slots_ + i);
        }
    }

    const int nq = (int)qs.size();
    const int planes = n_layers * n_q_heads;
    std::vector<int8_t> q8((size_t)nq * (size_t)planes * (size_t)head_dim);
    std::vector<float>  qd((size_t)nq * (size_t)planes * (size_t)nblk);
    std::vector<float>  qsum((size_t)nq * (size_t)planes * (size_t)nblk);
    for (int i = 0; i < nq; ++i) {
        const float * qi = qs[(size_t)i];
        for (int x = 0; x < planes; ++x) {
            const size_t row = (size_t)i * (size_t)planes + (size_t)x;
            kvflash_quantize_q8_1_with_sum(
                qi + (size_t)x * (size_t)head_dim, head_dim,
                q8.data() + row * (size_t)head_dim,
                qd.data() + row * (size_t)nblk,
                qsum.data() + row * (size_t)nblk);
        }
    }

    KvFlashFusedGeom g;
    g.L = n_layers;
    g.HK = n_kv_heads;
    g.Hq = n_q_heads;
    g.D = head_dim;
    g.ct = cfg_.chunk_tokens;
    g.C = sealed;
    g.nq = nq;
    g.impl = 0;

    std::vector<float> out_mean((size_t)nq * (size_t)sealed, 0.0f);
    std::vector<float> out_top((size_t)nq * (size_t)sealed, 0.0f);
    std::vector<float> out_max((size_t)nq * (size_t)sealed, 0.0f);
    constexpr size_t kMaxPartialBytes = 128ULL << 20;
    const bool run_ok = kvflash_fused_run_paged(
        k2_ws_, g, pk, q8.data(), qd.data(), qsum.data(),
        kMaxPartialBytes, out_mean.data(), out_top.data(), out_max.data(),
        tm, error);
    if (!run_ok) {
        if (kvflash_fused_ws_drain_failed(k2_ws_)) {
            quarantine_blocks(pk.chunk_blocks);
        }
        return false;
    }

    // Match kvflash_select_scores(planes): max over queries of per-chunk top-8 plane mass.
    out_top_scores.assign((size_t)sealed, 0.0f);
    for (int i = 0; i < nq; ++i) {
        const float * row = out_top.data() + (size_t)i * (size_t)sealed;
        for (int c = 0; c < sealed; ++c) {
            out_top_scores[(size_t)c] = std::max(out_top_scores[(size_t)c], row[c]);
        }
    }
    return true;
#else
    (void)slot; (void)sealed; (void)n_layers; (void)n_q_heads; (void)n_kv_heads;
    (void)head_dim; (void)qs; (void)out_top_scores; (void)tm; (void)error;
    return false;
#endif
}

bool KvSlotResidency::build_active_block_table(
        int slot, int cur_pos, std::vector<int32_t> & out_blocks,
        int & out_res_tokens, int & out_prefix_res_tokens,
        int chunk_start_pos) const {
    out_blocks.clear();
    out_res_tokens = 0;
    out_prefix_res_tokens = 0;
    if (slot < 0 || slot >= (int)slots_.size()) return false;
    const SlotState & st = slots_[(size_t)slot];
    if (!st.active) return false;

    PagedKvSequenceSnapshot snap;
    if (pool_.sequence(st.handle, snap) != PagedKvStatus::Ok) return false;

    const int bs = (int)pool_.block_size();
    const int total_logical_blocks = (cur_pos + bs - 1) / bs;
    if (total_logical_blocks > (int)snap.block_table.size()) return false;

    const int split_pos = (chunk_start_pos >= 0 && chunk_start_pos <= cur_pos)
        ? chunk_start_pos : cur_pos;
    const int split_block = split_pos / bs;
    out_blocks.reserve((size_t)budget_chunks_ * (size_t)blocks_per_chunk_ + 8);
    for (int lb = 0; lb < split_block; ++lb) {
        const uint32_t pb = snap.block_table[(size_t)lb];
        if (pb == PagedKvPool::kEvictedBlock) continue;
        out_blocks.push_back((int32_t)pb);
    }
    const int prefix_full_blocks = (int)out_blocks.size();
    out_prefix_res_tokens = prefix_full_blocks * bs + (split_pos % bs);
    for (int lb = split_block; lb < total_logical_blocks; ++lb) {
        const uint32_t pb = snap.block_table[(size_t)lb];
        if (pb == PagedKvPool::kEvictedBlock) return false;
        out_blocks.push_back((int32_t)pb);
    }
    const int tail_tokens = cur_pos - split_block * bs;
    out_res_tokens = prefix_full_blocks * bs + tail_tokens;
    return true;
}

bool KvSlotResidency::truncate(int slot, int new_pos, bool truncate_pool) {
    if (slot < 0 || slot >= (int)slots_.size() || new_pos < 0) return false;
    SlotState & st = slots_[(size_t)slot];
    if (!st.active) return false;
    // A non-chunk-aligned rewind point must still have its partial boundary chunk
    // resident so pre-R blocks are never holes after truncation.
    if (new_pos % cfg_.chunk_tokens != 0) {
        const int rc = new_pos / cfg_.chunk_tokens;
        if (rc >= (int)st.chunks.size() || !st.chunks[(size_t)rc].resident) {
            return false;
        }
    }
    if (truncate_pool &&
        pool_.truncate_logical_blocks(st.handle, (uint32_t)new_pos) != PagedKvStatus::Ok) {
        return false;
    }
    const int keep_chunks = (new_pos + cfg_.chunk_tokens - 1) / cfg_.chunk_tokens;
    if ((int)st.chunks.size() > keep_chunks && halo_mapped_requested() && backend_) {
        ggml_backend_synchronize(backend_);
    }
    while ((int)st.chunks.size() > keep_chunks) {
        Chunk & ch = st.chunks.back();
        if (ch.resident && st.resident_chunks > 0) --st.resident_chunks;
        (void)release_chunk_k2(ch);
        st.chunks.pop_back();
    }
    if (new_pos % cfg_.chunk_tokens != 0 && !st.chunks.empty()) {
        st.chunks.back().dirty = true;
        (void)release_chunk_k2(st.chunks.back());
    }
    ++st.epoch;
    return true;
}

uint64_t KvSlotResidency::epoch(int slot) const {
    return (slot >= 0 && slot < (int)slots_.size()) ? slots_[(size_t)slot].epoch : 0;
}
int KvSlotResidency::resident_chunks(int slot) const {
    return (slot >= 0 && slot < (int)slots_.size()) ? slots_[(size_t)slot].resident_chunks : 0;
}
int KvSlotResidency::pinned_chunks(int slot) const {
    return (slot >= 0 && slot < (int)slots_.size()) ? slots_[(size_t)slot].pinned_chunks : 0;
}
int KvSlotResidency::effective_pin_reserve_chunks(int slot) const {
    return (slot >= 0 && slot < (int)slots_.size())
        ? std::min(pin_reserve_chunks_, slots_[(size_t)slot].pinned_chunks) : 0;
}
int KvSlotResidency::total_chunks(int slot) const {
    return (slot >= 0 && slot < (int)slots_.size()) ? (int)slots_[(size_t)slot].chunks.size() : 0;
}
bool KvSlotResidency::is_chunk_resident(int slot, int chunk) const {
    if (slot < 0 || slot >= (int)slots_.size()) return false;
    const auto & cs = slots_[(size_t)slot].chunks;
    return chunk >= 0 && chunk < (int)cs.size() && cs[(size_t)chunk].resident;
}
bool KvSlotResidency::is_unit_evicted(
        int slot, int unit_id, int chunks_per_unit) const {
    if (slot < 0 || slot >= (int)slots_.size() || unit_id < 0 || chunks_per_unit <= 0) {
        return false;
    }
    const auto & cs = slots_[(size_t)slot].chunks;
    const int c0 = unit_id * chunks_per_unit;
    const int c1 = std::min((int)cs.size(), c0 + chunks_per_unit);
    if (c0 >= c1) return false;
    for (int c = c0; c < c1; ++c) {
        if (!cs[(size_t)c].resident) return true;
    }
    return false;
}
const uint8_t * KvSlotResidency::host_chunk_data(int slot, int chunk) const {
    if (slot < 0 || slot >= (int)slots_.size()) return nullptr;
    const auto & cs = slots_[(size_t)slot].chunks;
    if (chunk < 0 || chunk >= (int)cs.size() || !cs[(size_t)chunk].host || cs[(size_t)chunk].host->empty()) return nullptr;
    return cs[(size_t)chunk].host->data();
}

bool KvSlotResidency::capture_snapshot(
        int slot, int tokens, Snapshot & out, std::string & error) {
    out = Snapshot{};
    if (slot < 0 || slot >= (int)slots_.size() || tokens <= 0) {
        error = "capture_snapshot: invalid slot or token count";
        return false;
    }
    SlotState & st = slots_[(size_t)slot];
    if (!st.active) {
        error = "capture_snapshot: slot inactive";
        return false;
    }
    PagedKvSequenceSnapshot snap;
    if (pool_.sequence(st.handle, snap) != PagedKvStatus::Ok ||
        snap.kv_seq_len < (uint32_t)tokens) {
        error = "capture_snapshot: stale handle or short sequence";
        return false;
    }
    const int bs = (int)pool_.block_size();
    const int total_blocks = (tokens + bs - 1) / bs;
    const int n_chunks = (tokens + cfg_.chunk_tokens - 1) / cfg_.chunk_tokens;
    if (n_chunks > (int)st.chunks.size() || total_blocks > (int)snap.block_table.size()) {
        error = "capture_snapshot: chunk metadata shorter than tokens";
        return false;
    }

    out.tokens = tokens;
    out.pinned_chunks = st.pinned_chunks;
    out.chunks.resize((size_t)n_chunks);
    out.resident.assign((size_t)n_chunks, 0);
    out.scores.assign((size_t)n_chunks, -1e30f);
    out.has_score.assign((size_t)n_chunks, 0);
    out.recalled.assign((size_t)n_chunks, 0);

    bool need_xfer = false;
    struct PendingD2h {
        int c;
        int lb0;
        int n_lb;
        std::shared_ptr<HostChunkBuf> dst;
        bool cache_on_slot;
    };
    std::vector<PendingD2h> d2h_jobs;
    d2h_jobs.reserve((size_t)budget_chunks_ + 2);

    for (int c = 0; c < n_chunks; ++c) {
        Chunk & ch = st.chunks[(size_t)c];
        const int lb0 = c * blocks_per_chunk_;
        const int n_lb = std::min(blocks_per_chunk_, total_blocks - lb0);
        const bool full_chunk = (n_lb == blocks_per_chunk_) &&
            ((c + 1) * cfg_.chunk_tokens <= tokens);
        out.resident[(size_t)c] = ch.resident ? 1 : 0;
        out.scores[(size_t)c] = ch.score;
        out.has_score[(size_t)c] = ch.has_score ? 1 : 0;
        out.recalled[(size_t)c] = ch.recalled ? 1 : 0;

        if (!ch.resident) {
            if (ch.host && ch.host->size() == chunk_bytes_) {
                out.chunks[(size_t)c] = ch.host;
            } else if (chunk_bytes_ > 0 && backend_) {
                error = "capture_snapshot: evicted chunk missing host payload";
                return false;
            }
        } else {
            if (!ch.dirty && full_chunk && ch.host && ch.host->size() == chunk_bytes_) {
                out.chunks[(size_t)c] = ch.host;
            } else if (chunk_bytes_ > 0 && backend_) {
                for (int i = 0; i < n_lb; ++i) {
                    if (snap.block_table[(size_t)(lb0 + i)] == PagedKvPool::kEvictedBlock) {
                        error = "capture_snapshot: resident chunk contains evicted block";
                        return false;
                    }
                }
                const size_t snap_host_limit =
                    (cfg_.max_host_bytes > cfg_.snapshot_host_reserve_bytes)
                        ? (cfg_.max_host_bytes - cfg_.snapshot_host_reserve_bytes)
                        : 0;
                if (cfg_.max_host_bytes > 0 &&
                    host_bytes_used() + chunk_bytes_ > snap_host_limit) {
                    out = Snapshot{};
                    error = "capture_snapshot: kvflash host RAM archive budget exhausted";
                    return false;
                }
                auto buf = alloc_host_chunk(chunk_bytes_);
                d2h_jobs.push_back({c, lb0, n_lb, buf, full_chunk});
                out.chunks[(size_t)c] = buf;
                need_xfer = true;
            }
        }
    }

    if (need_xfer) {
        std::vector<uint32_t> gpu_blks;
        std::vector<uint8_t *> gpu_dsts;
        std::vector<uint8_t> host_pinned;
        gpu_blks.reserve(d2h_jobs.size() * (size_t)blocks_per_chunk_);
        gpu_dsts.reserve(d2h_jobs.size());
        host_pinned.reserve(d2h_jobs.size());
        for (const auto & job : d2h_jobs) {
            gpu_dsts.push_back(job.dst->data());
            host_pinned.push_back(job.dst->halo_host_ptr != nullptr ? 1 : 0);
            for (int i = 0; i < blocks_per_chunk_; ++i) {
                gpu_blks.push_back(
                    i < job.n_lb ? snap.block_table[(size_t)(job.lb0 + i)] : 0xFFFFFFFFu);
            }
        }
        bool synced = true;
        if (!transfer_chunks(gpu_blks, gpu_dsts, /*is_d2h=*/true, error,
                             host_pinned.data(), &synced)) {
            if (!synced) {
                for (auto & job : d2h_jobs) {
                    quarantined_dma_bufs_.push_back(std::move(job.dst));
                }
            }
            out = Snapshot{};
            return false;
        }
        for (const auto & job : d2h_jobs) {
            if (job.cache_on_slot) {
                Chunk & ch = st.chunks[(size_t)job.c];
                ch.host = job.dst;
                ch.dirty = false;
            }
        }
    }
    return true;
}

void KvSlotResidency::build_restore_resident_mask(
        const Snapshot & snap, int preamble_tokens,
        std::vector<uint8_t> & out_block_mask,
        std::vector<uint8_t> & out_chunk_mask) const {
    const int bs = (int)pool_.block_size();
    const int total_blocks = (snap.tokens + bs - 1) / bs;
    const int n_chunks = (int)snap.chunks.size();
    out_chunk_mask.assign((size_t)n_chunks, 0);
    out_block_mask.assign((size_t)total_blocks, 0);
    if (n_chunks == 0) return;

    const int n_pin = std::min(n_chunks, std::max(1, compute_pinned_chunks(preamble_tokens)));

    int chosen = 0;
    auto pick = [&](int c) {
        if (c < 0 || c >= n_chunks || out_chunk_mask[(size_t)c] || chosen >= budget_chunks_) return;
        out_chunk_mask[(size_t)c] = 1;
        ++chosen;
    };
    // Always keep chunk 0 + last chunk (may be partial tail) + pinned preamble
    pick(0);
    pick(n_chunks - 1);
    for (int c = 1; c < n_pin; ++c) pick(c);
    // Preserve previously-resident recalled chunks ahead of ordinary history
    for (int c = n_chunks - 2; c >= n_pin && chosen < budget_chunks_; --c) {
        if (c < (int)snap.resident.size() && snap.resident[(size_t)c] &&
            c < (int)snap.recalled.size() && snap.recalled[(size_t)c]) {
            pick(c);
        }
    }
    // Keep newest previously-resident chunks up to budget_chunks_
    for (int c = n_chunks - 2; c >= n_pin && chosen < budget_chunks_; --c) {
        if (c < (int)snap.resident.size() && snap.resident[(size_t)c]) pick(c);
    }
    for (int c = 0; c < n_chunks; ++c) {
        if (!out_chunk_mask[(size_t)c]) continue;
        const int lb0 = c * blocks_per_chunk_;
        const int lb1 = std::min(total_blocks, lb0 + blocks_per_chunk_);
        for (int lb = lb0; lb < lb1; ++lb) out_block_mask[(size_t)lb] = 1;
    }
}

bool KvSlotResidency::restore_snapshot(
        int slot, PagedKvSequenceHandle handle, const Snapshot & snap,
        int preamble_tokens, const std::vector<uint8_t> & chunk_mask,
        const std::vector<uint32_t> & block_table, std::string & error) {
    if (slot < 0 || slot >= (int)slots_.size() || !snap.valid()) {
        error = "restore_snapshot: invalid slot or snapshot";
        return false;
    }
    clear(slot);
    SlotState next;
    next.active = true;
    next.handle = handle;
    next.epoch = 1;
    next.pinned_chunks = compute_pinned_chunks(preamble_tokens);

    const int bs = (int)pool_.block_size();
    const int total_blocks = (snap.tokens + bs - 1) / bs;
    const int n_chunks = (int)snap.chunks.size();
    next.chunks.resize((size_t)n_chunks);

    bool need_h2d = false;
    for (int c = 0; c < n_chunks; ++c) {
        Chunk & ch = next.chunks[(size_t)c];
        const bool is_res = (c < (int)chunk_mask.size() && chunk_mask[(size_t)c] != 0);
        ch.resident = is_res;
        ch.pinned = (c == 0) || (c < next.pinned_chunks);
        ch.last_use = ++global_clock_;
        if (c < (int)snap.scores.size() && c < (int)snap.has_score.size()) {
            ch.score = snap.scores[(size_t)c];
            ch.has_score = snap.has_score[(size_t)c] != 0;
        }
        if (c < (int)snap.recalled.size()) {
            ch.recalled = is_res && (snap.recalled[(size_t)c] != 0);
        }
        const bool is_partial_last = (c == n_chunks - 1) && (snap.tokens % cfg_.chunk_tokens != 0);
        if (!is_partial_last && snap.chunks[(size_t)c]) {
            ch.host = snap.chunks[(size_t)c];
            ch.dirty = false;
        } else {
            ch.dirty = is_res;
        }
        if (is_res) {
            ++next.resident_chunks;
            if (chunk_bytes_ > 0 && backend_) need_h2d = true;
        }
    }

    if (need_h2d) {
        std::vector<uint32_t> gpu_blks;
        std::vector<uint8_t *> gpu_srcs;
        std::vector<uint8_t> host_pinned;
        gpu_blks.reserve((size_t)next.resident_chunks * (size_t)blocks_per_chunk_);
        gpu_srcs.reserve((size_t)next.resident_chunks);
        host_pinned.reserve((size_t)next.resident_chunks);
        for (int c = 0; c < n_chunks; ++c) {
            if (!next.chunks[(size_t)c].resident) continue;
            const auto & src = snap.chunks[(size_t)c];
            if (!src || src->size() != chunk_bytes_) {
                error = "restore_snapshot: missing chunk payload";
                return false;
            }
            const int lb0 = c * blocks_per_chunk_;
            const int n_lb = std::min(blocks_per_chunk_, total_blocks - lb0);
            for (int i = 0; i < blocks_per_chunk_; ++i) {
                gpu_blks.push_back(i < n_lb ? block_table[(size_t)(lb0 + i)] : 0xFFFFFFFFu);
            }
            gpu_srcs.push_back(src->data());
            host_pinned.push_back(src->halo_host_ptr != nullptr ? 1 : 0);
        }
        bool synced = true;
        if (!transfer_chunks(gpu_blks, gpu_srcs, /*is_d2h=*/false, error,
                             host_pinned.data(), &synced)) {
            if (!synced) {
                for (int c = 0; c < n_chunks; ++c) {
                    if (next.chunks[(size_t)c].resident && snap.chunks[(size_t)c]) {
                        quarantined_dma_bufs_.push_back(snap.chunks[(size_t)c]);
                    }
                }
            }
            return false;
        }
    }

    if (is_dcbox()) {
        std::vector<int> ev_chunks;
        for (int c = 0; c < n_chunks; ++c) if (!next.chunks[(size_t)c].resident) ev_chunks.push_back(c);
        if (!ev_chunks.empty()) {
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
            if (!ensure_k2_ready(k2_cfg_layers_, k2_cfg_kv_heads_, k2_cfg_head_dim_, &error)) return false;
            const size_t plane_q8 = (size_t)k2_layers_ * (size_t)k2_kv_heads_ * (size_t)cfg_.chunk_tokens * (size_t)(k2_head_dim_ / 32) * 34u;
            std::vector<const uint8_t *> host_k, host_v;
            std::vector<int32_t> dc_dst;
            auto recycle = [&]() { for (int32_t d : dc_dst) k2_free_slots_.push_back(d); };
            host_k.reserve(ev_chunks.size()); host_v.reserve(ev_chunks.size()); dc_dst.reserve(ev_chunks.size());
            for (int c : ev_chunks) {
                const auto & src = snap.chunks[(size_t)c];
                if (!src || src->size() < 2 * plane_q8) {
                    recycle(); error = "restore_snapshot: evicted chunk missing Q8_0 K+V payload"; return false;
                }
                const int32_t dst = alloc_k2_slot(slot);
                if (dst < 0) { recycle(); error = "restore_snapshot: DCBOX256 archive slot exhaustion"; return false; }
                host_k.push_back(src->data()); host_v.push_back(src->data() + plane_q8); dc_dst.push_back(dst);
            }
            bool quant_synced = true; std::string qerr;
            if (!kvflash_dcbox256_quantize_flat_q8(
                    k2_ws_, k2_layers_, k2_kv_heads_, cfg_.chunk_tokens,
                    host_k, host_v, dc_dst, dcbox_host_, &qerr, &quant_synced, k2_head_dim_)) {
                if (!quant_synced) {
                    k2_ws_poisoned_ = true;
                    for (int c : ev_chunks) quarantined_dma_bufs_.push_back(snap.chunks[(size_t)c]);
                } else recycle();
                error = "restore_snapshot: DCBOX256 rebuild failed: " + qerr;
                return false;
            }
            for (size_t i = 0; i < ev_chunks.size(); ++i) next.chunks[(size_t)ev_chunks[i]].k2_slot = dc_dst[i];
#else
            error = "restore_snapshot: DCBOX256 quantizer unavailable in CPU-only build";
            return false;
#endif
        }
    }

    ++next.epoch;
    slots_[(size_t)slot] = std::move(next);
    return true;
}
size_t KvSlotResidency::live_only_host_bytes() const {
    // Runs on the single scheduler thread alongside memory_report(): a chunk
    // is exclusive to live slots iff every shared_ptr owner is inside slots_.
    std::unordered_map<const HostChunkBuf *, size_t> seen;
    for (const SlotState & st : slots_) {
        if (!st.active) continue;
        for (const Chunk & ch : st.chunks) {
            if (ch.host) ++seen[ch.host.get()];
        }
    }
    size_t total = 0;
    for (const SlotState & st : slots_) {
        if (!st.active) continue;
        for (const Chunk & ch : st.chunks) {
            if (!ch.host) continue;
            auto it = seen.find(ch.host.get());
            if (it == seen.end() || it->second == 0) continue;
            if (static_cast<size_t>(ch.host.use_count()) == it->second) {
                total += ch.host->size();
            }
            it->second = 0;
        }
    }
    return total;
}

const KvSlotResidency::Stats & KvSlotResidency::stats(int slot) const {
    static const Stats kEmpty{};
    return (slot >= 0 && slot < (int)slots_.size()) ? slots_[(size_t)slot].stats : kEmpty;
}

}  // namespace luce::common
