#include "moe_hybrid_storage.h"
#include "moe_hybrid_types.h"
#include "moe_source_page_range.h"
#include "copied_source_reclaim.h"

#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <cerrno>
#include <cstdio>
#if defined(__linux__)
#include <unistd.h>
#endif

#if defined(LUCE_BACKEND_CUDA)
#include <cuda_runtime_api.h>
#endif

#if !defined(_WIN32)
#include <sys/mman.h>
#else
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#if !defined(WIN32_LEAN_AND_MEAN)
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace luce::common {

namespace {

void advise_copied_source(const void * mapping, size_t mapping_size,
                          const ExpertTensorFileData & tensor, int layer, int source_fd) {
    reclaim_copied_file_source(mapping, mapping_size, tensor.data, tensor.size,
                               source_fd, "expert", layer);
}

void unregister_mix_tensor(ggml_tensor * tensor) {
    if (!tensor || !tensor->data) return;

    if (tensor->type == GGML_TYPE_Q3_1_ROCMFP3_MIX) {
        ggml_cuda_rocmfp3_mix_unregister(tensor->data);
    } else if (tensor->type == GGML_TYPE_Q2_1_ROCMFP2_MIX) {
        ggml_cuda_rocmfp2_mix_unregister(tensor->data);
    } else if (tensor->type == GGML_TYPE_LUCE_LUTVQ) {
        ggml_cuda_lutvq_unregister(tensor->data);
    }
}

}  // namespace

void MoeHybridStorage::unregister_mix_tensors() {
    for (MoeHybridLayerStorage & layer : layers) {
        unregister_mix_tensor(layer.gate_hot);
        unregister_mix_tensor(layer.up_hot);
        unregister_mix_tensor(layer.down_hot);
        unregister_mix_tensor(layer.gate_up_hot);
        unregister_mix_tensor(layer.gate_cold);
        unregister_mix_tensor(layer.up_cold);
        unregister_mix_tensor(layer.down_cold);
        unregister_mix_tensor(layer.gate_up_cold);
    }
}

static bool duplicate_hot_experts_on_cold_gpu() {
    static const bool enabled = []() {
        const char * raw = std::getenv("LUCE_MOE_DUPLICATE_HOT_ON_COLD");
        return raw && *raw && std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

int query_gpu_compute_sm() {
#if defined(LUCE_BACKEND_CUDA)
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0) return 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return 0;
    return prop.major * 10 + prop.minor;
#else
    // HIP/gfx1151 has the same MMQ bug — keep sub-batch workaround active.
    return 0;
#endif
}

void CachedFfnGraph::free() {
    if (alloc) { ggml_gallocr_free(alloc); alloc = nullptr; }
    if (ctx) { ggml_free(ctx); ctx = nullptr; }
    gf = nullptr;
    inp = nullptr;
    ids = nullptr;
    weights = nullptr;
    output = nullptr;
    global_ids = nullptr;
    raw_weights = nullptr;
    hot_local_lut = nullptr;
    valid_lut = nullptr;
    residual_in = nullptr;
    n_hot = 0;
    n_tokens = 1;
}

void CachedHotBatchedGraph::free() {
    if (alloc) { ggml_gallocr_free(alloc); alloc = nullptr; }
    if (ctx) { ggml_free(ctx); ctx = nullptr; }
    gf = nullptr;
    inp = nullptr;
    sel = nullptr;
    wts = nullptr;
    output = nullptr;
    n_tokens = 0;
}

namespace {

static bool read_expert_slices(ggml_backend_t backend,
                               ggml_tensor * tensor,
                               const std::vector<int32_t> & expert_ids,
                               size_t expert_bytes,
                               std::vector<uint8_t> & out,
                               std::string * err) {
    if (!tensor || expert_ids.empty() || expert_bytes == 0) {
        out.clear();
        return true;
    }
    out.resize(expert_bytes * expert_ids.size());
    for (size_t i = 0; i < expert_ids.size(); ++i) {
        const int32_t expert_id = expert_ids[i];
        const size_t offset = expert_bytes * (size_t)expert_id;
        ggml_backend_tensor_get(tensor, out.data() + expert_bytes * i, offset, expert_bytes);
    }
    (void)backend;
    (void)err;
    return true;
}

static bool read_expert_slices_from_mem(const uint8_t * tensor_data,
                                        size_t tensor_size,
                                        const std::vector<int32_t> & expert_ids,
                                        size_t expert_bytes,
                                        std::vector<uint8_t> & out,
                                        std::string * err) {
    if (!tensor_data || expert_ids.empty() || expert_bytes == 0) {
        out.clear();
        return true;
    }
    out.resize(expert_bytes * expert_ids.size());
    for (size_t i = 0; i < expert_ids.size(); ++i) {
        const int32_t expert_id = expert_ids[i];
        const size_t offset = expert_bytes * (size_t)expert_id;
        if (offset + expert_bytes > tensor_size) {
            if (err) *err = "expert slice out of bounds in file";
            return false;
        }
        std::memcpy(out.data() + expert_bytes * i, tensor_data + offset, expert_bytes);
    }
    return true;
}

static bool validate_expert_tensor(ggml_tensor * tensor, int n_expert, size_t * expert_bytes, std::string * err) {
    if (!tensor) {
        *expert_bytes = 0;
        return true;
    }
    if (tensor->ne[2] != n_expert) {
        if (err) *err = "tensor expert dimension mismatch";
        return false;
    }
    if ((int64_t)tensor->nb[2] <= 0) {
        if (err) *err = "tensor expert stride invalid";
        return false;
    }
    *expert_bytes = (size_t)tensor->nb[2];
    return true;
}

static ggml_tensor * new_like_with_expert_count(ggml_context * ctx, ggml_tensor * src, int hot_count) {
    if (!src || hot_count <= 0) return nullptr;
    const int64_t ne[4] = { src->ne[0], src->ne[1], hot_count, 1 };
    return ggml_new_tensor(ctx, src->type, 4, ne);
}

// Copies chosen experts of one file tensor into consecutive experts of a
// stack. With a reader (and the offset-zero mapping it reads), the experts are
// read from the file on several threads once flush() runs; otherwise they are
// copied out of the mapping at once.
class ExpertCopier {
public:
    ExpertCopier(const void * mapping, const TensorFileReader * reader, std::string * err)
        : file_base_(static_cast<const uint8_t *>(mapping)), reader_(mapping ? reader : nullptr), err_(err) {}

    bool copy(ggml_tensor * stack, const ExpertTensorFileData & src,
              const std::vector<int32_t> & ids, size_t expert_bytes) {
        if (!reader_ || !src.data || ids.empty() || expert_bytes == 0) {
            if (!read_expert_slices_from_mem(src.data, src.size, ids, expert_bytes, slice_buf_, err_)) {
                return false;
            }
            if (!slice_buf_.empty()) ggml_backend_tensor_set(stack, slice_buf_.data(), 0, slice_buf_.size());
            return true;
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            const size_t rel = expert_bytes * (size_t)ids[i];
            if (rel + expert_bytes > src.size) {
                if (err_) *err_ = "expert slice out of bounds in file";
                return false;
            }
            const uint64_t file_offset = (uint64_t)(src.data - file_base_) + rel;
            // Consecutive experts are consecutive in the file and the stack:
            // one span, read in whole pieces instead of one small read per
            // expert.
            if (!spans_.empty() && spans_.back().tensor == stack &&
                spans_.back().tensor_offset + spans_.back().size == expert_bytes * i &&
                spans_.back().file_offset + spans_.back().size == file_offset) {
                spans_.back().size += expert_bytes;
                continue;
            }
            spans_.push_back({stack, expert_bytes * i, file_offset, expert_bytes});
        }
        return true;
    }

    bool flush() {
        if (spans_.empty()) return true;
        const bool ok = reader_->load(spans_, err_);
        spans_.clear();
        return ok;
    }

private:
    const uint8_t * file_base_;
    const TensorFileReader * reader_;
    std::string * err_;
    std::vector<TensorFileSpan> spans_;
    std::vector<uint8_t> slice_buf_;
};

// Allocates a layer's hot stack on `backend`, sized for the placed experts
// plus its spare cache slots (dst.hot_active + dst.cache_slots), and copies
// the placed experts into it.
static bool materialize_hot_layer(MoeHybridLayerStorage & dst, const MoeLayerDesc & desc,
                                  const LayerExpertFileData & fd, ggml_backend_t backend,
                                  ExpertCopier & copier, int il, std::string * err) {
    const int hot_alloc = dst.hot_active + dst.cache_slots;
    ggml_init_params ip{};
    ip.mem_size   = 24 * ggml_tensor_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    dst.hot_ctx = ggml_init(ip);
    if (!dst.hot_ctx) {
        if (err) *err = "failed to init hot_ctx";
        return false;
    }
    if (dst.fused_gate_up) {
        dst.gate_up_hot = new_like_with_expert_count(dst.hot_ctx, desc.ffn_gate_up_exps, hot_alloc);
        dst.down_hot    = new_like_with_expert_count(dst.hot_ctx, desc.ffn_down_exps, hot_alloc);
    } else {
        dst.gate_hot = new_like_with_expert_count(dst.hot_ctx, desc.ffn_gate_exps, hot_alloc);
        dst.up_hot   = new_like_with_expert_count(dst.hot_ctx, desc.ffn_up_exps, hot_alloc);
        dst.down_hot = new_like_with_expert_count(dst.hot_ctx, desc.ffn_down_exps, hot_alloc);
    }
    dst.hot_buf = ggml_backend_alloc_ctx_tensors(dst.hot_ctx, backend);
    if (!dst.hot_buf) {
        char msg[128];
        std::snprintf(msg, sizeof(msg),
            "failed to allocate hot expert GPU buffer (layer %d, %d hot experts)", il, dst.hot_active);
        if (err) *err = msg;
        return false;
    }
    ggml_backend_buffer_set_usage(dst.hot_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (dst.fused_gate_up) {
        return copier.copy(dst.gate_up_hot, fd.gate_up_exps, dst.hot_expert_ids, dst.gate_up_expert_bytes) &&
               copier.copy(dst.down_hot, fd.down_exps, dst.hot_expert_ids, dst.down_expert_bytes);
    }
    return copier.copy(dst.gate_hot, fd.gate_exps, dst.hot_expert_ids, dst.gate_expert_bytes) &&
           copier.copy(dst.up_hot, fd.up_exps, dst.hot_expert_ids, dst.up_expert_bytes) &&
           copier.copy(dst.down_hot, fd.down_exps, dst.hot_expert_ids, dst.down_expert_bytes);
}

void free_hot_stack(MoeHybridLayerStorage & layer) {
    if (layer.hot_buf) {
        ggml_backend_buffer_free(layer.hot_buf);
        layer.hot_buf = nullptr;
    }
    if (layer.hot_ctx) {
        ggml_free(layer.hot_ctx);
        layer.hot_ctx = nullptr;
    }
    layer.gate_hot = nullptr;
    layer.up_hot = nullptr;
    layer.down_hot = nullptr;
    layer.gate_up_hot = nullptr;
}

} // namespace

void MoeHybridStorage::release_graph_caches() {
    for (auto & layer : layers) {
        layer.hot_graph.free();
        layer.cold_graph.free();
        for (auto & graph : layer.hot_graph_by_width) graph.free();
        for (auto & graph : layer.cold_graph_by_width) graph.free();
        layer.hot_graph_by_width.clear();
        layer.cold_graph_by_width.clear();
        layer.hot_batched_graph.free();
        for (auto & graph : layer.hot_batched_mixed) graph.free();
        for (auto & graph : layer.cold_batched_mixed) graph.free();
        layer.shared_batched_graph.free();
    }
}

void MoeHybridStorage::release_prefill_arenas() {
    for (ggml_gallocr_t * alloc : {&prefill_route_alloc, &prefill_hot_alloc, &prefill_cold_alloc}) {
        if (*alloc) {
            ggml_gallocr_free(*alloc);
            *alloc = nullptr;
        }
    }
}

void MoeHybridStorage::release_hot_experts() {
    // Registry entries point into the hot buffers, and the cached graphs and
    // prefill arenas may hold their addresses: all go before the buffers.
    for (MoeHybridLayerStorage & layer : layers) {
        unregister_mix_tensor(layer.gate_hot);
        unregister_mix_tensor(layer.up_hot);
        unregister_mix_tensor(layer.down_hot);
        unregister_mix_tensor(layer.gate_up_hot);
    }
    release_prefill_arenas();
    release_graph_caches();
    for (MoeHybridLayerStorage & layer : layers) {
        free_hot_stack(layer);
        // Swapped-in experts went with the stack; the placed set returns
        // with rematerialize_moe_hybrid_hot_experts().
        for (int32_t global : layer.spare_global) {
            if (global >= 0 && (size_t) global < layer.hot_local_by_global.size()) {
                layer.hot_local_by_global[(size_t) global] = -1;
            }
        }
        layer.spare_global.assign(layer.spare_global.size(), -1);
        layer.spare_lru.assign(layer.spare_lru.size(), 0);
        layer.reset_expert_vram_mask((int) layer.hot_local_by_global.size());
    }
}

MoeHybridStorage::~MoeHybridStorage() {
    // Registry entries point into the owner buffers, so remove them before the
    // buffers can be released or their addresses reused.
    unregister_mix_tensors();
    release_prefill_arenas();
    release_graph_caches();
    for (auto & layer : layers) {
        free_hot_stack(layer);
        if (layer.cold_buf) {
            ggml_backend_buffer_free(layer.cold_buf);
            layer.cold_buf = nullptr;
        }
        if (layer.cold_ctx) {
            ggml_free(layer.cold_ctx);
            layer.cold_ctx = nullptr;
        }
        layer.gate_cold = nullptr;
        layer.up_cold = nullptr;
        layer.down_cold = nullptr;
        layer.gate_up_cold = nullptr;
    }
    if (cpu_backend) {
        ggml_backend_free(cpu_backend);
        cpu_backend = nullptr;
    }
    if (mmap_data) {
#if !defined(_WIN32)
        ::munmap(const_cast<void *>(mmap_data), mmap_size);
#else
        // On Windows, the mapping is unmapped when the view handle is closed.
        // mmap_data was mapped via MapViewOfFile; UnmapViewOfFile is the correct cleanup.
        ::UnmapViewOfFile(mmap_data);
#endif
        mmap_data = nullptr;
        mmap_size = 0;
    }
}

bool MoeHybridStorage::matches(const MoeHybridConfig & cfg) const {
    return placement.matches(cfg) &&
           (int)layers.size() == cfg.n_layer &&
           cold_backend_kind == cfg.cold_expert_backend &&
           materialized_hot_experts == cfg.materialize_hot_experts &&
           materialized_cold_experts == cfg.materializes_cold_experts() &&
           mixed_mmq_policy == cfg.mixed_mmq_policy;
}

bool MoeHybridStorage::empty() const {
    return layers.empty();
}

void MoeHybridStorage::count_routes(int layer, const int32_t * expert_ids, size_t n) {
    if (layer < 0 || (size_t)layer >= layers.size()) return;
    const MoeHybridLayerStorage & st = layers[(size_t)layer];
    // Classify by the owner maps decode routes with (the physical ones when
    // no decode maps are set), as the evaluator does.
    const std::vector<int32_t> & hot = st.decode_hot_local_by_global.empty()
        ? st.hot_local_by_global : st.decode_hot_local_by_global;
    for (size_t i = 0; i < n; ++i) {
        const int32_t gid = expert_ids[i];
        if (gid < 0 || (size_t)gid >= hot.size()) continue;
        if (hot[(size_t)gid] >= 0) {
            ++route_counts.primary;
        } else if (st.is_streamed(gid)) {
            ++route_counts.streamed;
        } else {
            ++route_counts.secondary;
        }
    }
}

// Fills the cold stack of layer `il`: the complement of the hot set by
// default, or the layer's explicit cfg.cold_expert_ids. When the cold stack
// is materialized, the experts it leaves out are streamed (n_streamed);
// otherwise every cold expert is.
static bool assign_cold_experts(const MoeHybridConfig & cfg, int il,
                                const std::vector<uint8_t> & is_hot,
                                bool duplicate_hot_on_cold,
                                bool materialized,
                                MoeHybridLayerStorage & dst,
                                std::string * err) {
    if (cfg.cold_expert_ids.empty()) {
        for (int expert = 0; expert < cfg.n_expert; ++expert) {
            if (duplicate_hot_on_cold || !is_hot[(size_t)expert]) {
                dst.cold_local_by_global[(size_t)expert] = (int32_t)dst.cold_expert_ids.size();
                dst.cold_expert_ids.push_back((int32_t)expert);
            }
        }
        dst.n_streamed = materialized ? 0 : (int)dst.cold_expert_ids.size();
        return true;
    }
    if (cfg.cold_expert_ids.size() != (size_t)cfg.n_layer || duplicate_hot_on_cold || !materialized) {
        if (err) {
            *err = "explicit cold-stack owners need one list per layer, a materialized "
                   "cold stack and no duplicated hot experts";
        }
        return false;
    }
    for (int32_t expert : cfg.cold_expert_ids[(size_t)il]) {
        if (expert < 0 || expert >= cfg.n_expert || is_hot[(size_t)expert] ||
            dst.cold_local_by_global[(size_t)expert] >= 0) {
            if (err) {
                *err = "explicit cold-stack expert " + std::to_string(expert) + " in layer " +
                       std::to_string(il) + " is out of range, hot, or listed twice";
            }
            return false;
        }
        dst.cold_local_by_global[(size_t)expert] = (int32_t)dst.cold_expert_ids.size();
        dst.cold_expert_ids.push_back(expert);
    }
    int owned = 0;
    for (uint8_t hot : is_hot) owned += hot ? 1 : 0;
    int foreign = 0;
    if (!cfg.foreign_expert_ids.empty()) {
        if (cfg.foreign_expert_ids.size() != (size_t)cfg.n_layer) {
            if (err) *err = "foreign expert lists need one list per layer";
            return false;
        }
        dst.foreign_by_global.assign((size_t)cfg.n_expert, 0);
        dst.foreign_routes = true;
        for (int32_t expert : cfg.foreign_expert_ids[(size_t)il]) {
            if (expert < 0 || expert >= cfg.n_expert || is_hot[(size_t)expert] ||
                dst.cold_local_by_global[(size_t)expert] >= 0 ||
                dst.foreign_by_global[(size_t)expert]) {
                if (err) {
                    *err = "foreign expert " + std::to_string(expert) + " in layer " +
                           std::to_string(il) + " is out of range, resident, or listed twice";
                }
                return false;
            }
            dst.foreign_by_global[(size_t)expert] = 1;
            ++foreign;
        }
    }
    dst.n_streamed = cfg.n_expert - owned - (int)dst.cold_expert_ids.size() - foreign;
    return true;
}

bool build_moe_hybrid_storage(const MoeHybridConfig & cfg,
                              ggml_backend_t gpu_backend,
                              const MoeHybridPlacement & placement,
                              const std::vector<MoeLayerDesc> & layer_descs,
                              MoeHybridStorage & out,
                              std::string * err,
                              ggml_backend_t cold_gpu_backend) {
    if (!placement.matches(cfg)) {
        if (err) *err = "placement does not match config";
        return false;
    }
    if ((int)layer_descs.size() != cfg.n_layer) {
        if (err) *err = "layer_descs size does not match n_layer";
        return false;
    }

    out.placement = placement;
    out.layers.resize((size_t)cfg.n_layer);
    out.cpu_backend = ggml_backend_cpu_init();
    if (!out.cpu_backend) {
        if (err) *err = "failed to init cpu backend";
        return false;
    }
    ggml_backend_cpu_set_n_threads(out.cpu_backend, std::max(1, std::min(cfg.n_expert_used, 8)));
    out.cold_backend_kind = cfg.cold_expert_backend;
    out.materialized_hot_experts = cfg.materialize_hot_experts;
    out.mixed_mmq_policy = cfg.mixed_mmq_policy;
    out.materialized_cold_experts = cfg.materializes_cold_experts();
    // Cold owner None (cluster expert-parallel): non-resident routes are
    // reduced by another process, so there is no cold backend, no cold
    // buffer and no cold expert map on this side.
    const bool no_cold_owner =
        cfg.cold_expert_backend == MoeHybridColdBackend::None;
    out.cold_backend = no_cold_owner ? nullptr
        : cfg.cold_expert_backend == MoeHybridColdBackend::Gpu
            ? (cold_gpu_backend ? cold_gpu_backend : gpu_backend)
            : out.cpu_backend;
    if (!out.cold_backend && !no_cold_owner) {
        if (err) *err = "failed to select cold expert backend";
        return false;
    }
    const bool duplicate_hot_on_cold =
        out.cold_backend_kind == MoeHybridColdBackend::Gpu &&
        duplicate_hot_experts_on_cold_gpu();
    if (duplicate_hot_on_cold) {
        std::fprintf(stderr,
                     "[hybrid-storage] duplicating hot experts on cold GPU "
                     "for a full expert stack\n");
    }

    for (int il = 0; il < cfg.n_layer; ++il) {
        const MoeLayerDesc & desc = layer_descs[(size_t)il];
        MoeHybridLayerStorage & dst = out.layers[(size_t)il];
        dst.cold_backend = out.cold_backend;
        dst.cold_backend_kind = out.cold_backend_kind;

        // Skip dense layers (no experts)
        if (!desc.ffn_gate_exps && !desc.ffn_up_exps && !desc.ffn_down_exps && !desc.ffn_gate_up_exps) {
            continue;
        }

        dst.hot_expert_ids = placement.hot_expert_ids[(size_t)il];
        dst.hot_local_by_global.assign((size_t)cfg.n_expert, -1);
        dst.cold_local_by_global.assign((size_t)cfg.n_expert, -1);

        std::vector<uint8_t> is_hot((size_t)cfg.n_expert, 0);
        for (size_t i = 0; i < dst.hot_expert_ids.size(); ++i) {
            const int32_t expert = dst.hot_expert_ids[i];
            if (expert < 0 || expert >= cfg.n_expert) {
                if (err) *err = "hot expert id out of range";
                return false;
            }
            dst.hot_local_by_global[(size_t)expert] = (int32_t)i;
            is_hot[(size_t)expert] = 1;
        }
        dst.decode_hot_local_by_global = dst.hot_local_by_global;
        if (!no_cold_owner &&
            !assign_cold_experts(cfg, il, is_hot, duplicate_hot_on_cold,
                                 cfg.materializes_cold_experts(), dst, err)) {
            return false;
        }
        dst.decode_cold_local_by_global = dst.cold_local_by_global;

        // Populate the model-sized VRAM bitmask from hot expert IDs.
        dst.reset_expert_vram_mask(cfg.n_expert);
        for (int32_t eid : dst.hot_expert_ids) {
            dst.set_expert_hot(eid);
        }

        dst.fused_gate_up = desc.has_fused_gate_up();
        if (!validate_expert_tensor(desc.ffn_gate_exps, cfg.n_expert, &dst.gate_expert_bytes, err) ||
            !validate_expert_tensor(desc.ffn_up_exps, cfg.n_expert, &dst.up_expert_bytes, err) ||
            !validate_expert_tensor(desc.ffn_down_exps, cfg.n_expert, &dst.down_expert_bytes, err) ||
            !validate_expert_tensor(desc.ffn_gate_up_exps, cfg.n_expert, &dst.gate_up_expert_bytes, err)) {
            return false;
        }

        const int cold_count = (int)dst.cold_expert_ids.size();
        const int hot_count = (int)dst.hot_expert_ids.size();

        // Allocate hot expert tensors on GPU
        if (hot_count > 0 && cfg.materialize_hot_experts) {
            ggml_init_params ip{};
            ip.mem_size   = 16 * ggml_tensor_overhead();
            ip.mem_buffer = nullptr;
            ip.no_alloc   = true;
            dst.hot_ctx = ggml_init(ip);
            if (!dst.hot_ctx) {
                if (err) *err = "failed to init hot_ctx";
                return false;
            }
            if (dst.fused_gate_up) {
                dst.gate_up_hot = new_like_with_expert_count(dst.hot_ctx, desc.ffn_gate_up_exps, hot_count);
                dst.down_hot    = new_like_with_expert_count(dst.hot_ctx, desc.ffn_down_exps, hot_count);
            } else {
                dst.gate_hot = new_like_with_expert_count(dst.hot_ctx, desc.ffn_gate_exps, hot_count);
                dst.up_hot   = new_like_with_expert_count(dst.hot_ctx, desc.ffn_up_exps, hot_count);
                dst.down_hot = new_like_with_expert_count(dst.hot_ctx, desc.ffn_down_exps, hot_count);
            }
            dst.hot_buf = ggml_backend_alloc_ctx_tensors(dst.hot_ctx, gpu_backend);
            if (!dst.hot_buf) {
                if (err) *err = "failed to allocate hot expert buffer";
                return false;
            }
            ggml_backend_buffer_set_usage(dst.hot_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            std::vector<uint8_t> hot_bytes;
            if (dst.fused_gate_up) {
                if (!read_expert_slices(gpu_backend, desc.ffn_gate_up_exps, dst.hot_expert_ids,
                                        dst.gate_up_expert_bytes, hot_bytes, err))
                    return false;
                ggml_backend_tensor_set(dst.gate_up_hot, hot_bytes.data(), 0, hot_bytes.size());
                if (!read_expert_slices(gpu_backend, desc.ffn_down_exps, dst.hot_expert_ids,
                                        dst.down_expert_bytes, hot_bytes, err))
                    return false;
                ggml_backend_tensor_set(dst.down_hot, hot_bytes.data(), 0, hot_bytes.size());
            } else {
                if (!read_expert_slices(gpu_backend, desc.ffn_gate_exps, dst.hot_expert_ids,
                                        dst.gate_expert_bytes, hot_bytes, err))
                    return false;
                ggml_backend_tensor_set(dst.gate_hot, hot_bytes.data(), 0, hot_bytes.size());
                if (!read_expert_slices(gpu_backend, desc.ffn_up_exps, dst.hot_expert_ids,
                                        dst.up_expert_bytes, hot_bytes, err))
                    return false;
                ggml_backend_tensor_set(dst.up_hot, hot_bytes.data(), 0, hot_bytes.size());
                if (!read_expert_slices(gpu_backend, desc.ffn_down_exps, dst.hot_expert_ids,
                                        dst.down_expert_bytes, hot_bytes, err))
                    return false;
                ggml_backend_tensor_set(dst.down_hot, hot_bytes.data(), 0, hot_bytes.size());
            }
        }

        // Allocate cold expert tensors on the selected cold backend.
        if (cold_count > 0 && cfg.materializes_cold_experts()) {
            ggml_init_params ip{};
            ip.mem_size   = 16 * ggml_tensor_overhead();
            ip.mem_buffer = nullptr;
            ip.no_alloc   = true;
            dst.cold_ctx = ggml_init(ip);
            if (!dst.cold_ctx) {
                if (err) *err = "failed to init cold_ctx";
                return false;
            }
            if (dst.fused_gate_up) {
                dst.gate_up_cold = new_like_with_expert_count(dst.cold_ctx, desc.ffn_gate_up_exps, cold_count);
                dst.down_cold    = new_like_with_expert_count(dst.cold_ctx, desc.ffn_down_exps, cold_count);
            } else {
                dst.gate_cold = new_like_with_expert_count(dst.cold_ctx, desc.ffn_gate_exps, cold_count);
                dst.up_cold   = new_like_with_expert_count(dst.cold_ctx, desc.ffn_up_exps, cold_count);
                dst.down_cold = new_like_with_expert_count(dst.cold_ctx, desc.ffn_down_exps, cold_count);
            }
            dst.cold_buf = ggml_backend_alloc_ctx_tensors(dst.cold_ctx, out.cold_backend);
            if (!dst.cold_buf) {
                if (err) {
                    *err = (out.cold_backend_kind == MoeHybridColdBackend::Gpu)
                        ? "failed to allocate cold expert GPU buffer"
                        : "failed to allocate cold expert CPU buffer";
                }
                return false;
            }
            ggml_backend_buffer_set_usage(dst.cold_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            std::vector<uint8_t> cold_bytes;
            if (dst.fused_gate_up) {
                if (!read_expert_slices(gpu_backend, desc.ffn_gate_up_exps, dst.cold_expert_ids,
                                        dst.gate_up_expert_bytes, cold_bytes, err))
                    return false;
                ggml_backend_tensor_set(dst.gate_up_cold, cold_bytes.data(), 0, cold_bytes.size());
                if (!read_expert_slices(gpu_backend, desc.ffn_down_exps, dst.cold_expert_ids,
                                        dst.down_expert_bytes, cold_bytes, err))
                    return false;
                ggml_backend_tensor_set(dst.down_cold, cold_bytes.data(), 0, cold_bytes.size());
            } else {
                if (!read_expert_slices(gpu_backend, desc.ffn_gate_exps, dst.cold_expert_ids,
                                        dst.gate_expert_bytes, cold_bytes, err))
                    return false;
                ggml_backend_tensor_set(dst.gate_cold, cold_bytes.data(), 0, cold_bytes.size());
                if (!read_expert_slices(gpu_backend, desc.ffn_up_exps, dst.cold_expert_ids,
                                        dst.up_expert_bytes, cold_bytes, err))
                    return false;
                ggml_backend_tensor_set(dst.up_cold, cold_bytes.data(), 0, cold_bytes.size());
                if (!read_expert_slices(gpu_backend, desc.ffn_down_exps, dst.cold_expert_ids,
                                        dst.down_expert_bytes, cold_bytes, err))
                    return false;
                ggml_backend_tensor_set(dst.down_cold, cold_bytes.data(), 0, cold_bytes.size());
            }
        }
    }

    return true;
}

bool build_moe_hybrid_storage_from_file(
    const MoeHybridConfig & cfg,
    ggml_backend_t gpu_backend,
    const MoeHybridPlacement & placement,
    const std::vector<MoeLayerDesc> & layer_descs,
    const std::vector<LayerExpertFileData> & file_data,
    MoeHybridStorage & out,
    std::string * err,
    int cache_slots,
    bool allocate_cold,
    ggml_backend_t cold_gpu_backend,
    const void * readonly_file_mmap,
    size_t readonly_file_mmap_size,
    int readonly_file_fd,
    const TensorFileReader * reader) {

    if (!placement.matches(cfg)) {
        if (err) *err = "placement does not match config";
        return false;
    }
    if ((int)layer_descs.size() != cfg.n_layer || (int)file_data.size() != cfg.n_layer) {
        if (err) *err = "layer_descs/file_data size does not match n_layer";
        return false;
    }

    out.placement = placement;
    out.layers.resize((size_t)cfg.n_layer);
    out.cpu_backend = ggml_backend_cpu_init();
    if (!out.cpu_backend) {
        if (err) *err = "failed to init cpu backend";
        return false;
    }
    ggml_backend_cpu_set_n_threads(out.cpu_backend, std::max(1, std::min(cfg.n_expert_used, 8)));
    out.cold_backend_kind = cfg.cold_expert_backend;
    out.materialized_hot_experts = cfg.materialize_hot_experts;
    out.mixed_mmq_policy = cfg.mixed_mmq_policy;
    out.materialized_cold_experts = cfg.materializes_cold_experts();
    // Cold owner None (cluster expert-parallel): non-resident routes are
    // reduced by another process, so there is no cold backend, no cold
    // buffer and no cold expert map on this side.
    const bool no_cold_owner =
        cfg.cold_expert_backend == MoeHybridColdBackend::None;
    out.cold_backend = no_cold_owner ? nullptr
        : cfg.cold_expert_backend == MoeHybridColdBackend::Gpu
            ? (cold_gpu_backend ? cold_gpu_backend : gpu_backend)
            : out.cpu_backend;
    if (!out.cold_backend && !no_cold_owner) {
        if (err) *err = "failed to select cold expert backend";
        return false;
    }
    const bool duplicate_hot_on_cold =
        out.cold_backend_kind == MoeHybridColdBackend::Gpu && allocate_cold &&
        duplicate_hot_experts_on_cold_gpu();
    if (duplicate_hot_on_cold) {
        std::fprintf(stderr,
                     "[hybrid-storage] duplicating hot experts on cold GPU "
                     "for a full expert stack\n");
    }

    ExpertCopier copier(readonly_file_mmap, reader, err);
    for (int il = 0; il < cfg.n_layer; ++il) {
        const MoeLayerDesc & desc = layer_descs[(size_t)il];
        const LayerExpertFileData & fd = file_data[(size_t)il];
        MoeHybridLayerStorage & dst = out.layers[(size_t)il];
        dst.cold_backend = out.cold_backend;
        dst.cold_backend_kind = out.cold_backend_kind;

        // Skip dense layers (no experts)
        if (!desc.ffn_gate_exps && !desc.ffn_up_exps && !desc.ffn_down_exps && !desc.ffn_gate_up_exps) {
            continue;
        }

        dst.hot_expert_ids = placement.hot_expert_ids[(size_t)il];
        dst.hot_local_by_global.assign((size_t)cfg.n_expert, -1);
        dst.cold_local_by_global.assign((size_t)cfg.n_expert, -1);

        std::vector<uint8_t> is_hot((size_t)cfg.n_expert, 0);
        for (size_t i = 0; i < dst.hot_expert_ids.size(); ++i) {
            const int32_t expert = dst.hot_expert_ids[i];
            if (expert < 0 || expert >= cfg.n_expert) {
                if (err) *err = "hot expert id out of range";
                return false;
            }
            dst.hot_local_by_global[(size_t)expert] = (int32_t)i;
            is_hot[(size_t)expert] = 1;
        }
        dst.decode_hot_local_by_global = dst.hot_local_by_global;
        if (allocate_cold && !no_cold_owner &&
            !assign_cold_experts(cfg, il, is_hot, duplicate_hot_on_cold,
                                 cfg.materializes_cold_experts(), dst, err)) {
            return false;
        }
        dst.decode_cold_local_by_global = dst.cold_local_by_global;

        // Populate the model-sized VRAM bitmask from hot expert IDs.
        dst.reset_expert_vram_mask(cfg.n_expert);
        for (int32_t eid : dst.hot_expert_ids) {
            dst.set_expert_hot(eid);
        }

        dst.fused_gate_up = desc.has_fused_gate_up();
        if (!validate_expert_tensor(desc.ffn_gate_exps, cfg.n_expert, &dst.gate_expert_bytes, err) ||
            !validate_expert_tensor(desc.ffn_up_exps, cfg.n_expert, &dst.up_expert_bytes, err) ||
            !validate_expert_tensor(desc.ffn_down_exps, cfg.n_expert, &dst.down_expert_bytes, err) ||
            !validate_expert_tensor(desc.ffn_gate_up_exps, cfg.n_expert, &dst.gate_up_expert_bytes, err)) {
            return false;
        }

        const int hot_count = (int)dst.hot_expert_ids.size();
        const int cold_count = (int)dst.cold_expert_ids.size();
        const int spare = (cold_count > 0 && cache_slots > 0)
                          ? std::min(cache_slots, cold_count) : 0;
        dst.hot_active  = hot_count;
        dst.cache_slots = spare;
        dst.spare_global.assign((size_t)spare, -1);
        dst.spare_lru.assign((size_t)spare, 0);

        if (hot_count > 0 && cfg.materialize_hot_experts &&
            !materialize_hot_layer(dst, desc, fd, gpu_backend, copier, il, err)) {
            return false;
        }

        // Allocate cold expert tensors on the selected cold backend.
        if (allocate_cold && cold_count > 0 && cfg.materializes_cold_experts()) {
            ggml_init_params ip{};
            ip.mem_size   = 16 * ggml_tensor_overhead();
            ip.mem_buffer = nullptr;
            ip.no_alloc   = true;
            dst.cold_ctx = ggml_init(ip);
            if (!dst.cold_ctx) {
                if (err) *err = "failed to init cold_ctx";
                return false;
            }
            if (dst.fused_gate_up) {
                dst.gate_up_cold = new_like_with_expert_count(dst.cold_ctx, desc.ffn_gate_up_exps, cold_count);
                dst.down_cold    = new_like_with_expert_count(dst.cold_ctx, desc.ffn_down_exps, cold_count);
            } else {
                dst.gate_cold = new_like_with_expert_count(dst.cold_ctx, desc.ffn_gate_exps, cold_count);
                dst.up_cold   = new_like_with_expert_count(dst.cold_ctx, desc.ffn_up_exps, cold_count);
                dst.down_cold = new_like_with_expert_count(dst.cold_ctx, desc.ffn_down_exps, cold_count);
            }
            dst.cold_buf = ggml_backend_alloc_ctx_tensors(dst.cold_ctx, out.cold_backend);
            if (!dst.cold_buf) {
                if (err) {
                    *err = (out.cold_backend_kind == MoeHybridColdBackend::Gpu)
                        ? "failed to allocate cold expert GPU buffer"
                        : "failed to allocate cold expert CPU buffer";
                }
                return false;
            }
            ggml_backend_buffer_set_usage(dst.cold_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            if (dst.fused_gate_up) {
                if (!copier.copy(dst.gate_up_cold, fd.gate_up_exps, dst.cold_expert_ids, dst.gate_up_expert_bytes)) return false;
                if (!copier.copy(dst.down_cold, fd.down_exps, dst.cold_expert_ids, dst.down_expert_bytes)) return false;
            } else {
                if (!copier.copy(dst.gate_cold, fd.gate_exps, dst.cold_expert_ids, dst.gate_expert_bytes)) return false;
                if (!copier.copy(dst.up_cold, fd.up_exps, dst.cold_expert_ids, dst.up_expert_bytes)) return false;
                if (!copier.copy(dst.down_cold, fd.down_exps, dst.cold_expert_ids, dst.down_expert_bytes)) return false;
            }
        }
        if (!copier.flush()) return false;
        // Only the mmap-retaining wrapper supplies proven file-mapping bounds.
        // All synchronous hot/cold uploads have returned, and both temporary
        // slice buffers are gone. Retain the mapping for future streaming reads.
        if (readonly_file_mmap && readonly_file_fd >= 0 && moe_source_pageout_eligible(
                out.cold_backend_kind == MoeHybridColdBackend::Gpu,
                cfg.materialize_hot_experts, cfg.materializes_cold_experts(),
                allocate_cold && cold_count > 0 && dst.cold_buf != nullptr)) {
            if (dst.fused_gate_up) {
                advise_copied_source(readonly_file_mmap, readonly_file_mmap_size, fd.gate_up_exps, il, readonly_file_fd);
            } else {
                advise_copied_source(readonly_file_mmap, readonly_file_mmap_size, fd.gate_exps, il, readonly_file_fd);
                advise_copied_source(readonly_file_mmap, readonly_file_mmap_size, fd.up_exps, il, readonly_file_fd);
            }
            advise_copied_source(readonly_file_mmap, readonly_file_mmap_size, fd.down_exps, il, readonly_file_fd);
        }
    }

    return true;
}


int moe_hybrid_cache_swap_in(MoeHybridLayerStorage & st, int global_expert,
                             ggml_backend_t gpu_backend) {
    if (global_expert < 0 || global_expert >= (int)st.hot_local_by_global.size()) return -1;
    const int existing = st.hot_local_by_global[(size_t)global_expert];
    if (existing >= 0) {  // already resident (pinned-hot or cached)
        if (existing >= st.hot_active && st.cache_slots > 0) {
            const int sl = existing - st.hot_active;
            if (sl >= 0 && sl < st.cache_slots) st.spare_lru[(size_t)sl] = ++st.lru_clock;
        }
        return existing;
    }
    if (st.cache_slots <= 0) return -1;  // no cache
    const int cold_local = st.cold_local_by_global[(size_t)global_expert];
    if (cold_local < 0) return -1;       // not a cold expert
    // Validate the tensors for whichever expert layout this model uses.
    if (st.fused_gate_up) {
        if (!st.gate_up_hot || !st.down_hot || !st.gate_up_cold || !st.down_cold) return -1;
    } else {
        if (!st.gate_hot || !st.up_hot || !st.down_hot ||
            !st.gate_cold || !st.up_cold || !st.down_cold) return -1;
    }

    // Pick a free spare slot, else evict the LRU one.
    int slot = -1; uint64_t best = (uint64_t)-1;
    for (int i = 0; i < st.cache_slots; ++i) {
        if (st.spare_global[(size_t)i] < 0) { slot = i; break; }
        if (st.spare_lru[(size_t)i] < best) { best = st.spare_lru[(size_t)i]; slot = i; }
    }
    if (slot < 0) return -1;
    const int evicted = st.spare_global[(size_t)slot];
    if (evicted >= 0) st.hot_local_by_global[(size_t)evicted] = -1;  // evicted -> served cold again
    st.clear_expert_hot(evicted);

    const int hslot = st.hot_active + slot;  // hot-local index of the spare slot
    auto copy_slice = [&](ggml_tensor * cold_t, ggml_tensor * hot_t, size_t ebytes) {
        const uint8_t * src = (const uint8_t *)cold_t->data + (size_t)cold_local * ebytes;
        // Pinned cold store + async H2D on cudaStreamPerThread -> overlaps the
        // compute stream. Pinned makes cudaMemcpyAsync truly asynchronous.
        ggml_backend_tensor_set_async(gpu_backend, hot_t, src, (size_t)hslot * ebytes, ebytes);
    };
    if (st.fused_gate_up) {
        copy_slice(st.gate_up_cold, st.gate_up_hot, st.gate_up_expert_bytes);
        copy_slice(st.down_cold,    st.down_hot,    st.down_expert_bytes);
    } else {
        copy_slice(st.gate_cold, st.gate_hot, st.gate_expert_bytes);
        copy_slice(st.up_cold,   st.up_hot,   st.up_expert_bytes);
        copy_slice(st.down_cold, st.down_hot, st.down_expert_bytes);
    }

    st.hot_local_by_global[(size_t)global_expert] = hslot;
    st.set_expert_hot(global_expert);
    st.spare_global[(size_t)slot] = global_expert;
    st.spare_lru[(size_t)slot] = ++st.lru_clock;
    return hslot;
}

MoeSparkBudget spark_budget_split(uint64_t expert_budget, uint64_t total_expert_bytes,
                                  int n_expert, uint64_t core_kv_safety,
                                  uint64_t target_bytes) {
    if (target_bytes > 0) {
        const uint64_t avail = target_bytes > core_kv_safety ? target_bytes - core_kv_safety : 0;
        if (avail < expert_budget) expert_budget = avail;
    }
    MoeSparkBudget r{expert_budget, 0};
    if (n_expert > 0 && total_expert_bytes > 0 && expert_budget > 0) {
        const uint64_t bytes_per_slot = total_expert_bytes / (uint64_t)n_expert;  // 1 expert, all layers
        if (bytes_per_slot > 0) {
            uint64_t reserve = expert_budget / 8;             // ~12% for the cache ring
            const uint64_t cap = 1536ULL * 1024 * 1024;       // capped at 1.5 GiB
            if (reserve > cap) reserve = cap;
            const int slots = (int)(reserve / bytes_per_slot);
            if (slots > 0) {
                r.cache_slots = slots;
                r.hot_bytes = expert_budget - (uint64_t)slots * bytes_per_slot;
            }
        }
    }
    return r;
}

bool rematerialize_moe_hybrid_hot_experts(ggml_backend_t gpu_backend,
                                          const std::vector<MoeLayerDesc> & layer_descs,
                                          MoeHybridStorage & storage,
                                          std::string * err,
                                          const TensorFileReader * reader) {
    if (!storage.materialized_hot_experts) return true;
    if (!storage.has_mmap() || storage.layer_regions.size() != storage.layers.size() ||
        layer_descs.size() != storage.layers.size()) {
        if (err) *err = "hot experts come back from the retained file mapping, which this storage lacks";
        return false;
    }
    const auto * base = static_cast<const uint8_t *>(storage.mmap_data);
    const auto file_data = [base](const ExpertFileRegion & region) {
        return region.size > 0 ? ExpertTensorFileData{base + region.offset, region.size} : ExpertTensorFileData{};
    };
    ExpertCopier copier(storage.mmap_data, reader, err);
    for (size_t il = 0; il < storage.layers.size(); ++il) {
        MoeHybridLayerStorage & dst = storage.layers[il];
        if (dst.hot_expert_ids.empty()) continue;
        if (dst.hot_buf) {
            if (err) *err = "hot experts are already resident";
            return false;
        }
        const LayerExpertRegions & regions = storage.layer_regions[il];
        LayerExpertFileData fd;
        fd.gate_exps = file_data(regions.gate_exps);
        fd.up_exps = file_data(regions.up_exps);
        fd.down_exps = file_data(regions.down_exps);
        fd.gate_up_exps = file_data(regions.gate_up_exps);
        if (!materialize_hot_layer(dst, layer_descs[il], fd, gpu_backend, copier, (int) il, err)) {
            return false;
        }
        for (int32_t expert : dst.hot_expert_ids) dst.set_expert_hot(expert);
    }
    // One read for every layer: each read starts the reader's threads, and
    // with them their staging for the copies to the GPU, anew.
    return copier.flush();
}

bool build_moe_hybrid_storage_from_file_with_mmap(
    const MoeHybridConfig & cfg,
    ggml_backend_t gpu_backend,
    const MoeHybridPlacement & placement,
    const std::vector<MoeLayerDesc> & layer_descs,
    const std::vector<LayerExpertFileData> & file_data,
    const void * mmap_base,
    size_t mmap_total_size,
    MoeHybridStorage & out,
    std::string * err,
    int cache_slots,
    ggml_backend_t cold_gpu_backend,
    int readonly_file_fd,
    const TensorFileReader * reader) {

    // First build storage normally (hot GPU + cold CPU buffers).
    if (!build_moe_hybrid_storage_from_file(
            cfg, gpu_backend, placement, layer_descs, file_data,
            out, err, cache_slots, true, cold_gpu_backend, mmap_base, mmap_total_size, readonly_file_fd,
            reader)) {
        return false;
    }

    // Store mmap metadata for streaming prefill.
    out.mmap_data = mmap_base;
    out.mmap_size = mmap_total_size;

    // Compute per-layer expert file regions (offsets relative to mmap base).
    const auto * base = static_cast<const uint8_t *>(mmap_base);
    out.layer_regions.resize((size_t)cfg.n_layer);
    for (int il = 0; il < cfg.n_layer; ++il) {
        const auto & fd = file_data[(size_t)il];
        auto & reg = out.layer_regions[(size_t)il];

        if (fd.gate_exps.data && fd.gate_exps.size > 0) {
            reg.gate_exps.offset = (size_t)(fd.gate_exps.data - base);
            reg.gate_exps.size = fd.gate_exps.size;
        }
        if (fd.up_exps.data && fd.up_exps.size > 0) {
            reg.up_exps.offset = (size_t)(fd.up_exps.data - base);
            reg.up_exps.size = fd.up_exps.size;
        }
        if (fd.down_exps.data && fd.down_exps.size > 0) {
            reg.down_exps.offset = (size_t)(fd.down_exps.data - base);
            reg.down_exps.size = fd.down_exps.size;
        }
        if (fd.gate_up_exps.data && fd.gate_up_exps.size > 0) {
            reg.gate_up_exps.offset = (size_t)(fd.gate_up_exps.data - base);
            reg.gate_up_exps.size = fd.gate_up_exps.size;
        }

        // Copy per-expert byte sizes from layer storage (already computed)
        const auto & ls = out.layers[(size_t)il];
        reg.expert_bytes_gate    = ls.gate_expert_bytes;
        reg.expert_bytes_up      = ls.up_expert_bytes;
        reg.expert_bytes_down    = ls.down_expert_bytes;
        reg.expert_bytes_gate_up = ls.gate_up_expert_bytes;
        reg.fused_gate_up        = ls.fused_gate_up;
    }

    return true;
}

}  // namespace luce::common
