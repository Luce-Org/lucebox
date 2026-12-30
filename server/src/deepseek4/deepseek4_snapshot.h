// DeepSeek V4 KV snapshots.
//
// A snapshot is a right-sized, host-resident copy of a DeepSeek4Cache: the raw
// sliding-window rows, the compressed rows, the indexer rows, the compressor
// states and the HC residual state, plus an optional aux sidecar with the
// host-side decode state (last logits, DSpark feature tail) and an I32 meta
// tensor carrying the per-layer row counts and the cache position.
//
// Every tensor has a stable name, so the ondisk prefix cache can serialize a
// snapshot context and deepseek4_snapshot_bind() can rebind it after a reload.
//
// Two ways to build one:
//   * deepseek4_snapshot_save(): own context + buffer (monolithic backend,
//     DSpark rollback, IPC target shards).
//   * deepseek4_snapshot_declare() + deepseek4_snapshot_fill(): several
//     snapshots share one caller-owned context (layer-split adapter merges
//     all shards into a single serializable context, no second copy).
//
// deepseek4_snapshot_validate() checks every tensor against the geometry the
// weights imply, so a malformed or foreign file is rejected before it is
// adopted.
#pragma once

#include "deepseek4_internal.h"

#include <string>
#include <vector>

namespace luce::common {

// Host-side decode state persisted next to the cache tensors so an adopted
// (deserialized) snapshot resumes exactly like an in-memory one.
struct DeepSeek4SnapshotAux {
    const float * logits = nullptr;
    size_t        n_logits = 0;
    const float * spec_feat = nullptr;
    size_t        n_spec_feat = 0;
};

// Layout of DeepSeek4Snapshot::meta_snap (I32):
//   [0] version, [1] n_layer, [2] n_vocab, [3] n_spec_feat, [4] cur_pos,
//   then per layer: n_comp, n_index_comp,
//   then the token ids at cur_pos - 1, cur_pos - 2, ... (kDeepSeek4SnapMetaTail
//   of them, -1 where unknown): the Engram n-gram context.
// Version 2 carries the per-layer geometry of shared compressed caches
// (V4.1): compressed rows only at kv sources, no compressor state at ratio-1
// sources, index rows at the kv sources that are index sources. Version 3
// adds the Engram context.
constexpr int kDeepSeek4SnapMetaVersion = 3;
constexpr int kDeepSeek4SnapMetaBase = 5;
constexpr int kDeepSeek4SnapMetaTail = DeepSeek4EngramHistory::kMaxTail;

// Metadata recovered by deepseek4_snapshot_bind().
struct DeepSeek4SnapshotBindInfo {
    int n_layer = 0;
    int n_vocab = 0;
    int n_spec_feat = 0;
    int cur_pos = 0;
};

// Tensor names. `prefix` (may be null) is prepended verbatim; the layer-split
// adapter uses "ls<shard>_" so several shards share one context.
std::string deepseek4_snapshot_tensor_name(const char * prefix, const char * base);
std::string deepseek4_snapshot_layer_tensor_name(const char * prefix, const char * fmt, int layer);
extern const char * const kDeepSeek4SnapHcName;
extern const char * const kDeepSeek4SnapMetaName;
extern const char * const kDeepSeek4SnapLogitsName;
extern const char * const kDeepSeek4SnapFeatName;

// Number of ggml tensors one snapshot declares (context sizing).
size_t deepseek4_snapshot_tensor_count(int n_layer, bool with_aux);

// Create the snapshot tensors in `ctx` (a no_alloc context) without copying
// any data. `aux == nullptr` declares no sidecar; otherwise the sidecar is
// sized from the aux lengths (which may be 0). `out` describes the tensors
// afterwards; the caller allocates a buffer for `ctx`, then calls
// deepseek4_snapshot_fill() with the same `aux`. `out.ctx`/`out.buf`/
// `out.owns_storage` are left for the caller to set.
bool deepseek4_snapshot_declare(ggml_context * ctx,
                                const DeepSeek4Cache & cache,
                                const char * name_prefix,
                                const DeepSeek4SnapshotAux * aux,
                                DeepSeek4Snapshot & out);

// deepseek4_snapshot_declare() for the state `cache` will have once it holds
// `tokens` positions: layers in [layer_begin, layer_end) gain the compressed
// and indexer rows completed by then (compress_ratios is indexed by cache
// layer); other layers keep their live counts. Declares shapes only, so a
// caller can size a snapshot before saving it.
bool deepseek4_snapshot_declare_at(ggml_context * ctx,
                                   const DeepSeek4Cache & cache,
                                   int tokens,
                                   const std::vector<uint32_t> & compress_ratios,
                                   int layer_begin, int layer_end,
                                   const char * name_prefix,
                                   const DeepSeek4SnapshotAux * aux,
                                   DeepSeek4Snapshot & out);

// Copy the live cache (and the aux the snapshot was declared with) into the
// allocated snapshot tensors and set `out.cur_pos`. When `base_snap` is a
// compatible whole host-resident snapshot of an earlier prefix, its leading
// compressed/index rows are memcpy'd in host RAM and only the tail rows are
// fetched from `cache`.
bool deepseek4_snapshot_fill(const DeepSeek4Cache & cache,
                             const DeepSeek4SnapshotAux * aux,
                             DeepSeek4Snapshot & out,
                             ggml_backend_t cache_backend = nullptr,
                             bool sync_backend = true,
                             const DeepSeek4Snapshot * base_snap = nullptr);

// declare + allocate on `snapshot_backend` + fill, in a context owned by `out`.
// `aux == nullptr` produces a snapshot without the aux sidecar (not
// exportable to disk; used by DSpark rollback and IPC target shards).
bool deepseek4_snapshot_save(const DeepSeek4Cache & cache,
                             ggml_backend_t snapshot_backend,
                             DeepSeek4Snapshot & out,
                             const DeepSeek4SnapshotAux * aux = nullptr,
                             ggml_backend_t cache_backend = nullptr,
                             const DeepSeek4Snapshot * base_snap = nullptr);

// Build a snapshot directly from one paged KV cache slot (using the exact same
// tensor names, types, and shapes as deepseek4_snapshot_declare(), with a
// zeroed hc_state_snap). When `base_snap` is a compatible whole host-resident
// snapshot of an earlier prefix, leading compressed/index rows are memcpy'd in
// host RAM and only tail blocks are copied from `src`.
bool deepseek4_snapshot_save_paged(const DeepSeek4Weights & w,
                                   const DeepSeek4PagedCache & src,
                                   uint32_t slot,
                                   const int32_t * block_table, uint32_t block_table_len,
                                   int tokens,
                                   ggml_backend_t snapshot_backend,
                                   DeepSeek4Snapshot & out,
                                   const DeepSeek4SnapshotAux * aux = nullptr,
                                   const DeepSeek4Snapshot * base_snap = nullptr);

// Exact ggml host buffer allocation size for deepseek4_snapshot_save_paged()
// (or its state-only form when `state_only` is true).
size_t deepseek4_paged_snapshot_bytes_estimate(const DeepSeek4Weights & w,
                                               const DeepSeek4PagedCache & paged,
                                               int tokens,
                                               const DeepSeek4SnapshotAux * aux,
                                               bool state_only = false);

// A state-only `snap` takes its compressed and index rows from `rows_from`,
// a whole snapshot of a prompt that extends it.
bool deepseek4_snapshot_restore(const DeepSeek4Snapshot & snap,
                                DeepSeek4Cache & cache,
                                const DeepSeek4Snapshot * rows_from = nullptr,
                                ggml_backend_t cache_backend = nullptr,
                                int skip_prefix_tokens = 0,
                                const std::vector<uint32_t> * compress_ratios = nullptr,
                                bool sync_backend = true);

// Free the compressed and index rows of a snapshot that owns its storage and
// keep the rest (DeepSeek4Snapshot::state_only). Row i of those tensors
// depends only on positions before (i + 1) * ratio, so a deeper snapshot of
// the same prompt holds the same rows. False, with `snap` unchanged, when it
// is not a whole owning snapshot or the allocation fails.
bool deepseek4_snapshot_drop_rows(DeepSeek4Snapshot & snap);

// Rebind a deserialized context (tensors named as declared above, optionally
// prefixed) into `out` using the meta tensor for row counts and position.
// Structural only; call deepseek4_snapshot_validate() for types and shapes.
// `out` takes ownership of ctx/buf iff `take_ownership`. Returns false and
// leaves `out` empty on any inconsistency.
bool deepseek4_snapshot_bind(ggml_context * ctx,
                             ggml_backend_buffer_t buf,
                             const char * name_prefix,
                             bool take_ownership,
                             DeepSeek4Snapshot & out,
                             DeepSeek4SnapshotBindInfo * info);

// Check every snapshot tensor against the geometry `w` implies (types, widths,
// state rows, HC size, vocab) and, when `max_ctx > 0`, that the row counts fit
// a cache of that size. `why` receives a short reason on failure.
bool deepseek4_snapshot_validate(const DeepSeek4Weights & w,
                                 int max_ctx,
                                 const DeepSeek4Snapshot & snap,
                                 std::string * why = nullptr,
                                 int layer_begin = 0,
                                 int layer_end = -1);

void free_deepseek4_snapshot(DeepSeek4Snapshot & s);

}  // namespace luce::common
